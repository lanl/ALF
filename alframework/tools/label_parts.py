"""Durable label batches and an atomic HDF5 view of each training generation."""

import json
import os
import warnings
from pathlib import Path

import h5py
import numpy as np

from alframework.tools.files import fsync_file, replaced_atomically
from alframework.tools.label_hdf5 import (
    GROUP_BY, LABEL_PARTS, LABEL_UNITS, PROPERTY_SCHEMA, SCHEMA_VERSION, LabelH5Writer, label_schema_attributes,
    many_groups_warning, split_group_by, validate_label_parts,
)
from alframework.tools.molecules import MOLECULE_ID
from alframework.tools.restarts import HeldLabels, shard_frames
from alframework.tools.data_shards import (PAIR_INDEX_DATASET, STRUCTURE_STATE_DATASETS, layout_conflict,
                                          store_current_data, stored_group_layout)
from alframework.tools.label_sources import LEGACY_LABEL_PROVENANCE, SHARD_LABEL_SOURCES, write_shard_label_sources


STATIC = frozenset(('species', PAIR_INDEX_DATASET))
# A snapshot that maps more part segments than this (groups x the parts each appears in, per column) is slow to
# publish and to read, whatever its grouping.
MANY_SEGMENTS = 1_000_000


def _static_names(columns):
    """The columns of a group stored once for the group: ``nac_pairs``, and ``species`` when it is one row of atoms
    (grouped by formula). Grouped by atom count, ``species`` has a row per frame and is a column like the others."""
    return {key for key in STATIC.intersection(columns) if not (key == 'species' and columns[key].ndim > 1)}


STATE_DEFAULTS = dict(zip(STRUCTURE_STATE_DATASETS, (0, 1)))
#: Columns a part stores only if one of its labels has them, and what they hold for the labels that don't.
OPTIONAL_DEFAULTS = {**STATE_DEFAULTS, MOLECULE_ID: b''}
REJECTED_IDS = 'alf_rejected_label_ids'


# With bounded storage, the longest a coordinator loop pass spends writing label parts beyond its first one.
HOLD_SECONDS = 30.0

# data_by_reference "labels": QM workers write their labels as parts here, and return receipts.
INCOMING = 'incoming'
# The receipts a generation has adopted, one JSON line each, in its part directory.
MANIFEST = 'parts.jsonl'
# On a merged part: the manifest lines (receipts) it holds, so a restart doesn't count them twice.
MERGED_FROM = 'alf_merged_from'
# Processes that merge worker parts into parts of label_storage_batch_size before a snapshot is published.
MERGE_WORKERS = 16


def incoming_directory(snapshot):
    """Where QM workers write label parts for the snapshots beside ``snapshot``, whatever their generation."""
    return part_directory(snapshot).parent / INCOMING


class LabelReceipt:
    """What a QM worker returns for the labels it wrote as one part, instead of the labeled structures.

    ``path`` is the part (``None`` when no label converged), ``formulas`` maps each formula group to its IDs and
    layout (``periodic``, ``tagged``, ``nac_pairs``: :func:`~alframework.tools.data_shards.group_layout`), and ``rejected`` maps each unconverged or invalid label's ID to the reason.
    """

    def __init__(self, path, formulas, rejected):
        self.path = path
        self.formulas = formulas
        self.rejected = rejected

    def ids(self):
        return [i for group in self.formulas.values() for i in group['ids']] + list(self.rejected)

    def __len__(self):
        return sum(len(group['ids']) for group in self.formulas.values()) + len(self.rejected)

    def as_record(self):
        return {'path': self.path, 'formulas': self.formulas, 'rejected': self.rejected}

    @classmethod
    def from_record(cls, record):
        return cls(record['path'], record['formulas'], record['rejected'])

    def __reduce__(self):
        return (LabelReceipt, (self.path, self.formulas, self.rejected))


def _receipt_layout(group):
    """A receipt's formula group layout, without its IDs; older receipts record ``periodic`` alone."""
    return {key: value for key, value in group.items() if key != 'ids'}


def _failure_reason(molecule):
    metadata = molecule.get_metadata() or {}
    # labeling_error is what labelers written for earlier versions of ALF record.
    return str(metadata.get('qm_error') or metadata.get('labeling_error') or 'the label did not converge')


def write_label_part(results, directory, properties, schema, h5_options=None, label_units=None):
    """On a QM worker: screen ``results`` as the coordinator would, store the converged ones as one part in
    ``directory``, and return a :class:`LabelReceipt`.

    Labels that can't be stored are marked unconverged first (``screen_labels``), and a formula group keeps one
    layout within the part, as ``HDF5HeldLabels`` does across parts.
    """
    import uuid
    from alframework.tools.batching import flatten_molecule_output
    from alframework.tools.data_shards import group_key, group_layout, layout_conflict
    from alframework.tools.label_validation import reject_label, screen_labels

    group_by = split_group_by(h5_options)[0]
    results = flatten_molecule_output(results)
    screen_labels(results, properties)
    formulas, rejected, accepted = {}, {}, []
    for result in results:
        if result.check_convergence():
            formula = group_key(result.get_atoms(), group_by)
            layout = group_layout(result, properties)
            group = formulas.setdefault(formula, {'ids': [], **layout})
            reason = layout_conflict(group, layout, formula)
            if reason:
                reject_label(result, reason)
            else:
                group['ids'].append(result.get_moleculeid())
                accepted.append(result)
                continue
        rejected[result.get_moleculeid()] = _failure_reason(result)
    formulas = {formula: group for formula, group in formulas.items() if group['ids']}
    path = None
    if accepted:
        if json.loads(schema) != json.loads(json.dumps(properties)):
            raise ValueError('Worker label properties differ from the configured generation schema.')
        Path(directory).mkdir(parents=True, exist_ok=True)
        path = str(Path(directory) / f'task-{uuid.uuid4().hex}.h5')
        store_current_data(path, accepted, properties, label_units=label_units,
                           attributes={REJECTED_IDS: json.dumps(sorted(rejected))},
                           h5_options={'libver': 'latest', 'track_order': True, **(h5_options or {})})
    return LabelReceipt(path, formulas, rejected)


def _validate_part_schema(handle, metadata):
    if handle.attrs.get(SCHEMA_VERSION, metadata[SCHEMA_VERSION]) != metadata[SCHEMA_VERSION]:
        raise ValueError(f'{handle.filename}: unsupported label schema version for this generation.')
    if handle.attrs.get(GROUP_BY, 'formula') != metadata.get(GROUP_BY, 'formula'):
        raise ValueError(f'{handle.filename}: groups its labels by {handle.attrs.get(GROUP_BY, "formula")}, but this '
                         f'generation groups by {metadata.get(GROUP_BY, "formula")}.')
    for attribute, default in ((PROPERTY_SCHEMA, None), (LABEL_UNITS, '{}')):
        recorded = handle.attrs.get(attribute, default)
        if recorded is None or json.loads(recorded) != json.loads(metadata.get(attribute, default)):
            raise ValueError(f'{handle.filename}: label properties or units differ from this generation.')


def merge_label_parts(job):
    """Merge worker parts into one part: each source read once, its formula groups appended in order.

    ``job`` is ``(target, sources, rejected, metadata, h5_options, lines)``, where ``sources`` lists
    ``(path, excluded)`` with the formula groups to leave out of that part and ``lines`` the manifest lines it
    holds. The part is written to ``target`` all at once, and records ``lines`` (``MERGED_FROM``). Returns
    ``target`` and the converged labels it holds.
    """
    target, sources, rejected, metadata, h5_options, lines = job
    groups, label_sources = {}, {}
    for path, excluded in sources:
        with h5py.File(path, 'r') as handle:
            _validate_part_schema(handle, metadata)
            recorded = handle.attrs.get(SHARD_LABEL_SOURCES, handle.attrs.get(LEGACY_LABEL_PROVENANCE, '[]'))
            for source in json.loads(recorded):
                label_sources.setdefault(json.dumps(source, sort_keys=True, default=str), source)
            for formula, group in handle.items():
                if formula in excluded:
                    continue
                columns = {key: dataset[()] for key, dataset in group.items()}
                merged = groups.setdefault(formula, {'static': {}, 'pieces': []})
                for key in _static_names(columns):
                    value = columns.pop(key)
                    if key in merged['static'] and not np.array_equal(merged['static'][key], value):
                        raise ValueError(f'{path}:{formula} has species or pair ordering that differs from the '
                                         'other parts of its formula.')
                    merged['static'][key] = value
                merged['pieces'].append(columns)
    stored = 0
    with replaced_atomically(target) as partial:
        packer = LabelH5Writer(str(partial), mode='w', **{'libver': 'latest', 'track_order': True,
                                                       **split_group_by(h5_options)[1]})
        try:
            for formula, merged in groups.items():
                pieces = merged['pieces']
                keys = set().union(*pieces)
                if any(set(piece) - OPTIONAL_DEFAULTS.keys() != keys - OPTIONAL_DEFAULTS.keys() for piece in pieces):
                    raise ValueError(f'{formula} has different datasets in different worker parts.')
                data = dict(merged['static'])
                for key in sorted(keys):
                    data[key] = np.concatenate([
                        piece[key] if key in piece else np.full(len(piece['_id']), OPTIONAL_DEFAULTS[key])
                        for piece in pieces])
                stored += len(data['_id'])
                packer.store_data(formula, **data)
            write_shard_label_sources(packer.store, list(label_sources.values()))
            packer.store.attrs[REJECTED_IDS] = json.dumps(sorted(rejected))
            packer.store.attrs.update(metadata)
            packer.store.attrs[MERGED_FROM] = json.dumps(list(lines))
        finally:
            packer.cleanup()
    return str(target), stored


def part_layout(part):
    """What :func:`publish_snapshot` needs from one part: its label sources, and each formula group's frame count,
    static columns and the dtype and shape of its other columns."""
    with h5py.File(part, 'r') as handle:
        recorded = handle.attrs.get(SHARD_LABEL_SOURCES, handle.attrs.get(LEGACY_LABEL_PROVENANCE, '[]'))
        groups = []
        for formula, group in handle.items():
            static_names = _static_names(group)
            static = {key: group[key][:] for key in static_names}
            columns = {key: (value.dtype, value.shape) for key, value in group.items() if key not in static_names}
            groups.append((formula, len(group['_id']), static, columns))
    return json.loads(recorded), groups


def _merge_and_lay_out(job):
    """Merge one part, then read its layout while the merging process still has it in cache, so the coordinator
    doesn't reopen every dataset of every part when it publishes."""
    target, _ = merge_label_parts(job)
    return target, part_layout(target)


def hold_ready(take_one_part, waiting, batch_size, *, drain=False, seconds=HOLD_SECONDS, drain_seconds=None,
               clock=None):
    """Write label parts until enough are written for this loop pass; returns how many were written.

    ``take_one_part()`` holds up to ``batch_size`` finished labels; ``waiting()`` counts the finished labels still
    in the queue. A pass writes one part, then more while a full part is waiting, for up to ``seconds``, so finished
    labels don't wait in memory while the loop writes one part per pass (at large scale a pass takes seconds).
    ``drain`` writes everything, or what it can in ``drain_seconds``. Without a ``batch_size`` (unbounded storage) one
    call holds everything at once.
    """
    import time
    clock = clock or time.monotonic
    started, written = clock(), 0
    while True:
        take_one_part()
        written += 1
        left = waiting() if batch_size is not None else 0
        limit = drain_seconds if drain else seconds
        if not left or (not drain and left < batch_size) or (limit is not None and clock() - started >= limit):
            return written


def part_directory(snapshot):
    snapshot = Path(snapshot)
    return snapshot.parent / '.alf-label-parts' / snapshot.name


class HDF5HeldLabels(HeldLabels):
    """Each held batch is an immutable file in its generation's private directory.

    With ``data_by_reference`` labels, QM workers write their own parts and the coordinator adopts their receipts
    (:meth:`adopt`) into the generation's manifest; :meth:`commit` merges those parts into parts of
    ``batch_size`` labels, with ``merge_workers`` processes, before publishing, so readers see the same layout.
    """

    def __init__(self, snapshot, properties, batch_size, h5_options=None, *, merge_workers=MERGE_WORKERS,
                 keep_worker_parts=False, label_units=None):
        self.h5_options = dict(h5_options or {})
        self.properties = properties
        self.label_units = label_units
        self.schema_attributes = label_schema_attributes(properties, label_units)
        if split_group_by(self.h5_options)[0] != 'formula':
            # Recorded on every merged part and the snapshot, and checked on every part this generation adopts.
            self.schema_attributes[GROUP_BY] = split_group_by(self.h5_options)[0]
        self.schema = self.schema_attributes[PROPERTY_SCHEMA]
        self.batch_size = batch_size
        self.merge_workers = merge_workers
        self.keep_worker_parts = keep_worker_parts
        self.select_snapshot(snapshot)

    def select_snapshot(self, snapshot):
        self.directory = part_directory(snapshot)
        self.failed_since_store = 0
        self._successful = self._converged = self._ids = self._group_layouts = None
        self._receipts = None
        self._next_piece = 0
        self._layouts = {}  # merged part path -> part_layout(), for this generation's snapshot

    def pieces(self):
        return sorted(path.name for path in self.directory.glob('part-*.h5'))

    def manifest(self):
        return self.directory / MANIFEST

    def _scan(self):
        converged, rejected, ids, layouts, merged = 0, 0, set(), {}, set()
        pieces = self.pieces()
        for name in pieces:
            with h5py.File(self.directory / name, 'r') as handle:
                _validate_part_schema(handle, self.schema_attributes)
                merged.update(json.loads(handle.attrs.get(MERGED_FROM, '[]')))
                failed_ids = json.loads(handle.attrs[REJECTED_IDS])
                rejected += len(failed_ids)
                ids.update(failed_ids)
                for formula, group in handle.items():
                    stored_ids = group['_id'].asstr()[:]
                    converged += len(stored_ids)
                    ids.update(stored_ids)
                    layouts[formula] = stored_group_layout(group)
        self._successful = converged + rejected
        self._converged, self._ids, self._group_layouts = converged, ids, layouts
        self._next_piece = int(Path(pieces[-1]).stem.split('-')[-1]) + 1 if pieces else 0
        # Adopted receipts not yet merged; a merged part already counts the ones it holds.
        self._receipts = []
        records = self._manifest_records()
        self._manifest_lines = len(records)
        for line, record in enumerate(records):
            if line not in merged:
                record['_line'] = line
                self._count_receipt(record)

    def _manifest_records(self):
        """The manifest's receipts. A last line a crash cut short was never adopted: it is cut off, so the next
        append starts a line of its own."""
        path = self.manifest()
        if not path.exists():
            return []
        data = path.read_bytes()
        if data and not data.endswith(b'\n'):
            data = data[:data.rfind(b'\n') + 1]
            with open(path, 'r+b') as stream:
                stream.truncate(len(data))
                os.fsync(stream.fileno())
        return [json.loads(line) for line in data.decode().splitlines()]

    def _count_receipt(self, record):
        excluded = record.get('excluded', {})
        for formula, group in record['formulas'].items():
            if formula not in excluded:
                self._group_layouts.setdefault(formula, _receipt_layout(group))
                self._converged += len(group['ids'])
        self._successful += sum(len(group['ids']) for group in record['formulas'].values()) + len(record['rejected'])
        self._ids.update(i for group in record['formulas'].values() for i in group['ids'])
        self._ids.update(record['rejected'])
        self._receipts.append(record)

    def hold(self, results, failed=0):
        if self._ids is None:
            self._scan()
        self.failed_since_store += failed
        for start in range(0, len(results), self.batch_size):
            chunk = results[start:start + self.batch_size]
            self._write_piece(chunk)

    def adopt(self, receipts, failed=0):
        """Record QM workers' parts by their receipts, with one sync of the manifest for the call.

        A formula group whose layout (periodicity, topology-ID columns, ``nac_pairs`` ordering) conflicts with what
        this generation already holds is left out of the part when it is merged, and its labels count as rejected,
        as :meth:`hold` would hold them.
        """
        if self._ids is None:
            self._scan()
        if not receipts:
            self.failed_since_store += failed
            return
        self._ensure_directory()
        records = []
        layouts = dict(self._group_layouts)
        for receipt in receipts:
            record = receipt.as_record()
            excluded = {}
            for formula, group in record['formulas'].items():
                layout = _receipt_layout(group)
                reason = layout_conflict(layouts.setdefault(formula, layout), layout, formula)
                if reason:
                    excluded[formula] = reason
            if excluded:
                record['excluded'] = excluded
            records.append(record)
        first = self._manifest_lines
        manifest = self.manifest()
        created = not manifest.exists()
        with open(manifest, 'a') as stream:
            for record in records:
                stream.write(json.dumps(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if created:
            fsync_file(self.directory)
        self.failed_since_store += failed
        self._manifest_lines += len(records)
        for line, record in enumerate(records, first):
            record['_line'] = line
            self._count_receipt(record)

    def _ensure_directory(self):
        if not self.directory.is_dir():
            self.directory.mkdir(parents=True)
            fsync_file(self.directory.parent)
            fsync_file(self.directory.parent.parent)

    def _write_piece(self, results):
        self._ensure_directory()
        accepted, rejected = [], []
        for result in results:
            self._keep_one_layout(result, self._group_layouts)
            if result.check_convergence():
                accepted.append(result)
            else:
                rejected.append(result.get_moleculeid())
        path = self.directory / f'part-{self._next_piece:08d}.h5'
        try:
            stored = store_current_data(str(path), accepted, self.properties,
                                        attributes={REJECTED_IDS: json.dumps(rejected)}, label_units=self.label_units,
                                        h5_options={'libver': 'latest', 'track_order': True, **self.h5_options})
        except BaseException:
            self._ids = None  # Scan durable pieces and reconstruct the cursor if the caller retries.
            raise
        self._next_piece += 1
        self._successful += len(results)
        self._converged += stored
        self._ids.update(result.get_moleculeid() for result in results)

    def merge_jobs(self):
        """The adopted receipts, in manifest order, as merges of about ``batch_size`` converged labels each."""
        if self._ids is None:
            self._scan()
        jobs, sources, rejected, lines, labels = [], [], {}, [], 0

        def close():
            if lines:
                target = self.directory / f'part-{self._next_piece + len(jobs):08d}.h5'
                jobs.append((str(target), list(sources), dict(rejected), self.schema_attributes,
                             self.h5_options, list(lines)))
                sources.clear()
                rejected.clear()
                lines.clear()

        for record in self._receipts:
            lines.append(record['_line'])
            excluded = record.get('excluded', {})
            rejected.update(record['rejected'])
            for formula, reason in excluded.items():
                rejected.update(dict.fromkeys(record['formulas'][formula]['ids'], reason))
            kept = sum(len(group['ids']) for formula, group in record['formulas'].items() if formula not in excluded)
            if record['path'] is not None:
                sources.append((record['path'], sorted(excluded)))
                labels += kept
            if labels >= self.batch_size:
                close()
                labels = 0
        close()
        return jobs

    def merge(self):
        """Merge the adopted worker parts into this generation's parts, in parallel; returns how many.

        The layout of each merged part is kept for :meth:`commit`'s snapshot (:func:`part_layout`)."""
        jobs = self.merge_jobs()
        if not jobs:
            return 0
        if len(jobs) == 1 or self.merge_workers <= 1:
            merged = [_merge_and_lay_out(job) for job in jobs]
        else:
            import concurrent.futures
            import multiprocessing
            # Spawned, not forked: the coordinator holds Parsl's threads and sockets.
            context = multiprocessing.get_context('spawn')
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(self.merge_workers, len(jobs)),
                                                        mp_context=context) as pool:
                merged = list(pool.map(_merge_and_lay_out, jobs))
        fsync_file(self.directory)
        self._layouts.update(merged)
        self._ids = None  # The merged parts now hold what the receipts described.
        return len(jobs)

    def discard_all(self):
        super().discard_all()
        self.manifest().unlink(missing_ok=True)  # Worker parts it named are orphans, which the next start removes.

    def commit(self, snapshot, properties, attributes):
        if json.dumps(properties, sort_keys=True) != self.schema:
            raise ValueError('Label properties and units must stay fixed while a generation is being written.')
        if self._ids is None:
            self._scan()
        # Every receipt of this generation, merged or not: a merge a crash interrupted may already hold some.
        worker_parts = [record['path'] for record in self._manifest_records() if record['path'] is not None]
        self.merge()
        parts = [self.directory / name for name in self.pieces()]
        stored = publish_snapshot(Path(snapshot), parts, {**attributes, **self.schema_attributes},
                                  layouts=self._layouts)
        if not self.keep_worker_parts:
            for path in worker_parts:
                Path(path).unlink(missing_ok=True)
        return stored

    def recover_snapshot(self, snapshot):
        # Published views still reference these files. Restart must keep them.
        return shard_frames(snapshot)


def remove_orphan_worker_parts(held):
    """Remove worker parts that ``held``'s generation hasn't adopted: a worker wrote them, but the coordinator
    stopped before recording their receipts, or after publishing the snapshot that merged them. Returns how many."""
    incoming = held.directory.parent / INCOMING
    if not incoming.is_dir():
        return 0
    adopted = {record['path'] for record in held._manifest_records()}
    removed = 0
    for path in incoming.glob('task-*.h5'):
        if str(path) not in adopted:
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def publish_snapshot(path, parts, attributes, layouts=None):
    """Keep the per-formula schema, row order, and the parts' label sources.

    ``layouts`` maps a part's path to its :func:`part_layout`, for parts already read; the others are read here.
    """
    if path.exists():
        raise FileExistsError(path)
    layouts = layouts or {}
    relative_paths = [os.path.relpath(part, path.parent) for part in parts]
    groups, sources, frames = {}, {}, 0
    for part, relative in zip(parts, relative_paths):
        recorded, part_groups = layouts.get(str(part)) or part_layout(part)
        for source in recorded:
            sources.setdefault(json.dumps(source, sort_keys=True, default=str), source)
        for formula, size, static, columns in part_groups:
            frames += size
            if formula not in groups:
                groups[formula] = (static, [])
            expected, segments = groups[formula]
            if static.keys() != expected.keys() or any(
                not np.array_equal(value, expected[key]) for key, value in static.items()
            ):
                raise ValueError(f'{part}:{formula} has inconsistent species or pair ordering.')
            segments.append((relative, size, columns))

    # A column that one part has is written for every group, as in a shard stored at once.
    optional = {name for _, segments in groups.values() for _, _, columns in segments
                for name in OPTIONAL_DEFAULTS.keys() & columns.keys()}
    many_groups_warning(path, len(groups), frames, attributes.get(GROUP_BY, 'formula'))
    segments = sum(len(group_segments) for _, group_segments in groups.values())
    if segments > MANY_SEGMENTS:
        warnings.warn(f'{path} maps {segments:,} part segments ({len(groups):,} groups across {len(parts):,} parts), '
                      'so publishing and reading it is dominated by per-segment work.', stacklevel=2)
    with replaced_atomically(path, sync_directory=True) as partial:
        with h5py.File(partial, 'w', libver='latest', track_order=True) as handle:
            for formula, (static, segments) in sorted(groups.items()):
                group = handle.create_group(formula)
                for name, data in static.items():
                    group.create_dataset(name, data=data)
                _write_virtual_columns(group, segments, optional)
            handle.attrs.update(attributes)
            handle.attrs[LABEL_PARTS] = json.dumps(relative_paths)
            write_shard_label_sources(handle, list(sources.values()))
            validate_label_parts(handle)
    return frames


def _write_virtual_columns(group, segments, optional):
    keys = set(segments[0][2]) - OPTIONAL_DEFAULTS.keys()
    frames = sum(size for _, size, _ in segments)
    if any(columns.keys() - OPTIONAL_DEFAULTS.keys() != keys for _, _, columns in segments):
        raise ValueError(f'{group.name} has inconsistent data columns across label parts.')
    keys |= optional
    for name in sorted(keys):
        shapes = {columns[name][1][1:] for _, _, columns in segments if name in columns}
        if len(shapes) > 1:
            raise ValueError(f'{group.name}/{name} has inconsistent shapes across label parts.')
        shape = next(iter(shapes), ())
        dtypes = [columns[name][0] for _, _, columns in segments if name in columns]
        if not dtypes:
            fill = np.array(OPTIONAL_DEFAULTS[name])
            group.create_dataset(name, shape=(frames,), dtype=fill.dtype, fillvalue=fill[()])
            continue
        dtype = np.result_type(*dtypes)
        # The mappings h5py's VirtualLayout and VirtualSource make, through the low-level API, which a snapshot with
        # one formula group per label spends a third less time creating: each part's rows as a hyperslab of the
        # virtual dataset, mapped from all of the part's dataset.
        full = (frames, *shape)
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.VIRTUAL)
        dataset_name = f'{group.name}/{name}'.encode()
        offset = 0
        for source, size, columns in segments:
            if name in columns:
                _, source_shape = columns[name]
                if source_shape[0] != size:
                    raise ValueError(f'{source}:{group.name}/{name} is misaligned with its label IDs.')
                rows = h5py.h5s.create_simple(full)
                rows.select_hyperslab((offset,) + (0,) * len(shape), (size, *shape))
                dcpl.set_virtual(rows, os.fsencode(source), dataset_name, h5py.h5s.create_simple(source_shape))
            offset += size
        if name in STATE_DEFAULTS:  # HDF5 fills text with b'', molecule_id's default, by itself.
            dcpl.set_fill_value(np.array([STATE_DEFAULTS[name]]))
        h5py.h5d.create(group.id, name.encode(), h5py.h5t.py_create(np.dtype(dtype), logical=1),
                        h5py.h5s.create_simple(full), dcpl=dcpl).close()
