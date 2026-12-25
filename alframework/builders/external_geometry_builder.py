"""Import unlabeled geometries without inheriting a source calculation."""

import bisect
import functools
import hashlib
import re
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.io import read

from alframework.builders.rng import seeded_rng
from alframework.tools.atom_order import TOPOLOGY_ATOM_IDS, validated_atom_ids
from alframework.tools.config import integer
from alframework.tools.data_shards import STATE_METADATA, STRUCTURE_STATE_DATASETS
from alframework.tools.elements import atomic_numbers_of, symbol_text
from alframework.tools.files import cached_sha256, file_key, resolve_path
from alframework.tools.label_hdf5 import frame_boundary, validate_label_parts
from alframework.tools.molecules import MOLECULE_ID, MoleculesObject
from alframework.tools.tasks import alf_task


_text = symbol_text

#: How ``selection_mode`` turns a molecule ID into a frame number.
SELECTION_MODES = ('deterministic_hash', 'shuffled', 'sequential', 'sequential_interleave')


class GeometryManifest(Sequence):
    """Every frame in the configured sources, in order, as ``(path, group, frame, sha256)``.

    It stores one count per group rather than one entry per frame, and finds a frame from cumulative
    counts, so it stays small with millions of frames.
    """

    def __init__(self, blocks):
        # A group with no frames shares its start with the next block, and bisect_right skips it.
        self._blocks = list(blocks)
        self._starts, total = [], 0
        for block in self._blocks:
            self._starts.append(total)
            total += block[3]
        self._length = total

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError('geometry manifest index out of range')
        block = bisect.bisect_right(self._starts, index) - 1
        path, group, fingerprint, _ = self._blocks[block]
        return path, group, index - self._starts[block], fingerprint


_SOURCE_INDEX = {}


def _index_source(path):
    """Return a source's SHA-256 and its ``(group, frames)`` counts, scanning it once per worker per version.

    Label shards are written once and renamed into place, so after the first builder task on a worker
    each shard costs one ``stat``, not a full read.
    """
    key = file_key(path)
    cached = _SOURCE_INDEX.get(key[0])
    if cached is not None and cached[0] == key:
        return cached[1]
    fingerprint = cached_sha256(path)
    if path.suffix.lower() in {'.xyz', '.extxyz'}:
        counts = [(None, len(read(str(path), index=':', parallel=False)))]
    elif path.suffix.lower() in {'.h5', '.hdf5'}:
        with h5py.File(path, 'r') as handle:
            # HDF5 reads a missing label part as zeros, which would replay as atoms at the origin.
            validate_label_parts(handle)
            groups = []
            if 'coordinates' in handle and 'species' in handle:
                groups.append('/')
            handle.visititems(lambda name, obj: groups.append(name)
                              if isinstance(obj, h5py.Group) and 'coordinates' in obj
                              and 'species' in obj else None)
            counts = []
            for name in sorted(groups):
                coordinates = handle[name]['coordinates']
                if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
                    raise ValueError(f'{path}:{name}/coordinates must be [frames, atoms, 3]')
                counts.append((name, len(coordinates)))
    else:
        raise ValueError(f'Unsupported geometry file: {path}')
    # Only the latest version of each path is kept.
    _SOURCE_INDEX[key[0]] = (key, (fingerprint, counts))
    return fingerprint, counts


def geometry_manifest(builder_config, master_directory=None):
    """Index files in configured order, HDF5 groups in sorted order."""
    sources = builder_config.get('sources')
    if not isinstance(sources, list) or not sources:
        raise ValueError('builder_config.sources must be a nonempty list of files')
    root = Path(master_directory or '.').expanduser().resolve()
    blocks = []
    for source in sources:
        path = resolve_path(source, root).resolve()
        fingerprint, counts = _index_source(path)
        blocks.extend((str(path), group, fingerprint, frames) for group, frames in counts)
    manifest = GeometryManifest(blocks)
    if not len(manifest):
        raise ValueError('No geometry frames in configured sources')
    return manifest


def _h5_frame(group, index):
    positions = np.asarray(group['coordinates'][index], dtype=float)
    species = np.asarray(group['species'])
    if species.ndim == 2:
        species = species[0 if species.shape[0] == 1 else index]
    if species.ndim != 1 or len(species) != len(positions):
        raise ValueError('Geometry species must describe each atom')
    if species.dtype.kind not in 'SUOiu':
        raise ValueError('Species must be chemical symbols or integer atomic numbers')
    numbers = atomic_numbers_of(species)
    cell, pbc = frame_boundary(group, index)
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
    if TOPOLOGY_ATOM_IDS in group:
        ids = np.asarray(group[TOPOLOGY_ATOM_IDS])
        ids = ids if ids.ndim == 1 else ids[index]
        atoms.set_array(TOPOLOGY_ATOM_IDS, validated_atom_ids(ids, len(atoms)))
    source_id = _text(group['_id'][index]) if '_id' in group else None
    return atoms, source_id


@functools.lru_cache(maxsize=2)
def _shuffled_frames(frames, seed, repeat):
    """The order in which pass number ``repeat`` over ``frames`` frames visits them."""
    order = seeded_rng(seed, f'shuffled|{repeat}').permutation(frames)
    order.setflags(write=False)
    return order


def _checked_selection(builder_config):
    """The configured ``selection_mode``, after checking it and ``keep_stored_state``."""
    if not isinstance(builder_config.get('keep_stored_state', True), bool):
        raise ValueError(f"builder_config.keep_stored_state must be true or false, not "
                         f"{builder_config['keep_stored_state']!r}.")
    mode = builder_config.get('selection_mode', 'deterministic_hash')
    if mode not in SELECTION_MODES:
        raise ValueError(f"selection_mode must be one of {', '.join(SELECTION_MODES)}; received {mode!r}.")
    return mode


def validate_external_geometry_config(config, master_config=None):
    """Check ``external_geometry_builder_task``'s selection settings at startup. The files are read by the builder."""
    _checked_selection(config)


def build_external_geometries(moleculeids, builder_config, master_directory=None, earlier_molecule_ids=0):
    """Stateless ID-to-frame mapping; returned objects contain no labels.

    ``sequential`` uses the trailing integer of an ID and raises on exhaustion.
    ``shuffled`` adds that integer to ``earlier_molecule_ids``, the IDs used before the run last restarted its
    numbering, and takes that place in a shuffled order. Each pass over the frames has an order of its own.
    ``deterministic_hash`` samples with replacement using the ID and seed.
    Positions are in Angstrom, as in ASE and ALF HDF5 storage.
    """
    ids = list(moleculeids)
    if not ids or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError('Nonempty string molecule IDs are required')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate molecule IDs in one builder task')
    mode = _checked_selection(builder_config)
    manifest = geometry_manifest(builder_config, master_directory)
    if mode == 'sequential_interleave' and len({block[3] for block in manifest._blocks}) != 1:
        raise ValueError('sequential_interleave requires an equal number of frames per geometry group')
    outputs = []
    with ExitStack() as stack:
        handles = {}
        for moleculeid in ids:
            outputs.append(_build_one(moleculeid, manifest, mode, builder_config, handles, stack,
                                      earlier_molecule_ids))
    return outputs


def _stored_state(info, path, frame):
    """The ``charge`` and ``mult`` of an extended XYZ frame's comment line, for those it has."""
    return {key: integer(info[key], f'{path}, frame {frame}: {key}', minimum=minimum)
            for key, minimum in zip(STATE_METADATA, (None, 1)) if key in info}


def _trailing_number(moleculeid, mode):
    if moleculeid == 'test_builder':  # ALF's --test_builder / --test_qm probe
        return 0
    match = re.search(r'(\d+)$', moleculeid)
    if match is None:
        raise ValueError(f'selection_mode {mode} requires a trailing integer in each ID; received {moleculeid!r}.')
    return int(match.group(1))


def _build_one(moleculeid, manifest, mode, builder_config, handles, stack, earlier_molecule_ids):
    """Build one molecule, opening each HDF5 source once per task through ``handles``."""
    selection = {}
    if mode in {'sequential', 'sequential_interleave'}:
        selected = _trailing_number(moleculeid, mode)
        if selected >= len(manifest):
            raise IndexError(f'Geometry source exhausted at {selected}; {len(manifest)} frames available')
        if mode == 'sequential_interleave':
            frame_index, block_index = divmod(selected, len(manifest._blocks))
            selected = manifest._starts[block_index] + frame_index
    elif mode == 'shuffled':
        repeat, place = divmod(earlier_molecule_ids + _trailing_number(moleculeid, mode), len(manifest))
        selected = int(_shuffled_frames(len(manifest), int(builder_config.get('selection_seed', 0)), repeat)[place])
        selection = dict(geometry_repeat=repeat)
    else:
        key = f'{moleculeid}|{int(builder_config.get("selection_seed", 0))}'.encode()
        selected = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % len(manifest)
    path, group, frame, fingerprint = manifest[selected]
    state = {}
    if group is None:
        source = read(path, index=frame, parallel=False)
        source_id = source.info.get('_id', source.info.get('id'))
        identity = source.info.get(MOLECULE_ID)
        if builder_config.get('keep_stored_state', True):
            state = _stored_state(source.info, path, frame)
    else:
        if path not in handles:
            handles[path] = stack.enter_context(h5py.File(path, 'r'))
            # Checked at every opening: a part can go missing after the source was indexed.
            validate_label_parts(handles[path])
        source_group = handles[path][group]
        source, source_id = _h5_frame(source_group, frame)
        identity = _text(source_group[MOLECULE_ID][frame]) if MOLECULE_ID in source_group else None
        if builder_config.get('keep_stored_state', True):
            state = {key: int(source_group[dataset][frame])
                     for key, dataset in zip(STATE_METADATA, STRUCTURE_STATE_DATASETS) if dataset in source_group}
    if (not len(source) or not np.isfinite(source.positions).all()
            or np.any(source.numbers <= 0)):
        raise ValueError(f'Invalid geometry in {path}, frame {frame}')
    # Copy only geometry and explicitly supplied identity, never calculators,
    # source info/labels, velocities, or other per-atom calculation outputs.
    atoms = Atoms(numbers=source.numbers, positions=source.positions,
                  cell=source.cell, pbc=source.pbc)
    if TOPOLOGY_ATOM_IDS in source.arrays:
        atoms.set_array(TOPOLOGY_ATOM_IDS,
                        validated_atom_ids(source.arrays[TOPOLOGY_ATOM_IDS], len(source)))
    molecule = MoleculesObject(atoms, moleculeid)
    if identity:
        if not isinstance(identity, str):
            raise ValueError(f'{path}, frame {frame}: molecule_id must be a string')
        molecule.update_metadata({MOLECULE_ID: identity})
    # The electronic state the stored label was made in, which labelers read as charge and mult.
    molecule.update_metadata(state)
    molecule.update_metadata(dict(geometry_source=path, geometry_source_sha256=fingerprint,
                                  geometry_group=group, geometry_frame=frame,
                                  geometry_source_id=source_id, geometry_index=selected, **selection))
    return molecule


@alf_task('builder')
def molecular_collection_builder_task(moleculeid=None, moleculeids=None, builder_config=None,
                                     h5_path=None, current_h5_id=0, master_directory=None):
    """Interleave balanced bootstrap pools, then sample from seeds or closed labels."""
    ids = moleculeids if moleculeids is not None else [moleculeid]
    config = dict(builder_config)
    if not current_h5_id:
        config['selection_mode'] = 'sequential_interleave'
    else:
        config['selection_mode'] = 'deterministic_hash'
        if config.get('replay_closed_shards', True):
            config['sources'] = [*config['sources'], *(str(h5_path).format(i) for i in range(int(current_h5_id)))]
    result = build_external_geometries(ids, config, master_directory)
    if any(MOLECULE_ID not in molecule.get_metadata() for molecule in result):
        raise ValueError('Every molecular collection geometry must carry a molecule_id')
    return result if moleculeids is not None else result[0]


@alf_task('builder', validate_config=validate_external_geometry_config)
def external_geometry_builder_task(moleculeid=None, moleculeids=None,
                                   builder_config=None, master_directory=None, earlier_molecule_ids=0):
    """Builder compatible with ALF's single and multi-structure dispatch."""
    # ALF supplies both arguments for multi-structure builders; plural wins.
    plural = moleculeids is not None
    result = build_external_geometries(moleculeids if plural else [moleculeid],
                                       builder_config or {}, master_directory, earlier_molecule_ids)
    return result if plural else result[0]
