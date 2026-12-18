"""Write HDF5 label groups and check the backing files of virtual label shards."""

import json
import os
import warnings
from pathlib import Path

import h5py
import numpy as np


LABEL_PARTS = 'alf_label_parts'
PROPERTY_SCHEMA = 'alf_label_properties'
LABEL_UNITS = 'alf_label_units'
SCHEMA_VERSION = 'alf_label_schema_version'
# How a shard groups its frames (label_h5_layout.group_by). "formula": one group per sorted species list, the
# species stored once per group. "atom_count": one group per atom count (and periodicity and topology tagging), the
# species stored for each frame. Shards without the attribute group by formula.
GROUP_BY = 'alf_label_group_by'
GROUP_BY_CHOICES = ('formula', 'atom_count')
# A formula-grouped shard with more groups than this, and more than MANY_GROUPS_PER_LABEL groups per label, spends
# most of its storage and reading time on per-group work.
MANY_GROUPS = 10_000
MANY_GROUPS_PER_LABEL = 0.1


def split_group_by(h5_options):
    """``(group_by, writer options)`` from a ``label_h5_layout``'s writer options: the grouping is the caller's,
    the rest configure :class:`LabelH5Writer`."""
    options = dict(h5_options or {})
    group_by = options.pop('group_by', None) or 'formula'
    if group_by not in GROUP_BY_CHOICES:
        raise ValueError(f'label_h5_layout group_by must be one of {list(GROUP_BY_CHOICES)}, not {group_by!r}.')
    return group_by, options


def many_groups_warning(path, groups, frames, group_by):
    """Warn when grouping by formula leaves nearly one group per label, which is slow to store and to read."""
    if group_by == 'formula' and groups > MANY_GROUPS and groups > MANY_GROUPS_PER_LABEL * frames:
        warnings.warn(f'{path} holds {groups:,} formula groups for {frames:,} labels, so storing and reading it is '
                      'dominated by per-group work. With many compositions, label_h5_layout group_by "atom_count" '
                      'groups frames by atom count instead.', stacklevel=3)


def discover_label_shards(path):
    """Select published HDF5 label shards in lexical order, or one explicit file."""
    root = Path(path).expanduser().absolute()
    if root.is_file():
        return [str(root)]
    return sorted(str(path) for path in root.glob('*')
                  if path.suffix in ('.h5', '.hdf5') and path.is_file())


def _frame_ids(path):
    """``{(group, index): _id}`` of an HDF5 shard, reading only its ``_id`` columns; empty for a file that isn't
    HDF5 or has no frames."""
    if not h5py.is_hdf5(path):
        return {}
    ids = {}
    with h5py.File(path, 'r') as handle:
        for name, group in handle.items():
            if isinstance(group, h5py.Group) and '_id' in group:
                for index, value in enumerate(group['_id'][()]):
                    ids[(name, index)] = value.decode() if isinstance(value, bytes) else str(value)
    return ids


def _coordinates(path, group, index):
    with h5py.File(path, 'r') as handle:
        return handle[group]['coordinates'][index]


def _shared_frames(training, test, limit=3):
    """Up to ``limit`` test frames that are training frames: the same ``_id`` and coordinates. A copied shard, or a virtual one
    whose sources are training parts, holds them under new file names. Only ``_id`` columns are read, except for
    frames whose ``_id`` matches, so the cost grows linearly with the number of frames."""
    test_frames = {}
    for shard in test:
        for (group, index), frame_id in _frame_ids(shard).items():
            test_frames.setdefault(frame_id, []).append((shard, group, index))
    if not test_frames:
        return []
    shared = []
    for shard in training:
        for (group, index), frame_id in _frame_ids(shard).items():
            for test_shard, test_group, test_index in test_frames.get(frame_id, ()):
                if np.array_equal(_coordinates(shard, group, index),
                                  _coordinates(test_shard, test_group, test_index)):
                    shared.append(f'{frame_id} ({test_shard} and {shard})')
                    if len(shared) == limit:
                        return shared
    return shared


def check_external_test_set(training, test_dir):
    """Raise ``ValueError`` if an external test set shares data with training.

    ``training`` is the training directory, or its list of shards. The test set may not be the training directory,
    contain it or lie inside it, after resolving symbolic links, and none of its shards may be the same file as a
    training shard, through a symbolic or hard link, or hold a training frame: one with the same ``_id`` and
    coordinates, as in a copied shard. Frames from training would otherwise be reported as test frames."""
    test = Path(test_dir).expanduser().resolve()
    if isinstance(training, (str, os.PathLike)):
        train = Path(training).expanduser().resolve()
        if train == test or train in test.parents or test in train.parents:
            raise ValueError(f'h5_test_dir {str(test_dir)!r} resolves to {str(test)!r}, which is, contains or lies '
                             f'inside the training directory {str(train)!r}. An external test set needs data '
                             'training never reads; give it its own directory.')
        training = discover_label_shards(train) if train.exists() else []
    files = {}
    for shard in training:
        if os.path.exists(shard):
            stat = os.stat(shard)
            files[(stat.st_dev, stat.st_ino)] = shard
    shared = []
    test_shards = discover_label_shards(test) if test.exists() else []
    for shard in test_shards:
        stat = os.stat(shard)
        if (stat.st_dev, stat.st_ino) in files:
            shared.append(f'{shard} is {files[(stat.st_dev, stat.st_ino)]}')
    if shared:
        raise ValueError(f'h5_test_dir {str(test_dir)!r} holds training shards: {"; ".join(shared)}. An external '
                         'test set needs data training never reads.')
    frames = _shared_frames([shard for shard in training if os.path.exists(shard)], test_shards)
    if frames:
        raise ValueError(f'h5_test_dir {str(test_dir)!r} holds training frames, such as '
                         f'{"; ".join(frames)}. An external test set needs data training never reads; remove '
                         'copies of training shards from it.')


def _frame_value(group, key, index, static_shape):
    """``group[key]`` for frame ``index``: the dataset itself when it has ``static_shape``, otherwise its row."""
    data = group[key]
    return np.asarray(data[()] if tuple(np.shape(data)) == static_shape else data[index])


def frame_boundary(group, index, cell_key='cell'):
    """The cell (or ``None``) and periodicity of frame ``index`` of a shard group, an HDF5 group or a dict of arrays.

    Every reader of label shards uses this, so a frame means the same everywhere. An explicit ``pbc`` dataset,
    ``[3]`` for the group or ``[frames, 3]``, decides the periodicity; without one, a stored ``cell`` means periodic
    in all directions, which is how ALF's writer marks periodic frames, and no cell means none. A ``cell`` is
    ``[3, 3]`` for the group or ``[frames, 3, 3]``."""
    cell = _frame_value(group, cell_key, index, (3, 3)) if cell_key in group else None
    if 'pbc' in group:
        pbc = _frame_value(group, 'pbc', index, (3,)).astype(bool)
    else:
        pbc = np.full(3, cell is not None)
    return cell, pbc


def require_periodic_stress(group, dataset, context, *, cell_key='cell', coordinates_key='coordinates'):
    """Raise ``ValueError`` for the first frame of ``group`` that stores the stress ``dataset`` but isn't periodic in
    all three directions, by :func:`frame_boundary`; stress is defined for periodic cells only, and a trainer would
    otherwise fit a meaningless target. ``context`` names the shard and group."""
    if dataset not in group:
        return
    stress = group[dataset]
    count = len(group[coordinates_key]) if coordinates_key in group else len(stress)
    if stress.shape != (count, 6):
        raise ValueError(f'{context} stress {dataset!r} must have shape ({count}, 6) in ASE Voigt order, '
                         f'received {stress.shape}.')
    for key, shape in ((cell_key, (3, 3)), ('pbc', (3,))):
        if key in group and group[key].shape not in (shape, (count, *shape)):
            raise ValueError(f'{context} has invalid {key} shape {group[key].shape} for {count} stress frames.')
    for index in range(count):
        cell, pbc = frame_boundary(group, index, cell_key)
        if not pbc.all():
            raise ValueError(f'{context} frame {index} stores the stress {dataset!r} but has pbc {pbc.tolist()}; '
                             'stress is defined only for cells periodic in all three directions, so remove this '
                             'frame from the shards, or train without stress.')
        if cell is None or cell.shape != (3, 3) or not np.isfinite(cell).all() or not np.linalg.slogdet(cell)[0]:
            raise ValueError(f'{context} frame {index} stores stress {dataset!r} without a finite nonsingular cell.')
        if not np.isfinite(stress[index]).all():
            raise ValueError(f'{context} frame {index} has nonfinite stress {dataset!r}.')


def label_units_setting(properties, units=None):
    """Units declared for the stored HDF5 columns."""
    if units is None:
        return {}
    if not isinstance(units, dict):
        raise ValueError('label_units must map HDF5 dataset names to unit strings.')
    datasets = {spec[0] for spec in properties.values()}
    for key, unit in units.items():
        if key not in datasets or not isinstance(unit, str) or not unit.strip():
            raise ValueError(f'label_units[{key!r}] must name a stored dataset and give a nonempty unit string.')
    return {key: value.strip() for key, value in units.items()}


#: ``label_units`` spellings of eV, eV/Å and eV/Å³, compared in lowercase without spaces.
EV, EV_PER_ANGSTROM = {'ev'}, {'ev/å', 'ev/a', 'ev/ang', 'ev/angstrom', 'ev/aa'}
EV_PER_ANGSTROM3 = {f'{unit}{power}' for unit in EV_PER_ANGSTROM for power in ('^3', '3', '**3', '³')}


def ev_units(energy_dataset, forces_dataset, stress_dataset=None):
    """For a trainer whose models ALF reads in eV, eV/Å and eV/Å³: each named dataset, mapped to the ``label_units``
    spellings it may declare and the unit's name."""
    return {dataset: rule for dataset, rule in ((energy_dataset, (EV, 'eV')),
                                                (forces_dataset, (EV_PER_ANGSTROM, 'eV/Å')),
                                                (stress_dataset, (EV_PER_ANGSTROM3, 'eV/Å³'))) if dataset is not None}


def _allowed_unit(unit, spellings):
    return str(unit).strip().lower().replace(' ', '') in spellings


def require_ev_labels(master_config, energy_dataset, forces_dataset, trainer, stress_dataset=None):
    """Refuse ``label_units`` that declare ``energy_dataset``, ``forces_dataset`` or ``stress_dataset`` in units other
    than eV, eV/Å and eV/Å³, for a ``trainer`` whose models ALF reads in those units. Undeclared units aren't
    checked."""
    units = (master_config or {}).get('label_units') or {}
    for dataset, (allowed, name) in ev_units(energy_dataset, forces_dataset, stress_dataset).items():
        unit = units.get(dataset)
        if unit is not None and not _allowed_unit(unit, allowed):
            raise ValueError(f'label_units[{dataset!r}] is {unit!r}, but {trainer} works in {name}; set the '
                             f'properties_list multiplier so the stored labels are in {name}, and label_units to '
                             'match.')


def validate_test_set_units(test_dir, energy_dataset, forces_dataset, stress_dataset=None):
    """Check the shards of an external test set as :func:`validate_training_units` checks a round's, for a trainer
    whose models ALF reads in eV, eV/Å and eV/Å³: the labels the test reads each declare one unit, and that one."""
    required = ev_units(energy_dataset, forces_dataset, stress_dataset)
    validate_training_units(discover_label_shards(test_dir), list(required), required)


def label_schema_attributes(properties, units=None):
    """Metadata for the conversion already applied to a shard's rows."""
    units = label_units_setting(properties, units)
    attributes = {PROPERTY_SCHEMA: json.dumps(properties, sort_keys=True), SCHEMA_VERSION: 1}
    if units:
        attributes[LABEL_UNITS] = json.dumps(units, sort_keys=True)
    return attributes


def validate_training_units(shards, targets=None, required=None):
    """Check explicit units across one training inventory, including legacy shards: each dataset in ``targets`` (all,
    by default) declares one unit in every shard that declares one, and a dataset in ``required``, a mapping like
    :func:`ev_units` gives, declares one of its allowed units."""
    targets = None if targets is None else set(targets)
    declared = {}
    units_by_shard = {}
    for path in shards:
        with h5py.File(path, 'r') as handle:
            units = json.loads(handle.attrs.get(LABEL_UNITS, '{}'))
        units_by_shard[path] = units
        for key, unit in units.items():
            if targets is not None and key not in targets:
                continue
            previous_unit, previous_path = declared.setdefault(key, (unit, path))
            if unit != previous_unit:
                raise ValueError(f'{path}: {key!r} declares units {unit!r}, but {previous_path} declares '
                                 f'{previous_unit!r}.')
    for key, (allowed, name) in (required or {}).items():
        unit, path = declared.get(key, (None, None))
        if unit is not None and not _allowed_unit(unit, allowed):
            raise ValueError(f'{path}: {key!r} declares units {unit!r}, but the trainer works in {name}; train on '
                             f'shards labeled with the properties_list multiplier that stores {name}.')
    unknown = sorted({key for units in units_by_shard.values() for key in declared if key not in units})
    if unknown:
        warnings.warn(f'Training shards mix declared and unknown stored units for {", ".join(unknown)}.',
                      stacklevel=2)


def validate_label_parts(handle):
    """Check a virtual label shard before HDF5 can treat a missing source as fill values."""
    parts = json.loads(handle.attrs.get(LABEL_PARTS, '[]'))
    directory = Path(handle.filename).parent
    for relative_path in parts:
        source = directory / relative_path
        if not source.is_file():
            raise FileNotFoundError(f'{handle.filename}: required label part {source} is missing')


class LabelH5Writer:
    """Write groups of label arrays; the caller chooses the groups (see ``GROUP_BY``).

    ``complib`` and ``complevel`` select lossless compression. ``shuffle`` adds the byte-shuffle filter
    to numeric arrays, and ``frame_chunk`` groups that many whole frames into each chunk.
    """

    def __init__(self, store_file, mode='w-', complib='gzip', complevel=6, shuffle=False, frame_chunk=None,
                 **file_options):
        self.store = h5py.File(store_file, mode=mode, **file_options)
        self.clib = complib
        self.clev = None if complib in (None, 'lzf') else complevel
        self.shuffle = shuffle
        self.frame_chunk = frame_chunk

    def store_data(self, store_loc, **kwargs):
        """Create a group and write its datasets."""
        group = self.store.create_group(store_loc)
        for name, values in kwargs.items():
            if type(values) is list and values and type(values[0]) in (str, np.str_):
                values = [value.encode('utf8') for value in values]

            options = dict(compression=self.clib, compression_opts=self.clev)
            array = np.asarray(values)
            if self.shuffle and array.dtype.kind in 'biuf':
                options['shuffle'] = True
            if self.frame_chunk and array.ndim >= 1 and array.size and (self.clib or self.shuffle):
                options['chunks'] = (min(int(self.frame_chunk), array.shape[0]),) + array.shape[1:]
            group.create_dataset(name, data=values, **options)

    def cleanup(self):
        """Close the HDF5 file."""
        self.store.close()
