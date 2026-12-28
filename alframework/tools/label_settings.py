"""Labeler settings that change what a label means, recorded beside a run's label shards.

A labeler can declare such settings with ``alf_task(..., label_settings=...)``: a function of its configuration
that returns ``(settings, explicit)``, the settings as a dictionary and the names of those the configuration sets
itself rather than leaving at their default. The coordinator records them in ``alf_label_settings.json`` in the
label directory. At startup, :func:`check` refuses a configuration whose labels would differ from the recorded ones,
and, when shards exist from before the record, one that leaves such a setting at its default: those labels may have
been made without it.

A labeler that subtracts an energy offset records it as :data:`OFFSET`. Every run also records its label schema, the ``properties_list`` that maps results to stored datasets with their unit
multipliers, and its ``label_units``, and which labeler made its labels (:func:`labeler_name`), whatever its labeler.
Shards record their schema and label sources themselves; a run whose record doesn't hold these yet is checked against
its shards, so labels converted two ways, or from a teacher and from QM, can't be mixed.
"""
import json
from pathlib import Path

from alframework.tools.files import write_json_atomic

RECORD = 'alf_label_settings.json'


def record_path(master_config):
    """The record's path, beside the label shards ``h5_path`` names; ``None`` without ``h5_path``."""
    h5_path = (master_config or {}).get('h5_path')
    if not h5_path:
        return None
    return Path(h5_path.format(0)).parent / RECORD


def _recorded(path):
    return json.loads(path.read_text()) if path.is_file() else None


#: Record keys for the run's label schema (:func:`schema_settings`).
PROPERTIES, UNITS = 'label_properties', 'label_units'
#: Record key for the labeler that made a run's labels (:func:`labeler_name`), and the value a labeler gives it when
#: its configuration lets a run mix labelers, such as a teacher's ``allow_mixed_labels``.
LABELER, MIXED = 'labeler', 'mixed by choice'
#: The teacher's labeler name: shards whose label sources name a teacher checkpoint were labeled by it.
TEACHER = 'alframework.qm_interfaces.teacher_interface'
#: Record key for the energy (eV) a labeler subtracts from every stored energy, such as the PySCF tasks'
#: ``energy_offset_eV``. Labels whose sources record it are checked against it before it is recorded.
OFFSET = 'energy_offset_eV'


def labeler_name(task):
    """The labeler a QM task belongs to: its package under ``alframework.qm_interfaces``, such as
    ``alframework.qm_interfaces.pyscf``, or its own module for a task of your own. A labeler's one-structure and batch
    tasks share the name, so a change of batching mode keeps it."""
    module = getattr(getattr(task, 'func', task), '__module__', None) or ''
    parts = module.split('.')
    if parts[:2] == ['alframework', 'qm_interfaces'] and len(parts) > 2:
        return '.'.join(parts[:3])
    return module


def schema_settings(master_config):
    """The label schema of ``master_config`` as label settings: ``label_properties`` (its ``properties_list``) and,
    when set, ``label_units``. Both come from the master configuration, so both count as explicit."""
    properties = (master_config or {}).get('properties_list')
    if properties is None:
        return {}
    settings = {PROPERTIES: json.loads(json.dumps(properties, sort_keys=True))}
    if master_config.get('label_units') is not None:
        settings[UNITS] = json.loads(json.dumps(master_config['label_units'], sort_keys=True))
    references = master_config.get('label_references')
    if references is not None:
        datasets = {spec[0] for spec in properties.values()}
        if (not isinstance(references, dict) or not references or set(references) - datasets
                or any(not isinstance(value, str) or not value.strip() for value in references.values())):
            raise ValueError('label_references must map stored dataset names to nonempty method names.')
        settings['label_references'] = references
    return settings


def check_references(master, ml):
    """Check the active targets of a complete multi-reference dataset before a run starts or reloads."""
    references = master.get('label_references')
    if not references:
        return
    settings = ml.get('fine_tune') or ml
    targets = [settings.get('energy_dataset', settings.get('energy_key', 'energy')),
               settings.get('forces_dataset', settings.get('force_key', 'forces' if ml.get('fine_tune') else None)),
               settings.get('stress_dataset', settings.get('stress_key'))]
    datasets = {spec[0] for spec in master['properties_list'].values()}
    selected = [key for key in targets if key is not None]
    if set(selected) - datasets:
        raise ValueError(f"Selected training targets {selected} must be stored in properties_list {sorted(datasets)}.")
    if not selected or any(key not in references for key in selected):
        raise ValueError(f'Name the reference of each selected training target {selected} in label_references '
                         'and select the stored energy and force datasets in the trainer.')
    if len({references[key] for key in selected}) != 1:
        raise ValueError(f'Training targets {selected} use different methods in label_references {references}. '
                         'Select the targets of one reference level.')
    return selected


def _check_stored_shards(path, settings):
    """Refuse ``settings`` if the shards in ``path``'s directory record a schema or a labeler they don't match: for
    runs recorded before ALF recorded these, the shards' own attributes say how their labels were made."""
    import h5py

    from alframework.tools.label_hdf5 import PROPERTY_SCHEMA, discover_label_shards
    from alframework.tools.label_sources import read_label_sources

    properties, labeler, offset = settings.get(PROPERTIES), settings.get(LABELER), settings.get(OFFSET)
    for shard in discover_label_shards(path.parent):
        if properties is not None:
            with h5py.File(shard, 'r') as handle:
                stored = handle.attrs.get(PROPERTY_SCHEMA)
            if stored is not None and json.loads(stored) != properties:
                raise ValueError(f'{shard} stores labels with properties_list {json.loads(stored)!r}, but this '
                                 f'configuration gives {properties!r}; labels converted both ways would be mixed. '
                                 'Restore the stored properties_list, or start a separate label directory.')
        if labeler not in (None, TEACHER, MIXED) and any('checkpoint_sha256' in source
                                                         for source in read_label_sources(shard)):
            raise ValueError(f'{shard} holds labels from a teacher, but this run labels with {labeler}; a model '
                             'would train on mixed reference levels. Start a separate label directory.')
        if offset is not None:
            stored = sorted({float(source[OFFSET]) for source in read_label_sources(shard) if OFFSET in source})
            if any(value != offset for value in stored):
                raise ValueError(f'{shard} holds labels made with energy_offset_eV {", ".join(map(str, stored))}, but '
                                 f'this configuration gives {offset!r}; their energies would sit at another '
                                 'reference. Set energy_offset_eV to the stored value, or start a separate label '
                                 'directory.')


def check(master_config, settings, explicit=()):
    """Raise ``ValueError`` if ``settings`` would make labels unlike those already in the run's label directory."""
    path = record_path(master_config)
    if path is None or not settings:
        return
    recorded = _recorded(path)
    if recorded and PROPERTIES in settings and 'label_references' in recorded and 'label_references' not in settings:
        raise ValueError(f'{path} records label_references = {recorded["label_references"]!r}. Restore this mapping.')
    unchecked = {key: settings[key] for key in (PROPERTIES, LABELER, OFFSET) if key in settings and key not in (recorded or {})}
    if unchecked and path.parent.is_dir():
        _check_stored_shards(path, unchecked)
    # Both calculators belong to ASE, but their method records have disjoint keys.
    if recorded and LABELER in settings and MIXED not in (recorded.get(LABELER), settings[LABELER]):
        for old, new in (('ase_method', 'vasp_method'), ('vasp_method', 'ase_method')):
            if old in recorded and new in settings:
                raise ValueError(f'{path} records {old} = {recorded[old]!r}, but this run requests '
                                 f'{new} = {settings[new]!r}. Use separate label directories for different methods.')
    if recorded is not None:
        for key, value in settings.items():
            # A labeler that may mix with others, or a run that already mixes them, matches any labeler.
            if key == LABELER and MIXED in (value, recorded.get(key)):
                continue
            if key in recorded and recorded[key] != value:
                if key == 'ase_method':
                    from alframework.qm_interfaces.ase.generic import normalize_stored_method
                    if normalize_stored_method(recorded[key]) == value:
                        continue
                raise ValueError(f'{path} records {key} = {recorded[key]!r} for the labels already stored, but '
                                 f'this configuration gives {value!r}; labels made both ways would be mixed. Restore the '
                                 'recorded value, or start a separate label directory.')
    # Settings the record doesn't hold yet, such as one a newer ALF added, are treated as for labels made before any
    # record: a default may not be how the stored labels were made.
    unrecorded = [key for key in settings if recorded is None or key not in recorded]
    from alframework.tools.label_hdf5 import discover_label_shards
    if unrecorded and path.parent.is_dir() and discover_label_shards(path.parent):
        defaults = sorted(key for key in unrecorded if key not in set(explicit))
        if defaults:
            raise ValueError(f'{path.parent} holds labels made before ALF recorded {", ".join(defaults)}, so they '
                             'may have been made without the default. Set it explicitly in the QM configuration: '
                             'to match those labels, or to change them from now on.')


def task_settings(master_config, task, config):
    """``(settings, explicit)`` for a run: its labeler, the label schema of ``master_config``, and the label settings
    the labeler ``task`` declares for ``config``, which may give the labeler :data:`MIXED`."""
    from alframework.tools.capabilities import task_label_settings
    settings, explicit = task_label_settings(task, config, master_config)
    run = {LABELER: labeler_name(task), **schema_settings(master_config)}
    return {**run, **settings}, set(explicit) | set(run)


def check_task(master_config, task, config):
    """:func:`check` the run's label schema and the label settings a labeler task declares for ``config``; the
    coordinator calls it on each reload, so an edit to a running configuration can't change what new labels mean."""
    check(master_config, *task_settings(master_config, task, config))


def record_task(master_config, task, config):
    """:func:`record` what :func:`check_task` checks; the coordinator calls it at startup."""
    record(master_config, *task_settings(master_config, task, config))


def record(master_config, settings, explicit=()):
    """Check ``settings``, then record them beside the label shards."""
    check(master_config, settings, explicit)
    path = record_path(master_config)
    if path is None or not settings:
        return
    recorded = _recorded(path) or {}
    if all(recorded.get(key) == value for key, value in settings.items()):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, {**recorded, **settings})
