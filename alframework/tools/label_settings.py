"""Labeler settings that change what a label means, recorded beside a run's label shards.

A labeler can declare such settings with ``alf_task(..., label_settings=...)``: a function of its configuration
that returns ``(settings, explicit)``, the settings as a dictionary and the names of those the configuration sets
itself rather than leaving at their default. The coordinator records them in ``alf_label_settings.json`` in the
label directory. At startup, :func:`check` refuses a configuration whose labels would differ from the recorded ones,
and, when shards exist from before the record, one that leaves such a setting at its default: those labels may have
been made without it.

Every run also records its label schema, the ``properties_list`` that maps results to stored datasets with their unit
multipliers, and its ``label_units``, whatever its labeler. Shards record their schema themselves; a run whose record
doesn't hold it yet is checked against theirs, so labels converted two ways can't be mixed.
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


def schema_settings(master_config):
    """The label schema of ``master_config`` as label settings: ``label_properties`` (its ``properties_list``) and,
    when set, ``label_units``. Both come from the master configuration, so both count as explicit."""
    properties = (master_config or {}).get('properties_list')
    if properties is None:
        return {}
    settings = {PROPERTIES: json.loads(json.dumps(properties, sort_keys=True))}
    if master_config.get('label_units') is not None:
        settings[UNITS] = json.loads(json.dumps(master_config['label_units'], sort_keys=True))
    return settings


def _check_stored_schema(path, properties):
    """Refuse ``properties`` if a shard in ``path``'s directory records another schema: for runs recorded before
    ALF recorded the schema, the shards' own attributes say how their labels were converted."""
    import h5py

    from alframework.tools.label_hdf5 import PROPERTY_SCHEMA, discover_label_shards

    for shard in discover_label_shards(path.parent):
        with h5py.File(shard, 'r') as handle:
            stored = handle.attrs.get(PROPERTY_SCHEMA)
        if stored is not None and json.loads(stored) != properties:
            raise ValueError(f'{shard} stores labels with properties_list {json.loads(stored)!r}, but this '
                             f'configuration gives {properties!r}; labels converted both ways would be mixed. '
                             'Restore the stored properties_list, or start a separate label directory.')


def check(master_config, settings, explicit=()):
    """Raise ``ValueError`` if ``settings`` would make labels unlike those already in the run's label directory."""
    path = record_path(master_config)
    if path is None or not settings:
        return
    recorded = _recorded(path)
    if PROPERTIES in settings and PROPERTIES not in (recorded or {}) and path.parent.is_dir():
        _check_stored_schema(path, settings[PROPERTIES])
    if recorded is not None:
        for key, value in settings.items():
            if key in recorded and recorded[key] != value:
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
    """``(settings, explicit)`` for a run: the label schema of ``master_config`` and the label settings the labeler
    ``task`` declares for ``config``."""
    from alframework.tools.capabilities import task_label_settings
    settings, explicit = task_label_settings(task, config)
    schema = schema_settings(master_config)
    return {**settings, **schema}, set(explicit) | set(schema)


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
