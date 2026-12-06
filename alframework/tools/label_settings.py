"""Labeler settings that change what a label means, recorded beside a run's label shards.

A labeler can declare such settings with ``alf_task(..., label_settings=...)``: a function of its configuration
that returns ``(settings, explicit)``, the settings as a dictionary and the names of those the configuration sets
itself rather than leaving at their default. The coordinator records them in ``alf_label_settings.json`` in the
label directory. At startup, :func:`check` refuses a configuration whose labels would differ from the recorded ones,
and, when shards exist from before the record, one that leaves such a setting at its default: those labels may have
been made without it.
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


def check(master_config, settings, explicit=()):
    """Raise ``ValueError`` if ``settings`` would make labels unlike those already in the run's label directory."""
    path = record_path(master_config)
    if path is None or not settings:
        return
    recorded = _recorded(path)
    if recorded is not None:
        for key, value in settings.items():
            if key in recorded and recorded[key] != value:
                raise ValueError(f'{path} records {key} = {recorded[key]!r} for the labels already stored, but '
                                 f'this configuration gives {value!r}; labels made both ways would be mixed.')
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


def check_task(master_config, task, config):
    """:func:`check` the label settings a labeler task declares for ``config``; the coordinator calls it on each
    reload, so an edit to a running configuration can't change what new labels mean."""
    from alframework.tools.capabilities import task_label_settings
    check(master_config, *task_label_settings(task, config))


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
