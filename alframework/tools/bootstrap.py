"""Validate the bootstrap's settings and allocate its seed molecule IDs."""

import json
import numbers
import os

from alframework.tools.config import integer
from alframework.tools.restarts import find_empty_directory


def starts_with_bootstrap(master_config):
    """Whether a run started now would label a bootstrap: it has stored no labels and has no model."""
    if os.path.exists(master_config['status_path']):
        with open(master_config['status_path']) as status_file:
            status = json.load(status_file)
        return status['current_h5_id'] == 0 and status['current_model_id'] < 0
    return not (find_empty_directory(master_config['h5_path']) or find_empty_directory(master_config['model_path']))


def check_bootstrap_settings(master_config):
    """Refuse a ``finite_bootstrap`` that isn't a boolean and, for a run that starts with a bootstrap, a
    ``bootstrap_set`` that can't be reached."""
    finite = master_config.get('finite_bootstrap', False)
    if not isinstance(finite, bool):
        raise ValueError(f'finite_bootstrap must be true or false; received {finite!r}.')
    if not starts_with_bootstrap(master_config):
        return
    if 'bootstrap_set' not in master_config:
        raise ValueError('The master configuration needs bootstrap_set, the number of structures to label before the '
                         'first training, because this run has no labels and no model yet.')
    count = master_config['bootstrap_set']
    if finite:
        integer(count, 'bootstrap_set', minimum=1)
    elif not isinstance(count, numbers.Real) or isinstance(count, bool) or not count > 0:
        raise ValueError(f'bootstrap_set must be a positive number of structures; received {count!r}.')


def bootstrap_spare_count(master_config):
    """Return the validated ``bootstrap_spares``: extra seeds a finite bootstrap labels in place of failed ones."""
    spares = master_config.get('bootstrap_spares', 0)
    integer(spares, 'bootstrap_spares', minimum=0)
    if spares and not master_config.get('finite_bootstrap', False):
        raise ValueError('bootstrap_spares needs finite_bootstrap: an ordinary bootstrap already keeps building '
                         'until it has enough labels.')
    return spares


def lost_with_worker(task):
    """Whether Parsl lost a failed ``task`` with its worker or its allocation, not through an error of its own."""
    from parsl.executors.high_throughput.errors import ManagerLost, WorkerLost
    return isinstance(task.exception(), (ManagerLost, WorkerLost))


def harvest_bootstrap_builders(queue, minimum_QM, finite=False):
    """Whether the bootstrap should collect its finished builder tasks now.

    It collects once more than ``minimum_QM`` have finished, when any failed (to free its slot), in a finite
    bootstrap as soon as one finishes, and whenever every task has finished: the queue doesn't take new builders
    while it is full, so waiting for more would stall.
    """
    return (queue.get_exec_done_number() > minimum_QM
            or queue.get_failed_number() > 0
            or (finite and queue.get_completed_number() > 0)
            or queue.every_task_finished())


def bootstrap_molecule_ids(start, total, width, finite=False):
    """Bound an opt-in finite source without changing ordinary bootstrap admission."""
    return next_bootstrap_ids(start, total, width, finite)[0]


def next_bootstrap_ids(start, total, width, finite=False, skip=frozenset()):
    """Return up to ``width`` bootstrap IDs from ``start``, and the counter to continue from.

    IDs in ``skip`` are passed over, so a restarted finite bootstrap rebuilds only what it doesn't hold.
    """
    if finite and (isinstance(total, bool) or not isinstance(total, int) or total < 1):
        raise ValueError('finite_bootstrap requires a positive integer bootstrap_set')
    ids, index = [], start
    while len(ids) < width and not (finite and index >= total):
        moleculeid = f'mol-boot-{index:010d}'
        if moleculeid not in skip:
            ids.append(moleculeid)
        index += 1
    return ids, index
