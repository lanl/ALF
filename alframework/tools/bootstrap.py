"""Allocate seed molecule IDs and validate spare counts during bootstrap."""


def bootstrap_spare_count(master_config):
    """Return the validated ``bootstrap_spares``: extra seeds a finite bootstrap labels in place of failed ones."""
    spares = master_config.get('bootstrap_spares', 0)
    if isinstance(spares, bool) or not isinstance(spares, int) or spares < 0:
        raise ValueError(f'bootstrap_spares must be a non-negative integer; received {spares!r}.')
    if spares and not master_config.get('finite_bootstrap', False):
        raise ValueError('bootstrap_spares needs finite_bootstrap: an ordinary bootstrap already keeps building '
                         'until it has enough labels.')
    return spares


def harvest_bootstrap_builders(queue, minimum_QM, finite=False):
    """Whether the bootstrap should collect its finished builder tasks now.

    It collects once more than ``minimum_QM`` have finished, when any failed (to free its slot), in a finite
    bootstrap as soon as one finishes, and whenever every task has finished: the queue doesn't take new builders
    while it is full, so waiting for more would stall.
    """
    completed = queue.get_completed_number()
    return (queue.get_exec_done_number() > minimum_QM
            or queue.get_failed_number() > 0
            or (finite and completed > 0)
            or (completed > 0 and completed == queue.get_number()))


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
