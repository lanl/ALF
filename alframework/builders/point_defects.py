"""Vacancies, substitutions and electronic state shared by the quantum dot and nanotube builders.

A defect entry names the ``element`` it acts on and how many sites, either ``count`` or a ``min_count`` to
``max_count`` range drawn uniformly. A substitution entry also names the element it puts in, ``substitute``. A
builder that sorts its atoms into regions (the quantum dot's surface and interior) also asks each vacancy entry for
a ``region``.
"""

from dataclasses import dataclass

import numpy as np
from ase.data import atomic_numbers

from alframework.builders.ligand_placement import positive_integer


@dataclass(frozen=True)
class DefectRequest:
    element: str
    minimum: int
    maximum: int
    region: str | None = None
    substitute: str | None = None


def _element(value):
    return isinstance(value, str) and value in atomic_numbers and value != 'X'


def defect_requests(entries, kind, *, regions=None):
    """The validated entries of one defect list, ``kind`` ``'vacancy'`` or ``'substitution'``."""
    plural = 'vacancies' if kind == 'vacancy' else 'substitutions'
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError(f'{plural} must be a list of objects')
    allowed = {'element', 'count', 'min_count', 'max_count'}
    allowed |= {'region'} if regions else set()
    allowed |= {'substitute'} if kind == 'substitution' else set()
    requests = []
    for entry in entries:
        region = entry.get('region')
        if not _element(entry.get('element')) or (regions and region not in regions):
            needs = f' and region {" or ".join(regions)}' if regions else ''
            raise ValueError(f'Each {kind} entry needs an element{needs}')
        if unknown := sorted(set(entry) - allowed):
            raise ValueError(f'Unknown {kind} settings: {", ".join(unknown)}')
        substitute = entry.get('substitute')
        if kind == 'substitution' and (not _element(substitute) or substitute == entry['element']):
            raise ValueError('Each substitution entry needs a substitute element other than its element')
        if 'count' in entry:
            if 'min_count' in entry or 'max_count' in entry:
                raise ValueError(f'Set either count or min_count and max_count on a {kind} entry')
            minimum = maximum = positive_integer(entry['count'], f'{kind} count')
        else:
            maximum = positive_integer(entry.get('max_count'), f'{kind} max_count')
            minimum = entry.get('min_count', 0)
            if type(minimum) is not int or not 0 <= minimum <= maximum:
                raise ValueError(f'{kind} min_count must be an integer from zero through max_count')
        requests.append(DefectRequest(entry['element'], minimum, maximum, region, substitute))
    return tuple(requests)


def draw_substitutions(numbers, requests, rng):
    """New atomic numbers with each request's drawn count of its element replaced, and the replaced sites.

    Each entry draws from the sites of its element that no earlier entry changed.
    """
    numbers = np.array(numbers)
    changed = np.zeros(len(numbers), dtype=bool)
    sites = []
    for request in requests:
        count = int(rng.integers(request.minimum, request.maximum + 1))
        eligible = np.flatnonzero(~changed & (numbers == atomic_numbers[request.element]))
        if count > len(eligible):
            raise ValueError(f'{count} {request.element} to {request.substitute} substitutions need more than the '
                             f'{len(eligible)} {request.element} sites')
        chosen = rng.choice(eligible, size=count, replace=False) if count else np.empty(0, dtype=int)
        for site in sorted(int(site) for site in chosen):
            numbers[site] = atomic_numbers[request.substitute]
            changed[site] = True
            sites.append((site, request))
    return numbers, sites


def draw_vacancies(numbers, neighbors, coordination, requests, rng, *, min_coordination, connected,
                   regions=None, allowed=None, label='structure'):
    """The atoms to keep after removing each request's drawn count of vacancies, and the removed sites.

    Vacancies are drawn one at a time, only at sites whose removal leaves every remaining neighbor with more than
    ``min_coordination`` bonds before it. ``neighbors[i]`` lists atom i's bonded atoms and ``coordination`` counts
    them. ``regions`` maps a request's region to a mask of its atoms, and ``allowed`` masks the atoms any vacancy
    may take. ``connected(keep)`` says whether the kept atoms still form one piece.
    """
    coordination = np.array(coordination)
    keep = np.ones(len(numbers), dtype=bool)
    allowed = keep.copy() if allowed is None else np.asarray(allowed, dtype=bool)
    removed = []
    for request in requests:
        count = int(rng.integers(request.minimum, request.maximum + 1))
        mask = allowed if request.region is None else allowed & regions[request.region]
        for placed in range(count):
            eligible = np.flatnonzero(keep & mask & (numbers == atomic_numbers[request.element]))
            valid = [i for i in eligible
                     if all(coordination[j] > min_coordination for j in neighbors[i] if keep[j])]
            if not valid:
                where = f'{request.region} ' if request.region else ''
                raise ValueError(f'Only {placed} of {count} {where}{request.element} vacancies leave every remaining '
                                 f'atom with min_coordination={min_coordination} ({len(eligible)} sites remain)')
            site = int(rng.choice(valid))
            keep[site] = False
            for j in neighbors[site]:
                coordination[j] -= 1
            removed.append((site, request))
    if removed and not connected(keep):
        raise ValueError(f'Requested vacancies disconnect the {label}')
    return keep, removed


def electronic_state(config):
    """The configured ``charge`` (an integer, default 0) and ``mult`` (a positive integer, or None)."""
    charge = config.get('charge', 0)
    if type(charge) is not int:
        raise ValueError('charge must be an integer')
    mult = positive_integer(config['mult'], 'mult') if 'mult' in config else None
    return charge, mult


def check_multiplicity(atoms, charge, mult):
    """Refuse a multiplicity that the structure's electron count can't have."""
    electrons = int(atoms.numbers.sum()) - charge
    if mult is not None and (electrons < mult - 1 or (electrons - (mult - 1)) % 2):
        needs = 'an odd' if electrons % 2 == 0 else 'an even'
        raise ValueError(f'mult {mult} is impossible for this structure, with {electrons} electrons at charge '
                         f'{charge}: its electron count needs {needs} mult. Vacancies and substitutions change the '
                         'count, so a fixed mult needs defect counts that keep its parity in every structure, or '
                         'omit mult and set the spin in the QM settings.')
