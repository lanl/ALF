"""Build nanotubes by rolling a 2D sheet, periodic along the tube or finite in vacuum.

The sheet is a 2D periodic structure: a file whose cell vectors a and b lie in the sheet, or a two-atom honeycomb
given by its elements and bond length. For chiral indices (n, m), the chiral vector C = n·a + m·b becomes the
circumference, and the shortest sheet vector T perpendicular to C becomes the tube's repeat. Atoms keep their
height above the sheet's middle as a radial offset, so a sheet several atomic layers thick keeps its thickness.

A periodic tube repeats along its axis (the cell's c) and has vacuum along a and b. A finite tube has vacuum in
every direction, and its open ends stay open unless ``termination`` caps every bond the cut breaks.

The builder refuses a tube too narrow for its sheet: one whose inner layer would reach the axis, or whose atoms
come closer than ``min_dist_A``.
"""
from fractions import Fraction
import hashlib
import math
import os

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.data import atomic_numbers, chemical_symbols
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list

from alframework.tools.geometry import minimum_distance, periodic_gaps
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

_KEYS = {'sheet_file', 'honeycomb', 'chirality', 'length_A', 'periodic', 'vacuum_A', 'termination', 'shake',
         'seed', 'max_atoms', 'bond_scale', 'min_dist_A'}
_DEFAULT_MIN_DIST_FRACTION = 0.75  # Of the sheet's own closest pair.
_MAX_REPEAT_INDEX = 200


def _number(value, name, *, positive=False, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number.')
    if positive and value <= 0:
        raise ValueError(f'{name} must be positive.')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be at least {minimum}.')
    return float(value)


def _range(value, name):
    """A number or a [low, high] pair, as (low, high)."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f'{name} must be a number or a [low, high] pair.')
        low, high = (_number(item, name, positive=True) for item in value)
        if low > high:
            raise ValueError(f'{name} must list its low value first.')
        return low, high
    value = _number(value, name, positive=True)
    return value, value


def honeycomb_sheet(elements, bond_A):
    """A two-atom honeycomb sheet, such as graphene (["C", "C"]) or an h-BN layer (["B", "N"])."""
    if not isinstance(elements, (list, tuple)) or len(elements) != 2 or any(
            element not in chemical_symbols[1:] for element in elements):
        raise ValueError('honeycomb elements must list two element symbols.')
    a = _number(bond_A, 'honeycomb bond_A', positive=True) * math.sqrt(3)
    cell = [[a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0], [0, 0, 10.0]]
    return Atoms(list(elements), scaled_positions=[[0, 0, 0.5], [1 / 3, 1 / 3, 0.5]], cell=cell,
                 pbc=[True, True, False])


def load_sheet(builder_config, master_directory=None):
    """The sheet the config names, checked to be 2D periodic in a and b."""
    if ('sheet_file' in builder_config) == ('honeycomb' in builder_config):
        raise ValueError('Give either sheet_file or honeycomb.')
    if 'honeycomb' in builder_config:
        settings = builder_config['honeycomb']
        if not isinstance(settings, dict) or set(settings) != {'elements', 'bond_A'}:
            raise ValueError('honeycomb needs elements and bond_A.')
        return honeycomb_sheet(settings['elements'], settings['bond_A'])
    filename = builder_config['sheet_file']
    if not isinstance(filename, str) or not filename:
        raise ValueError('sheet_file must name a file.')
    if master_directory and not os.path.isabs(filename):
        filename = os.path.join(master_directory, filename)
    images = read(filename, index=':')
    if len(images) != 1:
        raise ValueError(f'{filename}: expected exactly one structure.')
    sheet = images[0]
    cell = sheet.cell.array
    if len(sheet) == 0 or np.linalg.matrix_rank(cell[:2]) != 2:
        raise ValueError(f'{filename}: a sheet needs atoms and cell vectors a and b spanning its plane.')
    sheet = Atoms(sheet.numbers, positions=sheet.positions, cell=cell, pbc=[True, True, False])
    if np.linalg.matrix_rank(cell) == 3:
        _rejoin_layer(sheet, filename)
    return sheet


def _rejoin_layer(sheet, filename):
    """Move atoms wrapped across the cell's c boundary back beside the rest of their layer."""
    scaled = sheet.get_scaled_positions(wrap=False)
    ordered, gaps = periodic_gaps(scaled[:, 2], 1.0)
    widest = int(np.argmax(gaps))
    if 1.0 - gaps[widest] > 0.5:
        raise ValueError(f'{filename}: the layer fills most of the cell along c; a sheet needs vacuum along c.')
    bottom = ordered[(widest + 1) % len(ordered)]  # The first height after the vacuum.
    scaled[:, 2] = bottom + np.remainder(scaled[:, 2] - bottom, 1.0)
    sheet.set_scaled_positions(scaled)


def _plane(sheet):
    """An orthonormal in-plane basis and the sheet normal."""
    a, b = sheet.cell.array[:2]
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    e1 = a / np.linalg.norm(a)
    return e1, np.cross(normal, e1), normal


def _perpendicular(sheet, n, m):
    """The shortest integer (p, q) with (p·a + q·b)·C = 0, oriented so C × T points along the normal."""
    a, b = sheet.cell.array[:2]
    metric = np.array([[a @ a, a @ b], [a @ b, b @ b]])
    u1, u2 = metric @ np.array([n, m], dtype=float)
    # p·u1 + q·u2 = 0, so (p, q) is proportional to (u2, -u1); make it the shortest integer pair.
    if abs(u2) <= 1e-9 * abs(u1):
        p, q = 0, 1
    elif abs(u1) <= 1e-9 * abs(u2):
        p, q = 1, 0
    else:
        ratio = Fraction(u2 / -u1).limit_denominator(_MAX_REPEAT_INDEX)
        if abs(float(ratio) - u2 / -u1) > 1e-6 * max(1.0, abs(u2 / u1)):
            raise ValueError(f'Chirality ({n}, {m}) has no sheet repeat vector perpendicular to it '
                             f'with indices up to {_MAX_REPEAT_INDEX}.')
        p, q = ratio.numerator, ratio.denominator  # p/q = u2/(-u1)
    chiral = n * a + m * b
    translation = p * a + q * b
    if np.cross(chiral, translation) @ np.cross(a, b) < 0:
        p, q = -p, -q
    return p, q


def roll(sheet, n, m, repeats, *, periodic=True, vacuum_A=10.0, bond_scale=1.2):
    """Roll ``sheet`` into an (n, m) tube of ``repeats`` translation units, and return it with its bonds cut at
    the ends (for termination) and its geometry: the radius and the lengths of C and T."""
    if (n, m) == (0, 0):
        raise ValueError('Chirality (0, 0) has no circumference.')
    p, q = _perpendicular(sheet, n, m)
    count = abs(n * q - m * p)
    supercell = make_supercell(sheet, [[n, m, 0], [p, q, 0], [0, 0, 1]], wrap=True)
    if len(supercell) != count * len(sheet):
        raise ValueError(f'Chirality ({n}, {m}) gave {len(supercell)} atoms, not {count * len(sheet)}.')
    a, b = sheet.cell.array[:2]
    chiral, translation = n * a + m * b, p * a + q * b
    circumference, length = np.linalg.norm(chiral), np.linalg.norm(translation)
    radius = circumference / (2 * np.pi)
    _, _, normal = _plane(sheet)
    middle = sheet.positions.mean(axis=0) @ normal
    # Fractional coordinates of each supercell atom along C and T.
    inverse = np.linalg.pinv(np.array([chiral, translation]).T)
    relative = supercell.positions - np.outer(supercell.positions @ normal, normal)
    fractions = (relative @ inverse.T) % 1.0
    offsets = supercell.positions @ normal - middle
    if radius + offsets.min() <= 0:
        raise ValueError(f'The ({n}, {m}) tube has a {radius:.2f} Å radius, less than the {-offsets.min():.2f} Å from '
                         "the sheet's middle to its inner layer; choose a larger chirality.")

    numbers, positions = [], []
    for repeat in range(repeats):
        theta = 2 * np.pi * fractions[:, 0]
        r = radius + offsets
        z = (fractions[:, 1] + repeat) * length
        positions.append(np.column_stack([r * np.cos(theta), r * np.sin(theta), z]))
        numbers.append(supercell.numbers)
    positions = np.concatenate(positions)
    numbers = np.concatenate(numbers)
    outer = radius + max(offsets.max(), 0.0)
    width = 2 * outer + vacuum_A
    tube = Atoms(numbers, positions=positions + [width / 2, width / 2, 0],
                 cell=[width, width, repeats * length], pbc=[False, False, True])
    dropped, cut = 0, []
    if not periodic:
        tube, cut = _open_ends(tube, bond_scale)
        dropped = len(positions) - len(tube)
    if periodic:
        tube.pbc = True
    else:
        tube.pbc = False
        tube.cell[2, 2] = repeats * length + vacuum_A
        tube.positions[:, 2] += vacuum_A / 2
    return tube, cut, dict(radius_A=float(radius), circumference_A=float(circumference),
                           repeat_length_A=float(length), repeat_indices=[int(p), int(q)], dropped_atoms=dropped)


def _open_ends(tube, bond_scale):
    """``tube`` cut open across its axial cell boundary, and the bonds the cut broke.

    Edge atoms that keep less than half their bonds are dropped, repeatedly, as they would dangle from the end.
    Each broken bond is (atom in the cut tube, unit vector toward its lost neighbor).
    """
    cutoffs = natural_cutoffs(tube, mult=bond_scale)
    i, j, vectors, shifts = neighbor_list('ijDS', tube, cutoffs)
    crossing = shifts[:, 2] != 0
    bonds = np.bincount(i, minlength=len(tube))
    keep = np.ones(len(tube), dtype=bool)
    while True:
        inside = ~crossing & keep[i] & keep[j]
        held = np.bincount(i[inside], minlength=len(tube))
        loose = keep & (2 * held < bonds)
        if not loose.any():
            break
        keep &= ~loose
    lost = keep[i] & (crossing | ~keep[j])
    index = np.cumsum(keep) - 1
    cut = [(int(index[atom]), vector / np.linalg.norm(vector)) for atom, vector in zip(i[lost], vectors[lost])]
    return tube[keep], cut


def _terminate(tube, cut, termination):
    """Add a capping atom along every bond the cut broke."""
    if termination is None or not cut:
        return tube
    if not isinstance(termination, dict) or set(termination) - {'element', 'bond_A'}:
        raise ValueError('termination must be null, or give element and bond_A.')
    element = termination.get('element', 'H')
    if element not in atomic_numbers:
        raise ValueError('termination element must be an element symbol.')
    bond = _number(termination.get('bond_A', 1.09), 'termination bond_A', positive=True)
    caps = Atoms([element] * len(cut),
                 positions=[tube.positions[atom] + bond * direction for atom, direction in cut])
    return tube + caps


def _closest_contact(tube, capped, min_dist):
    """The shortest distance under ``min_dist`` between atoms, skipping each cap and the atom it caps, or None."""
    i, j, d = neighbor_list('ijd', tube, min_dist)
    bonded = {(cap, parent) for cap, parent in capped} | {(parent, cap) for cap, parent in capped}
    close = [distance for a, b, distance in zip(i, j, d) if a != b and (int(a), int(b)) not in bonded]
    return min(close) if close else None


def _rng(builder_config, moleculeid):
    seed = builder_config.get('seed', 0)
    if type(seed) is not int:
        raise ValueError('seed must be an integer.')
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}|{moleculeid}'.encode()).digest()[:16], 'big'))


def _chiralities(value):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('chirality must list [n, m] pairs.')
    pairs = []
    for pair in value:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in pair)
                or tuple(pair) == (0, 0)):
            raise ValueError('Each chirality must be [n, m], two nonnegative integers, not both zero.')
        pairs.append(tuple(pair))
    return pairs


def build_nanotube(moleculeid, builder_config, master_directory=None):
    unknown = set(builder_config) - _KEYS
    if unknown:
        raise ValueError(f'Unknown nanotube builder settings: {sorted(unknown)}.')
    rng = _rng(builder_config, moleculeid)
    sheet = load_sheet(builder_config, master_directory)
    pairs = _chiralities(builder_config.get('chirality'))
    low, high = _range(builder_config.get('length_A', 10.0), 'length_A')
    periodic = builder_config.get('periodic', True)
    if not isinstance(periodic, bool):
        raise ValueError('periodic must be true or false.')
    vacuum = _number(builder_config.get('vacuum_A', 10.0), 'vacuum_A', minimum=0)
    shake = _number(builder_config.get('shake', 0.0), 'shake', minimum=0)
    bond_scale = _number(builder_config.get('bond_scale', 1.2), 'bond_scale', positive=True)
    termination = builder_config.get('termination')
    if 'min_dist_A' in builder_config:
        min_dist = _number(builder_config['min_dist_A'], 'min_dist_A', positive=True)
    else:
        min_dist = _DEFAULT_MIN_DIST_FRACTION * minimum_distance(sheet)
    if termination is not None and periodic:
        raise ValueError('termination applies to finite tubes; set periodic to false.')

    n, m = pairs[int(rng.integers(len(pairs)))]
    length = rng.uniform(low, high)
    p, q = _perpendicular(sheet, n, m)
    a, b = sheet.cell.array[:2]
    repeat_length = np.linalg.norm(p * a + q * b)
    repeats = max(1, math.ceil(length / repeat_length - 1e-9))
    tube, cut, geometry = roll(sheet, n, m, repeats, periodic=periodic, vacuum_A=vacuum, bond_scale=bond_scale)
    rolled = len(tube)
    tube = _terminate(tube, cut, termination)
    maximum = builder_config.get('max_atoms')
    if maximum is not None and len(tube) > maximum:
        raise ValueError(f'The ({n}, {m}) tube has {len(tube)} atoms, more than max_atoms ({maximum}).')
    capped = [(rolled + k, atom) for k, (atom, _) in enumerate(cut)] if len(tube) > rolled else []
    if shake:
        tube.positions += rng.normal(scale=shake, size=tube.positions.shape)
    # Checked after the shake, so the tube ALF labels is the one that keeps its atoms apart.
    closest = _closest_contact(tube, capped, min_dist)
    if closest is not None:
        raise ValueError(f'The ({n}, {m}) tube has atoms {closest:.2f} Å apart, closer than min_dist_A '
                         f'({min_dist:.2f} Å); choose a larger chirality' + (', or a smaller shake.' if shake else '.'))
    molecule = MoleculesObject(tube, moleculeid)
    report = dict(chirality=[n, m], repeats=repeats, periodic=periodic, atoms=len(tube),
                  terminated_bonds=len(cut) if termination is not None else 0, **geometry)
    molecule.update_metadata({'nanotube_builder': report,
                              'vacuum_axes': ['a', 'b'] if periodic else ['a', 'b', 'c']})
    return molecule


@alf_task('builder')
def nanotube_builder_task(moleculeid, builder_config, master_directory=None):
    """Build a nanotube through ALF's standard builder interface."""
    return build_nanotube(moleculeid, builder_config, master_directory)
