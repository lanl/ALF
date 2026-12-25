"""Build nanotubes by rolling a 2D sheet, periodic along the tube or finite in vacuum, with optional defects and
ligands.

The sheet is a 2D periodic structure: a file whose cell vectors a and b lie in the sheet, or a two-atom honeycomb
given by its elements and bond length. For chiral indices (n, m), the chiral vector C = n·a + m·b becomes the
circumference, and the shortest sheet vector T perpendicular to C becomes the tube's repeat. Atoms keep their
height above the sheet's middle as a radial offset, so a sheet several atomic layers thick keeps its thickness.

A periodic tube repeats along its axis (the cell's c) and has vacuum along a and b. A finite tube has vacuum in
every direction, and its open ends stay open unless ``termination`` caps every bond the cut breaks.

Each builder ID then draws its substitutions and vacancies, and its ligands on the outer wall, from random streams
of their own, so ``decorate: false`` keeps the same tube and the same defects.

The builder refuses a tube too narrow for its sheet: one whose inner layer would reach the axis, or whose atoms
come closer than ``min_dist_A``.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from alframework.tools.files import resolve_path
from alframework.tools.config import finite_float, integer, value_range
from alframework.builders.ligand_placement import (
    DEFAULT_ARRANGEMENT_ATTEMPTS, DEFAULT_PLACEMENT_ATTEMPTS, LIGAND_DEFAULTS, AdsorbateSampling,
    SiteFractionSampling, draw_composition, draw_site_composition, eligible_surface_atoms,
    failing_anchor, place_ligands, prepare_adsorbates, vdw_clearance,
)
from alframework.builders.point_defects import (
    check_multiplicity, defect_requests, draw_substitutions, draw_vacancies, electronic_state,
)
from alframework.builders.rng import builder_rng, builder_seed, seeded_rng
from alframework.tools.geometry import minimum_distance, periodic_gaps
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

_KEYS = {'sheet_file', 'honeycomb', 'chirality', 'length_A', 'periodic', 'vacuum_A', 'termination', 'shake',
         'seed', 'max_atoms', 'bond_scale', 'min_dist_A', 'substitutions', 'vacancies', 'min_coordination',
         'adsorbates', 'adsorbate_sampling', 'surface_depth_A', 'inter_adsorbate_gap_A', 'max_placement_attempts',
         'max_arrangement_attempts', 'decorate', 'charge', 'mult', 'vdw_clearance'}
_DEFAULT_MIN_DIST_FRACTION = 0.75  # Of the sheet's own closest pair.
_MAX_REPEAT_INDEX = 200
_TERMINATION_DEFAULTS = {'element': 'H', 'bond_A': 1.09}


def honeycomb_sheet(elements, bond_A):
    """Build a two-atom honeycomb cell with the same or different elements on its two sublattices."""
    if not isinstance(elements, (list, tuple)) or len(elements) != 2 or any(
            element not in chemical_symbols[1:] for element in elements):
        raise ValueError('honeycomb elements must list two element symbols.')
    a = finite_float(bond_A, 'honeycomb bond_A', positive=True) * math.sqrt(3)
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
    filename = str(resolve_path(filename, master_directory))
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
    _use_hexagonal_convention(sheet)
    return sheet


def _use_hexagonal_convention(sheet):
    """Describe a hexagonal sheet given with a 120° cell by vectors 60° apart, the same lattice with a + b for b.

    Chiral indices are defined for vectors 60° apart, where (n, n) is armchair and (n, 0) zigzag for a honeycomb.
    Structure files, ASE's among them, often use 120°. The tolerances also cover relaxed cells, so a sheet that is nearly hexagonal can't roll by the
    other convention.
    """
    a, b, c = sheet.cell.array
    lengths = np.linalg.norm([a, b], axis=1)
    if abs(lengths[0] - lengths[1]) <= 0.01 * lengths.max() and abs(sheet.cell.angles()[2] - 120) <= 1:
        sheet.set_cell([a, a + b, c])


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
    if periodic:
        tube.pbc = True
    else:
        tube, cut = _open_ends(tube, bond_scale)
        dropped = len(positions) - len(tube)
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


def _termination(value):
    """The capping element and bond length, or None for open ends."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set(_TERMINATION_DEFAULTS):
        raise ValueError('termination must be null, or an object with element (default H) and bond_A '
                         '(default 1.09 Å).')
    element = value.get('element', _TERMINATION_DEFAULTS['element'])
    if element not in atomic_numbers or element == 'X':
        raise ValueError('termination element must be an element symbol.')
    bond = value.get('bond_A', _TERMINATION_DEFAULTS['bond_A'])
    return element, finite_float(bond, 'termination bond_A', positive=True)


def _terminate(tube, cut, termination):
    """``tube`` with a capping atom along every bond the cut broke, and each (cap, capped atom) pair."""
    if termination is None or not cut:
        return tube, []
    element, bond = termination
    caps = Atoms([element] * len(cut), positions=[tube.positions[atom] + bond * direction for atom, direction in cut])
    return tube + caps, [(len(tube) + k, atom) for k, (atom, _) in enumerate(cut)]


def _bonds(tube, bond_scale):
    """Each atom's bonded neighbors, within ``bond_scale`` times the summed covalent radii."""
    i, j = neighbor_list('ij', tube, natural_cutoffs(tube, mult=bond_scale))
    neighbors = [[] for _ in range(len(tube))]
    for left, right in zip(i, j):
        if left != right:
            neighbors[left].append(int(right))
    return neighbors


def _connected(neighbors, keep):
    """Whether the kept atoms form one bonded piece."""
    index = np.cumsum(keep) - 1
    pairs = [(index[i], index[j]) for i in np.flatnonzero(keep) for j in neighbors[i] if keep[j]]
    size = int(keep.sum())
    if not pairs:
        return size <= 1
    rows, columns = zip(*pairs)
    graph = csr_matrix((np.ones(len(pairs)), (rows, columns)), shape=(size, size))
    return connected_components(graph, directed=False, return_labels=False) == 1


class _TubeSites:
    """Binding sites over the eligible exposed atoms of a tube's outer wall: the atoms, their edges, their triangles.

    The atoms are unrolled onto the wall, as (arc length around the axis, height along it), and triangulated with
    their periodic images around the tube and, for a periodic tube, along it. This is the flat counterpart of the
    quantum dot's triangulation. Edges and triangles join only neighboring atoms, which are bonded or share a
    bonded atom, so no site spans bare wall. A site's outward normal points radially away from the axis.
    """

    def __init__(self, tube, eligible, axis, period, bond_scale):
        self.atoms = np.flatnonzero(eligible)
        self._positions, self._numbers = tube.positions, tube.numbers
        self._axis = np.asarray(axis, dtype=float)
        self._period = None if period is None else np.asarray(period, dtype=float)
        relative = self._positions[self.atoms, :2] - self._axis
        radius = np.linalg.norm(relative, axis=1).mean()
        around = radius * np.arctan2(relative[:, 1], relative[:, 0])
        height = self._positions[self.atoms, 2]
        heights = (-1, 0, 1) if period is not None else (0,)
        length = 0. if period is None else float(np.linalg.norm(period))
        images = [(turn, shift) for turn in (-1, 0, 1) for shift in heights]
        points = np.concatenate([np.column_stack((around + turn * 2 * np.pi * radius, height + shift * length))
                                 for turn, shift in images])
        # Each mesh point is (eligible atom, how many periods along the axis its image lies).
        owners = np.tile(np.arange(len(self.atoms)), len(images))
        shifts = np.repeat([shift for _, shift in images], len(self.atoms))
        triangles = set()
        if len(self.atoms) >= 3:
            try:
                for simplex in Delaunay(points).simplices:
                    triangles.add(self._canonical(zip(owners[simplex], shifts[simplex])))
            except QhullError:
                pass
        triangles = [triangle for triangle in triangles if len(triangle) == 3]
        # Every tube atom, with its images along a periodic tube, for the shared-neighbor test.
        images = [0] if period is None else [-1, 0, 1]
        self._cloud = cKDTree(np.concatenate([tube.positions + shift * self._period
                                              if shift else tube.positions for shift in images]))
        self._cloud_radii = np.tile(covalent_radii[tube.numbers], len(images))
        edges = {self._canonical(pair) for triangle in triangles
                 for pair in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[0], triangle[2]))}
        self.edges = sorted(edge for edge in edges if self._neighboring(*edge, bond_scale))
        joined = set(self.edges)
        self.triangles = sorted(triangle for triangle in triangles if all(
            self._canonical(pair) in joined
            for pair in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[0], triangle[2]))))

    @staticmethod
    def _canonical(members):
        """Members as sorted (atom, period) pairs, shifted so the lowest period is zero: one key per site."""
        members = sorted({(int(atom), int(shift)) for atom, shift in members})
        lowest = min(shift for _, shift in members)
        return tuple((atom, shift - lowest) for atom, shift in members)

    def _cartesian(self, members):
        return np.array([self._positions[self.atoms[atom]] + (shift * self._period if shift else 0)
                         for atom, shift in members])

    def _neighboring(self, first, second, bond_scale):
        """Whether two members are bonded, or both bonded to one shared atom."""
        a, b = self._cartesian((first, second))
        ra, rb = (covalent_radii[self._numbers[self.atoms[atom]]] for atom, _ in (first, second))
        if np.linalg.norm(a - b) <= bond_scale * (ra + rb):
            return True
        cloud = self._cloud.data
        near = np.array(self._cloud.query_ball_point(a, bond_scale * (ra + self._cloud_radii.max())), dtype=int)
        to_a, to_b = np.linalg.norm(cloud[near] - a, axis=1), np.linalg.norm(cloud[near] - b, axis=1)
        radii = self._cloud_radii[near]
        return bool(np.any((to_a > 1e-6) & (to_b > 1e-6) & (to_a <= bond_scale * (ra + radii))
                           & (to_b <= bond_scale * (rb + radii))))

    def _site(self, kind, members, point=None):
        corners = self._cartesian(members)
        if point is None:
            point = corners.mean(axis=0)
        if self._period is not None:
            # Keep the site's image within the cell along the axis.
            length = np.linalg.norm(self._period)
            point = point - np.floor(point[2] / length) * self._period
        outward = np.r_[point[:2] - self._axis, 0.]
        return (kind, tuple(int(self.atoms[atom]) for atom, _ in members), point,
                outward / np.linalg.norm(outward))

    def named(self, site_types):
        groups = {'ontop': [((m, 0),) for m in range(len(self.atoms))], 'bridge': self.edges,
                  'hollow': self.triangles}
        return [self._site(kind, members) for kind in site_types for members in groups[kind]]

    def random(self, rng):
        """A point drawn uniformly by area over the triangulated sites, with its outward normal."""
        if not self.triangles:
            raise ValueError('Random ligand placement needs at least three neighboring exposed atoms matching '
                             'surface_elements')
        corners = np.array([self._cartesian(triangle) for triangle in self.triangles])
        areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        index = int(rng.choice(len(areas), p=areas / areas.sum()))
        first, second = rng.random(2)
        if first + second > 1:
            first, second = 1 - first, 1 - second
        point = np.array([1 - first - second, first, second]) @ corners[index]
        return self._site('random', self.triangles[index], point)


@dataclass(frozen=True)
class _Tube:
    pairs: tuple
    length: tuple
    periodic: bool
    vacuum: float
    shake: float
    bond_scale: float
    min_dist: float
    termination: tuple | None
    max_atoms: int | None
    substitutions: tuple
    vacancies: tuple
    min_coordination: int
    depth: float
    decorate: bool
    placements: tuple
    counts: tuple | None
    sampling: AdsorbateSampling | SiteFractionSampling | None
    gap: float
    vdw: float | None
    tries: int
    arrangements: int
    charge: int
    mult: int | None
    state_given: bool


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
    return tuple(pairs)


def _prepare_tube(config, sheet, master_directory):
    """The validated settings of one nanotube config."""
    unknown = set(config) - _KEYS
    if unknown:
        raise ValueError(f'Unknown nanotube builder settings: {sorted(unknown)}.')
    periodic = config.get('periodic', True)
    if not isinstance(periodic, bool):
        raise ValueError('periodic must be true or false.')
    termination = _termination(config.get('termination'))
    if termination is not None and periodic:
        raise ValueError('termination applies to finite tubes; set periodic to false.')
    decorate = config.get('decorate', True)
    if not isinstance(decorate, bool):
        raise ValueError('decorate must be true or false.')
    if 'min_dist_A' in config:
        min_dist = finite_float(config['min_dist_A'], 'min_dist_A', positive=True)
    else:
        min_dist = _DEFAULT_MIN_DIST_FRACTION * minimum_distance(sheet)
    max_atoms = None if config.get('max_atoms') is None else integer(config['max_atoms'], 'max_atoms', minimum=1)
    placements, counts, sampling = prepare_adsorbates(config, master_directory, builder_seed(config),
                                                      defaults=LIGAND_DEFAULTS)
    charge, mult = electronic_state(config)
    return _Tube(
        pairs=_chiralities(config.get('chirality')),
        length=value_range(config.get('length_A', 10.0), 'length_A', finite_float, positive=True),
        periodic=periodic, vacuum=finite_float(config.get('vacuum_A', 10.0), 'vacuum_A', minimum=0),
        shake=finite_float(config.get('shake', 0.0), 'shake', minimum=0),
        bond_scale=finite_float(config.get('bond_scale', 1.2), 'bond_scale', positive=True), min_dist=min_dist,
        termination=termination, max_atoms=max_atoms,
        substitutions=defect_requests(config.get('substitutions', []), 'substitution'),
        vacancies=defect_requests(config.get('vacancies', []), 'vacancy'),
        min_coordination=integer(config.get('min_coordination', 2), 'min_coordination', minimum=1),
        depth=finite_float(config.get('surface_depth_A', 1), 'surface_depth_A', minimum=0),
        decorate=decorate, placements=placements, counts=counts, sampling=sampling,
        gap=finite_float(config.get('inter_adsorbate_gap_A', 0.1), 'inter_adsorbate_gap_A', minimum=0),
        vdw=vdw_clearance(config.get('vdw_clearance')),
        tries=integer(config.get('max_placement_attempts', DEFAULT_PLACEMENT_ATTEMPTS), 'max_placement_attempts',
                      minimum=1),
        arrangements=integer(config.get('max_arrangement_attempts', DEFAULT_ARRANGEMENT_ATTEMPTS),
                             'max_arrangement_attempts', minimum=1),
        charge=charge, mult=mult, state_given='charge' in config or 'mult' in config)


def _add_defects(tube, cut, settings, rng):
    """``tube`` with its substitutions and vacancies, its remaining cut bonds, and the records of both."""
    if not settings.substitutions and not settings.vacancies:
        return tube, cut, [], []
    neighbors = _bonds(tube, settings.bond_scale)
    numbers, substituted = draw_substitutions(tube.numbers, settings.substitutions, rng)
    changed = np.zeros(len(tube), dtype=bool)
    changed[[site for site, _ in substituted]] = True
    keep, removed = draw_vacancies(
        numbers, neighbors, [len(bonded) for bonded in neighbors], settings.vacancies, rng,
        min_coordination=settings.min_coordination, connected=lambda kept: _connected(neighbors, kept),
        allowed=~changed, label='tube')
    vacancies = [dict(element=request.element, position_A=tube.positions[site].tolist()) for site, request in removed]
    tube = tube.copy()
    tube.numbers = numbers
    index = np.cumsum(keep) - 1
    substitutions = [dict(atom_index=int(index[site]), element=request.element, substitute=request.substitute)
                     for site, request in substituted]
    cut = [(int(index[atom]), direction) for atom, direction in cut if keep[atom]]
    return tube[keep], cut, substitutions, vacancies


def _decorate(tube, wall, settings, rng, axis):
    """``tube`` with its ligands, the ligand records and any ``site_fraction`` coverage report."""
    exposed = tube.get_tags() == 1
    if not settings.decorate or not settings.placements:
        return tube, [], None
    coverage = None
    if isinstance(settings.sampling, SiteFractionSampling):
        eligible_sites = int(eligible_surface_atoms(tube, exposed, settings.placements[0].surface_elements).sum())
        composition, coverage = draw_site_composition(settings.placements, settings.sampling, eligible_sites,
                                                      len(tube), settings.max_atoms, rng)
    else:
        eligible_sites = None
        composition = draw_composition(settings.placements, settings.counts, settings.sampling, rng)
    if not composition:
        return tube, [], coverage
    period = tube.cell[2] if settings.periodic else None
    sites = {}
    for index in set(composition):
        placement = settings.placements[index]
        eligible = eligible_surface_atoms(tube, exposed, placement.surface_elements) & wall
        if not eligible.any():
            raise ValueError(f'No exposed nanotube sites match {list(placement.surface_elements)} '
                             f'for {placement.geometry.source}')
        mesh = _TubeSites(tube, eligible, axis, period, settings.bond_scale)
        named = mesh.named(placement.site_types) if placement.mode == 'binding_sites' else None
        if named == []:
            raise ValueError(f'No {list(placement.site_types)} binding sites found for {placement.geometry.source}')
        sites[index] = mesh, named
    failures = Counter()
    placed = place_ligands(tube, settings.placements, sites, composition, rng, gap=settings.gap, vdw=settings.vdw,
                           tries=settings.tries, arrangements=settings.arrangements, period=period,
                           failures=failures)
    if placed is None:
        counts = Counter(settings.placements[index].geometry.source for index in composition)
        detail = f' ({len(composition)} ligands on {eligible_sites} eligible sites)' if eligible_sites else ''
        raise ValueError(f'Could not place the requested nanotube ligands {dict(counts)}{detail}; '
                         'lower coverage, narrow the tilts with max_tilt_deg, or use a longer or wider tube'
                         + (f', or lower vdw_clearance ({settings.vdw:g})' if settings.vdw is not None else '')
                         + failing_anchor(settings.placements, failures))
    return (*placed, coverage)


def _finish_cell(atoms, axis, periodic, vacuum):
    """Center the tube's axis in a cell with ``vacuum`` beyond its widest atom, and beyond its ends if finite.

    Returns the translation applied to the atoms.
    """
    radial = np.linalg.norm(atoms.positions[:, :2] - axis, axis=1).max()
    width = 2 * radial + vacuum
    shift = np.r_[width / 2 - np.asarray(axis), 0.]
    length = atoms.cell[2, 2]
    if not periodic:
        shift[2] = vacuum / 2 - atoms.positions[:, 2].min()
        length = np.ptp(atoms.positions[:, 2]) + vacuum
    atoms.translate(shift)
    atoms.set_cell([width, width, length])
    return shift


def _closest_contact(atoms, bonded, groups, min_dist):
    """The shortest distance under ``min_dist`` between atoms of the tube, or None.

    Pairs in ``bonded`` (each cap and the atom it caps) and pairs that involve a ligand are skipped: ligands keep
    the clearances they were placed with, which :func:`_ligand_contact` checks.
    """
    i, j, d = neighbor_list('ijd', atoms, min_dist)
    close = [distance for a, b, distance in zip(i, j, d)
             if a != b and groups[a] < 0 and groups[b] < 0 and (int(a), int(b)) not in bonded]
    return min(close) if close else None


def _ligand_contact(atoms, groups):
    """Whether a ligand atom comes within the summed covalent radii of an atom outside its own ligand."""
    if (groups < 0).all():
        return False
    radii = covalent_radii[atoms.numbers]
    i, j, d = neighbor_list('ijd', atoms, 2 * radii.max())
    other = (groups[i] != groups[j]) & ((groups[i] >= 0) | (groups[j] >= 0))
    return bool(np.any(other & (d < radii[i] + radii[j] - 1e-8)))


def build_nanotube(moleculeid, builder_config, master_directory=None):
    """Return one nanotube, with any substitutions, vacancies and ligands the configuration asks for."""
    sheet = load_sheet(builder_config, master_directory)
    settings = _prepare_tube(builder_config, sheet, master_directory)
    rng = builder_rng(builder_config, moleculeid)
    seed = builder_seed(builder_config)

    n, m = settings.pairs[int(rng.integers(len(settings.pairs)))]
    low, high = settings.length
    length = rng.uniform(low, high)
    p, q = _perpendicular(sheet, n, m)
    a, b = sheet.cell.array[:2]
    repeat_length = np.linalg.norm(p * a + q * b)
    repeats = max(1, math.ceil(length / repeat_length - 1e-9))
    tube, cut, geometry = roll(sheet, n, m, repeats, periodic=settings.periodic, vacuum_A=settings.vacuum,
                               bond_scale=settings.bond_scale)
    axis = tube.cell.lengths()[:2] / 2

    tube, cut, substitutions, vacancies = _add_defects(tube, cut, settings, seeded_rng(seed, f'{moleculeid}|defects'))
    radial = np.linalg.norm(tube.positions[:, :2] - axis, axis=1)
    exposed = radial >= radial.max() - settings.depth - 1e-8
    wall = len(tube)
    tube, capped = _terminate(tube, cut, settings.termination)
    tags = np.zeros(len(tube), dtype=int)
    tags[:wall] = exposed
    tube.set_tags(tags)
    if settings.max_atoms is not None and len(tube) > settings.max_atoms:
        raise ValueError(f'The ({n}, {m}) tube has {len(tube)} atoms, more than max_atoms ({settings.max_atoms}).')

    on_wall = np.arange(len(tube)) < wall
    tube, records, coverage = _decorate(tube, on_wall, settings, seeded_rng(seed, f'{moleculeid}|ligands'), axis)
    if settings.max_atoms is not None and len(tube) > settings.max_atoms:
        raise ValueError(f'The ({n}, {m}) tube and its ligands have {len(tube)} atoms, more than max_atoms '
                         f'({settings.max_atoms}).')
    check_multiplicity(tube, settings.charge, settings.mult)
    shift = _finish_cell(tube, axis, settings.periodic, settings.vacuum)
    for record in records:
        record['site'] = (np.asarray(record['site']) + shift).tolist()
    for vacancy in vacancies:
        vacancy['position_A'] = (np.asarray(vacancy['position_A']) + shift).tolist()

    if settings.shake:
        tube.positions += rng.normal(scale=settings.shake, size=tube.positions.shape)
    # Checked after the shake, so the tube ALF labels is the one that keeps its atoms apart.
    groups = np.full(len(tube), -1)
    for ligand, record in enumerate(records):
        groups[record['atom_indices']] = ligand
    bonded = {pair for cap, atom in capped for pair in ((cap, atom), (atom, cap))}
    closest = _closest_contact(tube, bonded, groups, settings.min_dist)
    smaller_shake = ', or a smaller shake.' if settings.shake else '.'
    if closest is not None:
        raise ValueError(f'The ({n}, {m}) tube has atoms {closest:.2f} Å apart, closer than min_dist_A '
                         f'({settings.min_dist:.2f} Å); choose a larger chirality' + smaller_shake)
    if _ligand_contact(tube, groups):
        raise ValueError(f'The ({n}, {m}) tube has a ligand atom within covalent contact of another molecule'
                         + (' after the shake; choose a smaller shake.' if settings.shake else '.'))

    report = dict(chirality=[n, m], repeats=repeats, periodic=settings.periodic, atoms=len(tube),
                  terminated_bonds=len(capped), **geometry, substitutions=substitutions, vacancies=vacancies,
                  adsorbates=records)
    if coverage is not None:
        report['site_coverage'] = coverage
    if settings.decorate and settings.placements:
        report['vdw_clearance'] = settings.vdw or 0.0
    molecule = MoleculesObject(tube, moleculeid)
    metadata = {'nanotube_builder': report, 'vacuum_axes': ['a', 'b'] if settings.periodic else ['a', 'b', 'c']}
    if settings.state_given:
        metadata['charge'] = settings.charge
        if settings.mult is not None:
            metadata['mult'] = settings.mult
    molecule.update_metadata(metadata)
    return molecule


def validate_nanotube_config(config, master_config=None):
    """Check ``nanotube_builder_task``'s settings at startup, so a tube that can't be built fails before the run."""
    directory = (master_config or {}).get('master_directory')
    _prepare_tube(config, load_sheet(config, directory), directory)


@alf_task('builder', validate_config=validate_nanotube_config)
def nanotube_builder_task(moleculeid, builder_config, master_directory=None):
    """Build a nanotube through ALF's standard builder interface."""
    return build_nanotube(moleculeid, builder_config, master_directory)
