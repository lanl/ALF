"""Generate pristine slabs and adslabs from a pool of bulk materials."""

import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import ceil, floor, gcd

import numpy as np
from ase import Atoms
from ase.build import surface
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic, get_layers, minkowski_reduce
from ase.neighborlist import neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from alframework.tools.config import finite_float, integer
from alframework.builders.ligand_placement import (
    DEFAULT_ARRANGEMENT_ATTEMPTS, DEFAULT_PLACEMENT_ATTEMPTS, LENGTH_TOLERANCE, AdsorbateSampling,
    SiteFractionSampling, adsorbates_clash, charge_metadata, check_neutral, draw_composition,
    draw_site_composition, eligible_surface_atoms, failing_anchor, prepare_adsorbates, read_geometry,
    MAX_VDW_RADIUS, pair_clearance, reserved_adsorbate_atoms, sample_adsorbate, source_key, vdw_clearance,
)
from alframework.tools.geometry import bulk_operations, periodic_gaps, slab_has_equivalent_faces
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


_IN_PLANE = (True, True, False)
# Atoms within this many times their summed covalent radii count as bonded when joining binding sites.
_BOND_SCALE = 1.2
#: Carbon's covalent radius in Å, the size of the trial atom that tests whether a surface atom can be reached.
_TRIAL_RADIUS = covalent_radii[atomic_numbers['C']]
#: Triangles whose circumcenters are closer than this fraction of their radius belong to one hollow.
_SAME_HOLLOW = 0.1
_BULK_INDEX = 'surface_bulk_index'


_IN_PLANE_KEYS = frozenset({'min_in_plane_A', *(f'{kind}_{axis}_A' for kind in ('min', 'max', 'target')
                                                for axis in ('a', 'b'))})


def _in_plane_bounds(config):
    shared_min = finite_float(config.get('min_in_plane_A', 8), 'min_in_plane_A', positive=True)
    bounds = []
    for axis in ('a', 'b'):
        lower_key, upper_key = f'min_{axis}_A', f'max_{axis}_A'
        lower = finite_float(config.get(lower_key, shared_min), lower_key, positive=True)
        upper = finite_float(config[upper_key], upper_key, positive=True) if upper_key in config else float('inf')
        target_key = f'target_{axis}_A'
        target = finite_float(config[target_key], target_key, positive=True) if target_key in config else None
        if lower > upper:
            raise ValueError(f'{lower_key} must not exceed {upper_key}')
        bounds.append((lower, upper, target))
    return tuple(bounds)


def _bulk_geometry(source):
    bulk = read_geometry(source).atoms
    if (not bulk.pbc.all() or not np.isfinite(bulk.cell).all()
            or np.linalg.det(bulk.cell) <= 1e-8):
        raise ValueError(f'{source[0]}: bulk requires a right-handed periodic conventional cell')
    return bulk


def _reduced_index(values):
    """``values`` as a Miller index without common factors, with the sign it was given."""
    if (not isinstance(values, (list, tuple)) or len(values) != 3
            or any(type(index) is not int for index in values) or not any(values)):
        raise ValueError('Each miller_indices entry must contain three integers, including a nonzero index')
    divisor = gcd(*values)
    return tuple(index // divisor for index in values)


def _miller_index(values):
    """The reduced index of a set of planes. A plane's two faces share it: the first nonzero number is positive."""
    miller = _reduced_index(values)
    return miller if next(index for index in miller if index) > 0 else tuple(-index for index in miller)


def _facet(values, source, tolerance):
    """The facet ``values`` asks for: its sign counts only if the crystal's two faces there are inequivalent."""
    miller, planes = _reduced_index(values), _miller_index(values)
    if miller == planes:
        return miller
    operations = bulk_operations(_bulk_geometry(source), tolerance)
    return planes if any(tuple(normal) == miller for normal in (operations @ planes).tolist()) else miller


def _miller_order(miller):
    return max(map(abs, miller)), sum(map(abs, miller)), tuple(-index for index in miller)


@lru_cache(maxsize=32)
def _miller_families(source, maximum, tolerance):
    operations = bulk_operations(_bulk_geometry(source), tolerance)
    candidates = {_miller_index(miller) for miller in product(range(-maximum, maximum + 1), repeat=3)
                  if gcd(*miller) == 1}
    pending = candidates.copy()
    families = []
    for miller in sorted(candidates, key=_miller_order):
        if miller in pending:
            # With fractional row coordinates, x' = x @ operation + t, so
            # operation @ h pulls the plane coefficients back to the original coordinates.
            orbit = {_miller_index(tuple(normal)) for normal in (operations @ miller).tolist()}
            family = tuple(sorted(orbit & pending, key=_miller_order))
            pending.difference_update(family)
            families.append(family)
    return tuple(families)


def _bond_cutoffs(bonds):
    pairs = {}
    for bond in bonds:
        if not isinstance(bond, (tuple, list)) or len(bond) != 3:
            raise ValueError('Each protected_bonds entry must contain two elements and a cutoff')
        first, second, distance = bond
        if any(not isinstance(element, str) or element not in atomic_numbers or element == 'X'
               for element in (first, second)):
            raise ValueError('protected_bonds must name two chemical elements and a cutoff in Angstrom')
        pair = tuple(sorted((first, second)))
        if pair in pairs:
            raise ValueError(f'Duplicate protected bond {pair}')
        pairs[pair] = finite_float(distance, 'protected bond cutoff', positive=True)
    return tuple((first, second, distance) for (first, second), distance in sorted(pairs.items()))


def _neighbor_signatures(atoms, first, second):
    """Count protected neighbors by original bulk index, including periodic images."""
    signatures = [Counter() for _ in atoms]
    origin = atoms.arrays[_BULK_INDEX]
    for i, j in zip(first, second):
        signatures[i][origin[j]] += 1
    return signatures


def _termination_shifts(phases, bond_starts, bond_ends):
    """Return midpoints of gaps between planes that do not cross protected bonds."""
    levels = np.sort(phases % 1)
    levels = levels[np.r_[True, np.diff(levels) > 1e-8]]
    gaps = np.diff(np.r_[levels, levels[0] + 1])
    for shift in ((levels + gaps / 2) % 1)[gaps > 1e-8]:
        # A bond crosses the cut if its unwrapped endpoints lie in different repeats.
        if np.all(np.floor(bond_starts - shift) == np.floor(bond_ends - shift)):
            yield float(shift)


def _nearest_repeat(length, target, lower, upper):
    ideal = target / length
    candidates = (min(upper, max(lower, repeat)) for repeat in (floor(ideal), ceil(ideal)))
    return min(candidates, key=lambda repeat: (round(abs(length * repeat - target), 8), repeat))


def _in_plane_repeats(lengths, bounds, substrate_atoms, atom_limit):
    ranges, targets = [], []
    for axis, length, (lower, upper, target) in zip(('a', 'b'), lengths, bounds):
        repeat = max(1, ceil((lower - LENGTH_TOLERANCE) / length))
        final_length = repeat * length
        if final_length > upper + LENGTH_TOLERANCE:
            raise ValueError(f'|{axis}| cannot fit [{lower:g}, {upper:g}] Å: '
                             f'the smallest repeat meeting the minimum is {final_length:g} Å')
        if target is None:
            ranges.append((repeat, repeat))
            targets.append(final_length)
        else:
            maximum = max(repeat, ceil(target / length))
            if np.isfinite(upper):
                maximum = min(maximum, floor((upper + LENGTH_TOLERANCE) / length))
            ranges.append((repeat, maximum))
            targets.append(target)

    nearest = tuple(_nearest_repeat(length, target, *limits)
                    for length, target, limits in zip(lengths, targets, ranges))
    max_atoms, reserved = atom_limit
    if max_atoms is None or nearest[0] * nearest[1] * substrate_atoms + reserved <= max_atoms:
        return nearest
    (min_a, max_a), (min_b, max_b) = ranges
    minimum_atoms = min_a * min_b * substrate_atoms + reserved
    if minimum_atoms > max_atoms:
        raise ValueError(f'{minimum_atoms} atoms including {reserved} reserved for the adsorbate '
                         f'exceed max_atoms={max_atoms}')
    budget = (max_atoms - reserved) // substrate_atoms
    length_a, length_b = lengths
    target_a, target_b = targets
    # For each feasible a repeat, b has the closest feasible value for its remaining atom budget.
    candidates = ((a, _nearest_repeat(length_b, target_b, min_b, min(max_b, budget // a)))
                  for a in range(min_a, min(max_a, budget // min_b) + 1))

    def rank(repeats):
        a, b = repeats
        error = abs(length_a * a - target_a) + abs(length_b * b - target_b)
        return round(error, 8), a * b, a, b

    return min(candidates, key=rank)


def _facet_slabs(bulk, miller, thickness, bounds, atom_limit, bonds, symmetry, independent):
    scaled, bond_starts, bond_ends, cutoffs, expected = bonds
    phases = scaled @ miller
    spacing = 1 / np.linalg.norm(bulk.cell.reciprocal().T @ miller)
    shifts = tuple(_termination_shifts(phases, bond_starts @ miller, bond_ends @ miller))
    symmetry_mode, tolerance = symmetry
    slabs = []
    rejected = set()
    bulk_counts = Counter(bulk.numbers)
    best_thickness = float('inf')
    for shift in shifts:
        translated = bulk.copy()
        translated.set_scaled_positions(scaled - shift * np.asarray(miller) / np.dot(miller, miller))
        unit = surface(translated, miller, 1, periodic=True)
        stacks = {1: unit}
        upper_shifts = shifts if independent else (shift,)
        for upper in upper_shifts:
            fraction = (upper - shift) % 1 if upper != shift else 1
            prefix = unit.positions[:, 2] < fraction * spacing if upper != shift else slice(None)
            prefix_atoms = unit.numbers[prefix]
            count = len(prefix_atoms)
            if not count:
                continue
            if upper != shift:
                counts = Counter(prefix_atoms)
                # Adding full repeats cannot restore stoichiometry if the partial repeat changes it.
                if any(counts[number] * len(bulk) != count * n for number, n in bulk_counts.items()):
                    rejected.add('the slab does not preserve bulk stoichiometry')
                    continue
            occupied = np.ptp(unit.positions[prefix, 2])
            repeats = max(0, ceil((thickness - occupied - LENGTH_TOLERANCE) / spacing))
            occupied += repeats * spacing
            if independent and occupied > best_thickness + LENGTH_TOLERANCE:
                continue
            try:
                a, b = _in_plane_repeats(unit.cell.lengths()[:2], bounds, repeats * len(unit) + count, atom_limit)
            except ValueError as exc:
                rejected.add(str(exc))
                continue
            # ASE builds the full stack so lateral offsets between repeats are preserved.
            layers = repeats + 1
            if layers not in stacks:
                stacks[layers] = surface(translated, miller, layers, periodic=True)
            slab = stacks[layers]
            if upper != shift:
                slab = slab[slab.positions[:, 2] < (repeats + fraction) * spacing]
            slab = slab.repeat((a, b, 1))
            slab.pbc = _IN_PLANE
            if cutoffs:
                left, right = neighbor_list('ij', slab, cutoffs)
                actual = _neighbor_signatures(slab, left, right)
                if any(actual[i] != expected[j] for i, j in enumerate(slab.arrays[_BULK_INDEX])):
                    rejected.add('the slab loses protected neighbors')
                    continue
            del slab.arrays[_BULK_INDEX]
            symmetric = slab_has_equivalent_faces(slab, tolerance) if symmetry_mode != 'off' else None
            if symmetry_mode == 'require' and not symmetric:
                rejected.add("top and bottom faces are inequivalent (slab_symmetry='require')")
                continue
            if independent and occupied < best_thickness - LENGTH_TOLERANCE:
                slabs.clear()
                best_thickness = occupied
            upper_cut = shift + repeats + fraction if independent else None
            slabs.append((miller, shift, slab, symmetric, upper_cut))
    return tuple(slabs), tuple(sorted(rejected or {'check protected_bonds'}))


@lru_cache(maxsize=32)
def _slabs(source, families, thickness, bounds, bonds, atom_limit, automatic, symmetry, independent):
    bulk = _bulk_geometry(source).copy()
    bulk.new_array(_BULK_INDEX, np.arange(len(bulk)))
    scaled = bulk.get_scaled_positions()
    bulk.set_scaled_positions(scaled)
    cutoffs = {(first, second): distance for first, second, distance in bonds}
    first, second, offsets = (neighbor_list('ijS', bulk, cutoffs) if cutoffs else
                              (np.empty(0, int), np.empty(0, int), np.empty((0, 3), int)))
    if cutoffs:
        symbols = bulk.get_chemical_symbols()
        matched = {tuple(sorted((symbols[i], symbols[j]))) for i, j in zip(first, second)}
        if missing := cutoffs.keys() - matched:
            raise ValueError(f'{source[0]}: no neighbors matched protected_bonds {sorted(missing)}')
    expected = _neighbor_signatures(bulk, first, second) if cutoffs else None
    bond_data = scaled, scaled[first], scaled[second] + offsets, cutoffs, expected
    result, skipped = [], []
    for family in families:
        rejected = set()
        for miller in family:
            slabs, reasons = _facet_slabs(bulk, miller, thickness, bounds, atom_limit, bond_data, symmetry, independent)
            if slabs:
                result.append(slabs)
                break
            rejected.update(reasons)
        else:
            detail = '; '.join(sorted(rejected))
            if not automatic:
                raise ValueError(f'{source[0]}: no intact slab for Miller {family[0]}; {detail}')
            skipped.append(f'{family[0]}: {detail}')
    if not result:
        raise ValueError(f'{source[0]}: no facet families survived max_miller. ' + ' | '.join(skipped))
    if skipped:
        warnings.warn(f'{source[0]}: skipped facet families: ' + ' | '.join(skipped), stacklevel=2)
    # Grouped by facet family in both modes, so a facet is drawn first and then one of its terminations: a facet
    # with more terminations is not drawn more often.
    return tuple(result)


def _opposite_facet(miller, shift, slab, symmetric, upper_cut):
    """One cut of :func:`_slabs`, turned over so that its top is the face with the negated index. Its cuts are given
    along that index too, where the slab's old top is its bottom."""
    slab = slab.copy()
    _flip_slab(slab)
    lower = -(shift if upper_cut is None else upper_cut) % 1
    return (tuple(-index for index in miller), lower, slab, symmetric,
            None if upper_cut is None else lower + upper_cut - shift)


def _flip_slab(slab):
    """Expose the other face using a proper rotation and a right-handed cell."""
    slab.positions[:, 1:] *= -1
    cell = np.asarray(slab.cell).copy()
    cell[:, 1:] *= -1
    cell[1:] *= -1
    slab.set_cell(cell)


def _unwrap_prepared_slab(slab):
    """Recover a contiguous slab around a clear vacuum gap before locating its faces."""
    heights = slab.positions[:, 2]
    period = slab.cell[2, 2]
    ordered, gaps = periodic_gaps(heights, period)
    index = int(np.argmax(gaps))
    width = gaps[index]
    # Compact, already unwrapped references can have no vacuum. Require a unique gap
    # wider than the largest covalent contact before changing the atom images.
    if (width > 2 * covalent_radii[slab.numbers].max()
            and np.count_nonzero(width - gaps <= LENGTH_TOLERANCE) == 1):
        unwrapped = np.remainder(heights - (ordered[index] + width / 2), period)
        if np.ptp(unwrapped) < np.ptp(heights) - LENGTH_TOLERANCE:
            heights[:] = unwrapped
    # Ignore the old c-boundary during layer detection and rebuild it after placement.
    slab.pbc = _IN_PLANE


def _reachable_from_above(slab):
    """Which atoms can hold an adsorbate atop them: a carbon atom bonded straight above would touch no higher atom.

    The depth band alone also holds second-layer atoms on open facets, such as fcc(100), where an adsorbate straight
    above one sits in a hollow of the first layer. A lower atom with room above it, such as a cation between the
    anions of a rough surface, still counts. Touching means within ``_BOND_SCALE`` times the covalent radii.
    """
    substrate = Atoms(slab.numbers, positions=slab.positions, cell=slab.cell, pbc=_IN_PLANE)
    radii = covalent_radii[slab.numbers] + _TRIAL_RADIUS
    lower, higher, vectors = neighbor_list('ijD', substrate, (1 + _BOND_SCALE) * radii.max())
    above = vectors[:, 2] > LENGTH_TOLERANCE
    lower, higher, vectors = lower[above], higher[above], vectors[above]
    vectors[:, 2] -= radii[lower]
    reachable = np.ones(len(slab), dtype=bool)
    reachable[lower[np.linalg.norm(vectors, axis=1) < _BOND_SCALE * radii[higher]]] = False
    return reachable


class _SurfaceSites:
    """A periodic 2D mesh, with Cartesian heights interpolated from the exposed atoms.

    Bridge and hollow sites join only neighboring atoms, which are bonded or share a bonded atom (within
    ``_BOND_SCALE`` times their covalent radii), so no site spans bare surface between distant eligible atoms.
    A hollow lies amid all the atoms of the empty circle around it: three on fcc(111), four on fcc(100). The mesh
    splits the four into two triangles, whose shared diagonal is no bridge.
    """

    def __init__(self, slab, top, numbers):
        xy_cell = minkowski_reduce(slab.cell, pbc=_IN_PLANE)[0][:2, :2]
        self.cell = xy_cell
        self.inverse = np.linalg.inv(xy_cell)
        # Keep the highest atom if several exposed atoms share a projected position.
        uv = top[:, :2] @ self.inverse
        uv = np.round(uv % 1, decimals=8) % 1
        by_height = np.argsort(-top[:, 2], kind='stable')
        _, unique = np.unique(uv[by_height], axis=0, return_index=True)
        highest = by_height[unique]
        self.ontop = np.column_stack((uv[highest] @ xy_cell, top[highest, 2]))
        offsets = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]) @ xy_cell
        offsets = np.column_stack((offsets, np.zeros(len(offsets))))
        self.points = (self.ontop[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
        self.numbers = np.tile(np.asarray(numbers)[highest], len(offsets))
        try:
            self.mesh = Delaunay(self.points[:, :2])
        except QhullError as exc:
            raise ValueError('Could not triangulate the exposed surface atoms') from exc
        self._slab = slab
        self._neighbors = None

    def _hollows(self):
        """The mesh's triangles merged into the polygons of points on one empty circle, and the diagonals inside
        them. Each polygon is ``(vertices, edges)``, its point indices and its boundary edges as sorted pairs."""
        simplices = self.mesh.simplices
        corners = self.points[simplices, :2]
        sides = corners[:, 1:] - corners[:, :1]
        offsets = np.linalg.solve(2 * sides, (sides ** 2).sum(axis=2)[:, :, None])[:, :, 0]
        centers, radii = corners[:, 0] + offsets, np.linalg.norm(offsets, axis=1)
        first, side = np.nonzero(self.mesh.neighbors >= 0)
        second = self.mesh.neighbors[first, side]
        same = (np.linalg.norm(centers[first] - centers[second], axis=1)
                < _SAME_HOLLOW * np.minimum(radii[first], radii[second]))
        links = csr_matrix((np.ones(same.sum()), (first[same], second[same])), shape=(len(simplices),) * 2)
        count, labels = connected_components(links, directed=False)
        members = [[] for _ in range(count)]
        for triangle, label in zip(simplices.tolist(), labels):
            members[label].append(triangle)
        polygons, diagonals = [], set()
        for triangles in members:
            edges = Counter(tuple(sorted(pair)) for triangle in triangles for pair in combinations(triangle, 2))
            diagonals.update(edge for edge, uses in edges.items() if uses == 2)
            polygons.append((sorted({point for triangle in triangles for point in triangle}),
                             [edge for edge, uses in edges.items() if uses == 1]))
        return polygons, diagonals

    def _within_cell(self, sites):
        uv = np.round(sites[:, :2] @ self.inverse, decimals=8)
        sites = sites[((uv >= 0) & (uv < 1)).all(axis=1)]
        _, indices = np.unique(np.round(sites, decimals=8), axis=0, return_index=True)
        return sites[indices]

    def _neighboring_edges(self):
        """Each mesh edge between neighboring atoms, as sorted point-index pairs."""
        if self._neighbors is None:
            simplices = self.mesh.simplices
            edges = {tuple(sorted((int(a), int(b)))) for triangle in simplices
                     for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[0], triangle[2]))}
            shifts = np.array([(a, b) for a in range(-2, 3) for b in range(-2, 3)]) @ self.cell
            shifts = np.column_stack((shifts, np.zeros(len(shifts))))
            cloud = (self._slab.positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
            cloud_radii = np.tile(covalent_radii[self._slab.numbers], len(shifts))
            tree = cKDTree(cloud)
            radii = covalent_radii[self.numbers]
            reach = _BOND_SCALE * (radii.max() + cloud_radii.max())
            neighbors = set()
            for a, b in edges:
                first, second = self.points[a], self.points[b]
                if np.linalg.norm(first - second) <= _BOND_SCALE * (radii[a] + radii[b]):
                    neighbors.add((a, b))
                    continue
                near = np.array(tree.query_ball_point(first, reach), dtype=int)
                to_first = np.linalg.norm(cloud[near] - first, axis=1)
                to_second = np.linalg.norm(cloud[near] - second, axis=1)
                shared = ((to_first > 1e-6) & (to_second > 1e-6)
                          & (to_first <= _BOND_SCALE * (radii[a] + cloud_radii[near]))
                          & (to_second <= _BOND_SCALE * (radii[b] + cloud_radii[near])))
                if shared.any():
                    neighbors.add((a, b))
            self._neighbors = neighbors
        return self._neighbors

    def named(self, site_types):
        sites = {'ontop': self.ontop}
        if 'bridge' in site_types or 'hollow' in site_types:
            neighbors = self._neighboring_edges()
            polygons, diagonals = self._hollows()
        if 'bridge' in site_types:
            edges = np.array(sorted(neighbors - diagonals), dtype=int).reshape(-1, 2)
            sites['bridge'] = self._within_cell(self.points[edges].mean(axis=1))
        if 'hollow' in site_types:
            centers = [self.points[vertices].mean(axis=0) for vertices, edges in polygons if neighbors.issuperset(edges)]
            sites['hollow'] = self._within_cell(np.array(centers).reshape(-1, 3))
        return [(kind, point) for kind in site_types for point in sites[kind]]

    def random(self, rng):
        # Uniform in the in-plane cell is area-weighted over its projected triangles.
        xy = rng.random(2) @ self.cell
        index = int(self.mesh.find_simplex(xy))
        if index < 0:
            raise ValueError('Surface triangulation does not cover the in-plane cell')
        transform = self.mesh.transform[index]
        weights = transform[:2] @ (xy - transform[2])
        z = np.r_[weights, 1 - weights.sum()] @ self.points[self.mesh.simplices[index], 2]
        return 'random', np.r_[xy, z]


def _has_image_clash(atoms, gap=0.0, vdw=None):
    """Whether atoms meet a periodic image. An adsorbate and its lateral image are different molecules, so they also
    keep ``gap`` (``inter_adsorbate_gap_A``) between them, and any ``vdw_clearance``."""
    radii = covalent_radii[atoms.numbers]
    adsorbate = atoms.get_tags() == 2
    if atoms.cell[2, 2] - np.ptp(atoms.positions[:, 2]) >= 2 * radii.max():
        # With sufficient vertical vacuum, only the adsorbate's lateral images need checking.
        if not adsorbate.any():
            return False
        atoms = atoms[adsorbate]
        atoms.pbc = _IN_PLANE
        radii = radii[adsorbate]
        adsorbate = np.ones(len(atoms), dtype=bool)
    reach = 2 * radii.max() + gap if vdw is None else max(2 * radii.max() + gap, 2 * vdw * MAX_VDW_RADIUS)
    i, j, distance, shift = neighbor_list('ijdS', atoms, reach)
    lateral = (shift[:, 2] == 0) & shift.any(axis=1) & adsorbate[i] & adsorbate[j]
    images = (shift[:, 2] != 0) | lateral
    clash = images & (distance < radii[i] + radii[j] + np.where(lateral, gap, 0.0) - 1e-8)
    if vdw is not None and lateral.any():
        numbers = atoms.numbers
        clash[lateral] |= distance[lateral] < pair_clearance(numbers[i[lateral]], numbers[j[lateral]], gap, vdw) - 1e-8
    return bool(np.any(clash))


def _finish_cell(atoms, vacuum, cell_height):
    if cell_height is not None:
        clearance = cell_height - np.ptp(atoms.positions[:, 2])
        if clearance < vacuum - LENGTH_TOLERANCE:
            raise ValueError(f'cell_height_A={cell_height:g} leaves only {clearance:.3f} Å of vacuum; '
                             f'increase it to preserve vacuum_A={vacuum:g}')
        vacuum = clearance
    shift = vacuum / 2 - atoms.positions[:, 2].min()
    atoms.center(vacuum=vacuum / 2, axis=2)
    atoms.pbc = True
    return shift


@dataclass(frozen=True)
class _Material:
    name: str | None
    weight: float
    source: str
    charge_sources: tuple
    slabs: tuple
    automatic: bool
    face: str
    depth: float
    vacuum: float
    cell_height: float | None
    fixed_bottom_layers: int
    fixed_bottom_depth: float
    adsorbates: tuple
    adsorbate_counts: tuple | None
    adsorbate_sampling: AdsorbateSampling | SiteFractionSampling | None
    max_atoms: int | None
    inter_adsorbate_gap: float
    max_placement_attempts: int
    max_arrangement_attempts: int
    vdw: float | None = None


def _prepare_material(config, master_directory, seed, name=None, weight=1.0):
    prepared = 'slab_file' in config
    if prepared and 'bulk_file' in config:
        raise ValueError('specify only one of slab_file and bulk_file')
    source = source_key(config.get('slab_file' if prepared else 'bulk_file'), master_directory)
    structure = read_geometry(source)
    charge = check_neutral(structure.charges, config, 'bulk_charge', source[0])
    automatic = 'max_miller' in config
    if automatic == ('miller_indices' in config):
        raise ValueError('Specify exactly one of max_miller and miller_indices')
    symmetry = config.get('slab_symmetry', 'off')
    if symmetry not in ('off', 'report', 'require'):
        raise ValueError('slab_symmetry must be off, report, or require')
    tolerance = finite_float(config.get('symmetry_tolerance_A', 0.001), 'symmetry_tolerance_A', positive=True)
    if automatic:
        maximum = integer(config['max_miller'], 'max_miller', minimum=1)
        families = _miller_families(source, maximum, tolerance)
    else:
        # A prepared slab isn't cut, so its index is a label, kept as given.
        facets = tuple(dict.fromkeys(_reduced_index(values) if prepared else _facet(values, source, tolerance)
                                     for values in config['miller_indices']))
        if not facets:
            raise ValueError('At least one entry in miller_indices is required')
        families = tuple((facet if prepared else _miller_index(facet),) for facet in facets)

    adsorbates, counts, sampling = prepare_adsorbates(config, master_directory, seed)
    inter_adsorbate_gap = finite_float(config.get('inter_adsorbate_gap_A', 0.1), 'inter_adsorbate_gap_A', minimum=0)
    max_placement_attempts = integer(config.get('max_placement_attempts', DEFAULT_PLACEMENT_ATTEMPTS),
                                     'max_placement_attempts', minimum=1)
    max_arrangement_attempts = integer(config.get('max_arrangement_attempts', DEFAULT_ARRANGEMENT_ATTEMPTS),
                                       'max_arrangement_attempts', minimum=1)
    max_atoms, reserved = None, 0
    if 'max_atoms' in config:
        max_atoms = integer(config['max_atoms'], 'max_atoms', minimum=1)
        reserved = reserved_adsorbate_atoms(adsorbates, counts, sampling)
    face = config.get('face', 'top')
    if face not in ('top', 'bottom', 'both'):
        raise ValueError('face must be top, bottom, or both')
    depth = finite_float(config.get('surface_depth_A', 2), 'surface_depth_A', positive=True)
    vacuum = finite_float(config.get('vacuum_A', 15), 'vacuum_A', positive=True)
    cell_height = (finite_float(config['cell_height_A'], 'cell_height_A', positive=True)
                   if 'cell_height_A' in config else None)
    fixed_bottom_layers = config.get('fixed_bottom_layers', 0)
    if type(fixed_bottom_layers) is not int or fixed_bottom_layers < 0:
        raise ValueError('fixed_bottom_layers must be a nonnegative integer')
    fixed_bottom_depth = finite_float(config.get('fixed_bottom_depth_A', 0), 'fixed_bottom_depth_A', minimum=0)
    if fixed_bottom_layers and fixed_bottom_depth:
        raise ValueError('Set only one of fixed_bottom_layers and fixed_bottom_depth_A to a nonzero value')
    independent = config.get('allow_independent_terminations', False)
    if type(independent) is not bool:
        raise ValueError('allow_independent_terminations must be Boolean')
    thickness = finite_float(config.get('min_slab_thickness_A', 10), 'min_slab_thickness_A', positive=True)
    if prepared:
        if automatic or len(families) != 1 or symmetry != 'off' or independent or config.get('protected_bonds'):
            raise ValueError('slab_file needs one explicit facet and no bulk-cutting options')
        sizes = sorted(_IN_PLANE_KEYS & set(config))
        if sizes:
            raise ValueError(f'slab_file sets the lateral size from its cell; remove {", ".join(sizes)}')
        slab = structure.atoms.copy()
        cell = np.asarray(slab.cell)
        if (not slab.pbc.all() or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0 or cell[2, 2] <= 0
                or not np.allclose(np.r_[cell[:2, 2], cell[2, :2]], 0, atol=1e-6)):
            raise ValueError('slab_file needs a right-handed periodic cell with c along +z')
        _unwrap_prepared_slab(slab)
        if np.ptp(slab.positions[:, 2]) + 1e-6 < thickness:
            raise ValueError(f'{source[0]}: prepared slab is thinner than {thickness} Å')
        if max_atoms is not None and len(slab) + reserved > max_atoms:
            raise ValueError(f'{source[0]}: {len(slab)} prepared slab atoms and {reserved} reserved adsorbate atoms '
                             f'exceed max_atoms={max_atoms}')
        slabs = (((families[0][0], None, slab, None, None),),)
    else:
        slabs = _slabs(source, families, thickness, _in_plane_bounds(config),
                       _bond_cutoffs(config.get('protected_bonds', [])),
                       (max_atoms, reserved), automatic, (symmetry, tolerance), independent)
        if not automatic:  # One group per facet, in order.
            slabs = tuple(group if facet == planes else tuple(_opposite_facet(*cut) for cut in group)
                          for group, facet, (planes,) in zip(slabs, facets, families, strict=True))
    return _Material(name, weight, source[0], charge, slabs, automatic, face, depth, vacuum,
                     cell_height, fixed_bottom_layers, fixed_bottom_depth, adsorbates, counts, sampling,
                     max_atoms, inter_adsorbate_gap, max_placement_attempts, max_arrangement_attempts,
                     vdw=vdw_clearance(config.get('vdw_clearance')))


def _material_pools(config, master_directory, seed):
    if 'materials' not in config:
        return (_prepare_material(config, master_directory, seed),)
    entries = config['materials']
    if 'bulk_file' in config or 'slab_file' in config or not isinstance(entries, list) or not entries:
        raise ValueError('Provide a nonempty materials list or one top-level bulk_file')
    defaults = {key: value for key, value in config.items() if key != 'materials'}
    seen, pools = set(), []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('materials entries must be objects')
        name = entry.get('id')
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError('materials entries require unique nonempty string IDs')
        seen.add(name)
        weight = finite_float(entry.get('weight', 1), f'material {name!r} weight', positive=True)
        settings = defaults.copy()
        if 'slab_file' in entry:
            # A prepared slab takes its size and facet from the file, so shared bulk-cutting settings don't apply to
            # it; its own entry is still checked for them.
            for key in (*_IN_PLANE_KEYS, 'max_miller', 'slab_symmetry', 'allow_independent_terminations',
                        'protected_bonds'):
                settings.pop(key, None)
        for alternatives in (('miller_indices', 'max_miller'), ('fixed_bottom_layers', 'fixed_bottom_depth_A')):
            if any(key in entry for key in alternatives):
                for key in alternatives:
                    settings.pop(key, None)
        settings.update(entry)
        try:
            pools.append(_prepare_material(settings, master_directory, seed, name, weight))
        except (ValueError, OSError, ImportError) as exc:
            raise type(exc)(f'Material {name!r}: {exc}') from exc
    return tuple(pools)


def _fixed_substrate_indices(slab, material, miller):
    """Select frozen atoms from the oriented substrate before adding an adsorbate."""
    if material.fixed_bottom_layers:
        layers, heights = get_layers(slab, (0, 0, 1))
        if material.fixed_bottom_layers >= len(heights):
            raise ValueError(f'{material.source}: fixed_bottom_layers must leave a mobile substrate layer '
                             f'for Miller {miller} ({len(heights)} layers)')
        fixed = layers < material.fixed_bottom_layers
    elif material.fixed_bottom_depth:
        heights = slab.positions[:, 2]
        fixed = heights - heights.min() <= material.fixed_bottom_depth + LENGTH_TOLERANCE
        if (fixed & (heights >= heights.max() - material.depth)).any():
            raise ValueError(f'{material.source}: fixed_bottom_depth_A must leave the exposed atoms within '
                             f'surface_depth_A={material.depth:g} mobile for Miller {miller} '
                             f'({np.ptp(heights):.3f} Å slab)')
    else:
        return []
    return np.flatnonzero(fixed).tolist()


def build_surface(moleculeid, builder_config, master_directory=None):
    """Build one slab or adsorbate geometry deterministically from its ALF ID."""
    if not isinstance(moleculeid, str) or not moleculeid:
        raise ValueError('A nonempty string moleculeid is required')
    from alframework.builders.rng import builder_seed, seeded_rng
    seed = builder_seed(builder_config)
    rng = seeded_rng(seed, moleculeid)
    materials = _material_pools(builder_config, master_directory, seed)
    material = materials[0]
    if len(materials) > 1:
        weights = np.array([item.weight for item in materials])
        weights /= weights.max()
        material = materials[rng.choice(len(materials), p=weights / weights.sum())]
    slabs = material.slabs[rng.integers(len(material.slabs))]
    miller, cut, template, symmetric, upper_cut = slabs[rng.integers(len(slabs))]
    slab = template.copy()
    face = material.face
    if face == 'both':
        face = ('top', 'bottom')[rng.integers(2)]
    if face == 'bottom':
        _flip_slab(slab)
    fixed_indices = _fixed_substrate_indices(slab, material, miller)
    exposed = slab.positions[:, 2] >= slab.positions[:, 2].max() - material.depth
    slab.set_tags(exposed.astype(int))
    source_role = 'slab_file' if cut is None else 'bulk_file'
    metadata = dict(miller_index=list(miller), termination_shift=cut, face=face,
                    bulk_charge=charge_metadata(material.charge_sources))
    metadata[source_role] = material.source
    if upper_cut is not None:
        metadata['upper_termination_shift'] = upper_cut
    if material.name is not None:
        metadata['material_id'] = material.name
    if symmetric is not None:
        metadata['slab_symmetric'] = symmetric
    if material.adsorbate_counts is not None or material.adsorbate_sampling is not None:
        sampling = material.adsorbate_sampling
        shared_sites = None
        if isinstance(sampling, SiteFractionSampling):
            shared_sites = _placement_sites(slab, exposed, material.adsorbates[0], metadata, allow_empty=True)
            composition, metadata['site_coverage'] = draw_site_composition(
                material.adsorbates, sampling, len(shared_sites[1]), len(slab), material.max_atoms, rng)
        else:
            composition = draw_composition(material.adsorbates, material.adsorbate_counts, sampling, rng)
        slab, placements = _add_adsorbates(slab, exposed, material, composition, rng, metadata, shared_sites)
        area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
        metadata.update(adsorbates=placements, surface_area_A2=area,
                        coverage_molecules_per_nm2=100 * len(placements) / area)
        metadata['vdw_clearance'] = material.vdw or 0.0
    elif material.adsorbates:
        entry = material.adsorbates[rng.integers(len(material.adsorbates))]
        slab, placement = _add_adsorbate(slab, exposed, entry, material, rng, metadata)
        metadata.update(placement)
        metadata['vdw_clearance'] = material.vdw or 0.0
    else:
        _finish_cell(slab, material.vacuum, material.cell_height)
        if _has_image_clash(slab):
            raise ValueError(f'{material.source}: increase vacuum_A for Miller {miller} to avoid periodic overlap')
    molecule = MoleculesObject(slab, moleculeid)
    molecule.update_metadata({'surface_builder': metadata, 'vacuum_axes': ['c']})
    if fixed_indices:
        slab.set_constraint(FixAtoms(indices=fixed_indices))
        molecule.update_metadata({'fixed_substrate_indices': fixed_indices})
    return molecule


def _placement_sites(slab, exposed, entry, surface_metadata, *, allow_empty=False):
    eligible = eligible_surface_atoms(slab, exposed, entry.surface_elements)
    if entry.mode == 'binding_sites':
        in_band = eligible.any()
        eligible = eligible & _reachable_from_above(slab)
        if in_band and not eligible.any() and not allow_empty:
            raise ValueError(f'Higher atoms cover every exposed atom of surface_elements={list(entry.surface_elements)} '
                             f'for {surface_metadata}; add the covering element to surface_elements, choose another '
                             "termination, or use mode 'random'")
    if not eligible.any():
        if allow_empty:
            return None, []
        raise ValueError(f'No exposed atoms match surface_elements for {surface_metadata}')
    mesh = _SurfaceSites(slab, slab.positions[eligible], slab.numbers[eligible])
    named = mesh.named(entry.site_types) if entry.mode == 'binding_sites' else None
    if named == []:
        raise ValueError(f'No {entry.site_types} binding sites found for {surface_metadata}')
    return mesh, named


def _add_adsorbate(slab, exposed, entry, material, rng, surface_metadata):
    mesh, named = _placement_sites(slab, exposed, entry, surface_metadata)
    max_span = float('inf') if material.cell_height is None else (
        material.cell_height - material.vacuum + LENGTH_TOLERANCE)
    if np.ptp(slab.positions[:, 2]) > max_span:
        _finish_cell(slab.copy(), material.vacuum, material.cell_height)  # Raises: the slab alone is too tall.
    anchor = None
    for _ in range(material.max_placement_attempts):
        kind, site = mesh.random(rng) if named is None else named[rng.integers(len(named))]
        adsorbate, metadata = sample_adsorbate(slab, entry, kind, site, rng, len(slab), anchor=anchor)
        anchor = metadata['anchor_index']
        if _clashes_with_slab(adsorbate, slab, entry, material, metadata):
            continue
        combined = slab + adsorbate
        if np.ptp(combined.positions[:, 2]) > max_span:
            continue  # Too tall for cell_height_A in this orientation; draw another, as several adsorbates do.
        shift = _finish_cell(combined, material.vacuum, material.cell_height)
        if not _has_image_clash(combined, material.inter_adsorbate_gap, material.vdw):
            metadata['site'][2] += float(shift)
            return combined, metadata
    raise ValueError(f'{entry.geometry.source} anchored at atom {anchor} ({entry.geometry.atoms[anchor].symbol}): '
                     f'no placement clears the slab and its periodic images for {surface_metadata}; '
                     'increase the in-plane dimensions, vacuum_A or cell_height_A'
                     + (f', or lower vdw_clearance ({material.vdw:g})' if material.vdw is not None else ''))


def _clashes_with_slab(adsorbate, slab, entry, material, metadata):
    """Whether an adsorbate breaks ``vdw_clearance`` against the slab. The lift already keeps the covalent
    clearance, and the anchor keeps only that one, so with ``vdw_clearance`` 0 nothing is checked."""
    return material.vdw is not None and adsorbates_clash(adsorbate, slab, entry.gap, vdw=material.vdw,
                                                         bonded=(metadata['anchor_index'],))


def _has_lateral_self_clash(adsorbate, cell, gap=0.0, vdw=None):
    """Whether an adsorbate comes within ``gap`` of the covalent clearance of its own lateral images, or within
    any ``vdw_clearance`` of them."""
    adsorbate.set_cell(cell)
    adsorbate.pbc = _IN_PLANE
    radii = covalent_radii[adsorbate.numbers]
    reach = 2 * radii.max() + gap if vdw is None else max(2 * radii.max() + gap, 2 * vdw * MAX_VDW_RADIUS)
    i, j, distance, shift = neighbor_list('ijdS', adsorbate, reach)
    if vdw is None:
        return bool(np.any(shift.any(axis=1) & (distance < radii[i] + radii[j] + gap - LENGTH_TOLERANCE)))
    clearance = pair_clearance(adsorbate.numbers[i], adsorbate.numbers[j], gap, vdw)
    return bool(np.any(shift.any(axis=1) & (distance < clearance - LENGTH_TOLERANCE)))


def _unused_named_sites(named, occupied, cell):
    if not occupied:
        return named
    vectors = np.array([site for _, site in named])[:, None, :] - occupied
    vectors[:, :, 2] = 0
    distances = find_mic(vectors.reshape(-1, 3), cell, pbc=_IN_PLANE)[1].reshape(vectors.shape[:2])
    return [point for point, available in zip(named, (distances > LENGTH_TOLERANCE).all(axis=1)) if available]


def _try_adsorbate_arrangement(slab, material, order, sites, max_span, rng, failures):
    combined = slab.copy()
    placements, occupied = [], []
    if np.ptp(slab.positions[:, 2]) > max_span:
        return None
    for index in order:
        entry = material.adsorbates[index]
        mesh, named = sites[index]
        if named is not None:
            named = _unused_named_sites(named, occupied, slab.cell)
            if not named:
                return None
        placed = combined[len(slab):]
        start = len(combined)
        low, high = combined.positions[:, 2].min(), combined.positions[:, 2].max()
        anchor = None
        for _ in range(material.max_placement_attempts):
            kind, site = mesh.random(rng) if named is None else named[rng.integers(len(named))]
            adsorbate, metadata = sample_adsorbate(slab, entry, kind, site, rng, start, anchor=anchor)
            anchor = metadata['anchor_index']
            z = adsorbate.positions[:, 2]
            if (max(high, z.max()) - min(low, z.min()) > max_span
                    or _clashes_with_slab(adsorbate, slab, entry, material, metadata)
                    or adsorbates_clash(adsorbate, placed, material.inter_adsorbate_gap, vdw=material.vdw)
                    or _has_lateral_self_clash(adsorbate, slab.cell, material.inter_adsorbate_gap, material.vdw)):
                continue
            if named is not None:
                occupied.append(site)
            combined += adsorbate
            metadata['atom_indices'] = list(range(start, len(combined)))
            placements.append(metadata)
            break
        else:
            failures[index, anchor] += 1
            return None
    return combined, placements


def _add_adsorbates(slab, exposed, material, composition, rng, surface_metadata, shared_sites=None):
    counts = Counter(composition)
    requested = ', '.join(f'{count} × {material.adsorbates[index].geometry.source}'
                          for index, count in sorted(counts.items())) or 'clean slab'
    context = (f'{material.name or material.source}, Miller {tuple(surface_metadata["miller_index"])} '
               f'({requested})')
    sites = {index: shared_sites if shared_sites is not None else
             _placement_sites(slab, exposed, material.adsorbates[index], context) for index in counts}
    max_span = float('inf') if material.cell_height is None else (
        material.cell_height - material.vacuum + LENGTH_TOLERANCE)
    failures = Counter()
    for _ in range(material.max_arrangement_attempts):
        arrangement = _try_adsorbate_arrangement(slab, material, rng.permutation(composition), sites, max_span, rng,
                                                 failures)
        if arrangement is None:
            continue
        combined, placements = arrangement
        shift = _finish_cell(combined, material.vacuum, material.cell_height)
        if not _has_image_clash(combined, material.inter_adsorbate_gap, material.vdw):
            for placement in placements:
                placement['site'][2] += float(shift)
            return combined, placements
    detail = f' ({len(composition)} ligands on {len(shared_sites[1])} eligible sites)' if shared_sites is not None else ''
    raise ValueError(f'{context}: could not fit the requested adsorbates{detail} with the required clearance and vacuum; '
                     'increase the in-plane dimensions or cell height, reduce coverage, or narrow the tilts with '
                     'max_tilt_deg'
                     + (f', or lower vdw_clearance ({material.vdw:g})' if material.vdw is not None else '')
                     + failing_anchor(material.adsorbates, failures))


def validate_surface_config(config, master_config=None):
    """Check ``surface_builder_task``'s settings at startup, so a slab that can't be built fails before the run."""
    from alframework.builders.rng import builder_seed
    _material_pools(config, (master_config or {}).get('master_directory'), builder_seed(config))


@alf_task('builder', validate_config=validate_surface_config)
def surface_builder_task(moleculeid, builder_config, master_directory=None):
    """Return one unlabeled slab candidate using ALF's standard builder interface."""
    return build_surface(moleculeid, builder_config, master_directory)
