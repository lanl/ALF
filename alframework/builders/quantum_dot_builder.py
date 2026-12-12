"""Build isolated quantum dots from screened spherical cuts or prepared geometries.

A config describes one dot, or a weighted pool of them under ``materials``. Each builder ID draws a material, a
radius from ``radius_A``, its vacancies and its ligands, each from its own random stream. Turning the ligands off
with ``decorate: false`` therefore keeps the same dot and the same vacancies.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import gcd

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from alframework.tools.config import finite_float, integer
from alframework.builders.ligand_placement import (
    DEFAULT_ARRANGEMENT_ATTEMPTS, DEFAULT_PLACEMENT_ATTEMPTS, LIGAND_DEFAULTS, AdsorbateSampling,
    SiteFractionSampling, check_neutral, draw_composition, draw_site_composition,
    eligible_surface_atoms, failing_anchor, place_ligands, prepare_adsorbates, read_geometry,
    reserved_adsorbate_atoms, source_key, vdw_clearance,
)
from alframework.builders.point_defects import check_multiplicity, defect_requests, draw_vacancies, electronic_state
from alframework.builders.rng import builder_seed, seeded_rng
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


_RADIUS_TOLERANCE = 1e-8
# A hull facet of the projected sites tilted further than this from its own atoms spans an empty region.
_MAX_FACET_TILT_COS = 0.5
_REGIONS = ('surface', 'interior')


def _unlike_pairs(positions, numbers, cutoff):
    pairs = cKDTree(positions).query_pairs(cutoff, output_type='ndarray')
    return pairs[numbers[pairs[:, 0]] != numbers[pairs[:, 1]]]


def _connected(pairs, size):
    graph = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(size, size))
    return connected_components(graph, directed=False, return_labels=False) == 1


def _neighbor_cutoff(bulk):
    search_radius = max(bulk.cell.lengths())
    left, right, distance = neighbor_list('ijd', bulk, search_radius)
    unlike = bulk.numbers[left] != bulk.numbers[right]
    if not unlike.any() or distance[unlike].min() <= _RADIUS_TOLERANCE:
        raise ValueError('Bulk must have distinct unlike-element neighbors')
    return float(1.2 * distance[unlike].min())


@lru_cache(maxsize=16)
def _spherical_parent(source, radius, minimum, cutoff, min_coordination, atom_budget):
    geometry = read_geometry(source)
    check_neutral(geometry.charges, {}, 'charge', source[0])
    bulk = geometry.atoms
    symbols = set(bulk.get_chemical_symbols())
    if (len(symbols) != 2 or not bulk.pbc.all() or not np.isfinite(bulk.cell.array).all() or bulk.cell.volume <= 0):
        raise ValueError('bulk_file must describe an ordered periodic binary compound')
    cutoff = _neighbor_cutoff(bulk) if cutoff is None else cutoff
    first = bulk.numbers[0]
    first_count = int(np.count_nonzero(bulk.numbers == first))
    second_count = len(bulk) - first_count
    divisor = gcd(first_count, second_count)
    required_counts = (first_count // divisor, second_count // divisor)

    # Reciprocal lengths bound how far a point within the sphere can lie in fractional space.
    reach = np.ceil(radius * np.linalg.norm(bulk.cell.reciprocal(), axis=1)).astype(int)
    translations = np.array(list(product(*(range(-n, n + 1) for n in reach))))
    positions = (translations[:, None, :] + bulk.get_scaled_positions(wrap=True)).reshape(-1, 3) @ bulk.cell
    numbers = np.tile(bulk.numbers, len(translations))
    cloud = cKDTree(positions)

    rejected = Counter()
    best = None
    for grid_center in product(range(16), repeat=3):
        center = np.asarray(grid_center) / 16
        origin = center @ bulk.cell
        inside = np.array(sorted(cloud.query_ball_point(origin, radius + _RADIUS_TOLERANCE)), dtype=int)
        distance = np.linalg.norm(positions[inside] - origin, axis=1)
        order = np.argsort(distance, kind='stable')
        inside, distance = inside[order], distance[order]
        if not len(inside):
            continue
        shell_ends = np.flatnonzero(np.r_[np.diff(distance) > _RADIUS_TOLERANCE, True])
        n_first = np.cumsum(numbers[inside] == first)
        for end in shell_ends[::-1]:
            size = end + 1
            if distance[end] < minimum - _RADIUS_TOLERANCE or size < 4:
                break
            if best is not None and round(distance[end], 8) < best[0][0]:
                break
            if atom_budget is not None and size > atom_budget:
                rejected['atom budget'] += 1
                continue
            if n_first[end] * required_counts[1] != (size - n_first[end]) * required_counts[0]:
                rejected['stoichiometry'] += 1
                continue
            selected = inside[:size]
            xyz, species = positions[selected] - origin, numbers[selected]
            pairs = _unlike_pairs(xyz, species, cutoff)
            coordination = np.bincount(pairs.ravel(), minlength=size)
            if (coordination < min_coordination).any():
                rejected['minimum coordination'] += 1
                continue
            if not _connected(pairs, size) or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) != 3:
                rejected['connectivity or three-dimensionality'] += 1
                continue
            extents = np.ptp(xyz, axis=0)
            rank = (round(distance[end], 8), float(extents.min() / extents.max()))
            if best is None or rank > best[0]:
                best = (rank, Atoms(numbers=species, positions=xyz), center.tolist(), float(distance[end]))
            break
    if best is None:
        details = ', '.join(f'{reason} ({count})' for reason, count in rejected.most_common())
        raise ValueError(f'{source[0]}: no spherical cut in [{minimum:g}, {radius:g}] Å meets the parent '
                         f'constraints ({details or "no complete eligible radial shells"})')
    _, parent, center, realized = best
    return parent, cutoff, center, realized


def _site_geometry(atoms, depth):
    try:
        planes = ConvexHull(atoms.positions).equations
    except QhullError as exc:
        raise ValueError('Quantum dot must be three-dimensional') from exc
    signed = atoms.positions @ planes[:, :3].T + planes[:, 3]
    outer = signed.max(axis=1)
    normal = np.isclose(signed, outer[:, None], rtol=0, atol=1e-7) @ planes[:, :3]
    lengths = np.linalg.norm(normal, axis=1)
    normals = normal / np.where(lengths > 1e-12, lengths, 1)[:, None]
    return outer >= -depth - _RADIUS_TOLERANCE, normals


def _validate_parent(parent, cutoff, min_coordination):
    radii = covalent_radii[parent.numbers]
    near = cKDTree(parent.positions).query_pairs(1.3 * radii.max(), output_type='ndarray')
    left, right = near.T
    distances = np.linalg.norm(parent.positions[left] - parent.positions[right], axis=1)
    if (distances < 0.65 * (radii[left] + radii[right])).any():
        raise ValueError('Quantum dot parent contains overlapping atoms')
    pairs = _unlike_pairs(parent.positions, parent.numbers, cutoff)
    coordination = np.bincount(pairs.ravel(), minlength=len(parent))
    if not _connected(pairs, len(parent)):
        raise ValueError('Quantum dot parent is disconnected; supply contiguous coordinates and check neighbor_cutoff_A')
    if (coordination < min_coordination).any():
        raise ValueError(f'Quantum dot parent contains atoms below min_coordination={min_coordination}')
    return pairs, coordination


def _vacancies(parent, exposed, pairs, coordination, requests, min_coordination, cutoff, rng):
    """The atoms to keep after the drawn vacancies, and a record of each removed atom."""
    neighbors = [[] for _ in range(len(parent))]
    for left, right in pairs:
        neighbors[left].append(right)
        neighbors[right].append(left)

    def connected(keep):
        return _connected(_unlike_pairs(parent.positions[keep], parent.numbers[keep], cutoff), int(keep.sum()))

    keep, removed = draw_vacancies(parent.numbers, neighbors, coordination, requests, rng,
                                   min_coordination=min_coordination, connected=connected,
                                   regions={'surface': exposed, 'interior': ~exposed}, label='quantum dot')
    return keep, [dict(parent_site=site, element=request.element, region=request.region,
                       parent_position_A=parent.positions[site].tolist()) for site, request in removed]


def _unit(vector, fallback):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else fallback


class _DotSites:
    """Binding sites over one entry's eligible exposed atoms: the atoms, their edges and their triangles.

    The eligible atoms are triangulated as seen from the dot's center (the convex hull of their directions), the
    curved counterpart of the surface builder's periodic Delaunay mesh. Edges and triangles join only neighboring
    atoms, which are bonded or share a bonded atom, so no site spans bare surface. A site's normal averages its
    atoms' outward normals.
    """

    def __init__(self, dot, eligible, normals, neighboring):
        self.atoms = np.flatnonzero(eligible)
        self.points = dot.positions[self.atoms]
        self.normals = normals[self.atoms]
        center = dot.positions.mean(axis=0)
        directions = self.points - center
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        # The whole triangulation gives the bridges; facets that face their own atoms give the hollows.
        mesh = facing_mesh = np.empty((0, 3), dtype=int)
        if len(self.atoms) >= 4:
            try:
                hull = ConvexHull(directions)
                facing = (directions[hull.simplices] @ hull.equations[:, :3, None])[..., 0]
                mesh = hull.simplices
                facing_mesh = mesh[(facing >= _MAX_FACET_TILT_COS).all(axis=1)]
            except QhullError:
                pass
        elif len(self.atoms) == 3:
            mesh = facing_mesh = np.array([[0, 1, 2]])
        elif len(self.atoms) == 2:
            mesh = np.array([[0, 1, 1]])
        near = neighboring[np.ix_(self.atoms, self.atoms)]
        edges = {tuple(sorted((int(a), int(b)))) for triangle in mesh for a, b in
                 ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[0], triangle[2])) if a != b}
        self.edges = sorted(edge for edge in edges if near[edge])
        self.triangles = facing_mesh[[near[a, b] and near[b, c] and near[a, c] for a, b, c in facing_mesh]]

    def _site(self, kind, members):
        members = list(members)
        return (kind, tuple(int(self.atoms[m]) for m in members), self.points[members].mean(axis=0),
                _unit(self.normals[members].sum(axis=0), self.normals[members[0]]))

    def named(self, site_types):
        groups = {'ontop': [(m,) for m in range(len(self.atoms))], 'bridge': self.edges,
                  'hollow': [tuple(triangle) for triangle in self.triangles]}
        return [self._site(kind, members) for kind in site_types for members in groups[kind]]

    def random(self, rng):
        """A point drawn uniformly by area over the triangulated sites, with its interpolated normal."""
        if not len(self.triangles):
            raise ValueError('Random ligand placement needs at least three exposed atoms matching surface_elements')
        corners = self.points[self.triangles]
        areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        index = int(rng.choice(len(areas), p=areas / areas.sum()))
        first, second = rng.random(2)
        if first + second > 1:
            first, second = 1 - first, 1 - second
        weights = np.array([1 - first - second, first, second])
        members = self.triangles[index]
        normal = _unit(weights @ self.normals[members], self.normals[members[0]])
        return ('random', tuple(int(self.atoms[m]) for m in members), weights @ self.points[members], normal)


@dataclass(frozen=True)
class _Dot:
    name: str | None
    weight: float
    source_kind: str
    source: tuple
    radii: tuple
    minimum: float
    cutoff: float | None
    min_coordination: int
    depth: float
    vacuum: float
    charge: int
    mult: int | None
    decorate: bool
    vacancies: tuple
    placements: tuple
    counts: tuple | None
    sampling: AdsorbateSampling | SiteFractionSampling | None
    gap: float
    vdw: float | None
    tries: int
    arrangements: int
    reserved: int
    atom_budget: int | None


def _prepare_dot(config, master_directory, name=None, weight=1.0):
    if ('bulk_file' in config) == ('dot_file' in config):
        raise ValueError('Specify exactly one of bulk_file and dot_file')
    seed = builder_seed(config)
    charge, mult = electronic_state(config)
    decorate = config.get('decorate', True)
    if type(decorate) is not bool:
        raise ValueError('decorate must be Boolean')
    min_coordination = integer(config.get('min_coordination', 2), 'min_coordination', minimum=1)
    cutoff = (finite_float(config['neighbor_cutoff_A'], 'neighbor_cutoff_A', positive=True)
              if 'neighbor_cutoff_A' in config else None)
    placements, counts, sampling = prepare_adsorbates(config, master_directory, seed, defaults=LIGAND_DEFAULTS)
    reserved = reserved_adsorbate_atoms(placements, counts, sampling)
    atom_budget = None
    if 'max_atoms' in config:
        atom_budget = integer(config['max_atoms'], 'max_atoms', minimum=1) - reserved
        if atom_budget < 4:
            raise ValueError(f'max_atoms leaves fewer than four parent atoms after reserving {reserved} ligand atoms')
    source_kind = 'bulk_file' if 'bulk_file' in config else 'dot_file'
    radii, minimum = (), 0.
    if source_kind == 'bulk_file':
        raw = config.get('radius_A')
        values = raw if isinstance(raw, list) else [raw]
        if not values:
            raise ValueError('radius_A must be a positive length or a nonempty list of them')
        radii = tuple(finite_float(value, 'radius_A', positive=True) for value in values)
        minimum = finite_float(config.get('min_radius_A', 0), 'min_radius_A', minimum=0)
        if minimum > min(radii):
            raise ValueError('min_radius_A cannot exceed radius_A')
    elif cutoff is None or 'radius_A' in config or 'min_radius_A' in config:
        raise ValueError('dot_file requires neighbor_cutoff_A and takes its size from the input geometry')
    return _Dot(
        name=name, weight=weight, source_kind=source_kind,
        source=source_key(config[source_kind], master_directory), radii=radii, minimum=minimum, cutoff=cutoff,
        min_coordination=min_coordination,
        depth=finite_float(config.get('surface_depth_A', 1), 'surface_depth_A', minimum=0),
        vacuum=finite_float(config.get('vacuum_A', 20), 'vacuum_A', positive=True), charge=charge, mult=mult,
        decorate=decorate,
        vacancies=defect_requests(config.get('vacancies', []), 'vacancy', regions=_REGIONS),
        placements=placements, counts=counts, sampling=sampling,
        gap=finite_float(config.get('inter_adsorbate_gap_A', 0.1), 'inter_adsorbate_gap_A', minimum=0),
        vdw=vdw_clearance(config.get('vdw_clearance')),
        tries=integer(config.get('max_placement_attempts', DEFAULT_PLACEMENT_ATTEMPTS), 'max_placement_attempts',
                      minimum=1),
        arrangements=integer(config.get('max_arrangement_attempts', DEFAULT_ARRANGEMENT_ATTEMPTS),
                             'max_arrangement_attempts', minimum=1),
        reserved=reserved, atom_budget=atom_budget)


def _dot_pool(config, master_directory):
    """The prepared dots: the config itself, or each ``materials`` entry over the shared settings."""
    entries = config.get('materials')
    if entries is None:
        return [_prepare_dot(config, master_directory)]
    if not isinstance(entries, list) or not entries or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError('materials must be a nonempty list of objects')
    shared = {key: value for key, value in config.items() if key != 'materials'}
    pool, seen = [], set()
    for entry in entries:
        name = entry.get('id')
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('Each quantum dot material needs a unique nonempty string id')
        seen.add(name)
        settings = shared.copy()
        # A material's own source replaces the shared one, and a prepared dot takes no cut radius.
        if 'bulk_file' in entry or 'dot_file' in entry:
            for key in ('bulk_file', 'dot_file'):
                settings.pop(key, None)
        if 'dot_file' in entry:
            for key in ('radius_A', 'min_radius_A'):
                settings.pop(key, None)
        settings.update({key: value for key, value in entry.items() if key not in ('id', 'weight')})
        try:
            pool.append(_prepare_dot(settings, master_directory, name,
                                     finite_float(entry.get('weight', 1), f'material {name!r} weight', positive=True)))
        except ValueError as exc:
            raise ValueError(f'material {name!r}: {exc}') from exc
    return pool


def _parent(dot, radius):
    if dot.source_kind == 'bulk_file':
        parent, cutoff, center, realized = _spherical_parent(dot.source, radius, dot.minimum, dot.cutoff,
                                                            dot.min_coordination, dot.atom_budget)
        return parent.copy(), cutoff, dict(radius_A=radius, cut_center_fractional=center, realized_radius_A=realized)
    geometry = read_geometry(dot.source, preserve_tags=True)
    parent = geometry.atoms.copy()
    parent.pbc = False
    if dot.atom_budget is not None and len(parent) > dot.atom_budget:
        raise ValueError(f'dot_file and {dot.reserved} reserved ligand atoms exceed max_atoms')
    for origin, value in geometry.charges:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isclose(value, dot.charge):
            raise ValueError(f'dot_file {origin} conflicts with the requested charge {dot.charge}')
    return parent, dot.cutoff, {}


def _decorate(core, normals, cutoff, dot, composition, rng, *, eligible_sites=None):
    if not composition:
        return core, []
    exterior = core.get_tags() == 1
    bonded = np.zeros((len(core), len(core)), dtype=bool)
    left, right = _unlike_pairs(core.positions, core.numbers, cutoff).T
    bonded[left, right] = bonded[right, left] = True
    neighboring = bonded | (bonded.astype(int) @ bonded.astype(int) > 0)
    sites = {}
    for index in set(composition):
        placement = dot.placements[index]
        eligible = eligible_surface_atoms(core, exterior, placement.surface_elements)
        if not eligible.any():
            raise ValueError(f'No exposed quantum dot sites match {list(placement.surface_elements)} '
                             f'for {placement.geometry.source}')
        mesh = _DotSites(core, eligible, normals, neighboring)
        named = mesh.named(placement.site_types) if placement.mode == 'binding_sites' else None
        if named == []:
            raise ValueError(f'No {list(placement.site_types)} binding sites found for {placement.geometry.source}')
        sites[index] = mesh, named

    failures = Counter()
    placed = place_ligands(core, dot.placements, sites, composition, rng, gap=dot.gap, tries=dot.tries,
                           arrangements=dot.arrangements, vdw=dot.vdw, failures=failures)
    if placed is not None:
        return placed
    counts = Counter(dot.placements[index].geometry.source for index in composition)
    detail = f' ({len(composition)} ligands on {eligible_sites} eligible sites)' if eligible_sites is not None else ''
    raise ValueError(f'Could not place the requested quantum dot ligands {dict(counts)}{detail}; '
                     'lower coverage, narrow the tilts with max_tilt_deg, or increase the dot size'
                     + (f', or lower vdw_clearance ({dot.vdw:g})' if dot.vdw is not None else '')
                     + failing_anchor(dot.placements, failures))


def _rng(seed, moleculeid, operation):
    """The random stream of one operation (material, radius, vacancies or ligands) for one builder ID."""
    return seeded_rng(seed, f'{moleculeid}|{operation}')


def _draw(options, rng, weights=None):
    if len(options) == 1:
        return options[0]
    if weights is not None:
        weights = np.asarray(weights, dtype=float) / sum(weights)
    return options[int(rng.choice(len(options), p=weights))]


def _checked_pool(config, master_directory):
    """The prepared dots, with every parent cut, so an impossible material or radius fails before any draw."""
    pool = _dot_pool(config, master_directory)
    for candidate in pool:
        for radius in candidate.radii or (None,):
            try:
                _parent(candidate, radius)
            except ValueError as exc:
                raise ValueError(f'material {candidate.name!r}: {exc}' if candidate.name else str(exc)) from exc
    return pool


def build_quantum_dot(moleculeid, builder_config, master_directory=None):
    """Return one isolated quantum dot, with optional vacancies and ligands."""
    if not isinstance(moleculeid, str) or not moleculeid:
        raise ValueError('Quantum dot requires a nonempty moleculeid')
    seed = builder_seed(builder_config)
    pool = _checked_pool(builder_config, master_directory)
    dot = _draw(pool, _rng(seed, moleculeid, 'material'), [candidate.weight for candidate in pool])
    radius = _draw(dot.radii, _rng(seed, moleculeid, 'radius')) if dot.radii else None
    parent, cutoff, report = _parent(dot, radius)
    report = {dot.source_kind: dot.source[0], **report}
    if dot.name is not None:
        report['material_id'] = dot.name

    pairs, coordination = _validate_parent(parent, cutoff, dot.min_coordination)
    exposed, normals = _site_geometry(parent, dot.depth)
    if parent.has('tags'):
        report['parent_source_tags'] = parent.get_tags().tolist()
    parent.set_tags(exposed.astype(int))
    keep, removed = _vacancies(parent, exposed, pairs, coordination, dot.vacancies, dot.min_coordination, cutoff,
                               _rng(seed, moleculeid, 'vacancies'))
    core = parent[keep]
    report.update(parent_formula=parent.get_chemical_formula(), parent_atoms=len(parent),
                  parent_dimensions_A=np.ptp(parent.positions, axis=0).tolist(),
                  parent_coordination=dict(sorted(Counter(map(int, coordination)).items())),
                  dot_formula=core.get_chemical_formula(), parent_site_indices=np.flatnonzero(keep).tolist(),
                  vacancies=removed, neighbor_cutoff_A=cutoff)

    rng = _rng(seed, moleculeid, 'ligands')
    eligible_sites = None
    if not dot.decorate:
        composition = []
    elif isinstance(dot.sampling, SiteFractionSampling):
        eligible_sites = int(eligible_surface_atoms(core, exposed[keep], dot.placements[0].surface_elements).sum())
        composition, report['site_coverage'] = draw_site_composition(
            dot.placements, dot.sampling, eligible_sites, len(core), dot.atom_budget, rng)
    else:
        composition = draw_composition(dot.placements, dot.counts, dot.sampling, rng)
    atoms, records = _decorate(core, normals[keep], cutoff, dot, composition, rng, eligible_sites=eligible_sites)
    check_multiplicity(atoms, dot.charge, dot.mult)
    shift = dot.vacuum / 2 - atoms.positions.min(axis=0)
    atoms.set_cell(np.ptp(atoms.positions, axis=0) + dot.vacuum)
    atoms.translate(shift)
    for record in records:
        record['site'] = (np.asarray(record['site']) + shift).tolist()
    report['adsorbates'] = records
    if dot.decorate and dot.placements:
        report['vdw_clearance'] = dot.vdw or 0.0
    molecule = MoleculesObject(atoms, moleculeid)
    molecule.update_metadata(dict(quantum_dot_builder=report, charge=dot.charge, vacuum_axes=['a', 'b', 'c']))
    if dot.mult is not None:
        molecule.update_metadata({'mult': dot.mult})
    return molecule


def validate_quantum_dot_config(config, master_config=None):
    """Check ``quantum_dot_builder_task``'s settings at startup, so a dot that can't be built fails before the run."""
    _checked_pool(config, (master_config or {}).get('master_directory'))


@alf_task('builder', validate_config=validate_quantum_dot_config)
def quantum_dot_builder_task(moleculeid, builder_config, master_directory=None):
    """Build an isolated quantum dot through ALF's standard builder interface."""
    return build_quantum_dot(moleculeid, builder_config, master_directory)
