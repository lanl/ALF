"""Build isolated quantum dots from screened spherical cuts or prepared geometries.

A config describes one dot, or a weighted pool of them under ``materials``. Each builder ID draws a material, a
radius from ``radius_A``, its vacancies and its ligands, each from its own random stream. Turning the ligands off
with ``decorate: false`` therefore keeps the same dot and the same vacancies.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import gcd

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from alframework.builders.ligand_placement import (
    DEFAULT_ARRANGEMENT_ATTEMPTS, DEFAULT_PLACEMENT_ATTEMPTS, AdsorbateSampling, SiteFractionSampling,
    adsorbates_clash, check_neutral, checked_length, draw_composition, draw_site_composition, eligible_surface_atoms,
    positive_integer, prepare_adsorbates, read_geometry, reserved_adsorbate_atoms, sample_adsorbate, source_key,
)
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


_CATIONS = {'Zn', 'Cd', 'Hg'}
_ANIONS = {'O', 'S', 'Se', 'Te'}
_RADIUS_TOLERANCE = 1e-8
# Quantum dot ligands bind atop one exposed atom unless an entry asks for other sites.
_LIGAND_DEFAULTS = {'mode': 'binding_sites', 'site_types': ['ontop']}
# A hull facet of the projected sites tilted further than this from its own atoms spans an empty region.
_MAX_FACET_TILT_COS = 0.5
_VACANCY_KEYS = {'element', 'region', 'count', 'min_count', 'max_count'}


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
    if (len(symbols) != 2 or not symbols & _CATIONS or not symbols & _ANIONS
            or not bulk.pbc.all() or not np.isfinite(bulk.cell.array).all() or bulk.cell.volume <= 0):
        raise ValueError('bulk_file must describe an ordered periodic binary II–VI cell')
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


def _vacancy_requests(entries):
    """Each vacancy entry's element, region and inclusive count range."""
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError('vacancies must be a list of objects')
    requests = []
    for entry in entries:
        element, region = entry.get('element'), entry.get('region')
        if (not isinstance(element, str) or element not in atomic_numbers or element == 'X'
                or region not in ('surface', 'interior')):
            raise ValueError('Each vacancy entry needs an element and region surface or interior')
        if unknown := sorted(set(entry) - _VACANCY_KEYS):
            raise ValueError(f'Unknown vacancy settings: {", ".join(unknown)}')
        if 'count' in entry:
            if 'min_count' in entry or 'max_count' in entry:
                raise ValueError('Set either count or min_count and max_count on a vacancy entry')
            count = positive_integer(entry['count'], 'vacancy count')
            requests.append((element, region, count, count))
            continue
        maximum = positive_integer(entry.get('max_count'), 'vacancy max_count')
        minimum = entry.get('min_count', 0)
        if type(minimum) is not int or not 0 <= minimum <= maximum:
            raise ValueError('vacancy min_count must be an integer from zero through max_count')
        requests.append((element, region, minimum, maximum))
    return tuple(requests)


def _vacancies(parent, exposed, pairs, coordination, requests, min_coordination, cutoff, rng):
    """Remove the drawn vacancies one at a time, only where every remaining atom keeps min_coordination."""
    neighbors = [[] for _ in range(len(parent))]
    for left, right in pairs:
        neighbors[left].append(right)
        neighbors[right].append(left)
    coordination = coordination.copy()
    keep = np.ones(len(parent), dtype=bool)
    removed = []
    for element, region, minimum, maximum in requests:
        count = int(rng.integers(minimum, maximum + 1))
        region_mask = exposed == (region == 'surface')
        for placed in range(count):
            eligible = np.flatnonzero(keep & region_mask & (parent.numbers == atomic_numbers[element]))
            valid = [i for i in eligible
                     if all(coordination[j] > min_coordination for j in neighbors[i] if keep[j])]
            if not valid:
                raise ValueError(f'Only {placed} of {count} {region} {element} vacancies leave every remaining atom '
                                 f'with min_coordination={min_coordination} ({len(eligible)} sites remain)')
            site = int(rng.choice(valid))
            keep[site] = False
            for j in neighbors[site]:
                coordination[j] -= 1
            removed.append(dict(parent_site=site, element=element, region=region,
                                parent_position_A=parent.positions[site].tolist()))
    if removed and not _connected(_unlike_pairs(parent.positions[keep], parent.numbers[keep], cutoff),
                                  int(keep.sum())):
        raise ValueError('Requested vacancies disconnect the quantum dot')
    return keep, removed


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
    tries: int
    arrangements: int
    reserved: int
    atom_budget: int | None


def _prepare_dot(config, master_directory, name=None, weight=1.0):
    if ('bulk_file' in config) == ('dot_file' in config):
        raise ValueError('Specify exactly one of bulk_file and dot_file')
    seed, charge = config.get('seed', 0), config.get('charge', 0)
    if type(seed) is not int or type(charge) is not int:
        raise ValueError('Quantum dot seed and charge must be integers')
    mult = positive_integer(config['mult'], 'mult') if 'mult' in config else None
    decorate = config.get('decorate', True)
    if type(decorate) is not bool:
        raise ValueError('decorate must be Boolean')
    min_coordination = positive_integer(config.get('min_coordination', 2), 'min_coordination')
    cutoff = checked_length(config['neighbor_cutoff_A'], 'neighbor_cutoff_A') if 'neighbor_cutoff_A' in config else None
    placements, counts, sampling = prepare_adsorbates(config, master_directory, seed, defaults=_LIGAND_DEFAULTS)
    reserved = reserved_adsorbate_atoms(placements, counts, sampling)
    atom_budget = None
    if 'max_atoms' in config:
        atom_budget = positive_integer(config['max_atoms'], 'max_atoms') - reserved
        if atom_budget < 4:
            raise ValueError(f'max_atoms leaves fewer than four parent atoms after reserving {reserved} ligand atoms')
    source_kind = 'bulk_file' if 'bulk_file' in config else 'dot_file'
    radii, minimum = (), 0.
    if source_kind == 'bulk_file':
        raw = config.get('radius_A')
        values = raw if isinstance(raw, list) else [raw]
        if not values:
            raise ValueError('radius_A must be a positive length or a nonempty list of them')
        radii = tuple(checked_length(value, 'radius_A') for value in values)
        minimum = checked_length(config.get('min_radius_A', 0), 'min_radius_A', allow_zero=True)
        if minimum > min(radii):
            raise ValueError('min_radius_A cannot exceed radius_A')
    elif cutoff is None or 'radius_A' in config or 'min_radius_A' in config:
        raise ValueError('dot_file requires neighbor_cutoff_A and takes its size from the input geometry')
    return _Dot(name, weight, source_kind, source_key(config[source_kind], master_directory), radii, minimum,
                cutoff, min_coordination, checked_length(config.get('surface_depth_A', 1), 'surface_depth_A',
                                                         allow_zero=True),
                checked_length(config.get('vacuum_A', 20), 'vacuum_A'), charge, mult, decorate,
                _vacancy_requests(config.get('vacancies', [])), placements, counts, sampling,
                checked_length(config.get('inter_adsorbate_gap_A', 0.1), 'inter_adsorbate_gap_A', allow_zero=True),
                positive_integer(config.get('max_placement_attempts', DEFAULT_PLACEMENT_ATTEMPTS),
                                 'max_placement_attempts'),
                positive_integer(config.get('max_arrangement_attempts', DEFAULT_ARRANGEMENT_ATTEMPTS),
                                 'max_arrangement_attempts'),
                reserved, atom_budget)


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
                                     checked_length(entry.get('weight', 1), f'material {name!r} weight')))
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

    for _ in range(dot.arrangements):
        combined, records, used = core.copy(), [], set()
        for index in rng.permutation(composition):
            placement = dot.placements[index]
            mesh, named = sites[index]
            available = None if named is None else [site for site in named if site[:2] not in used]
            if available == []:
                break
            existing = combined[len(core):]
            for _ in range(dot.tries):
                kind, members, point, normal = (mesh.random(rng) if available is None
                                                else available[rng.integers(len(available))])
                start = len(combined)
                ligand, record = sample_adsorbate(core, placement, kind, point, rng, start, normal)
                if (adsorbates_clash(ligand, core, placement.gap, pbc=False)
                        or adsorbates_clash(ligand, existing, dot.gap, pbc=False)):
                    continue
                combined += ligand
                record.update(atom_indices=list(range(start, len(combined))), site_atom_indices=list(members),
                              outward_normal=normal.tolist())
                records.append(record)
                if available is not None:
                    used.add((kind, members))
                break
            else:
                break
        if len(records) == len(composition):
            return combined, records
    counts = Counter(dot.placements[index].geometry.source for index in composition)
    detail = f' ({len(composition)} ligands on {eligible_sites} eligible sites)' if eligible_sites is not None else ''
    raise ValueError(f'Could not place the requested quantum dot ligands {dict(counts)}{detail}; '
                     'lower coverage or increase the dot size')


def _check_multiplicity(atoms, charge, mult):
    electrons = int(atoms.numbers.sum()) - charge
    if mult is not None and (electrons < mult - 1 or (electrons - (mult - 1)) % 2):
        raise ValueError(f'mult {mult} is impossible for {electrons} electrons; quantum dot charge {charge}')


def _rng(seed, moleculeid, operation):
    key = sha256(f'{seed}|{moleculeid}|{operation}'.encode()).digest()[:16]
    return np.random.default_rng(int.from_bytes(key, 'big'))


def _draw(options, rng, weights=None):
    if len(options) == 1:
        return options[0]
    if weights is not None:
        weights = np.asarray(weights, dtype=float) / sum(weights)
    return options[int(rng.choice(len(options), p=weights))]


def build_quantum_dot(moleculeid, builder_config, master_directory=None):
    """Return one isolated quantum dot, with optional vacancies and ligands."""
    if not isinstance(moleculeid, str) or not moleculeid:
        raise ValueError('Quantum dot requires a nonempty moleculeid')
    seed = builder_config.get('seed', 0)
    if type(seed) is not int:
        raise ValueError('Quantum dot seed and charge must be integers')
    pool = _dot_pool(builder_config, master_directory)
    # Cut every parent now, so an impossible material or radius stops the run at its first build.
    for candidate in pool:
        for radius in candidate.radii or (None,):
            try:
                _parent(candidate, radius)
            except ValueError as exc:
                raise ValueError(f'material {candidate.name!r}: {exc}' if candidate.name else str(exc)) from exc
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
    _check_multiplicity(atoms, dot.charge, dot.mult)
    shift = dot.vacuum / 2 - atoms.positions.min(axis=0)
    atoms.set_cell(np.ptp(atoms.positions, axis=0) + dot.vacuum)
    atoms.translate(shift)
    for record in records:
        record['site'] = (np.asarray(record['site']) + shift).tolist()
    report['adsorbates'] = records
    molecule = MoleculesObject(atoms, moleculeid)
    molecule.update_metadata(dict(quantum_dot_builder=report, charge=dot.charge, vacuum_axes=['a', 'b', 'c']))
    if dot.mult is not None:
        molecule.update_metadata({'mult': dot.mult})
    return molecule


@alf_task('builder')
def quantum_dot_builder_task(moleculeid, builder_config, master_directory=None):
    """Build an isolated quantum dot through ALF's standard builder interface."""
    return build_quantum_dot(moleculeid, builder_config, master_directory)
