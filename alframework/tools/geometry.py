"""Geometry operations shared by builders, samplers, and training, including crystal symmetry."""

from itertools import chain, product
from math import ceil, floor, sqrt

import numpy as np
from ase.geometry import minkowski_reduce
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

# The closest pair is found first with a neighbor search within this radius (Angstrom), which costs
# O(N) instead of the O(N^2) all-pairs minimum-image matrix. The search returns every periodic image of
# every pair closer than the radius, so if it finds any pair, its closest is the exact minimum-image
# minimum. Only structures with no pair this close (dilute gases) fall back to the full matrix.
SEARCH_RADIUS = 3.0
# Molecules (no periodic direction) up to this many atoms use the all-pairs matrix directly: without a
# cell, a neighbor search costs ~10x more than the matrix at molecular sizes (0.8 vs 7.9 ms at 120 atoms).
ALL_PAIRS_LIMIT = 1000


def periodic_gaps(coordinates, period):
    """Return sorted wrapped coordinates and the gap after each, including the seam."""
    ordered = np.sort(np.remainder(coordinates, period))
    return ordered, np.diff(np.r_[ordered, ordered[0] + period])


def minimum_distance(atoms):
    """Minimum image distance between distinct atoms, or infinity without pairs.

    Only diagonal self-pairs are excluded: coincident distinct atoms, including
    periodic equivalents, have distance zero. An atom's own periodic images
    are outside this interatomic screen.
    """
    if len(atoms) < 2:
        return float('inf')
    if not np.any(atoms.pbc) and len(atoms) <= ALL_PAIRS_LIMIT:
        return _all_pairs_minimum(atoms)
    from ase.neighborlist import neighbor_list
    first, second, distances = neighbor_list('ijd', atoms, SEARCH_RADIUS, self_interaction=False)
    distinct = first != second
    if distinct.any():
        return float(distances[distinct].min())
    return _all_pairs_minimum(atoms)


def _all_pairs_minimum(atoms):
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


# The neighbor searches ALF's batched code can use, by the name a configuration gives (such as a batched
# evaluator's neighbor_backend). Every one finds the same pairs: both directions, and an atom's own periodic images.
NEIGHBOR_BACKENDS = ('auto', 'alchemiops', 'torch_linked_cell', 'torch_n2', 'vesin', 'ase')


def _system_neighbors(points, box, cutoff, backend):
    """(i, j, S) for all pairs within ``cutoff`` of one fully periodic system, with ASE or vesin on the CPU."""
    if backend == 'vesin':
        import vesin
        i, j, shifts = vesin.NeighborList(cutoff=cutoff, full_list=True).compute(
            points=points, box=box, periodic=True, quantities='ijS')
    else:
        from ase.neighborlist import primitive_neighbor_list
        i, j, shifts = primitive_neighbor_list('ijS', [True] * 3, box, points, cutoff, self_interaction=False)
    return np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64), np.asarray(shifts, dtype=np.float64)


def _per_system_search(backend):
    """A search with TorchSim's batched interface that runs ASE or vesin one system at a time on the CPU, for
    fully periodic systems. It returns each system's pairs in turn, in that library's order."""
    def search(positions, cells, pbc, cutoff, system_idx, self_interaction=False):
        import torch
        points, boxes = positions.detach().cpu().double().numpy(), cells.detach().cpu().double().numpy()
        counts = torch.bincount(system_idx, minlength=len(boxes)).tolist()
        firsts, seconds, systems, shifts, offset = [], [], [], [], 0
        for system, count in enumerate(counts):
            i, j, cell_shifts = _system_neighbors(points[offset:offset + count], boxes[system], cutoff, backend)
            firsts.append(i + offset)
            seconds.append(j + offset)
            systems.append(np.full(len(i), system, dtype=np.int64))
            shifts.append(cell_shifts)
            offset += count
        device = positions.device
        mapping = torch.as_tensor(np.stack([np.concatenate(firsts), np.concatenate(seconds)]), device=device)
        return (mapping, torch.as_tensor(np.concatenate(systems), device=device),
                torch.as_tensor(np.concatenate(shifts), device=device))
    return search


def neighbor_search(backend='auto'):
    """A batched neighbor search, by name (:data:`NEIGHBOR_BACKENDS`), with TorchSim's interface.

    ``search(positions, cells, pbc, cutoff, system_idx)`` takes a packed batch, ``positions`` [atoms, 3], ``cells``
    [systems, 3, 3] in ASE's row-vector convention, ``pbc`` [systems, 3] and each atom's system, and returns
    ``(mapping, system_mapping, shifts)``: the pairs [2, pairs], each pair's system, and its periodic shift in
    cell vectors, so a pair's vector is ``positions[second] - positions[first] + shift @ cell``.

    - ``auto``: on the batch's device, ALCHEMI's cell list when installed (NVIDIA), else TorchSim's PyTorch cell
      list, which runs on CUDA, ROCm and CPU. ``None`` without TorchSim, so a caller can fall back.
    - ``alchemiops``, ``torch_linked_cell``, ``torch_n2`` (all pairs within each system): TorchSim's, on the device.
    - ``vesin``, ``ase``: one system at a time on the CPU, for fully periodic systems, without TorchSim.
    """
    if backend not in NEIGHBOR_BACKENDS:
        raise ValueError(f'neighbor_backend must be one of {list(NEIGHBOR_BACKENDS)}; received {backend!r}.')
    if backend == 'vesin':
        try:
            import vesin  # noqa: F401
        except ImportError:
            raise ValueError("neighbor_backend 'vesin' needs vesin; install ALF's vesin extra.") from None
    if backend in ('vesin', 'ase'):
        return _per_system_search(backend)
    try:
        from torch_sim.neighbors.alchemiops import ALCHEMIOPS_AVAILABLE
        from torch_sim.neighbors import alchemiops_nl_cell_list, torch_nl_linked_cell, torch_nl_n2
    except ImportError:
        if backend == 'auto':
            return None
        raise ValueError(f'neighbor_backend {backend!r} needs TorchSim (torch-sim-atomistic).') from None
    if backend == 'alchemiops' or (backend == 'auto' and ALCHEMIOPS_AVAILABLE):
        if not ALCHEMIOPS_AVAILABLE:
            raise ValueError("neighbor_backend 'alchemiops' needs nvalchemi-toolkit-ops, which runs on NVIDIA GPUs.")
        return alchemiops_nl_cell_list
    return torch_nl_n2 if backend == 'torch_n2' else torch_nl_linked_cell


def shortest_pair_distances(positions, first, second, shifts, systems, n_systems):
    """Each system's shortest distance among listed pairs, or infinity for a system without any.

    ``shifts`` [pairs, 3] are the pairs' periodic shifts as Cartesian vectors and ``systems`` each pair's system.
    Pairs of an atom with its own periodic images don't count.
    """
    import torch
    distinct = first != second
    lengths = (positions[second] - positions[first] + shifts)[distinct].norm(dim=1)
    distances = torch.full((n_systems,), float('inf'), dtype=positions.dtype, device=positions.device)
    return distances.scatter_reduce_(0, systems[distinct], lengths, reduce='amin')


def batched_minimum_distances(positions, cells, system_idx, n_systems, backend='auto'):
    """Each fully periodic system's minimum interatomic distance, for a whole packed batch at once.

    ``positions`` [atoms, 3] and ``cells`` [systems, 3, 3] (ASE's row-vector convention) are torch tensors on
    the batch's device; ``system_idx`` [atoms] gives each atom's system. Same quantity as
    ``minimum_distance``, found with one batched neighbor search within ``SEARCH_RADIUS``: a system with
    no pair that close gets infinity, and callers fall back to ``minimum_distance`` for it. Returns
    ``None`` when no batched search is available. Values agree with ``minimum_distance`` to float64
    rounding (the order of operations differs). ``backend`` names the search (:func:`neighbor_search`).
    """
    import torch
    search = neighbor_search(backend)
    if search is None:
        return None
    positions, cells = positions.to(torch.float64), cells.to(torch.float64)
    pbc = torch.ones((n_systems, 3), dtype=torch.bool, device=positions.device)
    mapping, system_mapping, shifts = search(positions, cells, pbc, SEARCH_RADIUS, system_idx)
    shifts = torch.einsum('pi,pij->pj', shifts.to(positions.dtype), cells[system_mapping])
    return shortest_pair_distances(positions, *mapping, shifts, system_mapping, n_systems)


# Pair distances one chunk of padded frames holds at once in padded_minimum_distances (frames x atoms x atoms).
PAIR_BUDGET = 1 << 24


def padded_minimum_distances(positions, mask, device=None, pair_budget=PAIR_BUDGET):
    """Each frame's minimum interatomic distance, without periodic images, for a padded batch.

    ``positions`` [frames, atoms, 3] and ``mask`` [frames, atoms] (true for real atoms; padding has species 0)
    are NumPy arrays or torch tensors. In chunks of about ``pair_budget`` pairs, in float64, each frame's closest
    pair of real atoms is found from squared distances by matrix products (torch's cdist on ``device``, the
    positions' own by default, or NumPy without torch), and that pair's distance is then computed directly, so the
    value is exact even far from the origin, where the products alone lose precision. Only two pairs within about
    1e-8 Å of each other can be told apart wrongly, which no screen notices. A frame with fewer than two real atoms
    gets infinity. Frames of more than ``ALL_PAIRS_LIMIT`` atoms use ``minimum_distance``. Returns a float64 NumPy
    array.
    """
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(positions, torch.Tensor):
        mask = torch.as_tensor(mask, dtype=torch.bool)
    else:
        positions, mask = np.asarray(positions, dtype=np.float64), np.asarray(mask, dtype=bool)
    frames, atoms = mask.shape
    found = np.full(frames, np.inf)
    if atoms < 2 or frames == 0:
        return found
    if atoms > ALL_PAIRS_LIMIT:
        from ase import Atoms
        for frame in range(frames):
            points = positions[frame][mask[frame]]
            points = points.double().cpu().numpy() if torch is not None and isinstance(points, torch.Tensor) else points
            found[frame] = minimum_distance(Atoms(positions=points))
        return found
    step = max(1, pair_budget // (atoms * atoms))
    for start in range(0, frames, step):
        chunk = slice(start, start + step)
        if torch is not None:
            target = torch.device(device) if device is not None else torch.as_tensor(positions[:0]).device
            found[chunk] = _closest_pairs_torch(torch, torch.as_tensor(positions[chunk]).to(target, torch.float64),
                                                torch.as_tensor(mask[chunk]).to(target))
        else:
            found[chunk] = _closest_pairs_numpy(positions[chunk], mask[chunk])
    return found


def _closest_pairs_torch(torch, points, real):
    atoms = real.shape[1]
    pairs = real[:, :, None] & real[:, None, :] & ~torch.eye(atoms, dtype=torch.bool, device=points.device)
    rough = torch.cdist(points, points).masked_fill(~pairs, float('inf')).flatten(1)
    closest = rough.argmin(dim=1)
    rows = torch.arange(len(points), device=points.device)
    exact = (points[rows, closest // atoms] - points[rows, closest % atoms]).norm(dim=1)
    return torch.where(torch.isfinite(rough[rows, closest]), exact, float('inf')).cpu().numpy()


def _closest_pairs_numpy(points, real):
    atoms = real.shape[1]
    squares = np.einsum('fai,fai->fa', points, points)
    rough = squares[:, :, None] + squares[:, None, :] - 2 * np.einsum('fai,fbi->fab', points, points)
    pairs = real[:, :, None] & real[:, None, :] & ~np.eye(atoms, dtype=bool)
    rough = np.where(pairs, rough, np.inf).reshape(len(points), -1)
    closest = rough.argmin(axis=1)
    rows = np.arange(len(points))
    exact = np.linalg.norm(points[rows, closest // atoms] - points[rows, closest % atoms], axis=1)
    return np.where(np.isfinite(rough[rows, closest]), exact, np.inf)


def random_rotation_matrix(deflection=1.0, randnums=None):
    """Returns a random rotation matrix

    Args:
        deflection (float): Pole deflection.
        randnums (ndarray): A (3,) numpy array containing the parameters theta, phi, and z.

    Returns:
        (ndarray): Random 3x3 rotation matrix.

    """
    if randnums is None:
        randnums = np.random.uniform(size=(3,))

    theta, phi, z = randnums

    theta = theta * 2.0 * deflection * np.pi  # Rotation about the pole (Z).
    phi = phi * 2.0 * np.pi  # For direction of pole deflection.
    z = z * 2.0 * deflection  # For magnitude of pole deflection.

    r = np.sqrt(z)

    V = [np.sin(phi) * r, np.cos(phi) * r, np.sqrt(2.0 - z)]

    st = np.sin(theta)
    ct = np.cos(theta)

    R_z = np.array([[ct, st, 0], [-st, ct, 0], [0, 0, 1]])

    M = (np.outer(V, V) - np.eye(3)) @ R_z

    return M


# --- Crystal symmetry, for facet and slab-face selection ------------------------------------

def _vectors_of_length(triangular, length, tolerance):
    """Enumerate lattice vectors in a thin shell using the triangular basis."""
    dimension = len(triangular)
    vector = np.zeros(dimension, dtype=int)
    lower = max(0.0, length - tolerance) ** 2
    upper = (length + tolerance) ** 2

    def visit(axis, used):
        remaining = upper - used
        if remaining < 0:
            return
        diagonal = triangular[axis, axis]
        offset = triangular[axis, axis + 1:] @ vector[axis + 1:]
        center = -offset / diagonal
        radius = sqrt(remaining) / abs(diagonal)
        first, last = ceil(center - radius), floor(center + radius)
        choices = range(first, last + 1)
        if axis == 0 and used < lower:
            # Skip the interior of the shell instead of enumerating it.
            inner = sqrt(lower - used) / abs(diagonal)
            choices = chain(range(first, min(last, floor(center - inner)) + 1),
                            range(max(first, ceil(center + inner)), last + 1))
        for index in choices:
            vector[axis] = index
            if axis == 0:
                yield vector.copy()
            else:
                yield from visit(axis - 1, used + (diagonal * index + offset) ** 2)

    yield from visit(dimension - 1, 0.0)


def _lattice_operations(basis, tolerance):
    """Find unimodular operations preserving basis lengths and angles."""
    basis = np.asarray(basis)
    triangular = np.linalg.qr(basis.T)[1]
    lengths = np.linalg.norm(basis, axis=1)
    sums = np.linalg.norm(basis[:, None] + basis, axis=2)
    differences = np.linalg.norm(basis[:, None] - basis, axis=2)
    length_options = [[(row, row @ basis) for row in _vectors_of_length(triangular, length, tolerance)]
                      for length in lengths]

    def assemble(rows, cartesian):
        index = len(rows)
        if index == len(basis):
            matrix = np.array(rows)
            if abs(round(np.linalg.det(matrix))) == 1:
                yield matrix
            return
        for row, vector in length_options[index]:
            if all(abs(np.linalg.norm(vector + other) - sums[index, j]) <= tolerance
                   and abs(np.linalg.norm(vector - other) - differences[index, j]) <= tolerance
                   for j, other in enumerate(cartesian)):
                yield from assemble([*rows, row], [*cartesian, vector])

    yield from assemble([], [])


class _PeriodicPointMatcher:
    """Match species in a reduced cell; only wrap dimensions that are periodic."""

    def __init__(self, positions, numbers, cell, pbc, tolerance):
        self.cell = cell
        self.inverse = np.linalg.inv(cell)
        self.pbc = np.asarray(pbc)
        self.numbers = numbers
        self.tolerance = tolerance
        self.positions = self._wrap(positions)
        shifts = np.array(list(product(*[(-1, 0, 1) if flag else (0,) for flag in pbc]))) @ cell
        tiled = (self.positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        self.tree = cKDTree(tiled)
        _, inverse, counts = np.unique(numbers, return_inverse=True, return_counts=True)
        rare = np.flatnonzero(counts[inverse] == counts.min())
        self.anchor = rare[np.argmax(self.positions[rare, 2])] if not self.pbc[2] else rare[0]
        self.targets = self.positions[numbers == numbers[self.anchor]]

    def _wrap(self, positions):
        scaled = positions @ self.inverse
        scaled[:, self.pbc] %= 1.0
        return scaled @ self.cell

    def matches(self, transformed):
        for translation in self.targets - transformed[self.anchor]:
            if not self.pbc[2]:
                if abs(translation[2]) > self.tolerance:
                    continue
                translation[2] = 0  # The face swap must stay within one slab.
            if self._has_bijection(self._wrap(transformed + translation)):
                return True
        return False

    def _has_bijection(self, positions):
        nearby = self.tree.query_ball_point(positions, self.tolerance)
        size = len(self.numbers)
        options = []
        for number, indices in zip(self.numbers, nearby):
            matches = {index % size for index in indices if number == self.numbers[index % size]}
            if not matches:
                return False
            options.append(matches)
        if all(len(matches) == 1 for matches in options):
            return len(set.union(*options)) == size
        edges = [(i, j) for i, matches in enumerate(options) for j in matches]
        rows, columns = zip(*edges)
        graph = csr_matrix((np.ones(len(edges), dtype=bool), (rows, columns)), shape=(size, size))
        return bool(np.all(maximum_bipartite_matching(graph) != -1))


def bulk_operations(atoms, tolerance):
    """Return validated fractional row-vector operations in the input basis."""
    cell, transform = minkowski_reduce(atoms.cell)
    inverse = np.rint(np.linalg.inv(transform)).astype(int)
    scaled = np.linalg.solve(cell.T, atoms.positions.T).T % 1
    matcher = _PeriodicPointMatcher(atoms.positions, atoms.numbers, cell, (True, True, True), tolerance)
    identity = np.eye(3, dtype=int)
    operations = [inverse @ op @ transform for op in _lattice_operations(cell, tolerance)
                  if not np.array_equal(op, identity) and matcher.matches(scaled @ op @ cell)]
    return np.array([identity, *operations])


def slab_has_equivalent_faces(atoms, tolerance):
    """Check for a face swap of the bare ASE slab, without periodicity through vacuum."""
    pbc = (True, True, False)
    cell, _ = minkowski_reduce(atoms.cell, pbc=pbc)
    xy_basis = cell[:2, :2]
    positions = atoms.positions.copy()
    z = positions[:, 2]
    z -= (z.max() + z.min()) / 2
    scaled_xy = np.linalg.solve(xy_basis.T, positions[:, :2].T).T
    matcher = _PeriodicPointMatcher(positions, atoms.numbers, cell, pbc, tolerance)
    return any(matcher.matches(np.column_stack((scaled_xy @ op @ xy_basis, -z)))
               for op in _lattice_operations(xy_basis, tolerance))
