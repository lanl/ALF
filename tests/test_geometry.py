"""ALF's geometry operations (alframework.tools.geometry)."""
import numpy as np
import pytest


def _padded_molecules(sizes, atoms, seed=0):
    rng = np.random.default_rng(seed)
    positions = np.zeros((len(sizes), atoms, 3))
    mask = np.zeros((len(sizes), atoms), dtype=bool)
    for frame, size in enumerate(sizes):
        positions[frame, :size] = rng.uniform(0, 4.0, size=(size, 3))
        positions[frame, size:] = 0.01 * frame  # padding sits close to real atoms, and must be ignored
        mask[frame, :size] = True
    return positions, mask


def test_padded_minimum_distances_match_each_molecule_alone():
    from ase import Atoms
    from alframework.tools.geometry import minimum_distance, padded_minimum_distances
    sizes = [2, 5, 9, 1, 12, 7]
    positions, mask = _padded_molecules(sizes, 12)
    found = padded_minimum_distances(positions, mask, pair_budget=200)  # several chunks
    for frame, size in enumerate(sizes):
        expected = minimum_distance(Atoms(positions=positions[frame, :size])) if size > 1 else np.inf
        assert found[frame] == pytest.approx(expected, rel=0, abs=1e-12)


def test_padded_minimum_distances_are_exact_for_close_pairs_far_from_the_origin():
    from alframework.tools.geometry import padded_minimum_distances
    positions = np.full((1, 40, 3), 1.0e4) + np.arange(40)[None, :, None] * np.array([3.0, 0, 0])
    positions[0, 7] = positions[0, 6] + np.array([1e-4, 0, 0])
    found = padded_minimum_distances(positions, np.ones((1, 40), dtype=bool))
    assert float(found[0]) == pytest.approx(1e-4, rel=1e-9)


def test_without_torch_the_screen_gives_the_same_minima(monkeypatch):
    import builtins
    from alframework.tools.geometry import padded_minimum_distances
    positions, mask = _padded_molecules([2, 5, 9, 1, 12, 7], 12, seed=4)
    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    with_torch = padded_minimum_distances(positions, mask, pair_budget=200)
    monkeypatch.setattr(builtins, '__import__', no_torch)
    without = padded_minimum_distances(positions, mask, pair_budget=200)
    np.testing.assert_allclose(without, with_torch, rtol=0, atol=1e-12)


@pytest.mark.science
@pytest.mark.parametrize("backend", ["ase", "vesin", "torch_linked_cell", "torch_n2"])
def test_batched_minimum_distances_find_the_closest_image_in_a_skewed_cell(backend):
    """Each system's closest pair is one atom and a periodic image of another, placed a known distance apart."""
    torch = pytest.importorskip("torch")
    from alframework.tools.geometry import batched_minimum_distances
    if backend == "vesin":
        pytest.importorskip("vesin")
    elif backend != "ase":
        pytest.importorskip("torch_sim")
    # Rows are lattice vectors.
    cells = np.array([[[7.0, 0.0, 0.0], [2.5, 8.0, 0.0], [1.5, -2.0, 9.0]],
                      [[8.0, 0.0, 0.0], [-3.0, 7.0, 0.0], [2.0, 1.0, 7.5]]])
    images = np.array([[0, 1, 0], [1, 0, 1]])
    separations = np.array([[0.3, -0.5, 0.9], [-0.6, 0.8, 0.2]])
    first = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.5]])
    second = first + separations - np.einsum("si,sij->sj", images, cells)
    positions = np.stack([first, second], axis=1).reshape(-1, 3)
    found = batched_minimum_distances(torch.tensor(positions), torch.tensor(cells), torch.tensor([0, 0, 1, 1]), 2,
                                      backend=backend)
    np.testing.assert_allclose(found.numpy(), np.linalg.norm(separations, axis=1), rtol=1e-10)
