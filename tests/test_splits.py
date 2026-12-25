"""Split sizes are fractions of the whole dataset, and gap-stratified splits keep the near-degenerate share of
every set equal."""

from types import SimpleNamespace

import numpy as np
import pytest

from alframework.tools.splits import (frame_gaps, gap_stratified_split, keep_elements_in_training, random_split,
                                      split_counts, split_settings)


@pytest.mark.parametrize("count, valid, test, sizes", [
    (100, 0.1, 0.1, (80, 10, 10)),
    (100, 0.2, 0.1, (70, 20, 10)),
    (16, 0.25, 0.25, (8, 4, 4)),
    (16, 0.2, 0.2, (10, 3, 3)),
    (25, 0.1, 0.1, (19, 3, 3)),  # Halves round up: 2.5 frames hold out 3.
    (15, 0.1, 0.1, (11, 2, 2)),
    (3, 0.1, 0.1, (1, 1, 1)),
    (10, 0.2, 0, (8, 2, 0)),
    (2, 0.1, 0, (1, 1, 0)),
])
def test_split_sizes_are_fractions_of_every_frame(count, valid, test, sizes):
    assert split_counts(count, test_size=test, valid_size=valid) == sizes


@pytest.mark.parametrize("valid, test, count, match", [
    (0.5, 0.5, 10, "sum"), (0, 0.1, 10, "positive"), (0.1, -0.1, 10, "fraction"), (float("nan"), 0.1, 10, "sum"),
    (0.1, 0.1, 2, "three frames"), (0.1, 0, 1, "two frames"),
])
def test_split_sizes_refuse_bad_fractions_and_too_few_frames(valid, test, count, match):
    with pytest.raises(ValueError, match=match):
        split_counts(count, test_size=test, valid_size=valid)


def test_random_split_is_reproducible_disjoint_and_complete():
    train, valid, test = random_split(50, test_size=0.1, valid_size=0.2, seed=3)
    assert (len(train), len(valid), len(test)) == (35, 10, 5)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, valid, test])), np.arange(50))
    assert all(np.array_equal(a, b) for a, b in zip(random_split(50, test_size=0.1, valid_size=0.2, seed=3),
                                                     (train, valid, test), strict=True))
    assert not np.array_equal(random_split(50, test_size=0.1, valid_size=0.2, seed=4)[1], valid)


@pytest.mark.parametrize("parts, expected", [
    (([0, 1, 2, 3, 5], [4, 6], [7]), ([0, 1, 2, 3, 4, 5], [6], [7])),
    (([0, 1, 2, 3, 4], [5, 6], [7]), ([0, 1, 2, 3, 4], [5, 6], [7])),  # Training has chlorine.
    (([0, 1, 2, 3], [5, 6, 7], [4]), ([1, 2, 3, 4], [5, 6, 7], [0])),  # The test set keeps one frame.
], ids=["held_out", "in_training", "only_test_frame"])
def test_an_element_only_in_held_out_frames_moves_to_training(parts, expected):
    numbers = np.array([[8, 1, 1]] * 4 + [[17, 1, 0]] + [[8, 1, 1]] * 3)
    for frames in (numbers, [row[row > 0] for row in numbers]):
        kept = keep_elements_in_training(tuple(np.array(part) for part in parts), frames)
        assert [part.tolist() for part in kept] == list(expected)


def test_too_few_frames_to_train_on_every_element_warn():
    parts = np.array([0]), np.array([1]), np.array([], dtype=int)
    with pytest.warns(UserWarning, match="atomic number 17.*Label more structures"):
        kept = keep_elements_in_training(parts, np.array([[8, 1], [17, 1]]))
    assert [part.tolist() for part in kept] == [[0], [1], []]


@pytest.mark.parametrize("trainer", ["fine_tuning", "hippynn"])
def test_each_trainers_split_trains_on_a_rare_element_wherever_its_frame_is(trainer):
    count, seed = 20, 5
    held_out = 0
    for rare in range(count):
        numbers = np.array([[8, 1, 1]] * count)
        numbers[rare, 0] = 17
        if trainer == "fine_tuning":
            from ase import Atoms
            from alframework.ml_interfaces.fine_tuning import split_frames
            train, valid = split_frames([Atoms(row) for row in numbers], 0.2, seed)
            train, valid = ([atoms.numbers for atoms in part] for part in (train, valid))
        else:
            torch = pytest.importorskip("torch")
            pytest.importorskip("hippynn")
            from alframework.ml_interfaces.hippynn.interface import make_held_out_splits
            splits = {}
            # Database indices needn't be positions, as after a filter.
            database = SimpleNamespace(species_key="Z", make_explicit_split=splits.__setitem__,
                                       arr_dict={"indices": torch.arange(count) + 100, "Z": torch.as_tensor(numbers)})
            make_held_out_splits(database, valid_size=0.2, test_size=0.1, seed=seed)
            valid = numbers[torch.cat(list(splits.values())).numpy() - 100]
            train = np.delete(numbers, torch.cat(list(splits.values())).numpy() - 100, axis=0)
        assert len(train) + len(valid) == count
        assert any(17 in row for row in train) and not any(17 in row for row in valid)
        held_out += len(valid) < (4 if trainer == "fine_tuning" else 6)
    assert held_out == (4 if trainer == "fine_tuning" else 6), "each held-out position gave up its frame"


def near_degenerate_fraction(gaps, positions, cutoff):
    return float(np.mean(np.abs(gaps[positions]) < cutoff))


def test_every_set_holds_the_same_share_of_small_gaps():
    rng = np.random.default_rng(1)
    gaps = np.concatenate([rng.uniform(0, 0.01, 1480), rng.uniform(0.05, 3.0, 8520)])  # 14.8% near-degenerate
    train, valid, test = gap_stratified_split(gaps, test_size=0.1, valid_size=0.1, bins=20, seed=42)
    assert len(np.unique(np.concatenate([train, valid, test]))) == len(gaps)
    assert (len(train), len(valid), len(test)) == (8000, 1000, 1000)
    fractions = [near_degenerate_fraction(gaps, part, 0.01) for part in (train, valid, test)]
    assert max(fractions) - min(fractions) < 0.005
    # The seed changes membership but not the balance.
    other = gap_stratified_split(gaps, test_size=0.1, valid_size=0.1, bins=20, seed=7)
    assert not np.array_equal(other[2], test)
    assert gap_stratified_split(gaps, test_size=0.1, valid_size=0.1, bins=20, seed=42)[2].tolist() == test.tolist()


def test_frame_gap_is_the_smallest_listed_pair_gap():
    energies = {0: np.array([0.0, 0.0]), 1: np.array([3.0, 2.0]), 2: np.array([3.1, 4.0])}
    np.testing.assert_allclose(frame_gaps(energies, [(0, 1), (1, 2)]), [0.1, 2.0])
    np.testing.assert_allclose(frame_gaps(energies, [(1, 2)]), [0.1, 2.0])


@pytest.mark.parametrize("gaps, sizes", [
    (np.arange(64), (52, 6, 6)),
    (np.ones(64), (52, 6, 6)),
    (np.arange(3), (1, 1, 1)),
])
def test_small_pools_keep_disjoint_splits_with_held_out_frames(gaps, sizes):
    parts = gap_stratified_split(gaps, test_size=0.1, valid_size=0.1)
    assert tuple(map(len, parts)) == sizes
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(gaps)))
    if len(gaps) == 64 and gaps[0] != gaps[-1]:
        for part in parts[1:]:
            assert gaps[part].min() < 16 and gaps[part].max() >= 48


def test_split_settings_default_and_refusals():
    assert split_settings(None, 4) == {"method": "random", "bins": 20, "pairs": [(0, 1), (1, 2), (2, 3)]}
    assert split_settings({"method": "gap_stratified", "pairs": [[1, 2]], "bins": 5}, 4)["pairs"] == [(1, 2)]
    for options, match in (({"method": "kmeans"}, "method"), ({"bins": 0}, "bins"), ({"seed": 1}, "not"),
                           ({"method": "gap_stratified", "pairs": [[1, 7]]}, "pairs")):
        with pytest.raises(ValueError, match=match):
            split_settings(options, 4)
    with pytest.raises(ValueError, match="sum"):
        gap_stratified_split(np.ones(10), test_size=0.5, valid_size=0.5)
    with pytest.raises(ValueError, match="three frames"):
        gap_stratified_split(np.ones(2), test_size=0.1, valid_size=0.1)
