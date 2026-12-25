"""Train/validation/test splits, by one rule for every trainer.

``valid_size`` and ``test_size`` are fractions of the whole dataset, so 0.1 and 0.1 hold out 10% each and
train on 80%. :func:`split_counts` rounds each to the nearest frame, halves up, and keeps at least one frame
in every split; :func:`random_split` draws the frames with a seed.

A random split can leave the validation or test set short of the few frames where two states nearly
cross, which are the frames excited-state dynamics depends on most. A gap-stratified split ranks the frames
by energy gap and distributes each held-out set across bins of similar gaps. The seed breaks ties and
chooses which frames in each bin go into each split.

Every trainer then calls :func:`keep_elements_in_training`, so that no element is only in held-out frames.
"""

import warnings

import numpy as np

from alframework.tools.config import integer

SPLIT_METHODS = ("random", "gap_stratified")


def check_split_fractions(valid_size, test_size):
    """Raise unless ``valid_size`` is a positive fraction, ``test_size`` a fraction or 0, and they sum below 1."""
    test_size, valid_size = float(test_size), float(valid_size)
    if not (np.isfinite(test_size) and np.isfinite(valid_size) and 0 <= test_size < 1 and 0 < valid_size < 1
            and test_size + valid_size < 1):
        raise ValueError("valid_size must be a positive fraction, test_size a fraction or 0, and they must sum to "
                         f"less than 1; got valid_size {valid_size} and test_size {test_size}.")
    return valid_size, test_size


def _nearest(value):
    # The small margin keeps a product such as 0.15 * 10 = 1.4999999999999998 on the half it means.
    return int(np.floor(value + 0.5 + 1e-9))


def split_counts(count, *, test_size, valid_size):
    """Return ``(n_train, n_valid, n_test)`` for ``count`` frames.

    Each held-out size is its fraction of all ``count`` frames, rounded to the nearest frame (halves up), with
    at least one frame. A ``test_size`` of 0 makes no test split, for a test set read from elsewhere.
    """
    valid_size, test_size = check_split_fractions(valid_size, test_size)
    count = int(count)
    needed = 3 if test_size else 2
    if count < needed:
        raise ValueError(f"Splitting needs at least {('two', 'three')[needed - 2]} frames, one for each split; "
                         f"got {count}.")
    n_test = min(count - 2, max(1, _nearest(test_size * count))) if test_size else 0
    n_valid = min(count - n_test - 1, max(1, _nearest(valid_size * count)))
    return count - n_valid - n_test, n_valid, n_test


def random_split(count, *, test_size, valid_size, seed):
    """Return sorted position arrays ``(train, valid, test)``, sized by :func:`split_counts`, drawn with ``seed``."""
    _, n_valid, n_test = split_counts(count, test_size=test_size, valid_size=valid_size)
    order = np.random.default_rng(seed).permutation(int(count))
    parts = order[:n_test], order[n_test:n_test + n_valid], order[n_test + n_valid:]
    test, valid, train = (np.sort(part) for part in parts)
    return train, valid, test


def keep_elements_in_training(parts, numbers):
    """Return the split ``parts``, position arrays ``(train, valid, test)`` of all frames, with every element in training.

    A model's atomic energies are fitted to its training frames. An element found only in held-out frames has none,
    and copies of a model that differ in this disagree by thousands of eV. For each such element, the first frame
    that contains it moves to training, from the larger held-out set that has one. If that is the set's only frame,
    a training frame whose elements the others cover takes its place. A split without such an element is unchanged.

    Args:
        parts (tuple): Position arrays, as :func:`random_split` and :func:`gap_stratified_split` return them.
        numbers: Each frame's atomic numbers, as an array ``[frames, atoms]`` padded with 0, or one array per frame.
    """
    count = len(numbers)
    if isinstance(numbers, np.ndarray) and numbers.ndim == 2:
        frames, elements = np.repeat(np.arange(count), numbers.shape[1]), numbers.reshape(-1)
    else:
        frames, elements = np.repeat(np.arange(count), [len(frame) for frame in numbers]), np.concatenate(numbers)
    present = np.zeros((count, int(elements.max()) + 1), dtype=bool)
    present[frames, elements] = True
    present[:, 0] = False
    home = np.zeros(count, dtype=int)
    for place, part in enumerate(parts):
        home[part] = place
    missing = np.flatnonzero(present.any(axis=0) & ~present[home == 0].any(axis=0))
    if not len(missing):
        return parts
    for element in missing:
        holders = np.flatnonzero(present[:, element])
        if (home[holders] == 0).any():
            continue  # A frame that moved for another element contains this one too.
        sizes = np.bincount(home)
        frame = max(holders, key=lambda holder: sizes[home[holder]])
        if sizes[home[frame]] == 1:
            training = np.flatnonzero(home == 0)
            uses = present[training].sum(axis=0) + present[frame]
            spare = [other for other in training if (uses[present[other]] > 1).all()]
            if not spare:
                warnings.warn(f"The element with atomic number {element} is only in a held-out frame, and the "
                              f"{count} frames are too few to move it to training, so its atomic energy can't be "
                              "fitted. Label more structures that contain it.", stacklevel=2)
                continue
            home[spare[0]] = home[frame]
        home[frame] = 0
    return tuple(np.flatnonzero(home == place) for place in range(len(parts)))


def gap_stratified_split(gaps, *, test_size, valid_size, bins=20, seed=0):
    """Return position arrays ``(train, valid, test)`` balanced on ``|gaps|``.

    The set sizes come from :func:`split_counts`. Allocate test frames across the gap bins first, then
    allocate validation frames across the remaining frames. Cumulative rounding keeps the totals exact even
    when a bin is too small to hold all three sets.
    """
    gaps = np.abs(np.asarray(gaps, dtype=float)).reshape(-1)
    if not np.isfinite(gaps).all():
        raise ValueError("Gap-stratified splitting needs finite gaps.")
    if not 0 < float(test_size):
        raise ValueError("A gap-stratified split needs a test_size above 0.")
    count = len(gaps)
    _, n_valid, n_test = split_counts(count, test_size=test_size, valid_size=valid_size)
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    order = order[np.argsort(gaps[order], kind="stable")]
    members_by_bin = np.array_split(order, max(1, min(int(bins), count)))
    sizes = np.array([len(members) for members in members_by_bin])
    test_counts = _distribute(n_test, sizes)
    valid_counts = _distribute(n_valid, sizes - test_counts)
    train, valid, test = [], [], []
    for members, test_count, valid_count in zip(members_by_bin, test_counts, valid_counts):
        rng.shuffle(members)
        valid_end = test_count + valid_count
        test.append(members[:test_count])
        valid.append(members[test_count:valid_end])
        train.append(members[valid_end:])
    return tuple(np.sort(np.concatenate(part)) for part in (train, valid, test))


def _distribute(total, sizes):
    cumulative = np.rint(total * sizes.cumsum() / sizes.sum()).astype(int)
    return np.diff(cumulative, prepend=0)


def frame_gaps(energies, pairs):
    """The smallest ``|E_j − E_i|`` over ``pairs`` for every frame. ``energies`` maps a state to ``[frames]``."""
    if not pairs:
        raise ValueError("Give at least one state pair to stratify on.")
    return np.min(np.stack([np.abs(np.asarray(energies[j], dtype=float) - np.asarray(energies[i], dtype=float))
                            for i, j in pairs]), axis=0)


def split_settings(options, n_states):
    """Validate a ``split`` block: ``{"method": "random" | "gap_stratified", "bins": 20, "pairs": [[1, 2]]}``.

    ``pairs`` defaults to every adjacent pair of states, and the frame's gap is the smallest of them.
    """
    options = dict(options or {})
    unknown = set(options) - {"method", "bins", "pairs"}
    if unknown:
        raise ValueError(f"split takes method, bins, and pairs, not {sorted(unknown)}.")
    method = options.get("method", "random")
    if method not in SPLIT_METHODS:
        raise ValueError(f"split.method must be one of {SPLIT_METHODS}, not {method!r}.")
    bins = integer(options.get("bins", 20), "split.bins", minimum=1)
    pairs = options.get("pairs")
    if pairs is None:
        pairs = [[s, s + 1] for s in range(n_states - 1)]
    pairs = [tuple(int(state) for state in pair) for pair in pairs]
    if method == "gap_stratified":
        if not pairs:
            raise ValueError("A gap-stratified split needs at least two states.")
        for i, j in pairs:
            if not (0 <= i < n_states and 0 <= j < n_states and i != j):
                raise ValueError(f"split.pairs entry {[i, j]} must name two different states below {n_states}.")
    return {"method": method, "bins": bins, "pairs": pairs}
