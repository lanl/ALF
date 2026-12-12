"""Topology atom IDs: which atom is which, given explicitly, and the canonical atom order they define.

Two atoms of the same element are never matched by guessing; a structure says which atom is which in its
``topology_atom_ids`` array, and frames are compared in the order those IDs give.
"""

import numpy as np

TOPOLOGY_ATOM_IDS = "topology_atom_ids"


def validated_atom_ids(values, n_atoms, *, context="topology_atom_ids"):
    ids = np.asarray(values)
    if (ids.shape != (n_atoms,) or ids.dtype.kind not in "iu"
            or not np.array_equal(np.sort(ids), np.arange(n_atoms))):
        raise ValueError(f"{context} must be an integer permutation of 0..{n_atoms - 1}.")
    return ids.astype(np.int64, copy=False)


def canonical_orders(values, n_frames, n_atoms, *, context="topology_atom_ids"):
    ids = np.asarray(values)
    if ids.shape == (n_atoms,):
        ids = np.broadcast_to(ids, (n_frames, n_atoms))
    if ids.shape != (n_frames, n_atoms):
        raise ValueError(f"{context} must have shape [atoms] or [frames, atoms].")
    for row in ids:
        validated_atom_ids(row, n_atoms, context=context)
    return np.argsort(ids, axis=1, kind="stable")
