"""The random draws of a builder, seeded by the builder configuration's ``seed`` and the structure's molecule ID.

The same ``seed`` and molecule ID always give the same structure, whichever worker builds it and in whatever
order, and different IDs give independent draws.
"""
import hashlib

import numpy as np


def builder_seed(builder_config):
    """The configuration's ``seed``, 0 by default; it must be an integer."""
    seed = (builder_config or {}).get('seed', 0)
    if type(seed) is not int:
        raise ValueError('seed must be an integer.')
    return seed


def seeded_rng(seed, moleculeid):
    """A NumPy generator for one structure, from ``seed`` and its molecule ID."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}|{moleculeid}'.encode()).digest()[:16], 'big'))


def builder_rng(builder_config, moleculeid):
    """:func:`seeded_rng` for the configuration's ``seed``."""
    return seeded_rng(builder_seed(builder_config), moleculeid)
