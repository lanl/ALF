"""Reaction structures for the reactive sampler.

:func:`load_reactive_task` reads one reaction's reactant, transition state and product from the ``r_files``,
``ts_files`` and ``p_files`` in ``molecule_library_dir``, indexed by reaction (``N_reactions`` of them), rattles them
by ``rattle_stdev_A`` unless ``rattle`` is false, and returns one of the three at random. All three travel in the
structure's metadata, where :func:`alframework.samplers.reactive_sampler.reactive_sampling` reads them for its NEB and
dimer searches. ``seed`` and the molecule ID set every random choice.
"""

import numpy as np

import ase.io

from alframework.builders.rng import builder_rng, builder_seed
from alframework.tools.config import finite_float
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


def _rattle_enabled(value):
    """``rattle`` as a boolean: True, False, or the string true or false in any case."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    raise ValueError('rattle must be a boolean or the string true/false.')


def _rattle_stdev(builder_config):
    """``rattle_stdev_A``: the standard deviation of each coordinate's displacement, in angstroms."""
    return finite_float(builder_config.get('rattle_stdev_A', 0.001), 'rattle_stdev_A', minimum=0, unit='in angstroms')


def validate_reactive_config(config, master_config=None):
    """Check ``load_reactive_task``'s displacement and seed at startup. The builder reads the reaction files."""
    _rattle_enabled(config.get('rattle', True))
    _rattle_stdev(config)
    builder_seed(config)


@alf_task('builder', validate_config=validate_reactive_config)
def load_reactive_task(moleculeid, builder_config, rattle=True):
    """Loads atomic configurations for reactions from files to be used by the sampler.

    Args:
        moleculeid (str): System unique identifier in the database.
        builder_config (dict): Dictionary containing the builder parameters.
        rattle (bool): Whether to displace the atoms, by ``rattle_stdev_A`` in ``builder_config``.

    Returns:
        (MoleculesObject): A MoleculesObject representing the system.
    """

    rattle = _rattle_enabled(rattle)
    stdev = _rattle_stdev(builder_config)
    rng = builder_rng(builder_config, moleculeid)

    # Finds random structure and random r/ts or product
    index_mol = int(rng.integers(int(builder_config['N_reactions']))) # Index for molecules
    index_r_ts_p = int(rng.integers(3)) # Index for r/ts/p

    r = ase.io.read(builder_config['molecule_library_dir'] + '/' + builder_config['r_files'], index_mol)
    ts = ase.io.read(builder_config['molecule_library_dir'] + '/' + builder_config['ts_files'], index_mol)
    p = ase.io.read(builder_config['molecule_library_dir'] + '/' + builder_config['p_files'], index_mol)

    if rattle:
        # Without a generator, ASE repeats the same displacements at every call.
        for structure in (r, ts, p):
            structure.rattle(stdev, rng=rng)

    atoms = [r, ts, p][index_r_ts_p]
        
    molecule_object = MoleculesObject(atoms, moleculeid)

    # The metadata contains the other structures for the reaction, these are accessed by the sampler
    molecule_object.metadata['reactant'] = r
    molecule_object.metadata['ts'] = ts
    molecule_object.metadata['product'] = p
    molecule_object.metadata['index_mol'] = index_mol
    
    return molecule_object
