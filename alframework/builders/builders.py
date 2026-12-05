"""ALF's original structure builders, each a builder task a master configuration can name.

- :func:`simple_cfg_loader_task`: a random structure from the ``.cfg`` files in ``molecule_library_dir``, with each
  coordinate displaced by up to ``shake``.
- :func:`simple_condensed_phase_builder_task` and its batched form, :func:`simple_multi_condensed_phase_builder_task`:
  molecules from a fragment library packed into a cell at a chosen density, through :func:`condensed_phase_builder`.
- :func:`TiAl_builder_task`: a random titanium-aluminum system, placed with the molten salt builder's
  :func:`~alframework.builders.moltensalt_builder.construct_simulation_box`.

The charge-neutral atomic-system task, ``atomic_system_task``, lives in :mod:`alframework.builders.moltensalt_builder`;
this module imports it, so configurations that name ``alframework.builders.builders.atomic_system_task`` keep working.
Newer builders each have their own module in this package; the builders guide lists them all.
"""

import glob
import random
import os
import numpy as np

import ase
from ase import Atoms
from ase import neighborlist
from ase.geometry.cell import complete_cell
from ase.io import cfg
from ase.io import read

from alframework.builders.rng import builder_rng
# The charge-neutral atomic-system builder lives in moltensalt_builder. Importing it here keeps
# alframework.builders.builders.atomic_system_task working in configurations, and gives TiAl_builder_task its box.
from alframework.builders.moltensalt_builder import (  # noqa: F401
    atomic_system_builder, atomic_system_task, construct_simulation_box, create_atomic_system, to_mic,
)
from alframework.tools.geometry import random_rotation_matrix
from alframework.tools.config import build_input_dict
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


# def cfg_loader(model_string,start_molecule_index,cfg_directory,number=1):
#    #TODO: add assertion that cfg_directory exists and has cfg files
#    #TODO: Add assertion that number is a number
#    cfg_list = glob.glob(cfg_directory+'/*.cfg')
#    atom_list = [['mol-{:s}-{:010d}'.format(model_string,start_molecule_index+i),cfg.read_cfg(random.choice(cfg_list))] for i in range(number)]
#    return(atom_list)

@alf_task('builder')
def simple_cfg_loader_task(moleculeid, builder_config, shake=0.05):
    """Loads an atomic configuration from cfg file to be used by the sampler.

    Args:
        moleculeid (str): System unique identifier in the database.
        builder_config (dict): Builder parameters; optional Boolean periodic overrides file PBC.
        shake (float): Amount of random pertubation added to each atom coordinate.

    Returns:
        (MoleculesObject): A MoleculesObject representing the system.
    """
    periodic = builder_config.get('periodic')
    if periodic is not None and not isinstance(periodic, (bool, np.bool_)):
        raise ValueError('periodic must be a boolean when specified.')
    # The file and its shake are drawn per molecule ID, so the same ID and seed give the same structure.
    rng = builder_rng(builder_config, moleculeid)
    cfg_list = sorted(glob.glob(builder_config['molecule_library_dir'] + '/*.cfg'))
    cfg_choice = cfg_list[int(rng.integers(len(cfg_list)))]
    ase_atoms = cfg.read_cfg(cfg_choice)
    if periodic is not None:
        ase_atoms.set_pbc(periodic)
    ase_atoms.rattle(shake, rng=rng)

    molecule_object = MoleculesObject(ase_atoms, moleculeid)
    molecule_object.update_metadata({'molecule_library_file': cfg_choice})

    return molecule_object


def readMolFiles(molecule_sample_path):
    """Reads MOL files.

    Args:
        molecule_sample_path (str): Path of the directory that stores the MOL files to be read.

    Returns:
        (tuple): Tuple (moldict, mols) where the first element stores the MOL files as a dict and the second as a list.

    """
    mol_files = os.listdir(molecule_sample_path)
    mols = []
    moldict = {}

    for f in mol_files:
        try:
            moldict[f] = read(molecule_sample_path + f, parallel=False)
            mols.append(read(molecule_sample_path + f, parallel=False))
        except:
            print('Error loading file:', molecule_sample_path + f)
            print('Skipping...')
            continue

    return moldict, mols


def condensed_phase_builder(start_system, molecule_library, solute_molecules=[], solvent_molecules=[], density=1.0,
                            min_dist=1.2, max_patience=200, max_atoms=None, center_first_molecule=False, shake=0.05, early_stop_probability=0.0,
                            rng=None):
    """Builder for condensed phase systems.

        Args:
            start_system (MoleculesObject): An object from the class MoleculesObject.
            molecule_library (dict): Dictionary whose keys are the molecules present in the system and values are
                                     ase.Atoms objects representing that molecule.
            solute_molecules (list): List of the solute molecules.
            solvent_molecules (list or dict): List of dict storing the solvent molecules. If it is a dict, then the
                                              keys are the molecules and the vales the relative probability of
                                              selecting that molecule.
            density (float): Density of the system.
            min_dist (float): Minimum distance between atoms.
            max_patience (int): Number of max tries before giving up on a given system.
            max_atoms (int): Maximum number of atoms allowed.
            center_first_molecule (bool): If True the first molecules will be placed with no rotation nor translation.
            shake (float): Amount of random perturbation added to each molecule on the x-, y-, z-axes independently.
            early_stop_probability (float): After successfully adding a molecule, prabability of stopping. For generating more smaller systems.
            rng (numpy.random.Generator): Draws every random choice when given, so the same generator state gives
                                          the same system. Without one, the global ``random`` and ``numpy.random``
                                          states are used.

        Returns:
            (MoleculesObject): An updated MoleculesObject representing the system.

    """
    # ensure system adhears to formating convention
    assert isinstance(start_system, MoleculesObject), 'start_system must be an instance of MoleculesObject'
    curr_sys = start_system.get_atoms()
    solute_molecules = list(solute_molecules)
    if max_atoms is not None and len(curr_sys) > max_atoms:
        raise ValueError('Starting structure exceeds max_atoms.')

    # Make sure we know what all of the molecules are
    for curN in solute_molecules:
        if curN not in list(molecule_library):
            raise RuntimeError("Solute {:s} not in molecule_library.".format(curN))
    for curN in solvent_molecules:
        if curN not in list(molecule_library):
            raise RuntimeError("Solvent {:s} not in molecule_library.".format(curN))

    # solvent_molecules can be a dictionary, where the lookup value is a relative probability of selecting that molecule
    solvent_weights = np.ones(len(solvent_molecules))
    if isinstance(solvent_molecules, dict):
        # solvent_list, solvent_weights = map(list, zip(*solvent_molecules.items())) # faster and easier way to do the code below
        solvent_list = list(solvent_molecules.keys())
        for idx, solvent in enumerate(solvent_list):
            solvent_weights[idx] = solvent_molecules[solvent]
    else:
        solvent_list = solvent_molecules

    if rng is None:
        uniform, choose_solvent, draw = np.random.uniform, lambda: random.choices(solvent_list, weights=solvent_weights)[0], random.random
        rotation = random_rotation_matrix
    else:
        uniform, draw = rng.uniform, rng.random
        probabilities = solvent_weights / solvent_weights.sum() if len(solvent_list) else None
        choose_solvent = lambda: solvent_list[int(rng.choice(len(solvent_list), p=probabilities))]
        rotation = lambda: random_rotation_matrix(randnums=rng.uniform(size=3))

    actual_dens = 0.0
    attempts_total = 0
    attempts_lsucc = 0

    while actual_dens < density or solute_molecules:
        if len(solute_molecules) > 0:
            new_mol_name = solute_molecules.pop(0)
            new_mol_solute = True
        else:
            if len(solvent_list) == 0:
                break
            new_mol_name = choose_solvent()
            new_mol_solute = False
        new_mol = molecule_library[new_mol_name].copy()
        if max_atoms is not None and len(curr_sys) + len(new_mol) > max_atoms:
            if new_mol_solute:
                raise ValueError(f'Required solute {new_mol_name!r} cannot fit within max_atoms={max_atoms}.')
            break

        if center_first_molecule:
            center_first_molecule = False
            new_mol.set_positions(new_mol.get_positions() - new_mol.get_center_of_mass() +
                                  np.diag(complete_cell(curr_sys.get_cell()))[np.newaxis, :] / 2 +
                                  uniform(-shake, shake, size=new_mol.get_positions().shape)
                                  )

        else:
            T = np.dot(complete_cell(curr_sys.get_cell()), uniform(0.0, 1.0, size=3))
            M = rotation()
            new_mol.set_positions(new_mol.get_positions() - new_mol.get_center_of_mass())
            xyz = new_mol.get_positions() + uniform(-shake, shake, size=new_mol.get_positions().shape)
            new_mol.set_positions(np.dot(xyz, M.T) + T)

        prop_sys = Atoms(np.concatenate([curr_sys.get_chemical_symbols(), new_mol.get_chemical_symbols()]),
                         positions=np.vstack([curr_sys.get_positions(), new_mol.get_positions()]),
                         cell=curr_sys.get_cell(),
                         pbc=curr_sys.get_pbc())

        # Neighborlist is set up so that If there are any neighbors, we have close contacts
        nl = neighborlist.NeighborList(min_dist, skin=0.0, self_interaction=False, bothways=True,
                                       primitive=ase.neighborlist.NewPrimitiveNeighborList)
        nl.update(prop_sys)
        failed = False
        # This should only wrap if pbc is True
        # The goal of this code is to determine close contacts, but only between the new frament and existing atoms
        for i in range(len(curr_sys), len(prop_sys)):
            indices, offsets = nl.get_neighbors(i)
            # The new molecule's own atoms count when they meet its periodic images, as a chain longer than the
            # cell would.
            if np.any((indices >= len(curr_sys)) & np.any(offsets != 0, axis=1)):
                failed = True
                break
            for j in indices[indices < len(curr_sys)]:
                # This is a clumsy way of fixing pbcs and basically auto-wraps
                dij = prop_sys.get_distance(i, j, mic=True)
                # dij = np.linalg.norm(xyz[i] - (xyz[j] + np.dot(off, prop_sys.get_cell())))
                if dij < min_dist:
                    failed = True
                    break
            if failed is True:
                break

        attempts_total += 1
        attempts_lsucc += 1
        if not failed:
            attempts_lsucc = 0
            curr_sys = prop_sys.copy()
            actual_dens = 1.66054e-24 * np.sum(curr_sys.get_masses()) / (1.0e-24 * curr_sys.get_volume()) # [g/cm^3]
            if not solute_molecules and early_stop_probability > draw():
                break
        elif new_mol_solute:
            # If the new molecule failed, and we are attempting to add solute (definite molecules) re add to list to try again.
            solute_molecules.append(new_mol_name)
        if failed and attempts_lsucc >= max_patience:
            if solute_molecules:
                raise RuntimeError(f'Placement exhausted with required solutes still missing: {solute_molecules}.')
            break

    start_system.update_metadata({'target_density': density, 'actual_density': actual_dens})
    start_system.update_atoms(curr_sys)

    return start_system


@alf_task('builder')
def simple_condensed_phase_builder_task(moleculeid, builder_config, molecule_library_dir, cell_range,
                                        solute_molecule_options, Rrange, periodic=True):
    """Condensed phase builder task that will be fed to the sampler.

    Args:
        moleculeid (str): String that uniquely identifies a system in the database.
        builder_config (dict): Dictionary that stores the config parameters of the builder.
        molecule_library_dir (str): Path of the molecule library directory.
        cell_range (list): A (3,2) list with the x, y, and z ranges for the cell size [min, max].
        solute_molecule_options (list): List of lists detailing sets of solutes.
        Rrange (list): Density range [density_min, density_max].
        periodic (bool): If False, the molecules form a cluster inside the cell instead of a periodic box, for QM
            codes, teachers, and models that treat structures as non-periodic.

    Returns:
        (MoleculesObject): A MoleculesObject representing the system.
    """
    #    import glob
    #    import random
    #    import os
    #    import numpy as np
    #    import json
    #
    #    import ase
    #    from ase import Atoms
    #    from ase import neighborlist
    #    from ase.geometry.cell import complete_cell
    #    from ase.io import read, write
    #
    #    from alframework.tools.geometry import random_rotation_matrix
    #    import random
    #    from copy import deepcopy

    # Every draw comes from this ID's generator, so the same ID and seed give the same box.
    rng = builder_rng(builder_config, moleculeid)
    cell_shape = [rng.uniform(dim[0], dim[1]) for dim in cell_range]

    empty_system = MoleculesObject(Atoms(cell=cell_shape, pbc=bool(periodic)), moleculeid)

    molecule_library, mols = readMolFiles(molecule_library_dir)

    solute_molecules = list(solute_molecule_options[int(rng.integers(len(solute_molecule_options)))])

    feed_parameters = {'solute_molecules': solute_molecules, 'density': rng.uniform(Rrange[0], Rrange[1])}

    input_parameters = build_input_dict(condensed_phase_builder,
                                        [{"start_system": empty_system, "molecule_library": molecule_library,
                                          "rng": rng},
                                         feed_parameters,
                                         builder_config]
                                        )

    system = condensed_phase_builder(**input_parameters)
    assert isinstance(system, MoleculesObject), 'system must be an instance of MoleculesObject'

    return system


@alf_task('builder')
def simple_multi_condensed_phase_builder_task(moleculeids, builder_config, molecule_library_dir, cell_range,
                                              solute_molecule_options, Rrange, periodic=False):
    """Multi condensed phase builder task that will be fed to the sampler.

    Args:
        moleculeids (str): List of strings that uniquely identifies a system in the database.
        builder_config (dict): Dictionary that stores the config parameters of the builder.
        molecule_library_dir (str): Path of the molecule library directory.
        cell_range (list): A (3,2) list with the x, y, and z ranges for the cell size [min, max].
        solute_molecule_options (list): List of lists detailing sets of solutes.
        Rrange (list): Density range [density_min, density_max].
        periodic (bool): If True, each structure is a periodic box. The default, False, as on ALF main, packs the
            molecules as a cluster inside the cell.

    Returns:
        (list): A list of objects from MoleculesObject.
    """
    #    import glob
    #    import random
    #    import os
    #    import numpy as np
    #    import json
    #
    #    import ase
    #    from ase import Atoms
    #    from ase import neighborlist
    #    from ase.geometry.cell import complete_cell
    #    from ase.io import read, write
    #
    #    from alframework.tools.geometry import random_rotation_matrix
    #    import random
    #    from copy import deepcopy

    molecule_library, mols = readMolFiles(molecule_library_dir)
    system_list = []

    for moleculeid in moleculeids:
        rng = builder_rng(builder_config, moleculeid)
        cell_shape = [rng.uniform(dim[0], dim[1]) for dim in cell_range]

        empty_system = MoleculesObject(Atoms(cell=cell_shape, pbc=bool(periodic)), moleculeid)

        feed_parameters = {'solute_molecules': list(solute_molecule_options[
                               int(rng.integers(len(solute_molecule_options)))]),
                           'density': rng.uniform(Rrange[0], Rrange[1])}

        input_parameters = build_input_dict(condensed_phase_builder,
                                            [{"start_system": empty_system, "molecule_library": molecule_library,
                                              "rng": rng},
                                             feed_parameters, builder_config])

        system = condensed_phase_builder(**input_parameters)
        assert isinstance(system, MoleculesObject), 'system must be an instance of MoleculesObject'
        system_list.append(system)

    return system_list


@alf_task('builder')
def TiAl_builder_task(moleculeid, target_num_atoms, min_distance, box_length_range, builder_config=None):
    """Atomic system task that will be fed to the sampler.

    Args:
        moleculeid (str): Unique identifier of the atomic system in the database.
        target_num_atoms (int): Targeted total number of atoms in the system.
        min_distance (float): Minimum absolute distance between any two atoms [Angstroms].
        box_length_range (list): A list containing the minimum and maximum simulation box length [Angstroms].
        builder_config (dict): Optional builder settings; its ``seed`` (default 0) and the ID seed every draw.

    Returns:
        (MoleculesObject): A MoleculesObject representing the system.

    """
    rng = builder_rng(builder_config, moleculeid)  # Its seed and the ID give the same system every time.
    box_length = rng.uniform(min(box_length_range), max(box_length_range))
    num_Ti = int(rng.integers(0, target_num_atoms + 1))

    atomic_system = {'Ti': num_Ti, 'Al': target_num_atoms - num_Ti}
    coords = construct_simulation_box(atomic_system, min_distance, box_length, max_tries=25, scale_coords=False,
                                      rng=rng)

    atoms_type_list = []
    for k, v in atomic_system.items():
        atoms_type_list.extend([k] * v)

    ase_atoms = ase.Atoms(atoms_type_list, coords, pbc=True, cell=np.diag([box_length] * 3))

    return MoleculesObject(ase_atoms, moleculeid)
