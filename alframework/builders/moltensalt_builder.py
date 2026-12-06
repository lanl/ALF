"""Charge-neutral random systems of ions or atoms, such as molten salts, for :func:`atomic_system_task`.

:func:`create_atomic_system` draws how many atoms of each element a system has, so that the charges in
``atom_charges`` sum to zero. :func:`construct_simulation_box` places them at random in a cubic box, at least
``min_distance`` apart under periodic boundaries (:func:`to_mic`), and :func:`atomic_system_builder` returns the
result as ASE atoms. :func:`atomic_system_task` is the builder task: it draws the box length from ``box_length_range``
and seeds every draw from ``builder_config``'s ``seed`` and the molecule ID, so the same ID gives the same system.
:func:`validate_atomic_system_config` checks its settings at startup.

The charges are integer formal charges in e. Species with charge 0, such as a dissolved metal, are drawn only while
the system is neutral, so they never balance a charge. The placement is random under one minimum distance for every
pair, whatever the species and charges, so the structures are starting points for sampling, not equilibrated melts.
Because the box length is drawn independently of the composition, the density varies from structure to structure;
choose ``box_length_range`` for the densities to sample.

:mod:`alframework.builders.builders` imports these names too, so configurations that name
``alframework.builders.builders.atomic_system_task`` keep working.
"""
import random
from itertools import product

import ase
import numpy as np
from ase.data import atomic_masses, atomic_numbers

from alframework.builders.rng import builder_rng
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task


def create_atomic_system(atom_charges, target_num_atoms, rng=None):
    """Create a neutral atomic system.

    Sometimes it will be impossible to have exactly ``target_num_atoms`` atoms in the system, because of the random
    way the atoms are chosen; the count can end one below the target or a few above it.

    Args:
      atom_charges (dict): Element symbols as keys and their integer formal charges (in e) as values.
      target_num_atoms (int): Targeted number of atoms to have in the system.
      rng (numpy.random.Generator): Draws every choice when given; otherwise Python's global generator.

    Returns:
      (dict): A dictionary where the keys are the atom types in the system and the corresponding values the number of
              each atom type in the system.

    """
    choose = random.choice if rng is None else (lambda options: options[int(rng.integers(len(options)))])
    total_charge = 0
    # The species keep atom_charges' order. A set's order of strings changes with each process's hash seed, which
    # would give the same seed and molecule ID a different system in each run.
    atom_types = list(atom_charges)
    atomic_system = {el: 0 for el in atom_types}

    anions = [atom for atom in atom_types if atom_charges[atom] < 0]
    cations = [atom for atom in atom_types if atom_charges[atom] > 0]
    if bool(anions) != bool(cations):
        raise ValueError(f'atom_charges {atom_charges!r} needs both a positive and a negative species to make a '
                         f'neutral system, or only neutral species.')
    # Neutral species are drawn only while the system is neutral, so they never balance a charge.
    max_anion_charge = min(atom_charges[anion] for anion in anions) if anions else 0  # anions are negative
    max_cation_charge = max(atom_charges[cation] for cation in cations) if cations else 0

    while True:
        # Picking a random atom
        if total_charge == 0:
            atom = choose(atom_types)
        else:
            atom = choose(anions) if total_charge > 0 else choose(cations)
        atomic_system[atom] += 1
        total_charge += atom_charges[atom]

        # We want the charges to always be at most as negative as the most positive cation or as positive as the most
        # negative anion. The reason for this is because when the number of atoms in 'atomic_system' is close to the
        # targeted number of atoms, we can always fix the total charge without having to put a lot of atoms.
        if total_charge > 0 and total_charge > abs(max_anion_charge):
            while total_charge > abs(max_anion_charge):
                balance_atom = choose(anions)
                atomic_system[balance_atom] += 1
                total_charge += atom_charges[balance_atom]

        elif total_charge < 0 and abs(total_charge) > max_cation_charge:
            while abs(total_charge) > max_cation_charge:
                balance_atom = choose(cations)
                atomic_system[balance_atom] += 1
                total_charge += atom_charges[balance_atom]

        # Checking if the number of atoms in the system is close to the targeted number of atoms.
        current_num_atoms = sum(atomic_system.values())
        if current_num_atoms >= (target_num_atoms - 1):
            if total_charge != 0:
                candidates = list(filter(lambda at: atom_charges[at] == -total_charge, atom_types))
                # If the anion/cation charges spectrum us "gapped" e.g. {-1,-3} then there is a chance that the total
                # charge will be, for instance, +2 and no single atom will neutralize it, so candidates will be empty.
                if candidates:
                    balance_atom = choose(candidates)
                    atomic_system[balance_atom] += 1
                    total_charge += atom_charges[balance_atom]

        if total_charge == 0 and current_num_atoms >= (target_num_atoms-1):
            break

    # Keeping only the elements whose frequency is greater than zero
    atomic_system = {atom_type: atomic_system[atom_type]
                     for atom_type in atom_charges.keys() if atomic_system[atom_type] > 0}

    return atomic_system


def to_mic(r_ij, box_length):
    """Impose minimum image convention (MIC) on the array containing the distances between atoms.

    Args:
        r_ij (ndarray): A (n_atoms, 3) matrix r_ij = r_i - r, or a (n_atoms, n_atoms, 3) array containing all r_i - r.
        box_length (float): Length of cubic cell.

    Returns:
        (ndarray): Distances under MIC.
    """
    return r_ij - box_length * np.round(r_ij/box_length)


def construct_simulation_box(atomic_system, min_distance, box_length=None, density=None, scale_coords=True,
                             max_iter=30, max_tries=25, rng=None):
    """Constructs an initial configuration for the given atomic system respecting the imposed constraints.

    Given a dictionary containing the atomic species and their charges, a random configuration of the system is
    constructed respecting the constraints (desired density (g/cm^3), box length, minimum distance between atoms).
    The atoms are randomly placed in the simulation box.

    Args:
        atomic_system (dict): A dictionary where the keys are the atom types and the values the corresponding number
                              of this atom type to be placed in the box.
        min_distance (float): Minimum absolute distance between any two atoms in Angstroms.
        box_length (float): Length of the cubic box.
        density (float): Density of the atomic system in g/cm^3.
        scale_coords (bool): Scales distances by the box length such that all coordinates are now between [0,1].
        max_iter (int): Maximum number of tries to place an atom in a specific grid.
        max_tries (int): Maximum number of tries to rerun the algorithm and try to fit the atoms that are missing to
                         reach the desired number of atoms.
        rng (numpy.random.Generator): Draws every placement when given, so the same generator gives the same box.

    Returns:
        (ndarray): A (N,3) array where 'N' is the total number of atoms in the system.
    """
    rng = np.random.default_rng() if rng is None else rng
    # The box volume is defined by the number of atoms, their type, and the desired density.
    if box_length is None and density is None:
        raise ValueError('construct_simulation_box needs either box_length (Angstroms) or density (g/cm^3).')

    if box_length is None: # Estimate box length from the desired density
        mass_system = sum([atomic_masses[atomic_numbers[atom_type]] * n_atoms / 6.022e23
                           for atom_type, n_atoms in atomic_system.items()]) # [g]
        box_volume = (mass_system / density * 1e24) # [Angstrom^3]
        box_length = box_volume ** (1/3) # [Angstrom]

    n_atoms = sum(atomic_system.values())

    N = int(box_length // min_distance)
    grid_spacing = box_length / N
    grid = np.arange(0, box_length, grid_spacing)

    if N**3 <= (n_atoms * 1.1):
        raise ValueError(f'Density is too high, there is no way or it will take a very long time to place {n_atoms} atoms '
                         f'in a box length of {box_length:.2f} given that each atom must be {min_distance} apart')

    # Creating a grid that when indexed by (i,j,k) returns the base coordinate at that point
    mesh_grid = np.array(np.meshgrid(grid, grid, grid)).T
    # Swapping axes such that meshgrid[a,b,c] corresponds to gridspacing * [a,b,c]
    mesh_grid = np.swapaxes(mesh_grid, 0, 2)
    mesh_grid = np.swapaxes(mesh_grid, 0, 1)
    occupied_mesh_grid = np.zeros_like(mesh_grid) # Will store the absolute position of each atom in the grid

    all_indices = np.indices((N,N,N)).T.reshape(-1,3)
    rng.shuffle(all_indices)
    available_indices = list(map(tuple, all_indices))
    occupied_indices = []

    aux_neighbors_idx = list(product((0,-1,1), (0,-1,1), (0,-1,1)))
    del aux_neighbors_idx[0] # Removing (0,0,0) since it is useless
    aux_neighbors_idx = np.array(aux_neighbors_idx)

    total_tries = 0

    while len(occupied_indices) < n_atoms:
        if not available_indices:
            # Refill 'available_indices' with the indices that are not occupied after a full sweep over all grid points.
            available_indices = set(map(tuple, all_indices.tolist())).difference(occupied_indices)
            total_tries += 1
            # This increase of 'max_iter' speeds the code because we are now trying harder to fit the remaining atoms
            # in the box for a given index, which may avoid calculating the neighbors and redoing the whole cycle.
            max_iter += 2
            if total_tries > max_tries:
                raise RuntimeError(f'Placed only {len(occupied_indices)} of {n_atoms} atoms at least min_distance '
                                   f'{min_distance} Angstroms apart in a {box_length:.2f} Angstrom box after '
                                   f'{max_tries} sweeps. Lower min_distance or target_num_atoms, or raise '
                                   f'box_length_range.')

        idx = available_indices.pop()
        neighbor_list = np.array(idx) + aux_neighbors_idx

        # Applying PBC to the neighbors
        neighbor_list[neighbor_list == -1] = N-1
        neighbor_list[neighbor_list == N] = 0

        # Getting only the coordinates of the occupied neighbors from the neighbor list since it suffices to check
        # distances for them (its redundant to check distances for a empty cells).
        i_neighbors, j_neighbors, k_neighbors = neighbor_list[:, 0], neighbor_list[:, 1], neighbor_list[:, 2]
        neighbors_coords = occupied_mesh_grid[tuple(i_neighbors), tuple(j_neighbors), tuple(k_neighbors)]
        occupied_neighbors_coords = neighbors_coords[np.any(neighbors_coords, axis=1)] # Empty grids have coords (0,0,0)

        # Trying to fit an atom at a random position in an available grid position
        for _ in range(max_iter):
            candidate_coord = mesh_grid[idx] + rng.uniform(0, grid_spacing, size=3)
            distances = np.linalg.norm(to_mic(candidate_coord - occupied_neighbors_coords, box_length), axis=1)
            if np.all(distances > min_distance):
                occupied_mesh_grid[idx] = candidate_coord
                occupied_indices.append(tuple(idx))
                break

    occupied_mesh_grid = occupied_mesh_grid.reshape(-1,3)
    coords = occupied_mesh_grid[np.any(occupied_mesh_grid, axis=1)]
    rng.shuffle(coords)

    if scale_coords:
        coords /= box_length

    return coords


def atomic_system_builder(atom_charges, target_num_atoms, min_distance, box_length, max_tries=25, scale_coords=False,
                          rng=None):
    """Builds the atomic system

    Args:
        atom_charges (dict): A dictionary where the keys are the atom types in the system and the corresponding values
                             the charge of each atom type.
        target_num_atoms (int): Targeted total number of atoms in the system.
        min_distance (float): Minimum absolute distance between any two atoms [Angstroms].
        box_length (float): Length of the box [Angstroms]
        max_tries (int): Maximum number of cycles in the atom placing algorithm
        scale_coords (bool): Determines whether to scale the coordinates by the box length or not.

    Returns:
        (ase.Atoms): ASE atoms object representing a random configuration of the atomic system.

    """
    atomic_system = create_atomic_system(atom_charges, target_num_atoms, rng=rng)
    coords = construct_simulation_box(atomic_system, min_distance, box_length, max_tries=max_tries,
                                      scale_coords=scale_coords, rng=rng)

    atoms_type_list = []
    for k, v in atomic_system.items():
        atoms_type_list.extend([k] * v)

    cell = np.diag([box_length] * 3)
    if scale_coords:
        return ase.Atoms(atoms_type_list, scaled_positions=coords, pbc=True, cell=cell)
    return ase.Atoms(atoms_type_list, coords, pbc=True, cell=cell)


def validate_atomic_system_config(config, master_config=None):
    """Check ``atomic_system_task``'s settings at startup, so a system that can't be built fails before the run."""
    charges = config.get('atom_charges')
    if not isinstance(charges, dict) or not charges:
        raise ValueError(f'atom_charges must map element symbols to formal charges, such as {{"Na": 1, "Cl": -1}}; '
                         f'got {charges!r}.')
    for element, charge in charges.items():
        if element not in atomic_numbers:
            raise ValueError(f'atom_charges names {element!r}, which is not an element symbol.')
        if isinstance(charge, bool) or not isinstance(charge, (int, np.integer)):
            raise ValueError(f'atom_charges[{element!r}] must be an integer formal charge; got {charge!r}.')
    if any(charge > 0 for charge in charges.values()) != any(charge < 0 for charge in charges.values()):
        raise ValueError(f'atom_charges {charges!r} needs both a positive and a negative species to make a neutral '
                         f'system, or only neutral species.')
    target = config.get('target_num_atoms')
    if isinstance(target, bool) or not isinstance(target, (int, np.integer)) or target < 1:
        raise ValueError(f'target_num_atoms must be a positive integer; got {target!r}.')
    min_distance = config.get('min_distance')
    if isinstance(min_distance, bool) or not isinstance(min_distance, (int, float)) or min_distance <= 0:
        raise ValueError(f'min_distance must be a positive distance in Angstroms; got {min_distance!r}.')
    lengths = config.get('box_length_range')
    if (not isinstance(lengths, (list, tuple)) or len(lengths) != 2
            or not all(isinstance(length, (int, float)) and not isinstance(length, bool) and length > 0
                       for length in lengths)):
        raise ValueError(f'box_length_range must be two positive box lengths in Angstroms, [min, max]; got '
                         f'{lengths!r}.')
    # construct_simulation_box places at most one atom per grid cell at least min_distance wide, and asks for 10%
    # spare cells; the smallest box must pass that check.
    cells = int(min(lengths) // min_distance) ** 3
    if cells <= target * 1.1:
        raise ValueError(f'box_length_range {list(lengths)!r} is too small for target_num_atoms {target} at '
                         f'min_distance {min_distance}: a {min(lengths)} Angstrom box has room for {cells} atoms '
                         f'and needs more than {target * 1.1:.0f}. Raise the smaller box length, or lower '
                         f'min_distance or target_num_atoms.')


@alf_task('builder', validate_config=validate_atomic_system_config)
def atomic_system_task(moleculeid, atom_charges, target_num_atoms, min_distance, box_length_range,
                       builder_config=None):
    """Atomic system task that will be fed to the sampler.

    Args:
        moleculeid (str): Unique identifier of the atomic system in the database.
        atom_charges (dict): A dictionary where the keys are the atom types in the system and the corresponding 
                             values are the charge of each atom type.
        target_num_atoms (int): Targeted total number of atoms in the system.
        min_distance (float): Minimum absolute distance between any two atoms [Angstroms].
        box_length_range (list): A list containing the minimum and maximum simulation box length [Angstroms].
        builder_config (dict): Optional builder settings; its ``seed`` (default 0) and the ID seed every draw.

    Returns:
        (MoleculesObject): A MoleculesObject representing the system.

    """
    rng = builder_rng(builder_config, moleculeid)  # Its seed and the ID give the same system every time.
    box_length = rng.uniform(min(box_length_range), max(box_length_range))

    ase_atoms = atomic_system_builder(atom_charges, target_num_atoms, min_distance, box_length, rng=rng)

    return MoleculesObject(ase_atoms, moleculeid)
