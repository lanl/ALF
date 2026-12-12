"""The record of one structure as it moves through ALF, from builder to sampler to QM to storage."""
from ase import Atoms
import numpy as np
import warnings

from alframework.tools.config import integer

MOLECULE_ID = 'molecule_id'


def checked_state(numbers, charge, mult, mult_name='mult'):
    """Return a structure's ``charge`` and spin multiplicity ``mult`` as integers, after checking that its
    electrons allow them.

    The electrons are the atomic numbers' sum minus the charge. A multiplicity ``2S + 1`` needs ``mult - 1``
    unpaired electrons: no more than there are electrons, and of the same parity. Every electron is counted. An
    effective core potential removes an even number, so the parity holds, and a backend that uses one checks the
    valence count itself (PySCF's ``Mole.build``). Labelers of periodic cells that count valence electrons from
    pseudopotentials, VASP and Quantum ESPRESSO, keep their own state handling. ``mult_name`` is the setting's name
    in the error, such as ``multiplicity`` for the PySCF settings.
    """
    charge = integer(charge, 'charge')
    mult = integer(mult, mult_name, minimum=1)
    electrons = int(np.sum(numbers)) - charge
    if electrons < 0:
        raise ValueError(f'Charge {charge} removes more electrons than the structure has ({electrons + charge}).')
    if electrons < mult - 1 or (electrons - (mult - 1)) % 2:
        raise ValueError(f'Multiplicity {mult} is impossible with {electrons} electrons (charge {charge}).')
    return charge, mult

class MoleculesObject:
    """One structure: its atoms and ID, its labels once computed, whether they converged, and its metadata."""
    def __init__(self, atoms, moleculeid):
        """
        Args:
            atoms (ase.Atoms): ase Atoms object defining the chemical system of interest.
            moleculeid (str): Unique identifier of the system in the database.
        """
        assert isinstance(atoms, Atoms), 'The parameter atoms must be an ase.Atoms object'
        assert isinstance(moleculeid, str), 'The molecule id key must be a string.'

        self.atoms = atoms
        self._moleculeid = moleculeid
        self.converged = None # Tells whether the QM calculation converged
        self.qm_results = {} # Dict to store the QM calculation results
        self.metadata = {} # General metadata

    def __len__(self):
        """Length method, returns the number of atoms in the system."""
        return len(self.atoms)

    def __str__(self):
        """String method"""
        if self.atoms is not None:
            return f'System: {self.atoms.get_chemical_formula()}, Cell: {self.atoms.get_cell()}, ' \
                   f'QM results: {self.qm_results}, Converged: {self.converged}'
        else:
            return f'System: None, QM results: {self.qm_results}, Converged: {self.converged}'

    def __repr__(self):
        """Representation method"""
        return self._moleculeid

    def __eq__(self, other):
        """Whether two objects hold the same physical structure: the same element at each position, the same
        periodicity, and, when any direction is periodic, the same cell. The ID, results and metadata don't count."""
        if not isinstance(other, MoleculesObject):
            return NotImplemented
        first, second = self.atoms, other.atoms
        if len(first) != len(second) or not np.array_equal(first.numbers, second.numbers):
            return False
        if not np.array_equal(first.pbc, second.pbc):
            return False
        if first.pbc.any() and not np.allclose(first.cell.array, second.cell.array, atol=0, rtol=1e-6):
            return False
        return bool(np.allclose(first.positions, second.positions, atol=0, rtol=1e-6))

    # def __hash__(self):
    #     """Hash method"""
    #     return hash(self._moleculeid)

    def __getitem__(self, item):
        """Get item method, allows indexing of the molecule object to resemble the old implementation"""
        warnings.warn('Warning: molecule object indexing is being deprecated. Replace with get methods.',
                      DeprecationWarning)
        if item == 0:
            return self._moleculeid
        elif item == 1:
            return self.atoms
        elif item == 2:
            return self.qm_results
        else:
            raise IndexError('Index must be either 0, 1, or 2.')

    def get_moleculeid(self):
        """Get the moleculeid of the system"""
        return self._moleculeid

    def get_atoms(self):
        """Get the ase.Atoms object"""
        return self.atoms

    def update_atoms(self, new_atoms):
        """Update the atoms attribute

        This is necessary because when running MLMD we may find a new configuration of the system that the NNs
        disagree. Thus, we want to store this configuration to run QM. When we update to None it means that
        there was no configuration during the MLMD in which the ensemble of NNs disagreed.

        Args:
              new_atoms (ase.Atoms): Atoms object representing the new configuration or system.

        """
        assert isinstance(new_atoms, Atoms) or new_atoms is None, \
            'Parameter must be either an ase Atoms object or None'
        self.atoms = new_atoms

    def append_atoms(self, new_atoms):
        """Append atoms to the existing atomic system.

        Args:
            new_atoms (ase.Atoms): ase.Atoms object to append to the current system.

        """
        self.atoms.extend(new_atoms)

    def get_results(self):
        """Get the QM results"""
        return self.qm_results

    def store_results(self, results, replace=True):
        """Stores the QM results

        Args:
            results (dict): Dictionary containing the results of the QM calculations that we wish to store
            replace (bool): If True completely update self.qm_results including values of common keys, but if False only
                            the keys in 'results' that doesn't exist in self.qm_results are added.

        """
        assert isinstance(results, dict), 'The results must be stored as a dictionary'

        if replace:
            self.qm_results.update(results)
        else:
            new_keys = set(results).difference(self.qm_results)
            self.qm_results.update({k: results[k] for k in new_keys})

    def check_stored_results(self):
        """Checks if there is any QM result stored"""
        if self.qm_results:
            return True
        else:
            return False

    def get_metadata(self):
        """Get metadata"""
        return self.metadata

    def update_metadata(self, new_metadata, replace=True):
        """Updates the object metadata

        Args:
            new_metadata (dict): New metadata to be added.
            replace (bool): If True completely update self.metadata including values of common keys, but if False only
                            the keys in 'new_metadata' that doesn't exist in self.metadata are added.

        """
        assert isinstance(new_metadata, dict), 'The new metadata must be a dict'

        if replace:
            self.metadata.update(new_metadata)
        else:
            new_keys = set(new_metadata).difference(self.metadata)
            self.metadata.update({k: new_metadata[k] for k in new_keys})

    def check_convergence(self):
        """True if converged, False otherwise, and None if no QM calculation was performed yet"""
        return self.converged

    def set_converged_flag(self, convergence_flag):
        """Set the convergence flag.

        Args:
            convergence_flag (bool): Bool indicating whether the calculation converged or not.
        """
        assert isinstance(convergence_flag, bool), 'The convergence flag must be either True or False'
        self.converged = convergence_flag

    def get_system_signature(self):
        """Returns the system signature as a string.

        Returns:
            (str): String representing the system cell and the atoms types and coordinates.

        #TODO: Compute system moments of inertia and rotate the system so that the highest order moment points along
               the x-axis, midde moment point along y-axis and last moment points along z-axis.
        """
        atoms_list = self.atoms.get_chemical_symbols()
        coords = self.atoms.get_positions()
        atomic_numbers = self.atoms.get_atomic_numbers()
        idx_sorted = np.argsort(atomic_numbers)

        signature_cell = "".join([f'{el:.6f}-'for el in self.atoms.get_cell().flatten()])
        signature_atoms = "".join([atoms_list[i] + f'{coords[i,0]:.6f}{coords[i,1]:.6f}{coords[i,2]:.6f}'
                                   for i in idx_sorted])

        return signature_cell + signature_atoms


def compare_chemical_composition(system1, system2):
    """Check if two MoleculesObject instances have the same chemical composition

    Args:
        system1 (MoleculesObject): First object to be compared.
        system2 (MoleculesObject): Second object to be compared.

    Returns:
        (bool): True if the two systems have the same chemical composition.
    """
    assert isinstance(system1, MoleculesObject) and isinstance(system2, MoleculesObject), \
        'The given objects must be an instance of MoleculesObject'

    atomic_nums1 = np.sort(system1.atoms.get_atomic_numbers())
    atomic_nums2 = np.sort(system2.atoms.get_atomic_numbers())

    return np.array_equal(atomic_nums1, atomic_nums2)
