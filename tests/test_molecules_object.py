"""MoleculesObject: the container holding one structure with its results and metadata."""

import numpy as np
import pytest
from ase import Atoms

from alframework.tools.molecules import MoleculesObject, compare_chemical_composition


def water():
    return Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.7, 0.7], [0.0, -0.7, 0.7]])


def test_new_molecule_starts_unlabeled():
    atoms = water()
    molecule = MoleculesObject(atoms, "water-0")

    assert len(molecule) == 3
    assert repr(molecule) == "water-0"
    assert molecule.get_moleculeid() == "water-0"
    assert molecule.get_atoms() is atoms
    assert not molecule.check_stored_results()
    assert molecule.check_convergence() is None


def test_storing_without_replace_keeps_existing_values():
    molecule = MoleculesObject(water(), "water-0")

    molecule.store_results({"energy": -76.0, "forces": np.ones((3, 3))})
    molecule.store_results({"energy": -75.5, "dipole": np.zeros(3)}, replace=False)
    molecule.update_metadata({"source": "unit-test"})
    molecule.update_metadata({"source": "ignored", "sample": 1}, replace=False)
    molecule.set_converged_flag(True)

    assert molecule.get_results()["energy"] == -76.0
    assert "dipole" in molecule.get_results()
    assert molecule.get_metadata() == {"source": "unit-test", "sample": 1}
    assert molecule.check_stored_results()
    assert molecule.check_convergence() is True


def test_indexing_a_molecule_is_deprecated():
    molecule = MoleculesObject(water(), "water-0")

    with pytest.warns(DeprecationWarning):
        assert molecule[0] == "water-0"
    with pytest.raises(IndexError):
        molecule[3]


def test_atoms_can_be_appended_or_cleared():
    molecule = MoleculesObject(Atoms("H", positions=[[0.0, 0.0, 0.0]]), "h")

    molecule.append_atoms(Atoms("O", positions=[[0.0, 0.0, 1.0]]))
    assert molecule.get_atoms().get_chemical_formula() == "HO"

    molecule.update_atoms(None)
    assert molecule.get_atoms() is None


def test_same_composition_is_recognized():
    molecule_a = MoleculesObject(water(), "a")
    molecule_b = MoleculesObject(Atoms("H2O", positions=[[3, 0, 0], [4, 0, 0], [5, 0, 0]]), "b")

    assert compare_chemical_composition(molecule_a, molecule_b)
    assert "O0.0000000.0000000.000000" in molecule_a.get_system_signature()

    with pytest.raises(AssertionError):
        compare_chemical_composition(molecule_a, object())


def carbon_monoxide(symbols="CO", **atoms_options):
    return MoleculesObject(Atoms(symbols, positions=[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]], **atoms_options), "co")


def test_equal_molecules_hold_the_same_structure_whatever_their_id_or_labels():
    labeled = carbon_monoxide()
    labeled.store_results({"energy": -1.0})
    other = MoleculesObject(labeled.get_atoms().copy(), "another-id")
    assert labeled == other


@pytest.mark.parametrize("other", [
    carbon_monoxide("OC"),  # the elements swapped between the two positions
    carbon_monoxide(cell=[5.0, 5.0, 5.0], pbc=True),
    MoleculesObject(Atoms("CO2", positions=[[0, 0, 0], [1.16, 0, 0], [-1.16, 0, 0]]), "co2"),
], ids=["swapped_elements", "periodic_cell", "more_atoms"])
def test_different_structures_are_not_equal(other):
    assert carbon_monoxide() != other


def test_cells_count_for_periodic_structures():
    small, large = carbon_monoxide(cell=[5.0] * 3, pbc=True), carbon_monoxide(cell=[6.0] * 3, pbc=True)
    assert small != large
    assert carbon_monoxide(cell=[5.0] * 3) == carbon_monoxide(cell=[6.0] * 3)  # A molecule's box doesn't count.


def test_a_molecule_is_not_equal_to_another_type():
    assert carbon_monoxide() != "co" and carbon_monoxide() not in [None, 1]
