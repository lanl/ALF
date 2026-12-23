"""Coupled cluster composites with PySCF: settings, how terms combine, the filters, and one small real run.

Most tests replace the PySCF calculations with fixed terms, or its stability analysis with a scripted one, so they
check ALF's arithmetic, filters and reference following, not the quantum chemistry. The real run uses minimal
basis sets and only checks that ALF drives PySCF end to end.
"""
import numpy as np
import pytest
from ase import Atoms

pytest.importorskip("pyscf")
from pyscf.data import nist  # noqa: E402

from alframework.qm_interfaces.pyscf import coupled_cluster as module  # noqa: E402
from alframework.qm_interfaces.pyscf.coupled_cluster import (  # noqa: E402
    CoupledClusterCalculator, CoupledClusterScreenError, validate_coupled_cluster_settings)
from alframework.tools.molecules import MoleculesObject  # noqa: E402
from tests.helpers.ase_qm import label_with_ase  # noqa: E402
from tests.helpers.labels import PROPERTIES  # noqa: E402

CALCULATOR = "alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator"
COMPOSITE = {"method": "ccsd(t)", "basis": "dz", "corrections": [
    {"method": "ccsd", "basis": "tz", "from_basis": "dz", "max_force_eV_A": 5.0},
    {"method": "mp2", "basis": "qz", "from_basis": "tz", "max_force_eV_A": 1.0}]}
EV, EV_PER_A = float(nist.HARTREE2EV), float(nist.HARTREE2EV) / float(nist.BOHR)


def water(**info):
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])
    atoms.info.update(info)
    return atoms


#: A different value on every atom and axis, so a composite that mixes atoms or axes between its terms shows. The
#: largest magnitude is 1, so a term's largest force component is its ``value``.
PATTERN = np.array([[1.0, -0.9, 0.8], [-0.7, 0.6, -0.5], [0.4, 0.3, -0.2]])


def gradient(value):
    """A gradient, in Hartree/Bohr, whose forces are ``value * PATTERN`` eV/Å."""
    return -value * PATTERN / EV_PER_A


TERMS = {("ccsd(t)", "dz"): (-76.0, gradient(0.5)), ("ccsd", "dz"): (-75.9, gradient(0.2)),
         ("ccsd", "tz"): (-76.1, gradient(0.4)), ("mp2", "tz"): (-76.05, gradient(0.1)),
         ("mp2", "qz"): (-76.08, gradient(0.3))}


@pytest.fixture
def stand_in(monkeypatch):
    """Replace PySCF with fixed terms; ``state`` sets each run's ⟨S²⟩ and the restricted composite's terms."""
    state = {"spin_squared": {"dz": 0.0, "tz": 0.0, "qz": 0.0}, "restricted": None, "calls": []}

    def term_results(atoms, charge, mult, options, *, restricted, want_forces):
        state["calls"].append({"restricted": restricted, "want_forces": want_forces, "charge": charge, "mult": mult})
        terms = state["restricted"] if restricted else TERMS
        references = {basis: {"spin_squared": 0.0 if restricted else s2, "stability_follows": 0,
                              "frozen_orbitals": 1} for basis, s2 in state["spin_squared"].items()}
        return ({key: (energy, value if want_forces else None) for key, (energy, value) in terms.items()},
                references)

    monkeypatch.setattr(module, "term_results", term_results)
    return state


def calculate(atoms, properties=("energy", "forces"), **settings):
    calc = CoupledClusterCalculator(**dict(COMPOSITE, **settings))
    calc.calculate(atoms, list(properties))
    return calc


@pytest.mark.parametrize("settings,message", [
    ({"method": "ccsdt"}, "method must be one of"),
    ({"corrections": [{"method": "mp2", "basis": "tz"}]}, "needs method, basis and from_basis"),
    ({"corrections": [{"method": "mp2", "basis": "tz", "from_basis": "tz"}]}, "same basis set"),
    ({"corrections": [{"method": "mp2", "basis": "qz", "from_basis": "tz", "max_force_eV_A": -1}]},
     "max_force_eV_A must be a finite positive"),
    ({"reference": "restricted", "multiplicity": 3}, "needs a singlet"),
    ({"reference": "rohf"}, "reference must be one of"),
    ({"restricted_check": {"window": 0.1}}, "restricted_check may give"),
    ({"frozen_core": "yes"}, "frozen_core must be true or false"),
    ({"temperature": 300}, "Unknown coupled cluster settings"),
])
def test_coupled_cluster_settings_refuse_mistakes(settings, message):
    with pytest.raises(ValueError, match=message):
        validate_coupled_cluster_settings(settings)


def test_coupled_cluster_startup_checks_run_through_the_generic_task():
    from alframework.qm_interfaces.ase.generic import validate_ase_config

    validate_ase_config({"ASE_calculator": CALCULATOR, "input": COMPOSITE}, {"properties_list": PROPERTIES})
    with pytest.raises(ValueError, match="leave QM_run_command unset"):
        validate_ase_config({"ASE_calculator": CALCULATOR, "QM_run_command": "pyscf", "input": COMPOSITE})
    with pytest.raises(ValueError, match="does not implement"):
        validate_ase_config({"ASE_calculator": CALCULATOR, "input": COMPOSITE},
                            {"properties_list": dict(PROPERTIES, dipole=["dipole", "system", 1.0])})


def test_coupled_cluster_adds_each_correction_to_the_base_term(stand_in):
    calc = calculate(water())
    # E = CCSD(T)/DZ + (CCSD/TZ - CCSD/DZ) + (MP2/QZ - MP2/TZ), and the forces likewise.
    assert calc.results["energy"] == pytest.approx((-76.0 + (-76.1 + 75.9) + (-76.08 + 76.05)) * EV)
    np.testing.assert_allclose(calc.results["forces"], (0.5 + (0.4 - 0.2) + (0.3 - 0.1)) * PATTERN)
    assert [term["method"] for term in calc.metadata["cc_terms"]] == [m for m, _ in TERMS]
    assert calc.metadata["cc_restricted_check"] == {"ran": False}


def test_coupled_cluster_without_forces_computes_no_gradients(stand_in):
    calc = calculate(water(), properties=("energy",))
    assert "forces" not in calc.results and stand_in["calls"] == [
        {"restricted": False, "want_forces": False, "charge": 0, "mult": 1}]


def test_coupled_cluster_refuses_basis_sets_with_different_references(stand_in):
    stand_in["spin_squared"] = {"dz": 0.51, "tz": 0.22, "qz": 0.13}
    stand_in["restricted"] = {key: (energy - 1.0, value) for key, (energy, value) in TERMS.items()}
    with pytest.raises(CoupledClusterScreenError, match="⟨S²⟩ differs by 0.380"):
        calculate(water())
    calculate(water(), max_spin_contamination_difference=None)


def test_coupled_cluster_refuses_a_correction_with_large_forces(stand_in):
    corrections = [dict(COMPOSITE["corrections"][0]), dict(COMPOSITE["corrections"][1], max_force_eV_A=0.1)]
    with pytest.raises(CoupledClusterScreenError, match="mp2 correction from tz to qz has a 0.20 eV/Å"):
        calculate(water(), corrections=corrections)


@pytest.mark.parametrize("shift_eV,force_shift,kept", [
    (+0.05, 2.0, False),  # Near a crossing, and the forces disagree: refused.
    (+0.05, 0.5, True),   # Near a crossing, but the forces agree.
    (+0.50, 2.0, True),   # The restricted composite is well above: not near a crossing.
])
def test_coupled_cluster_restricted_check_refuses_structures_near_a_spin_crossing(stand_in, shift_eV, force_shift,
                                                                                kept):
    stand_in["spin_squared"] = {"dz": 0.30, "tz": 0.30, "qz": 0.30}
    stand_in["restricted"] = {key: (energy + shift_eV / EV, value - force_shift / EV_PER_A)
                              for key, (energy, value) in TERMS.items()}
    if kept:
        check = calculate(water()).metadata["cc_restricted_check"]
        assert check["ran"] and check["flagged"] is (shift_eV < 0.1)
    else:
        with pytest.raises(CoupledClusterScreenError, match="forces differ by 2.00 eV/Å"):
            calculate(water())
    assert [call["restricted"] for call in stand_in["calls"]] == [False, True]


def test_coupled_cluster_restricted_check_refuses_a_flagged_structure_without_forces(stand_in):
    stand_in["spin_squared"] = {"dz": 0.30, "tz": 0.30, "qz": 0.30}
    stand_in["restricted"] = TERMS
    with pytest.raises(CoupledClusterScreenError, match="no forces were computed"):
        calculate(water(), properties=("energy",))


@pytest.mark.parametrize("atoms,s2", [(water(), 0.0), (Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]]), 0.75)])
def test_coupled_cluster_restricted_check_skips_unbroken_singlets_and_open_shells(stand_in, atoms, s2):
    stand_in["spin_squared"] = {"dz": s2, "tz": s2, "qz": s2}
    if len(atoms) == 2:
        atoms.info["mult"] = 2
    calculate(atoms)
    assert [call["restricted"] for call in stand_in["calls"]] == [False]


def test_coupled_cluster_recalculates_when_the_electronic_state_changes(stand_in):
    atoms = water()
    atoms.calc = CoupledClusterCalculator(**COMPOSITE)
    atoms.get_forces()
    atoms.info.update(charge=1, mult=2)
    atoms.get_forces()
    assert [(call["charge"], call["mult"]) for call in stand_in["calls"]] == [(0, 1), (1, 2)]


def test_coupled_cluster_labels_molecules_only(stand_in, tmp_path):
    cell = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5] * 3, pbc=True), "cell")
    label_with_ase(cell, {"ASE_calculator": CALCULATOR, "input": COMPOSITE}, str(tmp_path), PROPERTIES)
    assert not cell.check_convergence() and "molecules only" in cell.metadata["qm_error"]


@pytest.mark.slow
@pytest.mark.real_qm(backend="pyscf")
def test_coupled_cluster_labels_a_molecule_through_the_generic_task(tmp_path):
    settings = {"method": "ccsd(t)", "basis": "sto-3g", "restricted_check": {"enabled": False},
                "corrections": [{"method": "ccsd", "basis": "6-31g", "from_basis": "sto-3g"},
                                {"method": "mp2", "basis": "6-31g*", "from_basis": "6-31g"}]}
    molecule = MoleculesObject(water(), "water")
    label_with_ase(molecule, {"ASE_calculator": CALCULATOR, "input": settings}, str(tmp_path), PROPERTIES)
    assert molecule.check_convergence(), molecule.metadata
    results, metadata = molecule.get_results(), molecule.get_metadata()
    assert np.isfinite(results["energy"]) and np.isfinite(results["forces"]).all()
    assert results["forces"].shape == (3, 3)
    terms = {(term["method"], term["basis"]): term["energy_eV"] for term in metadata["cc_terms"]}
    assert results["energy"] == pytest.approx(terms[("ccsd(t)", "sto-3g")] + terms[("ccsd", "6-31g")]
                                              - terms[("ccsd", "sto-3g")] + terms[("mp2", "6-31g*")]
                                              - terms[("mp2", "6-31g")])
    assert metadata["label_source"]["input"] == settings
    assert all(reference["frozen_orbitals"] == 1 for reference in metadata["cc_references"].values())


class _Reference:
    """A converged UHF stand-in: following an instability restarts its SCF from the unstable direction's density."""

    converged, mo_occ = True, None

    def __init__(self):
        self.started_from = []

    def make_rdm1(self, mo, occupations):
        return f"density from {mo}"

    def kernel(self, dm0=None):
        self.started_from.append(dm0)


def _stability(monkeypatch, unstable_checks):
    """PySCF's internal UHF stability check, reporting an instability for the first ``unstable_checks`` calls."""
    from pyscf.scf import stability

    checks = []

    def uhf_internal(mf, return_status, verbose):
        checks.append(len(checks))
        return f"direction-{len(checks)}", len(checks) > unstable_checks

    monkeypatch.setattr(stability, "uhf_internal", uhf_internal)
    return checks


def test_coupled_cluster_follows_instabilities_until_the_reference_is_stable(monkeypatch):
    """A stretched bond's UHF reference is followed along each instability to a broken-symmetry minimum. This checks
    ALF's following, with PySCF's stability analysis replaced; real stretched bonds are too fragile numerically to
    test across PySCF releases."""
    checks = _stability(monkeypatch, unstable_checks=2)
    options = dict(module.validate_coupled_cluster_settings({"method": "ccsd", "basis": "sto-3g"}))
    reference = _Reference()
    mf, follows = module._follow(reference, options, "UHF reference")
    assert mf is reference and follows == 2 and len(checks) == 3
    assert reference.started_from == ["density from direction-1", "density from direction-2"]


def test_coupled_cluster_refuses_a_reference_that_stays_unstable(monkeypatch):
    _stability(monkeypatch, unstable_checks=10)
    options = dict(module.validate_coupled_cluster_settings({"method": "ccsd", "basis": "sto-3g"}),
                   stability_max_follow=2)
    with pytest.raises(module.CoupledClusterError, match="still unstable after 2 follows"):
        module._follow(_Reference(), options, "UHF reference")
