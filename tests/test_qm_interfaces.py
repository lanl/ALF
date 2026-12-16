"""QM labeling interfaces: ORCA, Q-Chem, and ASE calculators, and the charge and multiplicity check
(``alframework.tools.molecules.checked_state``) that every molecular labeler and the defect builders share.

No QM programs run: these check input files, output parsing, and task wrappers against fixed
outputs. Tests for further QM interfaces belong here.
"""

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces.legacy import orca5_interface, qchem_DFT_interface
from alframework.qm_interfaces.legacy.orca5_interface import orcaGenerator
from alframework.qm_interfaces.legacy.qchem_DFT_interface import qchemGenerator
from alframework.tools.molecules import MoleculesObject
from tests.helpers.ase_qm import executable
from tests.helpers.interface_checks import (
    check_energy_force_results,
    check_molecule_result,
    check_task_convergence,
)


def write_orca_outputs(path):
    (path / "orca.engrad").write_text(
        """The current total energy in Eh
#
-2.500000
#
The current gradient in Eh/bohr
#
0.100000
0.200000
0.300000
0.400000
0.500000
0.600000
#
"""
    )
    (path / "orca.log").write_text(
        """SCF CONVERGED AFTER 6 CYCLES
TOTAL RUN TIME: 0 days
HIRSHFELD ANALYSIS
header
SPIN\x20\x20
  0 H 0.10 0.01
  1 H 0.20 0.02
TOTAL
"""
    )
    (path / "orca_property.txt").write_text(
        """Electric_Properties
header
Total Dipole moment:

    X 1.0
    Y 2.0
    Z 3.0
---------------------
Electric_Properties
header
Total quadrupole moment

    XX 1.0 0.1 0.2
    YY 0.1 2.0 0.3
    ZZ 0.2 0.3 3.0
# --------------
Total Something Energy: -2.4
"""
    )


def test_orca_writes_input_reads_output(tmp_path):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    generator = orcaGenerator(
        scratch_path=str(tmp_path) + "/",
        nproc=2,
        orcainput="engrad HF",
        orcablocks="%maxcore 100",
    )

    generator.write_orca_input(atoms, charge=0, multiplicity=1, job_path=str(tmp_path) + "/", filename="orca.inp")
    input_text = (tmp_path / "orca.inp").read_text()
    assert "! engrad HF" in input_text
    assert "%pal nproc 2 end" in input_text
    assert "* xyzfile 0 1 input.xyz" in input_text

    write_orca_outputs(tmp_path)
    assert generator.check_normal_termination(str(tmp_path / "orca.log"))
    parsed = generator.parse_output(
        str(tmp_path) + "/",
        "orca",
        natom=2,
        properties=["energy", "forces", "dipole", "quadrupole", "hirshfeld", "hirshfeld_spin"],
    )

    assert parsed["energy"] == -2.5
    np.testing.assert_allclose(parsed["forces"], -np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
    np.testing.assert_allclose(parsed["dipole"], [1.0, 2.0, 3.0])
    assert parsed["quadrupole"].shape == (3, 3)
    np.testing.assert_allclose(parsed["hirshfeld"], [0.10, 0.20])
    np.testing.assert_allclose(parsed["hirshfeld_spin"], [0.01, 0.02])


@pytest.mark.science
@pytest.mark.parametrize(
    "unit,energy_scale,force_scale",
    [
        ({"energy": "hartree", "length": "bohr"}, 1.0, 1.0),
        ({"energy": "ev", "length": "angstrom"}, 27.2113834, 27.2113834 / 0.5291772083),
    ],
    ids=["hartree_bohr", "ev_angstrom"],
)
def test_orca_parser_converts_units(tmp_path, unit, energy_scale, force_scale):
    write_orca_outputs(tmp_path)
    generator = orcaGenerator(unit=unit)

    parsed = generator.parse_output(str(tmp_path) + "/", "orca", natom=2, properties=["energy", "forces"])

    assert parsed["energy"] == -2.5 * energy_scale
    np.testing.assert_allclose(parsed["forces"], -np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]) * force_scale)


def test_incomplete_orca_log_counts_as_failed(tmp_path):
    log = tmp_path / "orca.log"
    log.write_text("SCF CONVERGED AFTER 6 CYCLES\n")

    assert not orcaGenerator().check_normal_termination(str(log))


def test_legacy_orca_scf_energy_is_the_scf_energy_not_the_total(tmp_path):
    """Synthetic property file in which the SCF and total energies differ, as with a correlated method."""
    write_orca_outputs(tmp_path)
    (tmp_path / "orca_property.txt").write_text("   SCF Energy:     -8.000000\n   Total Energy:     -9.000000\n")
    parsed = orcaGenerator().parse_output(str(tmp_path) + "/", "orca", natom=2, properties=["SCF_energy"])
    assert parsed["SCF_energy"] == -8.0


def _orca_run(tmp_path, exit_code=0, write=("orca.engrad", "orca.log", "orca_property.txt")):
    """A stand-in ORCA that writes the named result files of write_orca_outputs, then exits with exit_code."""
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    write_orca_outputs(source)
    copies = "".join(f"shutil.copy({str(source / name)!r}, {name!r})\n" for name in write)
    return executable(tmp_path, f"import shutil, sys\n{copies}sys.exit({exit_code})\n")


@pytest.mark.parametrize("exit_code, write", [
    (1, ("orca.engrad", "orca.log", "orca_property.txt")),
    (0, ("orca.log",)),
], ids=["failed-exit", "no-gradient-file"])
def test_legacy_orca_never_reads_a_previous_attempts_result_files(tmp_path, h2_atoms, exit_code, write):
    """A rerun in the same scratch directory must not pass off the earlier attempt's gradient as its own."""
    job = tmp_path / "job"
    job.mkdir()
    write_orca_outputs(job)
    generator = orcaGenerator(scratch_path=str(job) + "/", nproc=1, orca_command=_orca_run(tmp_path, exit_code, write),
                              orcainput="engrad HF")
    assert generator.single_point(h2_atoms, properties=["energy", "forces"]) == {"converged": False}
    good = orcaGenerator(scratch_path=str(job) + "/", nproc=1, orca_command=_orca_run(tmp_path), orcainput="engrad HF")
    assert good.single_point(h2_atoms, properties=["energy", "forces"])["energy"] == -2.5


def test_legacy_orca_fails_a_truncated_gradient_or_a_missing_property(tmp_path, h2_atoms):
    command = _orca_run(tmp_path)
    engrad = tmp_path / "source" / "orca.engrad"
    engrad.write_text(engrad.read_text().replace("0.600000\n", ""))
    generator = orcaGenerator(scratch_path=str(tmp_path / "job") + "/", nproc=1, orca_command=command,
                              orcainput="engrad HF")
    assert generator.single_point(h2_atoms, properties=["energy", "forces"]) == {"converged": False}
    assert generator.single_point(h2_atoms, properties=["CORR_energy"]) == {"converged": False}


def test_legacy_orca_refuses_a_periodic_structure(tmp_path, h2_atoms):
    periodic = h2_atoms.copy()
    periodic.set_cell([5.0] * 3)
    periodic.pbc = True
    with pytest.raises(ValueError, match="nonperiodic"):
        orcaGenerator(scratch_path=str(tmp_path) + "/").single_point(periodic)


def test_qchem_input_file_is_correct(tmp_path):
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.7, 0.7], [0.0, -0.7, 0.7]])
    generator = qchemGenerator(scratch_path=str(tmp_path), qcheminput="JOBTYPE FORCE", qchemblocks="$pcm\n$end")
    input_path = tmp_path / "qchem.in"

    generator.write_qchem_input(atoms, charge=-1, mult=2, filename=str(input_path))

    text = input_path.read_text()
    assert "$molecule\n-1 2\n" in text
    assert "8 0.0 0.0 0.0" in text
    assert "1 0.0 0.7 0.7" in text
    assert "$rem\nJOBTYPE FORCE\n$end" in text


def test_orca_double_run_averages_results(tmp_path, monkeypatch, h2_atoms):

    responses = iter(
        [
            {"energy": -1.0, "forces": np.zeros((2, 3)), "converged": True},
            {"energy": -1.2, "forces": np.ones((2, 3)) * 0.2, "converged": True},
        ]
    )

    def fake_single_point(self, molecule, properties=None, **state):
        return next(responses)

    monkeypatch.setattr(orca5_interface.orcaGenerator, "single_point", fake_single_point)

    task_func = getattr(
        orca5_interface.orca_double_calculator_task, "func", orca5_interface.orca_double_calculator_task
    )
    result = task_func(
        MoleculesObject(h2_atoms, "h2"),
        {
            "ncpu": 1,
            "orca_env_file": None,
            "QM_run_command": "orca",
            "orcasimpleinput": "HF",
            "orcablocks": "",
            "Ediff": 0.25,
            "Fdiff": 0.25,
        },
        str(tmp_path),
        {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]},
    )

    check_molecule_result(result, natoms=2, required_properties=["energy", "forces"])
    check_task_convergence(result, True)
    assert result.get_results()["energy"] == -1.1
    np.testing.assert_allclose(result.get_results()["forces"], np.ones((2, 3)) * 0.1)


def test_qchem_task_stores_results(tmp_path, monkeypatch, water_atoms):

    expected = {"energy": -10.0, "forces": np.zeros((3, 3)), "converged": True}

    def fake_single_point(self, molecule, charge=0, mult=1, prefix="qchem", properties=None):
        assert charge == 0
        assert mult == 1
        assert prefix == "qchem"
        return expected

    monkeypatch.setattr(qchem_DFT_interface.qchemGenerator, "single_point", fake_single_point)
    task_func = getattr(
        qchem_DFT_interface.qchem_dft_calculator_task, "func", qchem_DFT_interface.qchem_dft_calculator_task
    )

    result = task_func(
        MoleculesObject(water_atoms, "water"),
        ncpu=1,
        qchem_env_file=None,
        QM_run_command="qchem",
        rem="JOBTYPE FORCE",
        qchemblocks="",
        QM_scratch_dir=str(tmp_path),
        properties_list={"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]},
    )

    check_molecule_result(result, natoms=3, required_properties=["energy", "forces"])
    check_task_convergence(result, True)
    check_energy_force_results(result.get_results(), natoms=3)
    assert result.get_results() == expected


ORCA_CONFIG = {"ncpu": 1, "orca_env_file": None, "QM_run_command": "orca", "orcasimpleinput": "HF", "orcablocks": "",
               "Ediff": 0.25, "Fdiff": 0.25}


def test_legacy_orca_writes_the_structures_charge_and_multiplicity(tmp_path, monkeypatch, h2_atoms):
    written = []
    monkeypatch.setattr(orca5_interface.orcaGenerator, "write_orca_input",
                        lambda self, atoms, charge, multiplicity, *args, **kwargs: written.append((charge, multiplicity)))
    monkeypatch.setattr(orca5_interface.orcaGenerator, "check_normal_termination", lambda self, path: False)
    monkeypatch.setattr(orca5_interface.os, "system", lambda command: 0)
    ion = MoleculesObject(h2_atoms, "h2-cation")
    ion.update_metadata({"charge": 1, "mult": 2})
    task = getattr(orca5_interface.orca_calculator_task, "func", orca5_interface.orca_calculator_task)
    task(ion, ORCA_CONFIG, str(tmp_path), {"energy": ["energy", "system", 1.0]})
    task(MoleculesObject(h2_atoms.copy(), "h2"), ORCA_CONFIG, str(tmp_path), {"energy": ["energy", "system", 1.0]})
    assert written == [(1, 2), (0, 1)]


@pytest.mark.parametrize("failed", [0, 1])
def test_legacy_orca_double_run_reports_a_failed_run_instead_of_raising(tmp_path, monkeypatch, h2_atoms, failed):
    runs = [{"energy": -1.0, "forces": np.zeros((2, 3)), "converged": True} for _ in range(2)]
    runs[failed] = {"converged": False}
    responses = iter(runs)
    monkeypatch.setattr(orca5_interface.orcaGenerator, "single_point",
                        lambda self, molecule, properties=None, **state: next(responses))
    task = getattr(orca5_interface.orca_double_calculator_task, "func", orca5_interface.orca_double_calculator_task)
    result = task(MoleculesObject(h2_atoms, "h2"), ORCA_CONFIG, str(tmp_path),
                  {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]})
    assert not result.check_convergence()
    assert ("first", "second")[failed] in result.get_metadata()["qm_error"]


def test_legacy_orca_reads_the_correlation_energy(tmp_path):
    generator = orcaGenerator(scratch_path=str(tmp_path) + "/")
    (tmp_path / "orca.engrad").write_text("")
    (tmp_path / "orca_property.txt").write_text("SCF Energy:   -1.0\nCorrelation Energy:   -0.25\nTotal Energy:   -1.25\n")
    (tmp_path / "orca.log").write_text("")
    values = generator.parse_output(str(tmp_path) + "/", "orca", 2, ["CORR_energy"])
    assert values["CORR_energy"] == pytest.approx(-0.25 * generator.E_unit)



def _pyscf_state(atoms):
    from alframework.qm_interfaces.pyscf.calculator import _molecule_state
    return _molecule_state(atoms, {'charge': 0, 'multiplicity': 1})


def _coupled_cluster_state(atoms):
    pytest.importorskip('pyscf')
    from alframework.qm_interfaces.pyscf.coupled_cluster import CoupledClusterCalculator
    # The state is checked before PySCF builds anything, so this is used only for refused states.
    CoupledClusterCalculator(method='ccsd', basis='sto-3g', reference='unrestricted').calculate(atoms, ['energy'])


def _orca_and_qchem_state(atoms):
    from alframework.qm_interfaces.ase.generic import _state
    return _state(atoms, 0, 1)


def _teacher_state(atoms):
    from alframework.qm_interfaces.teacher_interface import _unsupported
    from alframework.tools.molecules import MoleculesObject
    from tests.helpers.teachers import ScriptedTeacher
    molecule = MoleculesObject(atoms, 'h2')
    molecule.update_metadata(dict(atoms.info))
    settings = {'allow_periodic': False, 'compute_stress': False}
    reason = _unsupported(ScriptedTeacher({'charge_spin': True}), molecule, settings)
    if reason:
        raise ValueError(reason)


def _defect_builder_state(atoms):
    from alframework.builders.point_defects import check_multiplicity, electronic_state
    charge, mult = electronic_state(dict(atoms.info))
    check_multiplicity(atoms, charge, mult)


CHECKS = [_pyscf_state, _coupled_cluster_state, _orca_and_qchem_state, _teacher_state, _defect_builder_state]
REFUSED = [({'mult': 5}, 'Multiplicity 5 is impossible with 2 electrons'),
           ({'charge': 0.9}, 'charge must be an integer; received 0.9'),
           ({'mult': True}, 'must be a positive integer; received True')]


@pytest.mark.parametrize('check', CHECKS, ids=lambda check: check.__name__.strip('_'))
@pytest.mark.parametrize('state, refusal', REFUSED, ids=['impossible_mult', 'fractional_charge', 'boolean_mult'])
def test_every_molecular_labeler_and_builder_refuses_the_same_charge_and_multiplicity(check, state, refusal):
    """The PySCF calculator once truncated a charge of 0.9 to 0 and took True as a multiplicity of 1."""
    with pytest.raises(ValueError, match=refusal):
        check(Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]], info=state))


@pytest.mark.parametrize('check', [c for c in CHECKS if c is not _coupled_cluster_state],
                         ids=lambda check: check.__name__.strip('_'))
def test_every_molecular_labeler_and_builder_accepts_a_triplet_h2(check):
    """Neutral H2 can be a triplet; a check that returns the state returns the structure's own. Coupled cluster
    would run a calculation for an accepted state, so it is covered by the refusals."""
    state = check(Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]], info={'mult': 3}))
    assert state is None or tuple(state) == (0, 3)
