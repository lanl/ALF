"""The legacy Q-Chem generator runs its configured command and labels only output it can fully read."""

import shlex
import sys

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces.legacy.qchem_DFT_interface import qchemGenerator
from tests.helpers.ase_qm import distinct_gradient, qchem_output

HARTREE_IN_EV = 27.2113834
BOHR_IN_ANGSTROM = 0.5291772083


def printing(text):
    return shlex.quote(sys.executable) + " -c " + shlex.quote(f"print({text!r})")


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("natoms", [2, 8])
def test_the_wrapper_runs_beside_its_input_with_the_environment_and_its_output_is_converted(tmp_path, natoms):
    script = tmp_path / "fake qchem.py"
    script.write_text("import os, sys\nfrom pathlib import Path\n"
                      'assert Path("qchem.in").exists()\n'
                      "assert Path(sys.argv[1]).is_dir()\n"
                      'assert os.environ["LOADED_FOR_QCHEM"] == "yes"\n'
                      f"print({qchem_output(natoms)!r})\n")
    environment = tmp_path / "load env.sh"
    environment.write_text("export LOADED_FOR_QCHEM=yes\n")
    calc = qchemGenerator(scratch_path=str(tmp_path / "scratch space"), store_path=str(tmp_path / "stored"),
                          qchem_command=shlex.quote(sys.executable) + " " + shlex.quote(str(script)),
                          qchem_env_file=str(environment), unit={"energy": "ev", "length": "angstrom"})
    # Neutral singlets; eight atoms span two of Q-Chem's six-atom gradient blocks.
    result = calc.single_point(Atoms("H" * natoms, positions=[[0, 0, 0.8 * i] for i in range(natoms)]))
    assert result["converged"]
    assert result["energy"] == pytest.approx(-2.5 * HARTREE_IN_EV)
    np.testing.assert_allclose(result["forces"], -distinct_gradient(natoms) * HARTREE_IN_EV / BOHR_IN_ANGSTROM)
    assert (tmp_path / "stored" / "qchem" / "qchem.out").exists()


@pytest.mark.parametrize("command,environment", [("exit 7", None), ("true", "missing.sh")])
def test_a_failed_command_or_environment_is_unconverged(tmp_path, command, environment):
    calc = qchemGenerator(scratch_path=str(tmp_path), qchem_command=command, qchem_env_file=environment)
    result = calc.single_point(Atoms("H"))
    assert not result["converged"] and "exited" in result["error"]


@pytest.mark.slow
@pytest.mark.parametrize("text", ["", "Total energy in the final basis set = -1",
                                  "Total energy in the final basis set = nan",
                                  "Gradient of SCF Energy\nheader\n1 nope"])
def test_missing_or_unreadable_output_is_unconverged(tmp_path, text):
    result = qchemGenerator(scratch_path=str(tmp_path), qchem_command=printing(text)).single_point(Atoms("H"))
    assert not result["converged"] and result["error"]


#: H2 along x, as sent, and as Q-Chem may report it.
SENT = np.array([[1.0, 2.0, 3.0], [1.74, 2.0, 3.0]])
ROTATED = np.array([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]])


@pytest.mark.slow
@pytest.mark.parametrize("printed, properties, converged", [
    (ROTATED, ["energy", "forces"], False), (SENT, ["energy", "forces"], True),
    (SENT - SENT.mean(axis=0), ["energy", "forces"], True),  # Moving the molecule changes no force.
    (ROTATED, ["energy"], True),
], ids=["rotated", "as_sent", "moved", "energy_only"])
def test_forces_in_a_frame_q_chem_rotated_are_not_a_label(tmp_path, printed, properties, converged):
    """Q-Chem rotates molecules to its standard orientation by default, and prints forces in that frame."""
    calc = qchemGenerator(scratch_path=str(tmp_path), qchem_command=printing(qchem_output(2, printed)))
    result = calc.single_point(Atoms("H2", positions=SENT), properties=properties)
    assert result["converged"] is converged
    if not converged:
        assert "Q-Chem rotated the molecule" in result["error"] and "NO_REORIENT TRUE" in result["error"]


def test_moments_need_the_origin_of_the_structure_sent():
    """A quadrupole, and an ion's dipole, depend on the origin as well."""
    from alframework.qm_interfaces.ase.qchem import require_input_frame

    moved = qchem_output(2, SENT - SENT.mean(axis=0))
    require_input_frame(moved, SENT)
    require_input_frame(qchem_output(2, SENT), SENT, same_origin=True)
    require_input_frame(qchem_output(2), SENT, same_origin=True)  # The output says nothing about its frame.
    with pytest.raises(ValueError, match="Q-Chem moved the molecule"):
        require_input_frame(moved, SENT, same_origin=True)
    with pytest.raises(ValueError, match="orientation of 1 atoms, not 2"):
        require_input_frame(qchem_output(2, SENT[:1]), SENT)


def test_the_legacy_qchem_task_refuses_methods_whose_energy_is_not_the_scf_energy():
    from alframework.qm_interfaces.legacy.qchem_DFT_interface import validate_qchem_dft_config

    validate_qchem_dft_config({"rem": "METHOD b3lyp\nBASIS 6-31g*\nJOBTYPE FORCE"})
    for rem in ("METHOD ccsd\nBASIS cc-pvdz", "method = mp2", "exchange hf\ncorrelation rimp2"):
        with pytest.raises(ValueError, match="SCF energy"):
            validate_qchem_dft_config({"rem": rem})


def test_the_legacy_qchem_task_refuses_a_periodic_structure(tmp_path):
    from alframework.qm_interfaces.legacy.qchem_DFT_interface import qchem_dft_calculator_task
    from alframework.tools.molecules import MoleculesObject

    periodic = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5] * 3, pbc=True), "h2")
    labeled = qchem_dft_calculator_task.func(periodic, 1, None, printing(qchem_output()), "METHOD b3lyp", "",
                                             str(tmp_path), {"energy": ["energy", "system", 1.0]})
    assert not labeled.check_convergence()
    assert "nonperiodic" in labeled.get_metadata()["qm_error"]
