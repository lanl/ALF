"""Quantum ESPRESSO through ASE's profile-based calculator, with a stand-in pw.x printing ASE's sample output."""
import numpy as np
import pytest
from ase import Atoms, units

from alframework.qm_interfaces.ase import espresso
from alframework.qm_interfaces.ase import generic as interface
from alframework.tools.molecules import MoleculesObject
from tests.helpers.ase_qm import EMT_CONFIG, executable, label_with_ase
from tests.helpers.labels import PROPERTIES

pytest.importorskip("ase.calculators.espresso")
from ase.test.fio.test_espresso import pw_output_text  # noqa: E402  A relaxation of a 3-atom Fe2H cell.

_LINES = pw_output_text.splitlines()
_END = "\n\n     JOB DONE.\n"
#: The first SCF of ASE's sample relaxation, ended as a single-point run ends: a synthetic fixture, since no pw.x
#: runs here.
SCF_OUTPUT = "\n".join(_LINES[:_LINES.index("     BFGS Geometry Optimization")]) + _END
SCF_ENERGY = -509.83425823 * units.Ry
#: Distinct forces on each atom and axis, in pw.x's Ry/Bohr, written over the sample's zero forces.
FORCES_RY_BOHR = np.array([[0.011, -0.022, 0.033], [-0.044, 0.055, -0.066], [0.077, 0.088, -0.099]])
FORCED_OUTPUT = SCF_OUTPUT
for _atom, _force in enumerate(FORCES_RY_BOHR):
    _zero = f"atom    {_atom + 1} type  {2 if _atom < 2 else 1}   force =     0.00000000    0.00000000    0.00000000"
    assert FORCED_OUTPUT.count(_zero) == 1
    FORCED_OUTPUT = FORCED_OUTPUT.replace(_zero, f"atom    {_atom + 1} type  {2 if _atom < 2 else 1}   force = "
                                          + "".join(f"{value:15.8f}" for value in _force))


def fe2h(name="fe2h", symbols="Fe2H", stretch=1.0):
    """The cell and atoms of the first geometry of ASE's sample pw.x output, in alat units of 5.355484 bohr."""
    alat = 5.355484 * units.Bohr
    atoms = Atoms(symbols, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]],
                  cell=np.diag([alat, 1.01 * alat, alat]) * stretch, pbc=True)
    return MoleculesObject(atoms, name)


def config(tmp_path, output=SCF_OUTPUT, **extra):
    output_path = tmp_path / "pw.out"
    output_path.write_text(output)
    output = output_path
    command = executable(tmp_path, f"import sys\nassert sys.argv[1:3][0] == '-in'\n"
                                   f"sys.stdout.write(open({str(output)!r}).read())\n")
    return dict({"ASE_calculator": "ase.calculators.espresso.Espresso", "QM_run_command": command,
                 "profile": {"pseudo_dir": str(tmp_path / "pseudo")},
                 "input": {"input_data": {"system": {"ecutwfc": 30}},
                           "pseudopotentials": {"Fe": "Fe.upf", "H": "H.upf"}}}, **extra)


@pytest.mark.science
@pytest.mark.slow
def test_a_profile_based_calculator_labels_through_its_profile(tmp_path):
    settings = config(tmp_path, FORCED_OUTPUT, kpoint_spacing_A_inv=0.5)
    obj = label_with_ase(fe2h(), settings, str(tmp_path / "scratch"), PROPERTIES)
    assert obj.check_convergence(), obj.metadata
    assert obj.get_results()["energy"] == pytest.approx(SCF_ENERGY)
    assert np.shape(obj.get_results()["forces"]) == (3, 3)
    np.testing.assert_allclose(obj.get_results()["forces"], FORCES_RY_BOHR * units.Ry / units.Bohr)
    written = (tmp_path / "scratch" / "fe2h" / "espresso.pwi").read_text()
    assert "tprnfor" in written and str(tmp_path / "pseudo") in written
    assert "K_POINTS automatic\n5 5 5  0 0 0" in written
    assert "Fe.upf" in written and "H.upf" in written
    # The label source records the method, not the machine's command or paths.
    source = obj.metadata["label_source"]
    assert source["input"] == settings["input"] and source["kpoint_spacing_A_inv"] == 0.5
    assert str(tmp_path) not in str(source)


@pytest.mark.science
@pytest.mark.slow
def test_a_constrained_structure_is_labeled_with_the_forces_on_every_atom(tmp_path):
    """ASE writes FixAtoms to pw.x as zero force multipliers (if_pos), which would zero the label's forces on fixed
    atoms; a builder's fixed layers belong to sampling, and the structure keeps them."""
    from ase.constraints import FixAtoms

    obj = fe2h()
    obj.atoms.set_constraint(FixAtoms(indices=[0]))
    label_with_ase(obj, config(tmp_path, FORCED_OUTPUT), str(tmp_path / "scratch"), PROPERTIES)
    assert obj.check_convergence(), obj.metadata
    positions = (tmp_path / "scratch" / "fe2h" / "espresso.pwi").read_text().split("ATOMIC_POSITIONS")[1]
    assert " 0 0 0" not in positions.split("K_POINTS")[0]
    assert [type(c).__name__ for c in obj.get_atoms().constraints] == ["FixAtoms"]
    # The fixed atom keeps its force: the label holds the calculator's results, not the constrained get_forces().
    np.testing.assert_allclose(obj.get_results()["forces"], FORCES_RY_BOHR * units.Ry / units.Bohr)


def _moved(obj):
    obj.atoms.positions[2, 0] += 0.5
    return obj


@pytest.mark.slow
@pytest.mark.parametrize("output, structure, message", [
    (SCF_OUTPUT.replace("convergence has been achieved in  23 iterations",
                        "convergence NOT achieved after  23 iterations: stopping"), fe2h(), "did not converge"),
    (SCF_OUTPUT.replace("JOB DONE.", ""), fe2h(), "JOB DONE"),
    (SCF_OUTPUT.replace("convergence has been achieved in  23 iterations", ""), fe2h(), "holds 0 SCF calculations"),
    (pw_output_text + _END, fe2h(), "holds 2 SCF calculations"),
    (SCF_OUTPUT.replace("JOB DONE.", "EXX self-consistency reached\n     JOB DONE."), fe2h(), "hybrid functional"),
    (SCF_OUTPUT, _moved(fe2h()), "positions"),
    (SCF_OUTPUT, fe2h(stretch=1.02), "cell"),
    (SCF_OUTPUT, fe2h(symbols="Co2H"), "species"),
], ids=["unconverged", "truncated", "no-converged-scf", "relaxation", "hybrid", "moved-atom", "other-cell",
        "other-species"])
def test_a_quantum_espresso_output_must_be_one_converged_scf_on_the_requested_structure(
        tmp_path, output, structure, message):
    """Synthetic pw.x outputs: an SCF that didn't converge, a run cut short, one that finished without reporting a
    converged SCF, a relaxation with an earlier converged SCF, a hybrid set by the pseudopotentials, and outputs for
    another geometry, cell or element than the structure sent."""
    settings = config(tmp_path, output)
    settings["input"]["pseudopotentials"]["Co"] = "Co.upf"
    obj = label_with_ase(structure, settings, str(tmp_path / "scratch"), PROPERTIES)
    assert not obj.check_convergence()
    assert message in obj.metadata["qm_error"], obj.metadata["qm_error"]


def test_vacuum_axes_and_molecules_in_a_box_get_one_point(tmp_path):
    settings = config(tmp_path, kpoint_spacing_A_inv=0.5)
    options = settings["input"]
    slab = fe2h().atoms
    meta = {"vacuum_axes": ["c"]}
    assert espresso.options_for_structure(options, slab, meta, settings, PROPERTIES)["kpts"] == [5, 5, 1]
    molecule = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8] * 3, pbc=False)
    assert espresso.options_for_structure(options, molecule, {}, settings, PROPERTIES).get("kpts") is None


def test_a_structure_s_charge_and_multiplicity_set_the_electrons(tmp_path):
    settings = config(tmp_path)
    molecule = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8] * 3, info={"charge": 1, "mult": 2})
    system = espresso.options_for_structure(settings["input"], molecule, {}, settings, PROPERTIES)["input_data"]["system"]
    assert system == {"ecutwfc": 30, "tot_charge": 1, "nspin": 2, "tot_magnetization": 1}
    clash = dict(settings, input={**settings["input"], "input_data": {"system": {"tot_charge": 0}}})
    with pytest.raises(ValueError, match="charge is 1, .* tot_charge to 0"):
        espresso.options_for_structure(clash["input"], molecule, {}, clash, PROPERTIES)


@pytest.mark.parametrize("input_data", [
    {"system": {"nspin": 2, "tot_magnetization": 2}}, {"nspin": 2, "tot_magnetization": 2},
    {"SYSTEM": {"nspin": 2, "TOT_MAGNETIZATION": 2}},
], ids=["section", "flat", "upper-case"])
def test_a_singlet_structure_refuses_a_configured_magnetization(tmp_path, input_data):
    """pw.x would run a triplet, which the label would store as the structure's singlet."""
    settings = config(tmp_path)
    settings["input"]["input_data"] = input_data
    singlet = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8] * 3, info={"mult": 1})
    with pytest.raises(ValueError, match="mult is 1, .* tot_magnetization to 2"):
        espresso.options_for_structure(settings["input"], singlet, {}, settings, PROPERTIES)
    # A structure that gives no multiplicity takes the configured one, which its label stores.
    options = espresso.options_for_structure(settings["input"], Atoms("H2", cell=[8] * 3), {}, settings, PROPERTIES)
    assert espresso.labeled_state(options, Atoms("H2", cell=[8] * 3)) == {"mult": 3}


def test_an_open_shell_singlet_can_be_configured(tmp_path):
    settings = config(tmp_path)
    settings["input"]["input_data"]["system"].update(nspin=2, tot_magnetization=0)
    singlet = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8] * 3, info={"mult": 1})
    options = espresso.options_for_structure(settings["input"], singlet, {}, settings, PROPERTIES)
    system = options["input_data"]["system"]
    assert (system["nspin"], system["tot_magnetization"]) == (2, 0)


def test_section_names_in_any_case_reach_pw_x(tmp_path):
    """ASE takes section names in any case, but the lower-case control and system sections ALF adds its own settings
    to would replace upper-case ones."""
    from io import StringIO

    from ase.io.espresso import write_espresso_in

    settings = config(tmp_path)
    settings["input"]["input_data"] = {"CONTROL": {"tefield": True}, "System": {"ECUTWFC": 47},
                                       "ELECTRONS": {"mixing_beta": 0.3}}
    interface.validate_ase_config(settings, {"properties_list": PROPERTIES})
    atoms = fe2h().atoms
    options = espresso.options_for_structure(settings["input"], atoms, {}, settings, PROPERTIES)
    written = StringIO()
    write_espresso_in(written, atoms, input_data=options["input_data"], pseudopotentials=options["pseudopotentials"])
    lines = [line.split() for line in written.getvalue().splitlines()]
    for setting in (["tefield", "=", ".true."], ["tprnfor", "=", ".true."], ["ecutwfc", "=", "47"],
                    ["mixing_beta", "=", "0.3"]):
        assert setting in lines
    # Labels made while the sections were dropped don't mix with labels that use them.
    record = interface.method_record(settings)["input"]["input_data"]
    assert record == {"control": {"tefield": True}, "system": {"ECUTWFC": 47}, "ELECTRONS": {"mixing_beta": 0.3}}


def test_a_missing_pseudopotential_fails_that_label(tmp_path):
    obj = MoleculesObject(Atoms("FeO", positions=[[0, 0, 0], [1.6, 0, 0]], cell=[4] * 3, pbc=True), "feo")
    label_with_ase(obj, config(tmp_path), str(tmp_path / "scratch"), PROPERTIES)
    assert not obj.check_convergence()
    assert "no file for ['O']" in obj.metadata["qm_error"] and obj.metadata["qm_failed_stage"] == "construction"


@pytest.mark.parametrize("change,message", [
    ({"QM_run_command": None}, "needs QM_run_command"),
    ({"profile": {"pseudo_dir": "p", "command": "pw.x"}}, "not in profile"),
    ({"profile": {}}, "needs profile options \\['pseudo_dir'\\]"),
    ({"input": {"input_data": {"control": {"calculation": "relax"}}, "pseudopotentials": {"H": "H.upf"}}},
     "single points"),
    ({"input": {"input_data": {"CONTROL": {"CALCULATION": "relax"}}, "pseudopotentials": {"H": "H.upf"}}},
     "single points"),
    ({"input": {"input_data": {"system": {"ecutwfc": 30}, "SYSTEM": {"degauss": 0.01}},
                "pseudopotentials": {"H": "H.upf"}}}, "'system' twice"),
    ({"input": {"input_data": {"system": {"ecutwfc": 30, "Ecutwfc": 40}}, "pseudopotentials": {"H": "H.upf"}}},
     "'ecutwfc' twice"),
    ({"input": {"pseudopotentials": {"Xx": "X.upf"}}}, "element symbols"),
    ({"input": {"pseudopotentials": {"H": "H.upf"}, "ecutwfc": 30}}, "Put pw.x settings in input_data"),
    ({"kpoint_spacing_A_inv": 0.0}, "finite positive"),
    ({"kpoint_spacing_A_inv": 0.3, "input": {"pseudopotentials": {"H": "H.upf"}, "kpts": [2, 2, 2]}},
     "cannot be combined"),
])
def test_bad_quantum_espresso_settings_stop_at_startup(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        interface.validate_ase_config(dict(config(tmp_path), **change), {"properties_list": PROPERTIES})


@pytest.mark.parametrize("system", [{"input_dft": "HSE"}, {"INPUT_DFT": "b3lyp"}, {"input_dft": "vdw-df2-ahbr"},
                                    {"input_dft": "sla+pw+gaup+pbc"}])
def test_a_quantum_espresso_hybrid_stops_at_startup(tmp_path, system):
    """ASE would return the energy of an inner SCF, so every label would fail after pw.x ran."""
    settings = config(tmp_path)
    settings["input"]["input_data"]["system"].update(system)
    with pytest.raises(ValueError, match="hybrid functionals, such as input_dft"):
        interface.validate_ase_config(settings, {"properties_list": PROPERTIES})


@pytest.mark.parametrize("functional", ["PBE", "vdw-df2-b86r", "b86bpbe", "sla+pw+pbx+pbc", "rvv10", None])
def test_a_quantum_espresso_functional_without_exact_exchange_is_accepted(tmp_path, functional):
    settings = config(tmp_path)
    settings["input"]["input_data"]["system"]["input_dft"] = functional
    interface.validate_ase_config(settings, {"properties_list": PROPERTIES})


def test_profile_and_k_point_settings_need_a_calculator_that_uses_them():
    with pytest.raises(ValueError, match="only to profile-based calculators"):
        interface.validate_ase_config(dict(EMT_CONFIG, profile={"pseudo_dir": "p"}))
    with pytest.raises(ValueError, match="give other calculators their k-points"):
        interface.validate_ase_config(dict(EMT_CONFIG, kpoint_spacing_A_inv=0.3))


@pytest.mark.slow
def test_a_workflow_stage_runs_quantum_espresso_with_its_profile_and_spacing(tmp_path):
    from alframework.qm_interfaces.ase.workflow import label_workflow, validate_ase_workflow_config

    stage = dict(config(tmp_path, kpoint_spacing_A_inv=0.5), name="scf")
    workflow = {"stages": [stage]}
    validate_ase_workflow_config(workflow, {"properties_list": PROPERTIES})
    obj = label_workflow(fe2h(), workflow, str(tmp_path / "scratch"), PROPERTIES)
    assert obj.check_convergence(), obj.metadata
    assert "K_POINTS automatic\n5 5 5  0 0 0" in (tmp_path / "scratch" / "fe2h" / "scf" / "espresso.pwi").read_text()
    assert obj.metadata["label_source"]["stages"][0]["kpoint_spacing_A_inv"] == 0.5
    # Repeats must share their spacing to be averaged.
    repeats = {"stages": [dict(stage, name="a"), dict(stage, name="b", kpoint_spacing_A_inv=0.3)],
               "result_mode": "mean_if_agree", "agreement": {"energy": 1e-3, "forces": 1e-3}}
    with pytest.raises(ValueError, match="identical"):
        validate_ase_workflow_config(repeats, {"properties_list": PROPERTIES})


@pytest.mark.slow
def test_a_charge_and_magnetization_from_input_data_are_stored_with_the_label(tmp_path):
    """pw.x runs the configured state when a structure has none of its own, so the shard must store that state."""
    settings = config(tmp_path)
    # Fe2H has an odd number of electrons, so its cation has an even number, here with two unpaired.
    settings["input"]["input_data"]["system"].update(tot_charge=1, nspin=2, tot_magnetization=2)
    obj = label_with_ase(fe2h(), settings, str(tmp_path / "scratch"), PROPERTIES)
    assert obj.check_convergence(), obj.metadata
    assert (obj.metadata["charge"], obj.metadata["mult"]) == (1, 3)
    own = fe2h("own")
    own.update_metadata({"charge": 0, "mult": 2})
    assert espresso.labeled_state(settings["input"], own.atoms.copy()) == {"charge": 1, "mult": 3}
    own.atoms.info.update(charge=0, mult=2)
    assert espresso.labeled_state(settings["input"], own.atoms) == {}
    settings["input"]["input_data"]["system"]["tot_charge"] = 0.5
    with pytest.raises(ValueError, match="tot_charge 0.5 must be a whole number"):
        espresso.labeled_state(settings["input"], fe2h().atoms)
