"""PySCF labeling on the CPU: the ASE calculator and ``pyscf_task``, for molecules and periodic cells.

The coordinator, storage and conversion tests use known SCF results. Tests marked ``needs_pyscf`` use
the installed package, often just to inspect a method before solving. Only ``real_qm`` cases run a
solver. The real calculations here cover periodic stress and excited-state gradients.
"""

import types

import h5py
import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import pyscf as pi
from alframework.qm_interfaces.pyscf import calculator as pc
from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator, validate_pyscf_settings
from alframework.tools.labeling_coordinator import LabelingCoordinator
from alframework.tools.molecules import MoleculesObject
from alframework.tools.data_shards import store_current_data
from tests.helpers.ase_qm import FakeSCF, distinct_gradient, with_fake_scf

WATER = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
MOLECULE = {"basis": "sto-3g", "xc": "pbe"}
PERIODIC = {"periodic": {"basis": "gth-szv", "pseudo": "gth-pade"}}
STRESS = {"periodic": {"basis": "gth-szv", "pseudo": "gth-pade", "df": "fftdf", "ke_cutoff": 40}}
GROUND = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}
# A doublet with no degenerate orbitals. OH's degenerate pi orbitals left its SCF oscillating near
# 1e-10 Eh, and on CI it once failed to converge in 100 cycles.
NH2 = [[0.0, 0.0, 0.0], [1.024, 0.0, 0.0], [-0.2303, 0.9978, 0.0]]

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:
    HAVE_PYSCF = False
# CI's minimal job has no PySCF; the settings and refusal tests below still run there.
needs_pyscf = pytest.mark.skipif(not HAVE_PYSCF, reason="needs PySCF")


def hydrogen_cell():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.02]], cell=[3.5, 3.6, 3.7], pbc=True)
    atoms.positions += 1.2
    return atoms


def energy(atoms, **settings):
    atoms = atoms.copy()
    atoms.calc = PySCFCalculator(**settings)
    return atoms.get_potential_energy()


def built(atoms, charge=0, mult=1, **settings):
    """The PySCF method the calculator sets up for ``atoms``, without running its SCF."""
    import pyscf
    calculator = PySCFCalculator(**settings)
    calculator.atoms = atoms.copy()
    return calculator._build("periodic" if atoms.pbc.all() else "molecule", charge, mult, pyscf)


# The calculator: molecules.


def test_calculator_works_with_ase_dynamics(monkeypatch):
    from ase import units
    from ase.md.verlet import VelocityVerlet

    with_fake_scf(monkeypatch, FakeSCF(gradient=np.full((3, 3), 0.01)))
    atoms = WATER.copy()
    atoms.calc = PySCFCalculator(**MOLECULE)
    VelocityVerlet(atoms, timestep=0.25 * units.fs).run(2)
    assert np.isfinite(atoms.get_potential_energy()) and np.isfinite(atoms.get_forces()).all()
    assert atoms.calc.metadata["qm_backend"] == "pyscf" and atoms.calc.metadata["qm_system"] == "molecule"


@pytest.mark.parametrize("state", [{"charge": 2}, {"mult": 3}])
def test_pyscf_recalculates_when_the_electronic_state_changes(monkeypatch, state):
    scf = FakeSCF(e_tot=-2.0)
    with_fake_scf(monkeypatch, scf)
    atoms = WATER.copy()
    atoms.calc = PySCFCalculator(**MOLECULE)
    assert atoms.get_potential_energy() == -54.0
    scf.e_tot = -3.0
    atoms.info.update(charge=0, mult=1)
    assert atoms.get_potential_energy() == -54.0  # Same effective state.
    atoms.info.update(state)
    assert atoms.get_potential_energy() == -81.0
    scf.e_tot = -2.0
    atoms.info.clear()
    assert atoms.get_potential_energy() == -54.0


@needs_pyscf
def test_a_closed_shell_molecule_is_set_up_as_restricted_dft():
    assert type(built(WATER, **MOLECULE)).__name__.endswith("RKS")  # DFRKS with density fitting


@needs_pyscf
def test_impossible_multiplicity_is_refused():
    radical = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    with pytest.raises(ValueError, match="impossible"):
        energy(radical, **MOLECULE)


@needs_pyscf
@pytest.mark.parametrize("ecp,electrons", [(None, 54), ("def2-svp", 26), ({"I": "def2-svp"}, 26)],
                         ids=["none", "name", "per-element"])
def test_an_effective_core_potential_replaces_the_core_electrons_of_its_elements(ecp, electrons):
    """def2-svp's potential for I holds 28 electrons, and it has none for H."""
    method = built(Atoms("HI", positions=[[0.0, 0.0, 0.0], [1.61, 0.0, 0.0]]), basis="def2-svp", ecp=ecp)
    assert method.mol.nelectron == electrons


@needs_pyscf
@pytest.mark.parametrize("path", ["ground", "excited", "coupled_cluster"])
def test_every_molecular_calculation_gives_pyscf_the_configured_ecp(monkeypatch, path):
    import pyscf

    from alframework.qm_interfaces.pyscf.coupled_cluster import CoupledClusterCalculator

    seen = []

    def molecule_without_scf(**settings):
        seen.append(settings["ecp"])
        raise RuntimeError("stop before the SCF")

    monkeypatch.setattr(pyscf, "M", molecule_without_scf)
    settings = {"basis": "def2-svp", "ecp": {"I": "def2-svp"}}
    calculator = {"ground": lambda: PySCFCalculator(**settings),
                  "excited": lambda: PySCFCalculator(**settings, nroots=1, density_fit=False),
                  "coupled_cluster": lambda: CoupledClusterCalculator(**settings)}[path]()
    with pytest.raises(Exception, match="stop before the SCF"):
        calculator.calculate(Atoms("HI", positions=[[0.0, 0.0, 0.0], [1.61, 0.0, 0.0]]), ["energy"])
    assert seen == [{"I": "def2-svp"}]


def test_an_ecp_is_part_of_the_label_settings_only_where_it_is_set():
    """Runs without one resume with the settings they recorded, and adding one is a change of method."""
    recorded = [pi.pyscf_label_settings(dict(MOLECULE, **change))[0]["pyscf_method"]
                for change in ({}, {"ecp": None}, {"ecp": "def2-svp"})]
    assert "ecp" not in recorded[0] and recorded[0] == recorded[1]
    assert recorded[2] == dict(recorded[0], ecp="def2-svp")


# The calculator: periodic cells.


@needs_pyscf
@pytest.mark.parametrize("symbol,mult,electrons", [("O", 3, (8, 4)), ("N", 2, (6, 4))], ids=["triplet", "doublet"])
def test_a_periodic_multiplicity_is_one_cell_s_at_any_k_point_mesh(symbol, mult, electrons):
    """PySCF counts electrons over the mesh: over two k-points, twice the cell's 6 (O) or 5 (N) valence electrons."""
    cell = Atoms(symbol, cell=[3.5, 3.6, 3.7], pbc=True)
    method = built(cell, mult=mult, periodic={"basis": "gth-szv", "pseudo": "gth-pade", "df": "fftdf",
                                              "kpts": [1, 1, 2]})
    assert method.nelec == electrons


@needs_pyscf
def test_periodic_cell_is_set_up_with_multigrid():
    assert "multigrid" in type(built(hydrogen_cell(), **PERIODIC)._numint).__module__


@needs_pyscf
@pytest.mark.science
def test_pyscf_gets_a_skewed_cell_with_the_structure_s_lattice_vectors_and_positions():
    from pyscf.data import nist

    atoms = hydrogen_cell()
    atoms.set_cell([[3.5, 0.0, 0.0], [0.9, 3.6, 0.0], [0.4, 1.1, 3.7]])
    cell = built(atoms, **PERIODIC).cell
    np.testing.assert_allclose(cell.lattice_vectors() * nist.BOHR, atoms.cell.array)  # One lattice vector per row.
    np.testing.assert_allclose(cell.atom_coords() * nist.BOHR, atoms.positions)


@pytest.mark.science
def test_energy_and_forces_are_converted_to_ev_and_ev_per_angstrom(monkeypatch):
    gradient = np.arange(9.0).reshape(3, 3) - 4.0
    with_fake_scf(monkeypatch, FakeSCF(gradient=gradient))
    atoms = WATER.copy()
    atoms.calc = PySCFCalculator(**MOLECULE)
    assert atoms.get_potential_energy() == pytest.approx(-2.0 * 27.0)
    np.testing.assert_allclose(atoms.get_forces(), -gradient * 27.0 / 0.5)


@pytest.mark.science
def test_stress_is_symmetrized_converted_and_in_voigt_order(monkeypatch):
    sigma = np.arange(1.0, 10.0).reshape(3, 3)  # Not symmetric, so the average shows.
    with_fake_scf(monkeypatch, FakeSCF(gradient=np.zeros((2, 3)), stress=sigma))
    atoms = hydrogen_cell()
    atoms.calc = PySCFCalculator(**STRESS)
    symmetric = 0.5 * (sigma + sigma.T) * 27.0 / 0.5 ** 3
    xx, yy, zz, yz, xz, xy = (symmetric[i, j] for i, j in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)])
    np.testing.assert_allclose(atoms.get_stress(), [xx, yy, zz, yz, xz, xy])


@pytest.mark.parametrize("stress", [np.ones((1, 3)), np.full((3, 3), np.nan)], ids=["one_row", "nonfinite"])
def test_pyscf_rejects_invalid_stress_before_storing_a_label(monkeypatch, stress):
    with_fake_scf(monkeypatch, FakeSCF(gradient=np.zeros((2, 3)), stress=stress))
    properties = dict(GROUND, stress=["stress", "system", 1.0])
    labeled = pi.label_pyscf_molecule(molecule(hydrogen_cell()), STRESS, properties)
    assert not labeled.check_convergence() and not labeled.get_results()
    assert labeled.get_metadata()["qm_failed_stage"] == "output"
    assert "stress" in labeled.get_metadata()["qm_error"]


def test_smeared_energy_reported_is_the_free_energy(monkeypatch):
    with_fake_scf(monkeypatch, FakeSCF(gradient=np.zeros((2, 3)), e_free=-1.5, entropy=0.1))
    atoms = hydrogen_cell()
    atoms.calc = PySCFCalculator(periodic=dict(PERIODIC["periodic"], smearing_eV=2.0))
    assert atoms.get_potential_energy() == pytest.approx(-1.5 * 27.0)
    assert atoms.calc.metadata["smearing_entropy"] == 0.1 and "free energy" in atoms.calc.metadata["energy_is"]


@pytest.mark.parametrize(
    "atoms,settings,properties,message",
    [
        (Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[4, 4, 4], pbc=[True, True, False]), PERIODIC,
         ["energy"], "all or none"),
        (hydrogen_cell(), dict(PERIODIC, nroots=1, density_fit=False), ["energy"], "molecules only"),
        (WATER, MOLECULE, ["stress"], "periodic cells only"),
        (hydrogen_cell(), PERIODIC, ["stress"], "fftdf"),
    ],
    ids=["mixed_pbc", "periodic_excited", "molecule_stress", "multigrid_stress"],
)
def test_calculations_it_cannot_do_are_refused(atoms, settings, properties, message):
    atoms = atoms.copy()
    calculator = PySCFCalculator(**settings)
    with pytest.raises(ValueError, match=message):
        calculator.calculate(atoms, properties)


@needs_pyscf
def test_charged_periodic_cell_is_refused():
    atoms = hydrogen_cell()
    atoms.info.update(charge=2, mult=1)
    with pytest.raises(ValueError, match="neutral"):
        energy(atoms, **PERIODIC)


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"backend": "cuda"}, "backend"),
        ({"basis_set": "sto-3g"}, "Unknown PySCF settings"),
        ({"ecp": True}, "ecp must be null, the name"),
        ({"ecp": {"Iodine": "def2-svp"}}, "ecp must be null, the name"),
        ({"periodic": {"df": "pw"}}, "periodic.df"),
        ({"periodic": {"kpts": [2, 2]}}, "kpts"),
        ({"periodic": {"kpts": [2, 2, 2]}}, "Gamma point only"),
        ({"periodic": {"df": "gdf"}}, "no CPU forces"),
        ({"periodic": {"smearing": 0.01}}, "Unknown periodic"),
        ({"nroots": 1}, "density fitting"),
        ({"nroots": -1}, "nroots"),
        ({"multiplicity": 0}, "multiplicity"),
    ],
)
def test_bad_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        validate_pyscf_settings(settings)


def test_gdf_and_k_points_are_allowed_on_the_gpu():
    options = validate_pyscf_settings({"backend": "gpu", "periodic": {"df": "gdf", "kpts": [2, 2, 2]}})
    assert options["periodic"]["df"] == "gdf" and options["nroots"] == 0


@needs_pyscf
def test_gpu_backend_moves_the_method_to_gpu4pyscf(monkeypatch):
    from pyscf.data import nist

    moved = []
    monkeypatch.setattr(pc, "_single_device_backend", lambda pyscf: (None, None))
    real_import = pc.importlib.import_module
    fake_cupy = types.SimpleNamespace(ndarray=type("ndarray", (), {}), asnumpy=np.asarray)
    monkeypatch.setattr(pc, "importlib", types.SimpleNamespace(
        import_module=lambda name: fake_cupy if name == "cupy" else real_import(name)))
    gradient = distinct_gradient(3)

    def move(mf):
        moved.append(type(mf).__name__)
        return FakeSCF(gradient=gradient)

    monkeypatch.setattr(pc, "_to_gpu", move)
    atoms = WATER.copy()
    atoms.calc = PySCFCalculator(backend="gpu", **MOLECULE)
    np.testing.assert_allclose(atoms.get_forces(), -gradient * nist.HARTREE2EV / nist.BOHR)
    assert moved and "RKS" in moved[0]
    assert atoms.calc.metadata["qm_backend"] == "gpu4pyscf"


@needs_pyscf
def test_gpu_calculation_does_not_write_inherited_cpu_checkpoint(monkeypatch):
    """An unused temporary checkpoint must not make an otherwise valid label fail."""
    inherited = []

    def move(mf):
        inherited.append(mf.chkfile)
        return mf

    monkeypatch.setattr(pc, "_to_gpu", move)
    method = built(WATER, backend="gpu", **MOLECULE)
    assert inherited and inherited[0]
    assert method.chkfile is None


@needs_pyscf
def test_gpu_backend_switches_on_multigrid_after_the_move(monkeypatch):
    """PySCF's CPU multigrid integrator has no GPU counterpart, so GPU4PySCF's own is switched on after to_gpu."""
    from pyscf.pbc.dft import rks

    events = []
    monkeypatch.setattr(pc, "_to_gpu", lambda mf: events.append("to_gpu") or mf)
    original = rks.RKS.multigrid_numint
    monkeypatch.setattr(rks.RKS, "multigrid_numint",
                        lambda self, mesh=None: events.append("multigrid") or original(self, mesh))
    built(hydrogen_cell(), backend="gpu", **PERIODIC)
    assert events == ["to_gpu", "multigrid"]


@needs_pyscf
def test_hybrid_functional_with_periodic_multigrid_is_refused():
    with pytest.raises(ValueError, match="pure functionals only"):
        energy(hydrogen_cell(), xc="b3lyp", **PERIODIC)


# The labeling task.


def molecule(atoms, index=0):
    return MoleculesObject(atoms.copy(), f"mol-0000-{index:010d}")


@pytest.fixture
def ground_state_shard(tmp_path, monkeypatch):
    # Tie gradients to positions so the shard reader has to keep the atoms and forces aligned.
    with_fake_scf(monkeypatch, FakeSCF(gradient=WATER.positions + 0.1))
    labeled = [pi.label_pyscf_molecule(molecule(WATER, i), MOLECULE, GROUND) for i in range(3)]
    assert all(m.check_convergence() for m in labeled)
    assert set(labeled[0].get_results()) == {"E0", "F0"}
    shard = tmp_path / "data-0000.h5"
    store_current_data(str(shard), labeled, GROUND)
    return shard


def test_task_stores_the_ground_state_under_the_names_trainers_read(tmp_path, ground_state_shard):
    from alframework.ml_interfaces.fine_tuning import shard_atoms

    shard = ground_state_shard
    with h5py.File(shard) as handle:
        group = handle["H02_O01"]
        assert {"energy", "forces"} <= set(group) and "cell" not in group
    frames = shard_atoms([shard])
    assert len(frames) == 3
    for frame in frames:
        assert frame.info["REF_energy"] == pytest.approx(-2.0 * 27.0)
        np.testing.assert_allclose(frame.arrays["REF_forces"], -(frame.positions + 0.1) * 27.0 / 0.5)
    # One configuration gives one label source, on the shard and in the trained model's record.
    import json

    from alframework.tools.label_sources import read_label_sources, write_label_sources
    sources = read_label_sources(shard)
    assert len(sources) == 1
    assert {key: sources[0][key] for key in ("labeler", "backend", "xc", "basis")} == {
        "labeler": "pyscf_task", "backend": "pyscf", "xc": "pbe", "basis": "sto-3g"}
    assert bool(sources[0]["pyscf_version"]) == HAVE_PYSCF and sources[0]["energy_offset_eV"] == 0.0
    write_label_sources(tmp_path / "model", shards=[shard])
    record = json.loads((tmp_path / "model" / "label_sources.json").read_text())
    assert record["label_sources"] == sources and record["shards_without_label_sources"] == []


@pytest.mark.hippynn_only
@pytest.mark.slow
def test_hippynn_reads_the_pyscf_ground_state_labels(ground_state_shard):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    database = ALFPyAniDirectoryDB(directory=str(ground_state_shard.parent), inputs=["species", "coordinates"],
                                   targets=["energy", "forces"], quiet=True, seed=0)
    assert len(database.arr_dict["energy"]) == 3
    np.testing.assert_allclose(database.arr_dict["energy"], -2.0 * 27.0)


@needs_pyscf
@pytest.mark.slow
@pytest.mark.real_qm(backend="pyscf")
def test_task_labels_a_periodic_cell_with_its_stress(tmp_path):
    properties = dict(GROUND, stress=["stress", "system", 1.0])
    labeled = pi.label_pyscf_molecule(molecule(hydrogen_cell()), STRESS, properties)
    assert labeled.check_convergence(), labeled.get_metadata().get("qm_error")
    stress = labeled.get_results()["stress"]
    assert stress.shape == (6,) and np.isfinite(stress).all()
    assert labeled.get_metadata()["qm_system"] == "periodic"
    shard = tmp_path / "data-0000.h5"
    store_current_data(str(shard), [labeled], properties)
    with h5py.File(shard) as handle:
        group = handle["H02"]
        assert {"energy", "forces", "stress", "cell"} <= set(group)


@pytest.mark.slow
@needs_pyscf
@pytest.mark.real_qm(backend="pyscf")
def test_task_labels_excited_states_and_gaps():
    properties = {"E0": ["E0", "system", 1.0], "E1": ["E1", "system", 1.0], "F0": ["F0", "atomic", 1.0],
                  "F1": ["F1", "atomic", 1.0], "dE01": ["dE01", "system", 1.0]}
    labeled = pi.label_pyscf_molecule(molecule(WATER), dict(MOLECULE, nroots=1, density_fit=False), properties)
    results = labeled.get_results()
    assert labeled.check_convergence()
    assert results["dE01"] == pytest.approx(results["E1"] - results["E0"]) and results["dE01"] > 0
    for key in ("F0", "F1"):
        assert results[key].shape == (3, 3) and np.isfinite(results[key]).all()


def test_energy_offset_shifts_both_states_and_preserves_the_gap(monkeypatch):
    def states(atoms, options, *, device_index, backend):
        assert backend == "cpu" and options["nroots"] == 1
        return np.array([-3.0, -1.0]), np.zeros((2, len(atoms), 3)), None, None, {}

    monkeypatch.setattr(pc, "run_gpu4pyscf_states", states)
    properties = {key: [key, "system", 1.0] for key in ("E0", "E1", "dE01")}
    settings = dict(MOLECULE, nroots=1, density_fit=False, energy_offset_eV=1.5)
    labeled = pi.label_pyscf_molecule(molecule(WATER), settings, properties)
    assert labeled.check_convergence(), labeled.get_metadata().get("qm_error")
    assert labeled.get_results() == {"E0": -4.5, "E1": -2.5, "dE01": 2.0}
    assert labeled.get_metadata()["energy_offset_eV"] == 1.5 and labeled.get_metadata()["n_states"] == 2


def test_failed_scf_marks_the_structure_unconverged(monkeypatch):
    with_fake_scf(monkeypatch, FakeSCF(converged=False, gradient=np.zeros((3, 3))))
    labeled = pi.label_pyscf_molecule(molecule(WATER), MOLECULE, GROUND)
    assert not labeled.check_convergence() and labeled.get_results() == {}
    assert labeled.get_metadata()["qm_failed_stage"] == "scf"


@needs_pyscf
def test_open_shell_structure_is_set_up_as_unrestricted_dft(monkeypatch):
    """The radical's multiplicity reaches the method, which is UKS; its SCF isn't run, as an open-shell SCF's
    convergence is too sensitive for a test (OH once failed on CI)."""
    assert type(built(Atoms("NH2", positions=NH2), mult=2, **MOLECULE)).__name__.endswith("UKS")
    seen = []
    with_fake_scf(monkeypatch, FakeSCF(gradient=np.zeros((3, 3))))
    build = PySCFCalculator._build
    monkeypatch.setattr(PySCFCalculator, "_build",
                        lambda self, kind, charge, mult, pyscf: seen.append(mult) or build(self, kind, charge, mult, pyscf))
    radical = MoleculesObject(Atoms("NH2", positions=NH2), "mol-0000-0000000000")
    radical.update_metadata({"mult": 2})
    labeled = pi.label_pyscf_molecule(radical, MOLECULE, GROUND)
    assert seen == [2] and labeled.get_metadata()["mult"] == 2


@pytest.mark.parametrize(
    "settings,properties,message",
    [
        (MOLECULE, {"E0": ["energy", "system", 1.0], "E1": ["e1", "system", 1.0]}, "nroots \\+ 1"),
        (MOLECULE, dict(GROUND, dipole=["dipole", "system", 1.0]), "not \\['dipole'\\]"),
        (MOLECULE, dict(GROUND, stress=["stress", "atomic", 1.0]), "system property"),
        ({"basis": ""}, GROUND, "basis"),
    ],
    ids=["too_many_states", "unknown_property", "atomic_stress", "empty_basis"],
)
def test_configuration_mistakes_stop_alf_at_startup(settings, properties, message):
    with pytest.raises(ValueError, match=message):
        LabelingCoordinator(pi.pyscf_task, "pyscf", settings, {"properties_list": properties})


def test_task_works_with_sequential_batching():
    coordinator = LabelingCoordinator(pi.pyscf_task, "pyscf", dict(MOLECULE, batching={"mode": "sequential",
                                                                                       "batch_size": 2}),
                                      {"properties_list": GROUND})
    assert coordinator.describe().startswith("sequential batches of up to 2 structures")


@pytest.mark.parametrize("extra", [{"compute_nacr": True}, {"_compute_optical": True}, {"solvent": {"method": "C-PCM"}}],
                         ids=["nacr", "optical", "solvent"])
def test_cpu_state_path_refuses_what_only_the_gpu_gives(extra):
    from alframework.qm_interfaces.pyscf.gpu4pyscf import GPU4PySCFDependencyError, run_gpu4pyscf_states

    with pytest.raises(GPU4PySCFDependencyError, match="GPU backend"):
        run_gpu4pyscf_states(WATER.copy(), dict(extra, nroots=2), device_index=0, backend="cpu")


@needs_pyscf
def test_periodic_cell_is_set_up_with_fermi_smearing():
    from pyscf.data.nist import HARTREE2EV
    method = built(hydrogen_cell(), periodic={"basis": "gth-szv", "pseudo": "gth-pade", "smearing_eV": 2.0})
    assert method.sigma == pytest.approx(2.0 / HARTREE2EV) and method.smearing_method == "fermi"


@needs_pyscf
@pytest.mark.parametrize("kpts,df", [([1, 1, 1], "multigrid"), ([1, 1, 2], "fftdf")])
def test_smearing_keeps_the_unpaired_electrons_of_an_open_shell_cell(kpts, df):
    """Down-spin orbitals below the up-spin ones, which a shared Fermi level would fill first."""
    atoms = Atoms("O", positions=[[1.0, 1.1, 1.2]], cell=[4.0] * 3, pbc=True)
    method = built(atoms, mult=3, periodic={"basis": "gth-szv", "pseudo": "gth-pade", "smearing_eV": 0.3,
                                            "kpts": kpts, "df": df})
    levels = np.array([-1.0, -0.4, -0.3, 0.1])
    points = int(np.prod(kpts))
    energies = np.array([levels, levels - 0.5])
    if points > 1:
        energies = [[spin] * points for spin in energies]
    up, down = (np.sum(occupations) / points for occupations in method.get_occ(energies, np.zeros((2, 4, 4))))
    assert (up, down) == (pytest.approx(4.0, abs=1e-6), pytest.approx(2.0, abs=1e-6))


def test_open_shell_smearing_is_part_of_the_label_settings():
    def method(**settings):
        return pi.pyscf_label_settings(settings)[0]["pyscf_method"]

    smeared = {"smearing_eV": 0.1}
    assert method(multiplicity=3, periodic=smeared)["smearing_spin"] == "fixed"
    # Labels these make are the same as before ALF held the spin, so their record is too.
    assert "smearing_spin" not in {**method(periodic=smeared), **method(multiplicity=3)}


def test_the_tda_vector_threshold_defaults_to_what_each_backends_solver_needs():
    assert validate_pyscf_settings({})["tda_lindep"] == 1e-14
    assert validate_pyscf_settings({"backend": "gpu"})["tda_lindep"] == 1e-20
    chosen = validate_pyscf_settings({"backend": "gpu", "tda_lindep": 1e-18})
    assert validate_pyscf_settings(chosen)["tda_lindep"] == 1e-18


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("batching", [{"mode": "sequential", "batch_size": 2, "max_wait_seconds": 0.05}, None],
                         ids=["sequential", "unbatched"])
def test_pyscf_task_labels_through_the_real_coordinator(tmp_path, monkeypatch, batching):
    """Run bootstrap and retraining with the real PySCF task and controlled SCF outputs."""
    from parsl import python_app

    from tests.helpers import driver
    from tests.helpers.driver import MODEL_PATTERN, run_alf_driver

    monkeypatch.setattr(driver, "PROPERTIES", GROUND)
    gradient = distinct_gradient(3)
    with_fake_scf(monkeypatch, FakeSCF(gradient=gradient))

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        import zlib
        atoms = WATER.copy()
        atoms.rattle(0.03, seed=zlib.crc32(moleculeid.encode()))
        return MoleculesObject(atoms, moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True, True], current_training_id

    qm_config = dict(MOLECULE, **({"batching": batching} if batching else {}))
    run = run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=pi.pyscf_task, ml=ml,
                         qm_config=qm_config, bootstrap_set=3, parallel_samplers=2, target_queued_QM=2,
                         save_h5_threshold=2, maximum_completed_QM=6, timeout=300)
    assert run.status["current_model_id"] >= 1 and run.status["lifetime_failed_QM_tasks"] == 0
    shards = sorted((tmp_path / "h5").glob("data-*.h5"))
    assert len(shards) >= 2
    for shard in shards:
        with h5py.File(shard) as handle:
            for group in handle.values():
                np.testing.assert_allclose(group["energy"][()], -2.0 * 27.0)
                # Shards store the water atoms in increasing atomic number order.
                forces = -gradient[np.argsort(WATER.numbers)] * 27.0 / 0.5
                np.testing.assert_allclose(group["forces"][()], np.broadcast_to(forces, group["coordinates"].shape))


@pytest.mark.parametrize("settings,properties,message", [
    ({"auxbasis": "def2-universal-jkfit", "density_fit": False}, None, "auxbasis requires density_fit"),
    ({"nroots": 1, "multiplicity": 3, "density_fit": False}, None, "singlets only"),
    pytest.param(dict(PERIODIC, xc="b3lyp"), None, "pure functionals only", marks=needs_pyscf),
    (PERIODIC, dict(GROUND, stress=["stress", "system", 1.0]), "only with periodic.df 'fftdf', not 'multigrid'"),
], ids=["auxbasis", "triplet_excited", "hybrid_multigrid", "multigrid_stress"])
def test_settings_that_would_fail_every_task_are_refused_at_startup(settings, properties, message):
    with pytest.raises(ValueError, match=message):
        pi.validate_pyscf_config(settings, {"properties_list": properties} if properties else None)


def test_a_molecular_hybrid_is_not_refused_for_the_periodic_defaults():
    assert pi.validate_pyscf_config({"xc": "b3lyp"})["xc"] == "b3lyp"


@pytest.mark.parametrize("settings", [{"xc": "b3lyp", "basis": "sto-3g"}, dict(PERIODIC, xc="pbe"),
                                      {"xc": "b3lyp", "periodic": {"df": "fftdf"}}])
def test_resolved_settings_validate_to_themselves(settings):
    """pyscf_task resolves its settings once and hands them to the calculator, which validates them again."""
    options = validate_pyscf_settings(settings)
    assert validate_pyscf_settings(options) == options
    assert PySCFCalculator(**options).options == options


def test_stress_with_excited_states_is_refused():
    properties = {"E0": ["energy", "system", 1.0], "E1": ["E1", "system", 1.0], "stress": ["stress", "system", 1.0]}
    with pytest.raises(ValueError, match="drop stress"):
        pi.validate_pyscf_properties(properties, nroots=1)


def test_a_failed_label_records_the_backend_it_ran_on():
    failed = pi.label_pyscf_molecule(molecule(WATER), dict(MOLECULE, backend="gpu", nroots="many"), GROUND)
    assert not failed.check_convergence() and failed.get_metadata()["qm_backend"] == "gpu4pyscf"
