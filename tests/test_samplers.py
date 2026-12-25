"""Legacy ASE sampling: MLMD_calculator, the well potential, UDD, mlmd_sampling, and the distance
screen it shares with batched sampling.
"""

import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.mep import NEB

from alframework.samplers import reactive_sampler
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator, Well_Potential
from alframework.samplers.batched_mlmd import minimum_distance, sample_trajectories
from alframework.samplers.mlmd_sampling import mlmd_sampling, simple_mlmd_sampling_task
from alframework.samplers.udd_sampling import simple_udd_sampling_task
from alframework.tools.capabilities import validate_task_config
from alframework.tools.molecules import MoleculesObject
from alframework.tools.annealing import annealing_schedule
from tests.helpers.fakes import FakeLangevin, FakeUncertaintyCalculator, FixedCalculator
from tests.helpers.interface_checks import check_ase_calculator_interface, check_energy_force_results


@pytest.mark.parametrize("sampler_name", ["neb_sampler", "dimer_sampler"])
@pytest.mark.parametrize(
    "config,rank,expected",
    [({}, "2", "cuda:2"), ({"device": "cuda:1"}, "2", "cuda:1"), ({"device": "cpu"}, "2", "cpu")],
    ids=["worker_rank", "explicit_gpu", "explicit_cpu"],
)
def test_reactive_sampler_selects_its_device_like_mlmd(monkeypatch, sampler_name, config, rank, expected):
    current = []
    fake_torch = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4,
                                                                  set_device=current.append))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("PARSL_WORKER_RANK", rank)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    requested = []

    class Loaded(Exception):
        pass

    def load_calculators(path, device):
        requested.append(device)
        raise Loaded

    monkeypatch.setattr(reactive_sampler, "load_module_from_config", lambda *args: load_calculators)
    with pytest.raises(Loaded):
        getattr(reactive_sampler, sampler_name)(SimpleNamespace(metadata={}), config, "model-{:04d}", 0, 3, 1, 4)
    assert requested == [expected]
    # A worker's GPU becomes its current device before the models load.
    assert current == ([expected] if expected.startswith("cuda:") else [])


class _Rounds:
    """Stand-ins for the reactive sampler's optimizers and ensemble: each optimization moves every image along x,
    and the spread passes Escut once ``hot_round`` optimizations have run."""

    def __init__(self, hot_round):
        self.hot_round, self.optimizations, self.starts = hot_round, 0, []
        rounds = self

        class Spread(Calculator):
            implemented_properties = ["energy", "forces", "energy_stdev", "forces_stdev_mean", "forces_stdev_max"]

            def __init__(self, members):
                super().__init__()

            def calculate(self, atoms=None, properties=("energy_stdev",), system_changes=all_changes):
                hot = rounds.optimizations >= rounds.hot_round
                self.results = {"energy_stdev": 10.0 if hot else 0.0, "forces_stdev_mean": 0.0,
                                "forces_stdev_max": 0.0, "energy": 0.0, "forces": np.zeros((len(atoms), 3))}

        class Optimizer:
            def __init__(self, target, **kwargs):
                images = getattr(target, "images", None)
                self.images = images if images is not None else [target]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def run(self, fmax, steps):
                rounds.starts.append(self.images[len(self.images) // 2].positions.copy())
                rounds.optimizations += 1
                for image in self.images:
                    image.positions += [0.01, 0.0, 0.0]

        self.Spread, self.Optimizer = Spread, Optimizer


def _reactive_molecule():
    reactant = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[8.0] * 3)
    product = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[8.0] * 3)
    for atoms in (reactant, product):
        atoms.info.update(charge=0, mult=3)
        atoms.set_initial_magnetic_moments([1.0, 1.0])
    molecule = MoleculesObject(reactant.copy(), "reaction")
    molecule.update_metadata({"reactant": reactant, "product": product, "ts": product.copy()})
    return molecule


@pytest.mark.parametrize("method", ["neb", "dimer"])
def test_reactive_sampler_checks_every_optimization_and_continues_its_path(monkeypatch, method):
    rounds = _Rounds(hot_round=3)
    monkeypatch.setattr(reactive_sampler, "load_module_from_config", lambda *args: lambda path, device: [])
    monkeypatch.setattr(reactive_sampler, "_reactive_device", lambda *args: "cpu")
    monkeypatch.setattr(reactive_sampler, "MLMD_calculator", rounds.Spread)
    monkeypatch.setattr(reactive_sampler, "BFGS", rounds.Optimizer)
    monkeypatch.setattr(reactive_sampler, "MinModeTranslate", lambda atoms, **kwargs: rounds.Optimizer(atoms))
    monkeypatch.setattr(reactive_sampler, "MinModeAtoms", lambda atoms, control: atoms)
    methods = []

    def neb(images, **kwargs):
        methods.append(kwargs.get("method"))
        return NEB(images, **kwargs)

    monkeypatch.setattr(reactive_sampler, "NEB", neb)
    molecule = _reactive_molecule()
    before = {key: molecule.get_metadata()[key].positions.copy() for key in ("reactant", "product", "ts")}
    result = reactive_sampler.reactive_sampling.func(
        molecule, {}, "model-{:04d}", 0, 0, "unused", N_neb=3, max_iter=3, neb_steps=5,
        reactive_sampling_method=method, Escut=1.0, Fscut=100.0)
    # Three rounds, three optimizations, and the third, the only one over the cutoff, gives the frame.
    assert rounds.optimizations == 3 and result.get_atoms() is not None
    # The frame is labeled in the reaction's own charge and spin state.
    assert result.get_atoms().info == {"charge": 0, "mult": 3}
    np.testing.assert_array_equal(result.get_atoms().get_initial_magnetic_moments(), [1.0, 1.0])
    if method == "neb":
        # Every round's band, the first and those it continues, uses the same NEB method whatever ASE's default.
        assert methods == ["improvedtangent"] * 3
    # Each round starts where the previous one stopped.
    for earlier, later in zip(rounds.starts, rounds.starts[1:]):
        np.testing.assert_allclose(later, earlier + [0.01, 0.0, 0.0])
    for key, positions in before.items():
        np.testing.assert_array_equal(molecule.get_metadata()[key].positions, positions)
        assert molecule.get_metadata()[key].calc is None


@pytest.mark.parametrize("uncertain", [0.74, 1.12, 1.5], ids=["reactant", "between", "product"])
def test_neb_sampling_screens_the_whole_path_with_both_ends(monkeypatch, uncertain):
    """An ensemble can disagree only on the reactant, which nothing else in the sampler would find."""
    rounds = _Rounds(hot_round=0)

    class SpreadAt(rounds.Spread):
        def calculate(self, atoms=None, *args, **kwargs):
            super().calculate(atoms, *args, **kwargs)
            self.results["energy_stdev"] = 10.0 if abs(atoms.positions[1, 0] - uncertain) < 0.1 else 0.0

    monkeypatch.setattr(reactive_sampler, "load_module_from_config", lambda *args: lambda path, device: [])
    monkeypatch.setattr(reactive_sampler, "_reactive_device", lambda *args: "cpu")
    monkeypatch.setattr(reactive_sampler, "MLMD_calculator", SpreadAt)
    monkeypatch.setattr(reactive_sampler, "BFGS", lambda band: SimpleNamespace(run=lambda fmax, steps: None))
    result = reactive_sampler.reactive_sampling.func(
        _reactive_molecule(), {}, "model-{:04d}", 0, 0, "unused", N_neb=3, max_iter=1, neb_steps=5,
        reactive_sampling_method="neb", Escut=1.0, Fscut=100.0)
    assert result.get_atoms() is not None
    np.testing.assert_allclose(result.get_atoms().positions[1], [uncertain, 0, 0], atol=1e-9)


@pytest.mark.science
@pytest.mark.parametrize("pbc", [True, False], ids=["periodic", "molecule"])
def test_a_neb_path_crosses_a_periodic_boundary_the_short_way(monkeypatch, pbc):
    monkeypatch.setattr(reactive_sampler, "load_module_from_config", lambda *args: lambda path, device: [])
    monkeypatch.setattr(reactive_sampler, "_reactive_device", lambda *args: "cpu")
    monkeypatch.setattr(reactive_sampler, "MLMD_calculator", _Rounds(hot_round=9).Spread)
    monkeypatch.setattr(reactive_sampler, "BFGS", lambda band: SimpleNamespace(run=lambda fmax, steps: None))
    cell = np.array([[8.0, 0, 0], [3.0, 7.0, 0], [0, 0, 9.0]])
    start, step = np.array([5.0, 6.8, 1.0]), np.array([0.2, 0.4, 0.0])  # Ends past the second cell vector's face.
    reactant = Atoms("CH", positions=[[1, 1, 1], start], cell=cell, pbc=pbc)
    product = Atoms("CH", positions=[[1, 1, 1], start + step - cell[1]], cell=cell, pbc=pbc)
    molecule = MoleculesObject(reactant.copy(), "reaction")
    molecule.update_metadata({"reactant": reactant, "product": product})
    images = reactive_sampler.neb_sampler(molecule, {}, "model-{:04d}", 0, 3, 5, 0)
    path = np.array([image.positions[1] for image in images[:-1]])
    whole = step if pbc else step - cell[1]
    np.testing.assert_allclose(path, start + np.outer([0, 0.25, 0.5, 0.75], whole), atol=1e-9)
    np.testing.assert_allclose([image.positions[0] for image in images], [[1, 1, 1]] * 5, atol=1e-12)


def test_reactive_sampler_fails_without_a_gpu_unless_cpu_is_requested(monkeypatch):
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="No GPU"):
        reactive_sampler._reactive_device({}, 4)


@pytest.mark.science
@pytest.mark.parametrize("r_start, energy", [(1.0, 2.0), (0.0, 4.0)])
def test_well_pulls_outlying_atoms_inward(r_start, energy):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    calc = Well_Potential(r_start=r_start, force=2.0, origin=[0.0, 0.0, 0.0], mass_weighted=False)

    calc.calculate(atoms, properties=["energy", "forces"])

    assert calc.results["energy"] == energy
    np.testing.assert_allclose(calc.results["forces"], [[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])


@pytest.mark.science
def test_well_forces_scale_with_mass():
    atoms = Atoms("HeH", positions=[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    calc = Well_Potential(r_start=1.0, force=1.0, origin=[0.0, 0.0, 0.0])

    calc.calculate(atoms, properties=["energy", "forces"])

    masses = atoms.get_masses()
    np.testing.assert_allclose(calc.results["forces"][:, 0], -masses)


@pytest.mark.science
def test_well_cannot_zero_energy_or_forces():
    atoms = Atoms("H", positions=[[2.0, 0.0, 0.0]])
    calc = Well_Potential(
        r_start=1.0,
        force=2.0,
        origin=[0.0, 0.0, 0.0],
        zero_properties=["energy", "potential_energy", "forces", "stress"],
    )

    calc.calculate(atoms, properties=["energy", "forces", "stress"])

    assert calc.zero_properties == ["stress"]
    assert "energy" in calc.implemented_properties
    assert "potential_energy" in calc.implemented_properties
    assert "forces" in calc.implemented_properties
    assert "stress" in calc.implemented_properties
    assert calc.results["energy"] == 2.0 * atoms.get_masses()[0]
    np.testing.assert_allclose(calc.results["forces"], [[-2.0 * atoms.get_masses()[0], 0.0, 0.0]])
    assert calc.results["stress"] == 0


@pytest.mark.science
def test_mlmd_calculator_averages_the_ensemble(fixed_calculator_factory):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])
    model_a = fixed_calculator_factory(energy=1.0, forces=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model_b = fixed_calculator_factory(energy=3.0, forces=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    calc = MLMD_calculator([model_a, model_b])

    check_ase_calculator_interface(
        calc, atoms, ["energy", "forces", "energy_stdev", "forces_stdev_mean", "forces_stdev_max"]
    )
    check_energy_force_results(calc.results, len(atoms))
    assert calc.results["energy"] == 2.0
    np.testing.assert_allclose(calc.results["forces"], [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert calc.results["energy_stdev"] == 1.0
    assert calc.results["forces_stdev_max"] == 1.0
    assert calc.results["forces_stdev_mean"] == 1.0 / 3.0
    assert calc.get_property("forces_stdev_rms", atoms) == pytest.approx(np.sqrt(1 / 3))
    assert "E_en_bias" not in calc.results
    assert "F_en_bias" not in calc.results


@pytest.mark.science
@pytest.mark.parametrize("weight", [None, 0.0])
def test_mlmd_calculator_single_model_has_zero_uncertainty(fixed_calculator_factory, weight):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    model = fixed_calculator_factory(energy=1.5, forces=[[0.1, 0.2, 0.3]])
    calc = MLMD_calculator([model], udd_bias_weight=weight)

    calc.calculate(atoms, ["energy", "forces", "energy_stdev", "forces_stdev_mean", "forces_stdev_max"])

    assert calc.results["energy"] == 1.5
    np.testing.assert_allclose(calc.results["forces"], [[0.1, 0.2, 0.3]])
    assert calc.results["energy_stdev"] == 0.0
    assert calc.results["forces_stdev_mean"] == 0.0
    assert calc.results["forces_stdev_max"] == 0.0
    assert calc.results["forces_stdev_rms"] == 0.0


@pytest.mark.parametrize("count,options", [
    (1, {"udd_bias_weight": -0.5}),
    (2, {"udd_bias_weight": np.inf}),
    (2, {"udd_bias_weight": -0.5, "udd_bias_eps": -1.0}),
])
def test_the_ase_calculator_rejects_invalid_udd_before_dynamics(count, options):
    models = [FixedCalculator(1.0, [[0.0, 0.0, 0.0]]) for _ in range(count)]
    with pytest.raises(ValueError, match="udd_bias|UDD"):
        MLMD_calculator(models, well_params={"r_start": 1.0, "force": 1.0}, **options)


def test_reusing_models_does_not_count_a_well_as_an_ensemble_member():
    models = [FixedCalculator(1.0, [[0., 0., 0.]])]
    well = {"r_start": 0., "force": 1.}
    MLMD_calculator(models, well_params=well)
    with pytest.raises(ValueError, match="udd_bias_weight"):
        MLMD_calculator(models, well_params=well, udd_bias_weight=-0.5)
    assert len(models) == 1 and "zero_properties" not in well


@pytest.mark.science
def test_mlmd_calculator_applies_udd_bias(fixed_calculator_factory):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])
    model_a = fixed_calculator_factory(energy=1.0, forces=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model_b = fixed_calculator_factory(energy=3.0, forces=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    calc = MLMD_calculator([model_a, model_b], udd_bias_weight=0.5)

    calc.calculate(atoms, ["energy", "forces"])

    assert calc.results["energy_stdev"] == 1.0
    assert calc.results["unbiased_energy"] == 2.0
    np.testing.assert_allclose(calc.results["unbiased_forces"], [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert calc.results["E_en_bias"] == 0.5
    np.testing.assert_allclose(calc.results["F_en_bias"], [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    assert calc.results["energy"] == 2.5
    np.testing.assert_allclose(calc.results["forces"], [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0]])


@pytest.mark.science
def test_float32_members_resolve_a_one_step_energy_difference():
    # The mean lies halfway between adjacent float32 numbers. Rounding it back to float32
    # overstates the spread by sqrt(2) and weakens the bias force by the same factor.
    energy = np.float32(10000.0)
    step = np.spacing(energy)
    models = [FixedCalculator(energy, [[1., 0., 0.]]), FixedCalculator(energy + step, [[-1., 0., 0.]])]
    calc = MLMD_calculator(models, udd_bias_weight=-0.45)
    calc.calculate(Atoms("H"), ["energy", "forces"])
    assert calc.results["energy_stdev"] == float(step) / 2
    assert calc.results["E_en_bias"] == pytest.approx(-0.45 * float(step) / 2)
    assert calc.results["F_en_bias"][0, 0] == pytest.approx(0.45)


@pytest.mark.science
def test_identical_float32_predictions_have_zero_spread_and_bias():
    value = np.float32(-100000.015625)
    models = [FixedCalculator(value, [[0., 0., 0.]]) for _ in range(3)]
    for member in models:
        member.forces = np.full((1, 3), value, dtype=np.float32)
    calc = MLMD_calculator(models, udd_bias_weight=-0.45)
    calc.calculate(Atoms("H"), ["energy_stdev", "forces_stdev_rms"])
    assert calc.results["energy_stdev"] == calc.results["forces_stdev_rms"] == 0
    assert calc.results["E_en_bias"] == 0


@pytest.mark.science
def test_agreeing_models_get_no_udd_bias(fixed_calculator_factory):
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    model_a = fixed_calculator_factory(energy=1.5, forces=[[0.1, 0.2, 0.3]])
    model_b = fixed_calculator_factory(energy=1.5, forces=[[0.1, 0.2, 0.3]])
    calc = MLMD_calculator([model_a, model_b], udd_bias_weight=0.5)

    calc.calculate(atoms, ["energy", "forces"])

    assert calc.results["energy_stdev"] == 0.0
    assert calc.results["E_en_bias"] == 0.0
    np.testing.assert_allclose(calc.results["F_en_bias"], [[0.0, 0.0, 0.0]])
    assert calc.results["energy"] == calc.results["unbiased_energy"]
    np.testing.assert_allclose(calc.results["forces"], calc.results["unbiased_forces"])


@pytest.mark.science
def test_udd_bias_ignores_the_well(fixed_calculator_factory):
    atoms = Atoms("H2", positions=[[0.2, 0.0, 0.0], [0.0, 0.0, 0.7]])
    model_a = fixed_calculator_factory(energy=1.0, forces=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model_b = fixed_calculator_factory(energy=3.0, forces=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    calc = MLMD_calculator(
        [model_a, model_b],
        well_params={"r_start": 0.0, "force": 10.0, "origin": [0.0, 0.0, 0.0], "mass_weighted": False},
        udd_bias_weight=0.5,
    )

    calc.calculate(atoms, ["energy", "forces"])

    assert calc.results["energy_stdev"] == 1.0
    assert calc.results["E_en_bias"] == 0.5
    np.testing.assert_allclose(calc.results["F_en_bias"], [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    assert calc.results["unbiased_energy"] == pytest.approx(2.0 + 10.0 * (0.2 + 0.7))
    assert calc.get_property("forces_stdev_rms", atoms) == pytest.approx(np.sqrt(1 / 3))


@pytest.mark.science
@pytest.mark.parametrize("acquisition", [
    {"strategy": "largest", "eligibility": ["force_rms"]},
    {"strategy": "largest", "eligibility": ["spread"],
     "terms": {"spread": {"uncertainty": "Fsrms", "cutoff": 0.7}}},
])
def test_single_structure_acquisition_can_trigger_on_rms_force_spread(acquisition, h2_atoms):
    # One component has spread 2, the other five have zero. Only RMS exceeds its cutoff.
    models = [FixedCalculator(0.0, [[0.0, 0.0, 0.0], [0.0, force, 0.0]]) for force in (-2.0, 2.0)]
    result = mlmd_sampling(
        MoleculesObject(h2_atoms, "rms"), MLMD_calculator(models), dt=0.5, maxt=0.0005, Ncheck=1,
        Tsrt=0.0, Tend=0.0, Tamp=0.0, Tper=1.0, Ramp=None, Rper=None, Rend=None, distcut=0.1,
        acquisition=acquisition, Escut=1.0, Fscut=0.7)
    assert result.get_atoms() is not None
    metadata = result.get_metadata()
    assert metadata["Fsrms"] == pytest.approx(np.sqrt(4 / 6))
    assert not metadata["Fcrit"] and not metadata["Fmcrit"]
    assert metadata["acquisition_trigger_flags"] == {acquisition["eligibility"][0]: True}


def test_mlmd_sampling_density_schedule_changes_the_cell(monkeypatch):
    mlmd_sampling_module = importlib.import_module("alframework.samplers.mlmd_sampling")

    monkeypatch.setattr(mlmd_sampling_module, "Langevin", FakeLangevin)

    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        cell=np.eye(3) * 10.0,
        pbc=True,
    )
    molecule = MoleculesObject(atoms, "h2-density")
    mass = np.sum(atoms.get_masses())
    initial_volume = atoms.get_volume()
    density_unit_conversion = 1.66054e-24 / 1.0e-24
    starting_density_value = density_unit_conversion * mass / initial_volume

    result = mlmd_sampling_module.mlmd_sampling(
        molecule,
        FakeUncertaintyCalculator(),
        dt=1000.0,
        maxt=2.0,
        Escut=1.0,
        Fscut=1.0,
        Ncheck=1,
        Tamp=0.0,
        Tper=1.0,
        Tsrt=300.0,
        Tend=300.0,
        Ramp=0.2,
        Rper=2.0,
        Rend=2.0,
        distcut=0.1,
    )

    # The checks see steps 1 and 2, at 1 and 2 ps; the schedule is set at each check's time.
    expected_final_density = (1.0e-24 / 1.66054e-24) * annealing_schedule(
        t=2.0,
        tmax=2.0,
        amp=0.2,
        per=2.0,
        srt=starting_density_value,
        end=2.0,
    )

    assert result.get_atoms() is None
    assert len(result.get_metadata()["denss"]) == 2
    assert np.isclose(result.get_metadata()["denss"][-1], expected_final_density)
    assert np.isclose(result.get_metadata()["cell"].volume, mass / expected_final_density)


def test_udd_task_requires_a_bias_weight(h2_atoms):
    udd_sampling_module = importlib.import_module("alframework.samplers.udd_sampling")
    molecule = MoleculesObject(h2_atoms, "h2-udd")

    with pytest.raises(ValueError, match="udd_bias_weight"):
        error = udd_sampling_module.simple_udd_sampling_task.func(
            molecule,
            {"MLMD_calculator_options": {"well_params": None}},
            "models/model-{:04d}",
            0,
            1,
        )
        error.reraise()


@pytest.mark.parametrize("task,settings,message", [
    (simple_udd_sampling_task, {"udd_bias_weight": 0.5, "MLMD_calculator_options": {"udd_bias_weight": -0.5}},
     r"Top-level udd_bias_weight=0\.5 conflicts with MLMD_calculator_options\.udd_bias_weight=-0\.5"),
    (simple_mlmd_sampling_task, {"MLMD_calculator_options": {"udd_bias_eps": -1.0}}, "udd_bias_eps"),
    (simple_udd_sampling_task, {"use_potential_specific_code": "neurochem", "udd_bias_weight": -0.5},
     "NeuroChem"),
    (simple_mlmd_sampling_task, {"use_potential_specific_code": "neurochem",
                                "MLMD_calculator_options": {"udd_bias_weight": 0.2}}, "NeuroChem"),
    (simple_mlmd_sampling_task, {"use_potential_specific_code": "neurochem", "Fscut": 0.1,
                                "acquisition": {"strategy": "largest", "eligibility": ["force_rms"]}}, "force_rms"),
    (simple_mlmd_sampling_task, {"use_potential_specific_code": "neurochem",
                                "acquisition": {"strategy": "largest", "eligibility": ["spread"],
                                                "terms": {"spread": {"uncertainty": "Fsrms", "cutoff": 0.1}}}},
     "Fsrms"),
])
def test_simple_tasks_reject_unsupported_settings_at_startup_and_on_workers(task, settings, message, h2_atoms):
    with pytest.raises(ValueError, match=message):
        validate_task_config(task, settings, {})
    with pytest.raises(ValueError, match=message):
        error = task.func(MoleculesObject(h2_atoms, "invalid"), settings, "models/model-{:04d}", 0, 1)
        error.reraise()


@pytest.mark.parametrize("source", ["top", "nested", "both"])
def test_udd_task_passes_bias_to_the_sampler(monkeypatch, h2_atoms, source):
    udd_sampling_module = importlib.import_module("alframework.samplers.udd_sampling")
    molecule = MoleculesObject(h2_atoms, "h2-udd")
    captured = {}

    def fake_mlmd_task(molecule_object, sampler_config, model_path, current_model_id, gpus_per_node):
        captured["molecule_object"] = molecule_object
        captured["sampler_config"] = sampler_config
        captured["model_path"] = model_path
        captured["current_model_id"] = current_model_id
        captured["gpus_per_node"] = gpus_per_node
        return molecule_object

    monkeypatch.setattr(udd_sampling_module.simple_mlmd_sampling_task, "func", fake_mlmd_task)

    original_config = {
        "MLMD_calculator_options": {"well_params": None},
        "dt": 0.25,
    }
    if source != "nested":
        original_config["udd_bias_weight"] = 0.45
    if source != "top":
        original_config["MLMD_calculator_options"]["udd_bias_weight"] = 0.45
    before = original_config["MLMD_calculator_options"].copy()
    validate_task_config(simple_udd_sampling_task, original_config, {})
    result = udd_sampling_module.simple_udd_sampling_task.func(
        molecule,
        original_config,
        "models/model-{:04d}",
        7,
        4,
    )

    assert result is molecule
    assert captured["molecule_object"] is molecule
    assert captured["model_path"] == "models/model-{:04d}"
    assert captured["current_model_id"] == 7
    assert captured["gpus_per_node"] == 4
    assert captured["sampler_config"]["dt"] == 0.25
    assert captured["sampler_config"]["MLMD_calculator_options"] == {
        "well_params": None,
        "udd_bias_weight": 0.45,
    }
    assert "udd_bias_weight" not in captured["sampler_config"]
    assert original_config["MLMD_calculator_options"] == before
    assert ("udd_bias_weight" in original_config) == (source != "nested")


@pytest.mark.parametrize(
    "atoms, expected",
    [
        (Atoms("H2", positions=[[0.1, 0, 0], [9.9, 0, 0]], cell=[10] * 3, pbc=True), 0.2),
        (Atoms("H2", positions=[[0.1, 0, 0], [9.9, 0, 0]], cell=[10] * 3), 9.8),
        (Atoms("H3", positions=[[0, 0, 0], [0, 0, 0], [2, 0, 0]]), 0.0),
        (Atoms("H2", positions=[[0, 0, 0], [10, 0, 0]], cell=[10] * 3, pbc=True), 0.0),
        (
            Atoms("H2", positions=[[0.1, 0.1, 0], [9.9, 9.9, 0]], cell=[10] * 3, pbc=[True, False, False]),
            np.hypot(0.2, 9.8),
        ),
        (
            Atoms(
                "H2",
                scaled_positions=[[0.1, 0.01, 0.1], [0.1, 0.99, 0.1]],
                cell=[[8, 0, 0], [2, 7, 0], [1, 0.5, 6]],
                pbc=True,
            ),
            0.02 * np.sqrt(53),
        ),
        (Atoms("He", cell=[0.1] * 3, pbc=True), np.inf),
        (Atoms(), np.inf),
    ],
    ids=[
        "periodic_image",
        "nonperiodic_cell",
        "overlapping_atoms",
        "atoms_one_cell_apart",
        "partly_periodic",
        "triclinic_cell",
        "single_atom",
        "no_atoms",
    ],
)
def test_minimum_distance_handles_every_cell_type(atoms, expected):
    positions, cell, pbc = atoms.positions.copy(), atoms.cell.copy(), atoms.pbc.copy()
    assert minimum_distance(atoms) == pytest.approx(expected)
    np.testing.assert_array_equal(atoms.positions, positions)
    np.testing.assert_array_equal(atoms.cell, cell)
    np.testing.assert_array_equal(atoms.pbc, pbc)


def _all_pairs_minimum(atoms):
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min()) if len(atoms) > 1 else float("inf")


def _random_structures():
    rng = np.random.default_rng(7)
    cubic = Atoms("H64", positions=rng.uniform(0, 8, (64, 3)), cell=[8] * 3, pbc=True)
    skewed_cell = [[7.0, 0, 0], [3.5, 6.0, 0], [2.0, 2.5, 5.5]]
    skewed = Atoms("H50", scaled_positions=rng.uniform(0, 1, (50, 3)), cell=skewed_cell, pbc=True)
    tiny = Atoms("H2", scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.7, 0.4]], cell=[2.0, 2.2, 1.9], pbc=True)
    gas = Atoms("H3", positions=rng.uniform(0, 30, (3, 3)), cell=[30] * 3, pbc=True)  # no pair within 3 A
    slab = Atoms("H40", positions=rng.uniform(0, 9, (40, 3)), cell=[9, 9, 9], pbc=[True, True, False])
    molecule = Atoms("H30", positions=rng.uniform(0, 6, (30, 3)))
    coincident = Atoms("H3", positions=[[1, 1, 1], [1, 1, 1], [4, 4, 4]], cell=[10] * 3, pbc=True)
    return dict(cubic=cubic, skewed=skewed, tiny=tiny, gas=gas, slab=slab, molecule=molecule, coincident=coincident)


@pytest.mark.science
@pytest.mark.parametrize("name", list(_random_structures()))
def test_minimum_distance_matches_the_all_pairs_minimum_image(name):
    atoms = _random_structures()[name]
    assert minimum_distance(atoms) == pytest.approx(_all_pairs_minimum(atoms), rel=1e-12, abs=1e-12)


def test_minimum_distance_uses_the_all_pairs_matrix_for_molecules(monkeypatch):
    """Without a cell, a neighbor search costs more than the matrix at molecular sizes."""
    import ase.neighborlist
    atoms = _random_structures()["molecule"]
    expected = _all_pairs_minimum(atoms)
    monkeypatch.setattr(ase.neighborlist, "neighbor_list", lambda *args, **kwargs: pytest.fail("neighbor search used"))
    assert minimum_distance(atoms) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_minimum_distance_skips_the_all_pairs_matrix_for_dense_structures(monkeypatch):
    """The O(N^2) matrix is only for structures with no pair within the search radius."""
    atoms = _random_structures()["cubic"]
    expected = _all_pairs_minimum(atoms)
    monkeypatch.setattr(Atoms, "get_all_distances", lambda *args, **kwargs: pytest.fail("all-pairs matrix used"))
    assert minimum_distance(atoms) == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "batched"])
@pytest.mark.parametrize(
    "positions, periodic, cutoff, rejected, expected",
    [
        ([[0.1, 0, 0], [9.9, 0, 0]], True, 0.5, True, 0.2),
        ([[0.1, 0, 0], [9.9, 0, 0]], False, 0.5, False, 9.8),
        ([[0, 0, 0], [0, 0, 0]], False, 0.5, True, 0.0),
        ([[0, 0, 0], [10, 0, 0]], True, 0.5, True, 0.0),
        ([[0, 0, 0], [1, 0, 0]], False, 1.0, False, 1.0),
    ],
    ids=[
        "across_periodic_boundary",
        "same_distance_without_periodicity",
        "overlapping_atoms",
        "overlapping_periodic_image",
        "exactly_at_cutoff",
    ],
)
def test_close_contacts_are_rejected(legacy, positions, periodic, cutoff, rejected, expected):
    atoms = Atoms("H2", positions=positions, cell=[10] * 3, pbc=periodic)
    molecule = MoleculesObject(atoms, "screen")
    models = [FixedCalculator(0.0, np.zeros((2, 3))) for _ in range(2)]
    config = dict(dt=0.5, maxt=0.001, Ncheck=1, Escut=1.0, Fscut=1.0, distcut=cutoff, min_time=0.0)
    if legacy:
        result = mlmd_sampling(
            molecule,
            MLMD_calculator(models, well_params=None),
            **config,
            Tamp=0.0,
            Tper=1.0,
            Tsrt=0.0,
            Tend=0.0,
            Ramp=None,
            Rper=None,
            Rend=None,
        )
    else:
        config.update(
            srt_temp=[0.0, 0.0],
            end_temp=[0.0, 0.0],
            amp_temp=[0.0, 0.0],
            per_temp=[1.0, 1.0],
            amp_dens=None,
            per_dens=None,
            end_dens=None,
            MLMD_calculator_options={"well_params": None},
        )
        (result,) = sample_trajectories([molecule], models, config)
        assert result.get_metadata()["trajectory_outcome"] == ("rejected" if rejected else "completed")
    assert bool(result.get_metadata()["distcrit"]) is rejected
    assert result.get_metadata()["distmin"] == pytest.approx(expected)
    assert result.get_atoms() is None


def test_serial_sampler_labels_close_contacts_when_asked():
    atoms = Atoms("H2", positions=[[0.1, 0, 0], [9.9, 0, 0]], cell=[10] * 3, pbc=True)
    models = [FixedCalculator(0.0, np.zeros((2, 3))) for _ in range(2)]
    config = dict(dt=0.5, maxt=0.001, Ncheck=1, Escut=1.0, Fscut=1.0, distcut=1.0, min_time=0.0,
                  Tamp=0.0, Tper=1.0, Tsrt=0.0, Tend=0.0, Ramp=None, Rper=None, Rend=None)
    labeled = mlmd_sampling(MoleculesObject(atoms.copy(), "screen"), MLMD_calculator(models, well_params=None),
                            **config, acquisition={"distcut_frames": "label"})
    assert labeled.get_metadata()["distcrit"] and labeled.get_atoms() is not None
    assert not labeled.get_atoms().constraints


def test_final_frame_selection_needs_the_batched_sampler():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    models = [FixedCalculator(0.0, np.zeros((2, 3))) for _ in range(2)]
    config = dict(dt=0.5, maxt=0.001, Ncheck=1, Escut=1.0, Fscut=1.0, distcut=0.5, min_time=0.0,
                  Tamp=0.0, Tper=1.0, Tsrt=0.0, Tend=0.0, Ramp=None, Rper=None, Rend=None)
    with pytest.raises(ValueError, match="requires the batched sampler"):
        mlmd_sampling(MoleculesObject(atoms, "frame"), MLMD_calculator(models, well_params=None), **config,
                      acquisition={"selection": {"mode": "final_frame"}})


def test_mlmd_sampling_takes_its_settings_by_keyword():
    """main took Escut and Fscut fifth and sixth; an old positional call now fails instead of binding wrong values."""
    with pytest.raises(TypeError, match="positional"):
        mlmd_sampling(None, None, 0.5, 1.0, 0.1, 0.2, 10, 0, 1, 300, 300, None, None, None)


def test_a_task_that_skips_its_trajectory_file_leaves_the_shared_config_alone(monkeypatch):
    """Tasks in one thread pool share sampler_config; one task's draw must not turn off files for the next."""
    from alframework.samplers import mlmd_sampling as module

    seen = []

    def sampled(molecule_object, trajectory_interval=None):  # build_input_dict fills these by name.
        seen.append(trajectory_interval)

    monkeypatch.setattr(module, "load_module_from_config", lambda *args: lambda path, device: [])
    monkeypatch.setattr(module, "MLMD_calculator", lambda calculators, **options: None)
    monkeypatch.setattr(module, "mlmd_sampling", sampled)
    monkeypatch.setattr(module, "use_device", lambda device: "cpu")
    monkeypatch.setattr(module, "sampling_device", lambda config, gpus: "cpu")
    config = {"amp_temp": [0, 0], "per_temp": [1, 1], "srt_temp": [300, 300], "end_temp": [300, 300],
              "amp_dens": None, "per_dens": None, "end_dens": None, "ase_calculator": "unused",
              "MLMD_calculator_options": {}, "trajectory_frequency": 0, "trajectory_interval": 5,
              "dt": 0.5, "maxt": 1.0, "Ncheck": 10}
    module.simple_mlmd_sampling_task.func(MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]), "m"),
                                          config, "models/{}", 0, 0)
    assert seen == [None] and config["trajectory_interval"] == 5


def test_serial_sampler_refuses_a_density_schedule_for_a_cluster():
    """Density scaling moves every coordinate, so a cluster's bonds would be compressed."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    models = [FixedCalculator(0.0, np.zeros((2, 3))) for _ in range(2)]
    config = dict(dt=0.5, maxt=0.001, Ncheck=1, Escut=1.0, Fscut=1.0, distcut=0.5, min_time=0.0,
                  Tamp=0.0, Tper=1.0, Tsrt=0.0, Tend=0.0, Ramp=0.0, Rper=1.0, Rend=1.0)
    with pytest.raises(ValueError, match="Set end_dens to null for clusters"):
        mlmd_sampling(MoleculesObject(atoms, "cluster"), MLMD_calculator(models, well_params=None), **config)


@pytest.mark.science
def test_dynamics_biases_agree_on_numpy_and_torch():
    torch = pytest.importorskip("torch")
    from alframework.samplers.engines.biases import udd_coefficients, well_atom_energies_forces

    rng = np.random.default_rng(0)
    energies = rng.normal(size=(4, 3))
    for eps in (1e-12, 10.0):  # A spread below eps turns the force bias off.
        numpy_result = udd_coefficients(energies, 0.5, eps)
        torch_result = udd_coefficients(torch.as_tensor(energies), 0.5, eps)
        for expected, actual in zip(numpy_result, torch_result, strict=True):
            np.testing.assert_allclose(actual.numpy(), expected)
    np.testing.assert_allclose(numpy_result[1], 0.5 * energies.std(0))
    assert not numpy_result[0].any()
    positions, masses = rng.normal(scale=3.0, size=(6, 3)), rng.uniform(1.0, 16.0, size=6)
    origin = [0.5, 0.0, -0.5]
    positions[0] = origin
    for radius, mass_weighted in ((2.0, True), (2.0, False), (0.0, True), (0.0, False)):
        params = {"r_start": radius, "force": 0.3, "origin": origin, "mass_weighted": mass_weighted}
        numpy_result = well_atom_energies_forces(positions, masses, params)
        torch_result = well_atom_energies_forces(torch.as_tensor(positions), torch.as_tensor(masses), params)
        # Both backends share the same well formula. Check each against the physical result at the origin.
        for energy, force in (numpy_result, torch_result):
            assert energy[0] == 0.0
            np.testing.assert_array_equal(force[0], [0.0, 0.0, 0.0])
        for expected, actual in zip(numpy_result, torch_result, strict=True):
            np.testing.assert_allclose(actual.numpy(), expected)


def test_the_single_structure_sampler_ends_on_its_last_checked_step_and_takes_friction_per_fs(monkeypatch):
    """As in the multi-trajectory sampler: no steps after the check at maxt, and the same friction setting."""
    from ase import units

    module = importlib.import_module("alframework.samplers.mlmd_sampling")
    made = []

    class RecordingLangevin(FakeLangevin):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(module, "Langevin", RecordingLangevin)
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    settings = dict(dt=0.5, maxt=0.05, Escut=1e9, Fscut=1e9, Ncheck=30, Tamp=0.0, Tper=1.0, Tsrt=300.0,
                    Tend=300.0, Ramp=None, Rper=None, Rend=None, distcut=0.1)
    module.mlmd_sampling(MoleculesObject(atoms.copy(), "h2"), FakeUncertaintyCalculator(), **settings,
                         friction_per_fs=0.01)
    assert made[-1].run_calls == [1, 30, 30, 30, 9] and sum(made[-1].run_calls) == 100
    assert made[-1].friction == pytest.approx(0.01 / units.fs)
    module.mlmd_sampling(MoleculesObject(atoms.copy(), "h2"), FakeUncertaintyCalculator(), **settings)
    assert made[-1].friction == 0.02
