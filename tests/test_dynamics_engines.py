"""Dynamics engines: the packed TorchSim and ALCHEMI engines, and LAMMPS.

Each packed-engine test runs once per engine, shown in its test ID, and skips engines that aren't
installed. Physics is checked against ASE and MLMD_calculator. The LAMMPS tests need LAMMPS with
Python ML-IAP and a HIPPYNN with MLIAPEnsembleInterface, and skip without them. The whole file needs
torch. Set ALF_TEST_ENGINE_DEVICE to run on a GPU.
"""

import copy
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.verlet import VelocityVerlet

pytest.importorskip("torch")

from ase.io import write
from ase.neighborlist import neighbor_list

from alframework.ml_interfaces.ensemble_inference import (
    ASEEnsembleEvaluator,
    SelectedStateEvaluator,
    ensemble_statistics,
)
from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble, load_hippynn_batched_ensemble
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator  # noqa: E402
from alframework.samplers.batched_mlmd import sample_trajectories  # noqa: E402
from alframework.tools.molecules import MoleculesObject  # noqa: E402
from tests.helpers.engines import (  # noqa: E402
    DEVICE, Tether, engine_class, require_lammps, require_lammps_kokkos_cpu, require_lammps_mpi, without_net_force)
from tests.helpers.fakes import (
    QuadraticStateEnsemble,
    StateMember,
    spring_ensemble,  # noqa: E402
)

WATER = Atoms("OH2", positions=[[0, 0, 0], [1.25, 0, 0], [0.6, 1.0392, 0.05]])
CONFIG = dict(
    dt=0.5,
    maxt=0.1,
    Ncheck=5,
    distcut=0.5,
    min_time=0.0,
    Escut=0.012,
    Fscut=100.0,
    random_seed=4,
    srt_temp=[2500.0, 3500.0],
    end_temp=[2500.0, 3500.0],
    amp_temp=[0.0, 200.0],
    per_temp=[0.01, 0.05],
    amp_dens=None,
    per_dens=None,
    end_dens=None,
    driver={"strategy": "batched", "engine": "torchsim"},
    batching={"batch_size": 8},
)


def inputs():
    molecules = []
    for index in range(7):
        atoms = WATER.copy() if index % 2 == 0 else Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])
        if index == 5:
            atoms.positions[1] = [0.4, 0, 0]  # distcut rejection at the first check
        molecules.append(MoleculesObject(atoms, f"mol-0000-{index:010d}"))
    return molecules


@pytest.mark.parametrize("overlap", [False, True], ids=["across_periodic_boundary", "overlapping_atoms"])
def test_close_contacts_are_rejected(engine_name, overlap):
    bad = Atoms("H2", positions=[[0.1, 0, 0], [0.1 if overlap else 9.9, 0, 0]], cell=[10] * 3, pbc=True)
    good = Atoms("H2", positions=[[1, 0, 0], [2, 0, 0]], cell=[10] * 3, pbc=True)
    config = dict(
        CONFIG,
        dt=0.5,
        maxt=0.001,
        Ncheck=1,
        Escut=1.0,
        Fscut=1.0,
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
        MLMD_calculator_options={"well_params": None},
    )
    molecules = [MoleculesObject(a, name) for a, name in [(bad, "bad"), (good, "good")]]
    results = sample_trajectories(molecules, [Tether(0.0), Tether(0.0)], config, engine_class=engine_class(engine_name))
    assert [m.get_metadata()["trajectory_outcome"] for m in results] == ["rejected", "completed"]
    assert results[0].get_metadata()["distmin"] == pytest.approx(0.0 if overlap else 0.2)
    assert results[1].get_metadata()["distmin"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["first_trigger", "final_frame"])
def test_close_contacts_can_be_labeled(engine_name, mode):
    bad = Atoms("H2", positions=[[0.1, 0, 0], [9.9, 0, 0]], cell=[10] * 3, pbc=True)
    good = Atoms("H2", positions=[[1, 0, 0], [2, 0, 0]], cell=[10] * 3, pbc=True)
    config = dict(CONFIG, dt=0.5, maxt=0.001, Ncheck=1, Escut=1.0, Fscut=1.0, srt_temp=[0.0, 0.0],
                  end_temp=[0.0, 0.0], amp_temp=[0.0, 0.0], per_temp=[1.0, 1.0], amp_dens=None, per_dens=None,
                  end_dens=None, MLMD_calculator_options={"well_params": None},
                  acquisition={"selection": {"mode": mode}, "distcut_frames": "label"})
    molecules = [MoleculesObject(a, name) for a, name in [(bad, "bad"), (good, "good")]]
    results = sample_trajectories(molecules, [Tether(0.0), Tether(0.0)], config, engine_class=engine_class(engine_name))
    contact, clean = (m.get_metadata() for m in results)
    assert contact["trajectory_outcome"] == "eligible" and contact["distcrit"] is True and contact["step"] == 1
    assert contact["distmin"] == pytest.approx(0.2)
    assert results[0].get_atoms() is not None and not results[0].get_atoms().constraints
    if mode == "final_frame":
        assert contact["trajectory_final_step"] == 2 and clean["trajectory_outcome"] == "eligible"
    else:
        assert clean["trajectory_outcome"] == "completed"


def run(groups, config=CONFIG, models=spring_ensemble, engine_name="torchsim"):
    config = copy.deepcopy(config)
    config["driver"]["engine"] = engine_name
    results = {}
    for group in groups:
        copies = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in group]
        for molecule in sample_trajectories(copies, models(), copy.deepcopy(config), device=DEVICE):
            results[molecule.get_moleculeid()] = molecule
    return results


@pytest.mark.science
def test_zero_friction_langevin_matches_velocity_verlet(engine_name):
    reference = WATER.copy()
    reference.calc = MLMD_calculator(spring_ensemble())
    VelocityVerlet(reference, 0.5 * units.fs).run(40)
    engine = engine_class(engine_name)(
        [WATER.copy()], spring_ensemble(), 0.5, [0.0], [np.random.RandomState(0)], friction=0.0
    )
    engine.step([0], 40)
    np.testing.assert_allclose(engine.atoms(0).get_positions(), reference.get_positions(), atol=1e-12)
    assert engine.steps == [40]


def test_batching_does_not_change_results(engine_name):
    reference = run([[m] for m in inputs()], engine_name=engine_name)
    assert {"eligible", "rejected"} <= {r.get_metadata()["trajectory_outcome"] for r in reference.values()}
    assert len({r.get_metadata()["step"] for r in reference.values()}) >= 3
    for groups in ([inputs()], [inputs()[:3], inputs()[3:]], [list(reversed(inputs()))]):
        grouped = run(groups, engine_name=engine_name)
        for name, expected in reference.items():
            got = grouped[name]
            for key in ("trajectory_outcome", "step", "Es", "Fs", "temps", "random_seed", "frame_id"):
                if DEVICE != "cpu" and key in {"Es", "Fs"}:
                    assert got.get_metadata()[key] == pytest.approx(expected.get_metadata()[key], rel=1e-12, abs=1e-12)
                else:
                    assert got.get_metadata()[key] == expected.get_metadata()[key], (name, key)
            if expected.get_atoms() is not None:
                if DEVICE == "cpu":
                    np.testing.assert_array_equal(got.get_atoms().get_positions(), expected.get_atoms().get_positions())
                else:
                    np.testing.assert_allclose(
                        got.get_atoms().get_positions(), expected.get_atoms().get_positions(), rtol=1e-12, atol=1e-12
                    )


def test_labeling_close_contacts_leaves_final_frame_dynamics_unchanged(engine_name):
    # Uncertainty off, so every recorded violation is a close contact.
    final = dict(CONFIG, Escut=1e10, Fscut=1e10, acquisition={"selection": {"mode": "final_frame"}})
    plain = run([inputs()], config=final, engine_name=engine_name)
    labeled = run([inputs()], config=dict(final, acquisition=dict(final["acquisition"], distcut_frames="label")),
                  engine_name=engine_name)
    contacts = 0
    for name, expected in plain.items():
        got, want = labeled[name].get_metadata(), expected.get_metadata()
        assert got["temps"] == want["temps"] and got["trajectory_outcome"] == want["trajectory_outcome"], name
        assert got.get("trajectory_final_step", got["step"]) == want["step"], name
        violation = want.get("first_threshold_violation")
        if violation is not None and violation["distcrit"]:
            contacts += 1
            assert got["step"] == violation["step"], name
            np.testing.assert_allclose(labeled[name].get_atoms().get_positions(wrap=True), violation["positions"])
        else:
            assert got["step"] == want["step"], name
            np.testing.assert_array_equal(labeled[name].get_atoms().get_positions(), expected.get_atoms().get_positions())
    assert contacts >= 1


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["uncertainty", "summed"])
def test_batching_does_not_change_candidates(engine_name, strategy):
    config = dict(
        CONFIG,
        acquisition={
            "trajectory_policy": "continue",
            "strategy": strategy,
            **({"weights": {"energy": 1.0, "force_rms": 1.0}} if strategy == "summed" else {}),
            "selection": {"mode": "cohort_top_k", "cohort_size": 7, "k": 3},
        },
    )
    single, batched = (
        run([[m] for m in inputs()], config, engine_name=engine_name),
        run([inputs()], config, engine_name=engine_name),
    )
    for name in single:
        assert [c["frame_id"] for c in single[name].get_metadata()["acquisition_candidates"]] == [
            c["frame_id"] for c in batched[name].get_metadata()["acquisition_candidates"]
        ]
    assert max(len(r.get_metadata()["acquisition_candidates"]) for r in single.values()) > 1


def test_packed_udd_refuses_one_member_even_with_a_well():
    from alframework.samplers.engines.packed import PackedMLMDEngine

    options = {"well_params": {"r_start": 0.5, "force": 0.1}, "udd_bias_weight": -0.45}
    with pytest.raises(ValueError, match="udd_bias_weight"):
        PackedMLMDEngine([WATER.copy()], spring_ensemble()[:1], 0.5, [0.0], [np.random.default_rng(0)], options)


@pytest.mark.science
@pytest.mark.parametrize("weight", [-0.45, 0.45])
def test_udd_weight_sets_the_direction_of_the_bias(weight):
    # At r > 1.2 the disagreement of E_i = k_i (r - 1.2)^2 increases with separation.
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1.5, 0., 0.]])
    calculator = MLMD_calculator(spring_ensemble(), udd_bias_weight=weight)
    calculator.calculate(atoms, ["energy", "forces"])
    spread_k = np.sqrt(1.25)  # Population standard deviation of k = 2, 3, 4, 5.
    assert calculator.results["E_en_bias"] == pytest.approx(weight * spread_k * 0.3**2)
    assert calculator.results["F_en_bias"][1, 0] == pytest.approx(-weight * spread_k * 2 * 0.3)


@pytest.mark.science
@pytest.mark.parametrize("r_start", [0.0, 0.5])
def test_well_udd_forces_match_mlmd_calculator(engine_name, r_start):
    options = {"well_params": {"r_start": r_start, "force": 0.1}, "udd_bias_weight": 0.3}
    atoms = Atoms("OH2CH", positions=np.random.default_rng(0).normal(size=(5, 3)) * 1.6)
    if r_start == 0:
        atoms.positions[0] = 0  # A well with zero radius must give finite, zero force here.
    engine = engine_class(engine_name)(
        [atoms.copy()], spring_ensemble(), 0.5, [0.0], [np.random.RandomState(0)], calculator_options=options
    )
    calculator = MLMD_calculator(spring_ensemble(), **copy.deepcopy(options))
    calculator.calculate(atoms, properties=["energy", "forces"])
    assert np.isfinite(calculator.results["forces"]).all()
    assert np.isfinite(engine.state.forces.cpu().numpy()).all()
    np.testing.assert_allclose(engine.state.forces.cpu().numpy(), without_net_force(atoms, calculator.results["forces"]),
                               atol=1e-12)
    assert float(engine.state.energy[0]) == pytest.approx(calculator.results["energy"])


@pytest.mark.science
def test_selected_state_well_udd_forces_match_mlmd_calculator(engine_name):
    options = {"well_params": {"r_start": 0.5, "force": 0.1}, "udd_bias_weight": 0.3}
    atoms = Atoms("OH2CH", positions=np.random.default_rng(0).normal(size=(5, 3)) * 1.6)
    models = SelectedStateEvaluator(QuadraticStateEnsemble(), 1)
    engine = engine_class(engine_name)(
        [atoms.copy()], models, 0.5, [0.0], [np.random.RandomState(0)], calculator_options=options
    )
    reference = MLMD_calculator([StateMember(member, 1) for member in range(2)], **copy.deepcopy(options))
    reference.calculate(atoms, properties=["energy", "forces"])
    np.testing.assert_allclose(engine.state.forces.cpu().numpy(), without_net_force(atoms, reference.results["forces"]),
                               atol=1e-10)
    assert float(engine.state.energy[0]) == pytest.approx(reference.results["energy"])


@pytest.mark.science
def test_selected_state_bias_leaves_observations_unbiased(engine_name):
    options = {"well_params": {"r_start": 0.5, "force": 0.1}, "udd_bias_weight": 0.3}
    atoms = Atoms("OH2CH", positions=np.random.default_rng(0).normal(size=(5, 3)) * 1.6)
    models = SelectedStateEvaluator(QuadraticStateEnsemble(), 1)
    engine = engine_class(engine_name)(
        [atoms.copy()], models, 0.5, [0.0], [np.random.RandomState(0)], calculator_options=options
    )
    expected = models.predict([atoms])
    assert not np.allclose(engine.state.forces.cpu().numpy(), expected["forces"][0].mean(0))
    observed = engine.observe(0)["prediction"]
    np.testing.assert_allclose(observed["forces"][0], expected["forces"][0], atol=1e-12)
    [got], [want] = ensemble_statistics(observed), ensemble_statistics(expected)
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.science
@pytest.mark.slow
def test_langevin_holds_the_target_temperature(engine_name):
    rng = np.random.default_rng(0)
    # Hydrogens and oxygens: random forces scaled wrongly with the mass would still suit hydrogen's, about 1.
    systems = [Atoms("HO" * 4, positions=rng.normal(size=(8, 3)) * 0.05) for _ in range(32)]
    # Strong friction (inverse ASE time) so the short run holds many independent samples.
    engine = engine_class(engine_name)(
        systems,
        [Tether(4.0), Tether(5.0)],
        1.0,
        [300.0] * 32,
        [np.random.RandomState(i) for i in range(32)],
        friction=0.5,
    )
    temperatures = []
    for block in range(120):
        engine.step(list(range(32)), 10)
        if block >= 20:
            temperatures.append(np.mean([engine.atoms(i).get_temperature() for i in range(32)]))
    # Each system's center of mass is at rest (ASE's FixCom), so the 3N-3 remaining degrees of freedom,
    # which the running engine's Atoms count, are at the target.
    initial = float(np.mean(temperatures))
    assert initial == pytest.approx(300.0, rel=0.03)
    targets = np.array([200.0, 400.0] * 16)
    for index, target in enumerate(targets):
        engine.set_temperature(index, target)
    changed = []
    for block in range(120):
        assert not engine.step(list(range(32)), 10)
        if block >= 20:
            changed.append([engine.atoms(i).get_temperature() for i in range(32)])
    changed = np.asarray(changed)
    measured = {float(target): float(changed[:, targets == target].mean()) for target in (200.0, 400.0)}
    for target, mean in measured.items():
        assert mean == pytest.approx(target, rel=0.03)


def test_density_schedule_changes_the_cell(engine_name):
    box = WATER.copy()
    box.set_cell(np.eye(3) * 12.0)
    box.set_pbc(True)
    config = dict(CONFIG, Escut=100.0, amp_dens=[0.002, 0.002], per_dens=[0.02, 0.02], end_dens=[0.004, 0.004])
    molecules = [MoleculesObject(box.copy(), "box-a"), MoleculesObject(box.copy(), "box-b")]
    results = run([molecules], config, engine_name=engine_name)
    for name, result in results.items():
        metadata = result.get_metadata()
        assert metadata["trajectory_outcome"] == "completed"
        assert len(metadata["denss"]) > 0 and metadata["denss"][0] != metadata["denss"][-1]
        assert not np.allclose(np.asarray(metadata["cell"]), box.cell.array)
    solo = run([[molecules[0]]], config, engine_name=engine_name)["box-a"].get_metadata()
    np.testing.assert_array_equal(np.asarray(solo["cell"]), np.asarray(results["box-a"].get_metadata()["cell"]))


@pytest.mark.parametrize("pooled", [False, True], ids=["stop_policy", "continue_policy"])
def test_one_failed_trajectory_spares_the_others(engine_name, pooled):
    class Exploding(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.calls = 0

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            self.inner.calculate(atoms, properties, system_changes)
            self.results = dict(self.inner.results)
            if len(atoms) == 2:  # only the H2 member, after a few steps
                self.calls += 1
                if self.calls > 3:
                    self.results["forces"] = self.results["forces"] * np.nan

    config = copy.deepcopy(CONFIG)
    if pooled:
        # Establish an eligible frame before injecting a later failure.
        config["Escut"] = 1e-12
        config["acquisition"] = {
            "trajectory_policy": "continue",
            "selection": {"mode": "cohort_top_k", "cohort_size": 3, "k": 3},
        }
    clean = run([inputs()[:3]], config=config, engine_name=engine_name)
    failed = run(
        [inputs()[:3]], config=config, models=lambda: [Exploding(c) for c in spring_ensemble()], engine_name=engine_name
    )
    assert failed["mol-0000-0000000001"].get_metadata()["trajectory_outcome"] == "failed"
    assert "non-finite" in failed["mol-0000-0000000001"].get_metadata()["sampling_error"]
    if pooled:
        assert failed["mol-0000-0000000001"].get_metadata()["acquisition_candidates"]
    for name in ("mol-0000-0000000000", "mol-0000-0000000002"):
        assert failed[name].get_metadata()["step"] == clean[name].get_metadata()["step"]
        if DEVICE == "cpu":
            assert failed[name].get_metadata()["Es"] == clean[name].get_metadata()["Es"]
        else:
            assert failed[name].get_metadata()["Es"] == pytest.approx(
                clean[name].get_metadata()["Es"], rel=1e-12, abs=1e-12
            )


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("periodic", [False, True], ids=["molecular", "periodic"])
def test_batched_hippynn_matches_ase_calculators(periodic, engine_name, trained_ensemble):
    import torch

    rng = np.random.default_rng(1)
    systems = []
    for size, waters in ((6.5, 8), (7.5, 12), (5.0, 1)):
        positions = []
        for _ in range(waters):
            center = rng.uniform(0, size, 3)
            positions += [center, center + [0.96, 0, 0], center + [-0.24, 0.93, 0]]
        systems.append(Atoms("OH2" * waters, positions=positions, cell=np.eye(3) * size, pbc=periodic))
    batched = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE)
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(trained_ensemble), device=DEVICE)).predict(systems)
    energies, forces = batched.evaluate(
        torch.as_tensor(np.concatenate([a.numbers for a in systems])),
        torch.as_tensor(np.concatenate([a.positions for a in systems])),
        torch.as_tensor(np.stack([a.cell.array for a in systems])),
        systems[0].pbc,
        [len(a) for a in systems],
    )
    np.testing.assert_allclose(energies.cpu().numpy(), reference["energies"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(forces.cpu().numpy(), np.concatenate(reference["forces"], axis=1), rtol=1e-5, atol=1e-5)


def _periodic_waters(seed, boxes):
    rng = np.random.default_rng(seed)
    systems = []
    for cell, waters in boxes:
        positions = []
        for _ in range(waters):
            center = rng.uniform(0, 1, 3) @ np.asarray(cell)
            positions += [center, center + [0.96, 0, 0], center + [-0.24, 0.93, 0]]
        systems.append(Atoms("OH2" * waters, positions=positions, cell=cell, pbc=True))
    return systems


def _packed(systems):
    import torch

    return (torch.as_tensor(np.concatenate([a.numbers for a in systems])),
            torch.as_tensor(np.concatenate([a.positions for a in systems])),
            torch.as_tensor(np.stack([a.cell.array for a in systems])), [len(a) for a in systems])


def _batched_and_reference(batched, trained_ensemble, systems):
    """Energies, forces and the pair list's minimum distances match ASE's, one system at a time."""
    from alframework.tools.geometry import minimum_distance

    numbers, positions, cells, counts = _packed(systems)
    energies, forces = batched.evaluate(numbers, positions, cells, systems[0].pbc, counts)
    distances = batched.minimum_distances(numbers, positions, cells, counts)
    np.testing.assert_allclose(distances.cpu().numpy(), [minimum_distance(a) for a in systems], rtol=1e-12)
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(trained_ensemble), device=DEVICE)).predict(systems)
    np.testing.assert_allclose(energies.cpu().numpy(), reference["energies"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(forces.cpu().numpy(), np.concatenate(reference["forces"], axis=1), rtol=1e-5, atol=1e-5)


# A skewed cell and a cell smaller than the cutoff, where atoms pair with their own images.
SKEWED_AND_SMALL = ([[7.0, 0, 0], [2.0, 6.5, 0], [1.0, 1.5, 6.0]], 10), (np.eye(3) * 5.0, 1)


@pytest.mark.science
def test_batched_hippynn_reuses_pairs_until_an_atom_moves_half_the_skin(neighbor_ensemble):
    """Pairs are found once for all members and kept, Verlet-style, while no atom has moved more than
    half the skin; the results match HIPPYNN's ASE calculators before and after a rebuild."""
    trained_ensemble = neighbor_ensemble
    batched = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE, pair_skin=1.0)
    systems = _periodic_waters(2, SKEWED_AND_SMALL)
    _batched_and_reference(batched, trained_ensemble, systems)
    assert batched.pairs.builds == 1

    rng = np.random.default_rng(3)
    for atoms in systems:  # every atom moves 0.4 A in a random direction, under half the skin
        directions = rng.normal(size=atoms.positions.shape)
        atoms.positions += 0.4 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    _batched_and_reference(batched, trained_ensemble, systems)
    assert batched.pairs.builds == 1

    systems[0].positions[4] += [0.6, 0.0, 0.0]  # one atom past half the skin
    assert batched.minimum_distances(*_packed(systems)) is None
    assert batched.pairs.builds == 1, "only an evaluation rebuilds the list"
    _batched_and_reference(batched, trained_ensemble, systems)
    assert batched.pairs.builds == 2


def test_a_nan_in_one_system_cannot_hide_motion_in_another_from_the_pair_list():
    from alframework.ml_interfaces.hippynn.interface import VerletPairs

    numbers, positions, cells, counts = _packed(_periodic_boxes())
    pairs = VerletPairs(3.0, 1.0, "cpu", backend="ase")
    pairs.get(numbers, positions, cells, counts)
    positions[0, 0] = float("nan")
    positions[-1] = positions[-2] + 0.1  # a new close pair in the dilute box
    assert pairs.minimum_distances(numbers, positions, cells, counts) is None


@pytest.mark.science
def test_a_short_model_cutoff_can_leave_the_closest_pair_outside_the_list():
    from alframework.ml_interfaces.hippynn.interface import VerletPairs

    atoms = Atoms("H3", positions=[[0., 0., 0.], [2.1, 0., 0.], [5.3, 0., 0.]], cell=[30.] * 3, pbc=True)
    pairs = VerletPairs(2., 1., "cpu", backend="ase")
    pairs.get(*_packed([atoms]))
    # Each displacement is within half the skin. The listed pair is now 2.5 Å apart, but the
    # unlisted pair moved from 3.2 to 2.4 Å. Ask the sampler to check this structure separately.
    atoms.positions[:, 0] = [0., 2.5, 4.9]
    assert atoms.get_distance(1, 2, mic=True) == pytest.approx(2.4)
    assert pairs.minimum_distances(*_packed([atoms])).item() == float("inf")


@pytest.mark.science
@pytest.mark.parametrize("read", ["get", "minimum_distances"])
def test_a_concurrent_rebuild_cannot_replace_a_checked_pair_list(monkeypatch, read):
    """Switch batches between the geometry check and use, without relying on thread scheduling."""
    import torch
    from alframework.ml_interfaces.hippynn.interface import VerletPairs

    near = Atoms("H3", positions=[[0., 0., 0.], [0.5, 0., 0.], [2.5, 0., 0.]], cell=[40.] * 3, pbc=True)
    far = near.copy()
    far.positions[:, 0] = [11., 0., 1.]  # Only atoms 1 and 2 remain neighbors.
    original, replacement = _packed([near]), _packed([far])
    cache = VerletPairs(3., 1., "cpu", backend="ase")
    cache.get(*original)
    covers = cache._covers

    def interleave(*args):
        covered = covers(*args)
        monkeypatch.setattr(cache, "_covers", covers)
        cache.get(*replacement)
        return covered

    monkeypatch.setattr(cache, "_covers", interleave)
    result = getattr(cache, read)(*original)
    assert cache.builds == 2
    if read == "get":
        first, second, _ = result
        assert sorted(zip(first.tolist(), second.tolist())) == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    else:
        torch.testing.assert_close(result, torch.tensor([0.5], dtype=torch.float64))


@pytest.mark.science
def test_batched_hippynn_rebuilds_pairs_for_a_different_batch(neighbor_ensemble):
    trained_ensemble = neighbor_ensemble
    batched = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE)
    systems = _periodic_waters(4, SKEWED_AND_SMALL)
    _batched_and_reference(batched, trained_ensemble, systems)
    _batched_and_reference(batched, trained_ensemble, systems[:1])  # a trajectory left the batch
    assert batched.pairs.builds == 2
    stretched = systems[0].copy()
    stretched.set_cell(stretched.cell.array * 1.01, scale_atoms=False)
    _batched_and_reference(batched, trained_ensemble, [stretched])
    assert batched.pairs.builds == 3


@pytest.mark.science
def test_batched_hippynn_members_share_the_pairs_within_their_cutoff(neighbor_ensemble):
    """Each evaluation selects the listed pairs once per cutoff: those within it, not the skin's, at the current
    positions."""
    batched = load_hippynn_batched_ensemble(str(neighbor_ensemble), device=DEVICE, pair_skin=1.0)
    systems = _periodic_waters(2, SKEWED_AND_SMALL)
    _batched_and_reference(batched, neighbor_ensemble, systems)
    first, second = batched._graphs[True]
    cutoff, shorter = first[2], 0.8 * first[2]
    given = []

    def recorded(graph, kinds, cutoff):
        return (lambda *inputs: given.append(dict(zip(kinds, inputs))) or graph(*inputs)), kinds, cutoff

    for atoms in systems:
        atoms.positions[0] += [0.3, 0.0, 0.0]  # within the skin, so that the list is kept
    batched._graphs[True] = [recorded(*first), recorded(*second), recorded(*second[:2], shorter)]
    numbers, positions, cells, counts = _packed(systems)
    batched.evaluate(numbers, positions, cells, systems[0].pbc, counts)
    assert batched.pairs.builds == 1
    assert len(given) == 3
    assert all(given[0][kind] is given[1][kind] for kind in ("pair_first", "pair_second", "pair_shifts"))
    for pairs, within in ((given[0], cutoff), (given[2], shorter)):
        expected = np.concatenate([neighbor_list("d", atoms, within) for atoms in systems])
        vectors = positions[pairs["pair_second"].cpu()] - positions[pairs["pair_first"].cpu()]
        found = np.linalg.norm((vectors + pairs["pair_shifts"].cpu()).numpy(), axis=1)
        np.testing.assert_allclose(np.sort(found), np.sort(expected), atol=1e-5)


@pytest.mark.real_model
@pytest.mark.slow
def test_batched_hippynn_electrostatics_members_share_their_pairs(tmp_path):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    member = train_tiny_member(tmp_path / "ensemble", electrostatics=True, cell=10.0, epochs=1)
    shutil.copytree(member, member.parent / "model-01")
    batched = load_hippynn_batched_ensemble(str(member.parent), device=DEVICE)
    assert len({cutoff for _, _, cutoff in batched._member_graphs(True)}) == 1, "one selection for both members"


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("fixture, periodic", [
    ("trained_ensemble", False), ("trained_ensemble", True), ("trained_periodic_ensemble", True)])
def test_batched_hippynn_keeps_no_graph_of_the_forces(fixture, periodic, request):
    """Only training on forces differentiates them; in MD their graph would hold most of the GPU memory."""
    batched = load_hippynn_batched_ensemble(str(request.getfixturevalue(fixture)), device=DEVICE)
    returned = []

    def recorded(graph, *rest):
        def run(*inputs):
            returned.append(graph(*inputs))
            return returned[-1]
        return run, *rest

    batched._graphs[periodic] = [recorded(*member) for member in batched._member_graphs(periodic)]
    systems = _periodic_waters(2, SKEWED_AND_SMALL)
    numbers, positions, cells, counts = _packed(systems)
    batched.evaluate(numbers, positions, cells, [periodic] * 3, counts)
    assert [(energy.requires_grad, forces.requires_grad) for energy, forces in returned] == [(True, False)] * 2
    assert not any(parameter.requires_grad for member in batched._members for parameter in member.parameters())


@pytest.mark.slow
def test_batched_hippynn_keeps_a_force_output_that_is_not_the_energy_gradient(trained_ensemble):
    from alframework.ml_interfaces.hippynn import interface

    [directory, _] = sorted(trained_ensemble.glob("model-*"))
    member = interface._load_member(str(directory), DEVICE)
    energy = interface._target(member, interface.trained_energy_key(member))
    forces = interface._target(member, "forces")
    assert interface._forces(member, energy, "forces") is not forces
    forces.sign = 1  # a gradient output, not the forces
    assert interface._forces(member, energy, "forces") is forces


@pytest.mark.science
@pytest.mark.parametrize("kind, factor", [("transformed", 2), ("custom", -6), ("module_sign", 2),
                                         ("pre_hook", -4), ("hook", -6), ("override", 2)])
def test_batched_hippynn_preserves_the_force_coordinates_and_module(kind, factor):
    """For E = sum(q²), a derivative with respect to q = -r has the opposite sign to one with respect to r."""
    pytest.importorskip("hippynn")
    import torch
    from hippynn.graphs import GraphModule
    from hippynn.graphs.nodes.base import SingleNode
    from hippynn.graphs.nodes.inputs import PositionsNode
    from hippynn.graphs.nodes.physics import GradientNode
    from hippynn.layers.physics import Gradient

    from alframework.ml_interfaces.hippynn.interface import HippynnBatchedEnsemble

    class SumSquares(torch.nn.Module):
        def forward(self, q):
            return q.square().sum((1, 2)).unsqueeze(1)

    class ScaledGradient(Gradient):
        def forward(self, energies, positions):
            return 3 * super().forward(energies, positions)

    positions = PositionsNode("r")
    coordinates = -positions if kind == "transformed" else positions
    energy = SingleNode("e", (coordinates,), module=SumSquares(), db_name="energy")
    module = {"custom": ScaledGradient(-1), "module_sign": Gradient(1)}.get(kind, "auto")
    forces = GradientNode("f", (energy, coordinates), sign=-1, module=module, db_name="forces")
    if kind == "pre_hook":
        forces.torch_module.register_forward_pre_hook(lambda module, args: (2 * args[0], args[1]))
    elif kind == "hook":
        forces.torch_module.register_forward_hook(lambda module, args, output: 3 * output)
    elif kind == "override":
        forces.torch_module.forward = Gradient(1).forward
    member = GraphModule([positions], [energy, forces])
    batched = HippynnBatchedEnsemble(None, device="cpu", energy_key="energy", _member=member)
    r = torch.tensor([[1., 2., -3.]])
    e, f = batched.evaluate(torch.tensor([1]), r, torch.zeros(1, 3, 3), [False] * 3, [1])
    torch.testing.assert_close(e, torch.tensor([[14.]]))
    torch.testing.assert_close(f, factor * r.unsqueeze(0))


@pytest.mark.slow
def test_periodic_trained_hippynn_uses_shared_pairs(trained_periodic_ensemble):
    from hippynn.graphs.nodes.inputs import CellNode

    batched = load_hippynn_batched_ensemble(str(trained_periodic_ensemble), device=DEVICE)
    assert all(any(isinstance(n, CellNode) for n in model.input_nodes) for model in batched._members)
    systems = _periodic_waters(7, SKEWED_AND_SMALL)
    _batched_and_reference(batched, trained_periodic_ensemble, systems)
    assert batched.pairs is not None, "periodic-trained checkpoints must activate the external neighbor list"
    assert batched.pairs.builds == 1, "one neighbor build serves all ensemble members"
    _batched_and_reference(batched, trained_periodic_ensemble, systems)
    assert batched.pairs.builds == 1
    for atoms in systems:
        atoms.pbc = False
    with pytest.raises(ValueError, match="requires fully periodic"):
        _batched_and_reference(batched, trained_periodic_ensemble, systems)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["ase", "vesin", "torch_linked_cell", "torch_n2", "auto"])
def test_zero_skin_rebuilds_neighbors_even_for_identical_coordinates(trained_periodic_ensemble, backend):
    """Every shared neighbor search gives HIPPYNN's own ASE calculators' results, in a skewed cell and one smaller
    than the cutoff."""
    pytest.importorskip("vesin" if backend == "vesin" else "torch_sim" if backend != "ase" else "ase")
    batched = load_hippynn_batched_ensemble(str(trained_periodic_ensemble), device=DEVICE, pair_skin=0,
                                          neighbor_backend=backend)
    systems = _periodic_waters(8, SKEWED_AND_SMALL)
    _batched_and_reference(batched, trained_periodic_ensemble, systems)
    _batched_and_reference(batched, trained_periodic_ensemble, systems)
    assert batched.pairs.builds == 2


@pytest.mark.slow
def test_batched_hippynn_selects_the_requested_kernels(trained_ensemble):
    import hippynn
    from alframework.ml_interfaces.hippynn.compat import plain_pytorch_kernels

    kernels = hippynn.custom_kernels
    with plain_pytorch_kernels():
        env_setting = hippynn.settings.USE_ENV_KERNELS
        load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE, hippynn_kernel="sparse")
        sparse = kernels.MessagePassingKernels.get_implementation("sparse")
        assert all(getattr(kernels, name) is getattr(sparse, name) for name in ("envsum", "sensesum", "featsum"))
        assert hippynn.settings.USE_ENV_KERNELS == env_setting
        load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE, hippynn_kernel="pytorch")
        assert kernels.CUSTOM_KERNELS_ACTIVE == "pytorch"


@pytest.mark.science
def test_compiled_hippynn_networks_match_ase_and_compile_once(neighbor_ensemble, monkeypatch):
    import hippynn
    import torch

    compiled, networks = [], []
    torch_compile = torch.nn.Module.compile

    def backend(graph, inputs):
        """Counts the compilations and runs the traced graph as it is, so that the test needs no C++ compiler."""
        compiled.append(graph)
        return graph.forward

    def compile_module(module, **options):
        networks.append(module)
        return torch_compile(module, backend=backend, **options)

    monkeypatch.setattr(torch.nn.Module, "compile", compile_module)
    monkeypatch.setattr(hippynn.settings, "WARN_LOW_DISTANCES", True)
    # HIPPYNN can time two orders of summation for each batch size. Use one for the 33 atoms in the first batch below
    # and the other for the 66 in the second.
    sums = hippynn.custom_kernels.interaction_sums
    monkeypatch.setattr(sums, "_schedule_cache", {})
    monkeypatch.setattr(sums, "_time_schedules",
                        lambda args, device: sums.premix if len(args[1]) < 40 else sums.postmix)
    batched = load_hippynn_batched_ensemble(str(neighbor_ensemble), device=DEVICE, compile_networks=True,
                                           warn_low_distances=False)
    # Both members have the same architecture. An evaluator-local warning override must
    # let the second member reuse the first member's compiled graphs.
    first = batched._member_graphs(True)[0][0]
    after_first = []
    with first.register_forward_hook(lambda *_: after_first.append(len(compiled))):
        _batched_and_reference(batched, neighbor_ensemble, _periodic_waters(2, SKEWED_AND_SMALL))
    count = len(compiled)
    assert count
    assert after_first == [count]
    # Another loader resets HIPPYNN's kernel selection. The original evaluator must still run.
    ordinary = load_hippynn_batched_ensemble(str(neighbor_ensemble), device=DEVICE)
    systems = _periodic_waters(5, SKEWED_AND_SMALL * 2)
    _batched_and_reference(ordinary, neighbor_ensemble, systems)
    _batched_and_reference(batched, neighbor_ensemble, systems)
    assert len(compiled) == count
    from hippynn.graphs.nodes.inputs import CellNode
    if not any(isinstance(node, CellNode) for node in batched._members[0].input_nodes):
        batched._member_graphs(False)  # HIPPYNN shares the modules between graph copies.
    assert len(networks) == len(set(networks)) == batched.n_models
    assert hippynn.settings.WARN_LOW_DISTANCES is True


@pytest.mark.slow
@pytest.mark.parametrize("schedule", ["by_pair_count", "by_layer_shape"])
def test_compiled_hippynn_restores_kernels_even_when_a_member_fails(trained_ensemble, monkeypatch, schedule):
    """Inspect the functions before any test teardown or another loader can reset them. ``interaction_sum`` stays in
    the compiled networks unless HIPPYNN has ``_select_schedule``, which chooses its order by the number of pairs."""
    from types import SimpleNamespace
    import hippynn
    import torch

    kernels = hippynn.custom_kernels
    kernels.set_custom_kernels("auto")
    # The newer scalar interaction function is not reset by set_custom_kernels.
    monkeypatch.setattr(kernels, "interaction_sum", lambda *args: None, raising=False)
    sums = SimpleNamespace(_select_schedule=lambda *args: None) if schedule == "by_pair_count" else SimpleNamespace()
    monkeypatch.setattr(kernels, "interaction_sums", sums, raising=False)
    saved = {name: getattr(kernels, name) for name in ("envsum", "sensesum", "featsum", "interaction_sum")}
    monkeypatch.setattr(hippynn.settings, "WARN_LOW_DISTANCES", True)
    compiled = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE, compile_networks=True,
                                             warn_low_distances=False)
    assert all(getattr(kernels, key) is fn for key, fn in saved.items())
    calls = []

    def member(positions):
        assert hippynn.settings.WARN_LOW_DISTANCES is True
        left_out = {key for key, fn in saved.items() if getattr(kernels, key) is not fn}
        assert left_out == saved.keys() - ({"interaction_sum"} if schedule == "by_layer_shape" else set())
        calls.append(kernels.envsum)
        if len(calls) == 2:
            raise RuntimeError("member failed")
        return torch.zeros(1), torch.zeros_like(positions)

    compiled._graphs[False] = [(member, ["positions"], None)]
    numbers, positions, cells, counts = _packed([WATER])
    args = numbers, positions, cells, WATER.pbc, counts
    compiled.evaluate(*args)
    assert all(getattr(kernels, key) is fn for key, fn in saved.items())
    with pytest.raises(RuntimeError, match="member failed"):
        compiled.evaluate(*args)
    assert calls[0] is calls[1], "stable wrappers avoid compiler cache misses"
    assert all(getattr(kernels, key) is fn for key, fn in saved.items())


def test_compiled_hippynn_requires_supported_torch(monkeypatch):
    pytest.importorskip("hippynn")
    import torch

    monkeypatch.setattr(torch.nn.Module, "compile", None)
    with pytest.raises(RuntimeError, match="compile_networks.*PyTorch"):
        load_hippynn_batched_ensemble("missing", device=DEVICE, compile_networks=True)


@pytest.mark.slow
def test_concurrent_hippynn_evaluations_see_their_own_kernels(trained_ensemble):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from hippynn import custom_kernels
    from alframework.ml_interfaces.hippynn import compat

    ordinary = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE)
    numbers, positions, cells, counts = _packed([WATER])
    original = custom_kernels.envsum
    started, entered = Event(), Event()

    def run():
        started.set()
        return ordinary.evaluate(numbers, positions, cells, WATER.pbc, counts)

    def member(coordinates):
        entered.set()
        assert custom_kernels.envsum is original
        return coordinates.new_zeros(1), coordinates

    ordinary._graphs[False] = [(member, ["positions"], None)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        with compat.keep_kernels_uncompiled():
            wrapped = custom_kernels.envsum
            assert wrapped is not original
            with compat.plain_pytorch_kernels():
                assert custom_kernels.envsum is not wrapped
            assert custom_kernels.envsum is wrapped
            future = pool.submit(run)
            assert started.wait(timeout=10)
            assert not entered.wait(timeout=0.1)
        future.result(timeout=10)
    assert entered.is_set()
    assert custom_kernels.envsum is original


@pytest.mark.slow
@pytest.mark.parametrize("compiled", [False, True])
def test_hippynn_distance_warning_is_local_to_the_evaluator(trained_ensemble, monkeypatch, compiled):
    import warnings
    import hippynn
    import torch

    if compiled:
        compile_module = torch.nn.Module.compile
        monkeypatch.setattr(torch.nn.Module, "compile",
                            lambda module, **kw: compile_module(module, backend="eager", **kw))

    atoms = WATER.copy()
    atoms.positions[1] = [0.1, 0, 0]  # Below the trained sensitivity range.
    numbers, positions, cells, counts = _packed([atoms])
    inherited, quiet, loud = [load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE,
                                                           compile_networks=compiled, warn_low_distances=setting)
                              for setting in (None, False, True)]
    for default in (True, False):
        monkeypatch.setattr(hippynn.settings, "WARN_LOW_DISTANCES", default)
        for evaluator, expected in ((quiet, False), (loud, True), (inherited, default)):
            message = "Provided distances are underneath sensitivity range"
            if expected:
                with pytest.warns(UserWarning, match=message):
                    evaluator.evaluate(numbers, positions, cells, atoms.pbc, counts)
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message=message)
                    evaluator.evaluate(numbers, positions, cells, atoms.pbc, counts)
            assert hippynn.settings.WARN_LOW_DISTANCES is default


@pytest.mark.slow
def test_batched_hippynn_rejects_a_negative_skin(trained_ensemble):
    batched = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE, pair_skin=-0.1)
    with pytest.raises(ValueError, match="pair_skin"):
        _batched_and_reference(batched, trained_ensemble, _periodic_waters(5, SKEWED_AND_SMALL[:1]))


@pytest.mark.science
@pytest.mark.slow
def test_batched_hippynn_sampling_uncertainty_matches_ase(engine_name, trained_ensemble):

    batched = load_hippynn_batched_ensemble(str(trained_ensemble), device=DEVICE)
    # Keep the actual physical member outputs at each observed geometry. Float32
    # total-energy rounding can be small relative to E but noticeable relative to
    # std(E); distinguish prediction parity from correctness of its reduction.
    recorded = {}

    class RecordingEvaluator:
        n_models = batched.n_models

        def evaluate(self, numbers, positions, cells, pbc, counts):
            energies, forces = batched.evaluate(numbers, positions, cells, pbc, counts)
            numbers = numbers.cpu().numpy()
            positions = positions.detach().cpu().numpy()
            offset = 0
            for system, count in enumerate(counts):
                section = slice(offset, offset + count)
                key = (numbers[section].tobytes(), positions[section].tobytes())
                recorded[key] = {
                    "energies": energies[:, system : system + 1].detach().cpu().numpy().copy(),
                    "forces": [forces[:, section].detach().cpu().numpy().copy()],
                }
                offset += count
            return energies, forces

    config = dict(
        CONFIG,
        Escut=0.5,
        Fscut=1.0,
        maxt=0.02,
        distcut=0.7,
        srt_temp=[250.0, 350.0],
        end_temp=[250.0, 350.0],
        amp_temp=[0.0, 20.0],
        per_temp=[5.0, 10.0],
        MLMD_calculator_options={"well_params": {"r_start": 3.0, "force": 0.1}},
        acquisition={"trajectory_policy": "continue", "selection": {"mode": "cohort_top_k", "cohort_size": 3, "k": 50}},
    )
    molecules = [
        MoleculesObject(
            Atoms(
                "OH2" * n,
                positions=np.concatenate(
                    [[[3.0 * i, 0, 0], [3.0 * i + 0.96, 0, 0], [3.0 * i - 0.24, 0.93, 0]] for i in range(n)]
                ),
            ),
            f"w-{n}",
        )
        for n in (1, 2, 3)
    ]
    config["driver"] = dict(CONFIG["driver"], engine=engine_name)
    results = sample_trajectories(molecules, RecordingEvaluator(), config, device=DEVICE)
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(trained_ensemble), device=DEVICE))
    # Compare raw predictions at the approved tolerance, exact signal reductions,
    # and the propagation of measured member roundoff into each uncertainty.
    candidates = [c for r in results for c in r.get_metadata()["acquisition_candidates"]]
    assert len(candidates) > 3
    for candidate in candidates:
        frame = Atoms(numbers=candidate["numbers"], positions=candidate["positions"])
        prediction = recorded[(frame.numbers.tobytes(), frame.positions.tobytes())]
        individual = reference.predict([frame])
        np.testing.assert_allclose(prediction["energies"], individual["energies"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(prediction["forces"][0], individual["forces"][0], rtol=1e-5, atol=1e-5)
        actual, expected = ensemble_statistics(prediction)[0], ensemble_statistics(individual)[0]
        delta_e = prediction["energies"].astype(float) - individual["energies"]
        delta_f = prediction["forces"][0].astype(float) - individual["forces"][0]
        component_bound = np.std(delta_f, axis=0)
        # std is the norm of centered members / sqrt(n). The reverse triangle
        # inequality bounds its change by std(delta); mean/max/RMS inherit it.
        bounds = {
            "Es": float(np.std(delta_e)),
            "Fs": float(component_bound.mean()),
            "Fsmax": float(component_bound.max()),
            "Fsrms": float(np.sqrt(np.mean(component_bound**2))),
        }
        for key, bound in bounds.items():
            assert candidate["signals"][key] == pytest.approx(actual[key], rel=1e-12, abs=1e-12), key
            assert abs(actual[key] - expected[key]) <= bound + 1e-12, (key, bound)


def test_excited_states_stay_correct_after_a_trajectory_finishes(engine_name):
    model = SelectedStateEvaluator(QuadraticStateEnsemble(), 1, [1, 2])
    atoms = [WATER.copy() for _ in range(3)]
    for index, a in enumerate(atoms):
        a.positions *= 1 + 0.1 * index
    engine = engine_class(engine_name)(
        atoms, model, 0.1, [0.0] * 3, [np.random.RandomState(i) for i in range(3)], friction=0.0
    )
    for index in range(3):
        reference = ensemble_statistics(model.predict([atoms[index]]))[0]
        assert ensemble_statistics(engine.observe(index)["prediction"])[0] == pytest.approx(reference)
    # Remove an interior system, then actually step and evaluate the surviving layout.
    engine.finish(1)
    assert engine.step([0, 2], 1) == {}
    assert engine._rows == [0, 2]
    for index in (0, 2):
        observed = ensemble_statistics(engine.observe(index)["prediction"])[0]
        reference = ensemble_statistics(model.predict([engine.atoms(index)]))[0]
        assert observed == pytest.approx(reference)
    assert engine.steps == [1, 0, 1]


@pytest.mark.parametrize("ncheck", [7, 125])
def test_timing_boundaries_preserve_packed_trajectories(engine_name, monkeypatch, ncheck):
    from alframework.samplers import batched_mlmd

    config = copy.deepcopy(CONFIG)
    config.update(Ncheck=ncheck, maxt=0.125, Escut=-1.0, min_time=0.10, distcut=0.01,
                  srt_temp=[0.0, 0.0], end_temp=[0.0, 0.0], amp_temp=[0.0, 0.0])
    molecules = inputs()[:2]
    timed = run([molecules], config=config, engine_name=engine_name)
    monkeypatch.setattr(batched_mlmd, "STEP_TIMING_INTERVAL", 10**9)
    unsplit = run([molecules], config=config, engine_name=engine_name)
    for name, result in timed.items():
        actual, expected = result.get_metadata(), unsplit[name].get_metadata()
        assert actual["delta_realtime_step_100"] > 0
        assert actual["delta_realtime_step_200"] > 0
        for key in ("step", "frame_id", "trajectory_outcome", "Es", "Fs"):
            assert actual[key] == expected[key], key
        np.testing.assert_array_equal(actual["positions"], expected["positions"])
        np.testing.assert_array_equal(actual["temps"], expected["temps"])


def test_topology_or_force_rejection_stops_before_first_step(engine_name, tmp_path):
    pytest.importorskip("rdkit")  # The topology check perceives bonds with RDKit.
    reference = Atoms("OHH", positions=[[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]])
    path = tmp_path / "water.xyz"
    write(path, reference)
    reference.set_array("topology_atom_ids", np.arange(3))
    config = dict(
        CONFIG,
        driver=dict(engine=engine_name, strategy="single"),
        model_mode="excited_state",
        state_selection=dict(mode="fixed", state=1),
        min_time=0.0,
        maxt=0.001,
        Ncheck=1,
        max_force_cutoff=16.0,
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        friction_per_fs=0.1,
        topology_check=dict(
            enabled=True,
            reference_conformer_path=str(path),
            reference_charge=0,
            bond_min_scale=0.85,
            bond_max_scale=1.5,
            connectivity_scale=1.25,
        ),
    )
    config.pop("batching")

    def molecules():
        items = [MoleculesObject(reference.copy(), str(i)) for i in range(4)]
        items[1].atoms.positions[1] *= 2.0
        return items

    out = sample_trajectories(molecules(), QuadraticStateEnsemble(), config, engine_class=engine_class(engine_name))
    assert [m.get_moleculeid() for m in out] == ["0", "1", "2", "3"]
    assert out[1].get_metadata()["trajectory_outcome"] == "rejected" and out[1].get_metadata()["step"] == 0
    assert out[1].get_metadata()["screen_reject_reason"] == "topology_bond_window"
    assert all(out[i].get_metadata()["step"] > 0 for i in (0, 2, 3))
    assert all(m.get_metadata()["sampling_initial_active_width"] == 3 for m in out)
    config["max_force_cutoff"] = 1.0
    out = sample_trajectories(molecules(), QuadraticStateEnsemble(), config, engine_class=engine_class(engine_name))
    assert all(m.atoms is None and m.get_metadata()["step"] == 0 for m in out)
    assert out[0].get_metadata()["screen_reject_reason"] == "physical_force"


def _periodic_boxes():
    rng = np.random.default_rng(11)
    skewed = Atoms("H40", scaled_positions=rng.uniform(0, 1, (40, 3)),
                   cell=[[7.0, 0, 0], [3.5, 6.0, 0], [2.0, 2.5, 5.5]], pbc=True)
    tiny = Atoms("H2", scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.7, 0.4]], cell=[2.0, 2.2, 1.9], pbc=True)
    dilute = Atoms("H3", positions=rng.uniform(0, 30, (3, 3)), cell=[30] * 3, pbc=True)  # no pair within 3 A
    return [skewed, tiny, dilute]


def _screened_engine(engine_name):
    systems = _periodic_boxes()
    engine = engine_class(engine_name)([a.copy() for a in systems], [Tether(0.1), Tether(0.2)], 0.5,
                                       [300.0] * len(systems), [np.random.RandomState(i) for i in range(len(systems))])
    engine.batched_distance_screen = True  # the default off the CPU
    return engine


@pytest.mark.science
@pytest.mark.parametrize("listed", [False, True], ids=["search", "pair list"])
def test_batched_distance_screen_matches_minimum_distance_once_per_step(engine_name, listed, monkeypatch):
    """Every system's distance comes from one batched search per step, or from the evaluator's pair list without any
    while that covers the batch; values match the per-system screen (a skewed cell, a cell smaller than the search
    radius, and a dilute box that falls back to it)."""
    from alframework.ml_interfaces.hippynn.interface import VerletPairs
    from alframework.samplers.engines import packed
    from alframework.tools.geometry import minimum_distance

    searches = []
    batched = packed.batched_minimum_distances
    monkeypatch.setattr(packed, "batched_minimum_distances",
                        lambda *args: searches.append(1) or batched(*args))
    engine = _screened_engine(engine_name)
    if listed:
        # Build the cached list independently of the engine's automatic search. TorchSim 0.6.2's
        # ALCHEMI backend can overflow its neighbor limit for the tiny cell at cutoff + skin.
        pairs = VerletPairs(4.0, 1.0, engine.device, backend="ase")
        evaluate = engine.evaluator.evaluate

        def evaluate_with_pairs(numbers, positions, cells, pbc, counts):
            pairs.get(numbers, positions, cells, counts)
            return evaluate(numbers, positions, cells, pbc, counts)

        engine.evaluator.evaluate, engine.evaluator.minimum_distances = evaluate_with_pairs, pairs.minimum_distances
        assert not engine.step([0, 1, 2], 1)
    for step in range(3):
        for index in range(3):
            expected = minimum_distance(engine.atoms(index))
            assert engine.observe(index)["min_distance"] == pytest.approx(expected, rel=1e-12, abs=1e-12)
        assert len(searches) == (0 if listed else step + 1)
        assert not engine.step([0, 1, 2], 1)
    engine.finish(0)  # The list still holds all three systems, so the screen searches again.
    searches.clear()
    for index in (1, 2):
        expected = minimum_distance(engine.atoms(index))
        assert engine.observe(index)["min_distance"] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert len(searches) == 1


@pytest.mark.parametrize("values, message", [
    ([1., 2., 3.], "minimum distances for 3 systems, not 2"),
    ([[1.], [2.]], "shape"),
    ([1, 2], "floating"),
    ([1., -0.2], "nonnegative"),
    ([float("nan"), 2.], "nonnegative"),
    ([1., -float("inf")], "nonnegative"),
])
def test_invalid_minimum_distances_are_refused(engine_name, values, message):
    """Distances kept from before a trajectory finished would be read for the wrong system."""
    engine = _screened_engine(engine_name)
    kept = engine._torch.tensor(values)
    engine.evaluator.minimum_distances = lambda numbers, positions, cells, counts: kept
    engine.finish(0)
    with pytest.raises(ValueError, match=message):
        engine.observe(1)


@pytest.mark.science
def test_force_spread_is_found_once_per_evaluation(engine_name, monkeypatch):
    """Finishing a trajectory or scaling a cell keeps the other systems' spread, each still its own atoms'."""
    from alframework.ml_interfaces.ensemble_inference import ensemble_statistics
    from alframework.samplers.engines import packed

    engine = _screened_engine(engine_name)
    engine.step([0, 1, 2], 1)  # off the tethers' origins, where the members agree
    calls, std = [], np.std

    def count_force_spreads(values, *args, **kwargs):
        if np.ndim(values) == 3:  # Ignore the energy spread.
            calls.append(np.shape(values))
        return std(values, *args, **kwargs)

    def check(index):
        prediction = engine.observe(index)["prediction"]
        [row] = ensemble_statistics(prediction)
        first, second = prediction["forces"][0]
        spread = np.abs(first - second) / 2
        assert spread.max() > 0
        assert (row["Fs"], row["Fsmax"]) == pytest.approx((spread.mean(), spread.max()), rel=1e-12)

    monkeypatch.setattr(packed.np, "std", count_force_spreads)
    engine.observe(0)["prediction"]["force_std"][0].fill(0)  # A caller can edit its own observation.
    check(0)
    engine.finish(0)
    check(1)
    engine.scale_cell(1, 1.01)
    check(2)
    assert len(calls) == 1, "one spread for the whole batch"
    check(1)  # Observing the scaled cell triggers a fresh evaluation.
    assert len(calls) == 2


def test_a_pair_list_build_that_fails_keeps_the_previous_list(monkeypatch):
    """New pairs labelled with the old geometry would give a later batch at that geometry wrong forces."""
    import torch
    from alframework.ml_interfaces.hippynn.interface import VerletPairs

    numbers, positions, cells, counts = _packed(_periodic_boxes())
    pairs = VerletPairs(4.0, 1.0, torch.device("cpu"), backend="ase")
    before = [values.clone() for values in pairs.get(numbers, positions, cells, counts)]

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("no memory for a copy")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", out_of_memory)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            pairs.get(numbers, positions * 0.8, cells, counts)
    after = pairs.get(numbers, positions, cells, counts)
    assert all(torch.equal(old, new) for old, new in zip(before, after))


def test_batched_distance_screen_falls_back_without_a_batched_search(engine_name, monkeypatch):
    from alframework.tools import geometry
    from alframework.tools.geometry import minimum_distance

    monkeypatch.setattr(geometry, "neighbor_search", lambda backend="auto": None)
    engine = _screened_engine(engine_name)
    for index in range(3):
        assert engine.observe(index)["min_distance"] == pytest.approx(minimum_distance(engine.atoms(index)),
                                                                      rel=1e-12, abs=1e-12)



def _center_of_mass_motion(atoms):
    masses = atoms.get_masses()
    return atoms.get_center_of_mass(), (atoms.get_momenta() * 1.0).sum(axis=0) / masses.sum()


@pytest.mark.science
def test_packed_engines_hold_each_center_of_mass_at_rest(engine_name):
    """Momenta start, and stay, without center-of-mass motion even under a force with a net component (the
    tether), and finished systems return without the FixCom the engine counted their temperature with."""
    rng = np.random.default_rng(1)
    systems = [Atoms("H4O", positions=rng.normal(size=(5, 3)) + 2.0) for _ in range(4)]
    for atoms in systems:
        atoms.set_momenta(rng.normal(size=(5, 3)))  # with a net momentum, which the engine removes
    engine = engine_class(engine_name)(systems, [Tether(3.0), Tether(4.0)], 0.5, [300.0] * 4,
                                       [np.random.RandomState(i) for i in range(4)], friction=0.2)
    start = [engine.atoms(i).get_center_of_mass() for i in range(4)]
    for _ in range(5):
        assert not engine.step(list(range(4)), 10)
        for index in range(4):
            center, velocity = _center_of_mass_motion(engine.atoms(index))
            np.testing.assert_allclose(velocity, 0.0, atol=1e-9)
            np.testing.assert_allclose(center, start[index], atol=1e-8)
            assert engine.atoms(index).get_number_of_degrees_of_freedom() == 3 * 5 - 3
    engine.finish(0)
    assert engine.atoms(0).constraints == []


FIXED = [0, 2]


def free_and_anchored_engine(engine_name):
    """A packed engine holding a free water and one with atoms 0 and 2 fixed, and the anchored start."""
    from ase.constraints import FixAtoms

    free = WATER.copy()
    free.translate([2., 2., 2.])
    free.set_cell([12., 12., 24.])
    free.pbc = True
    free.set_momenta(np.ones((len(free), 3)))
    anchored = free.copy()
    anchored.set_constraint([FixAtoms(indices=[index]) for index in FIXED])
    engine = engine_class(engine_name)([free, anchored], [Tether(3.)], .5, [300., 300.],
                                       [np.random.RandomState(0), np.random.RandomState(1)])
    return engine, anchored.positions.copy()


@pytest.fixture
def anchored_run(engine_name):
    """The free and anchored waters run together, then the anchored one alone after the free one finishes."""
    engine, start = free_and_anchored_engine(engine_name)
    engine.step([0, 1], 10)
    engine.finish(0)
    engine.step([1], 10)
    return engine, start


def test_packed_engines_refuse_to_scale_a_cell_with_fixed_atoms(engine_name):
    engine, _ = free_and_anchored_engine(engine_name)
    with pytest.raises(ValueError, match='requires a fixed cell'):
        engine.scale_cell(1, 1.1)


def test_packed_engines_hold_fixed_atoms_and_move_the_rest_of_an_anchored_trajectory(anchored_run):
    engine, start = anchored_run
    # The free water beside it keeps its center of mass at rest.
    np.testing.assert_allclose(engine.atoms(0).get_momenta().sum(axis=0), 0., atol=1e-9)
    snapshot = engine.snapshot(1)
    np.testing.assert_array_equal(snapshot.positions[FIXED], start[FIXED])
    np.testing.assert_array_equal(snapshot.get_momenta()[FIXED], np.zeros((2, 3)))
    assert not np.allclose(snapshot.positions[1], start[1]), "the mobile atom moves"
    assert snapshot.get_number_of_degrees_of_freedom() == 3
    np.testing.assert_array_equal(np.concatenate([c.index for c in snapshot.constraints]), FIXED)
    # Observations report the model's raw forces on the fixed atoms, the tether's -3 x.
    raw = engine.observe_physical(1)['prediction']['forces'][0][0]
    np.testing.assert_allclose(raw[FIXED], -3. * start[FIXED])


def test_packed_engines_return_finished_structures_with_their_fixed_atoms(anchored_run):
    engine, _ = anchored_run
    engine.finish(1)
    np.testing.assert_array_equal(np.concatenate([c.index for c in engine.atoms(1).constraints]), FIXED)


def _pair_set(search, positions, cells, counts, cutoff):
    import torch
    system_idx = torch.repeat_interleave(torch.arange(len(counts)), torch.as_tensor(counts))
    pbc = torch.ones((len(counts), 3), dtype=torch.bool)
    (first, second), systems, shifts = search(positions, cells, pbc, cutoff, system_idx)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return {(int(s), int(a) - offsets[int(s)], int(b) - offsets[int(s)], *map(int, x))
            for a, b, s, x in zip(first.tolist(), second.tolist(), systems.tolist(), shifts.round().long().tolist(),
                                  strict=True)}


@pytest.mark.parametrize("backend", ["vesin", "torch_linked_cell", "torch_n2", "auto"])
def test_every_neighbor_backend_finds_the_same_pairs(backend):
    """Both directions and an atom's own periodic images, in a skewed cell, one smaller than the cutoff, and a
    large one."""
    import torch
    from alframework.tools.geometry import neighbor_search
    pytest.importorskip("vesin" if backend == "vesin" else "torch_sim")
    rng = np.random.default_rng(0)
    boxes = [np.array([[7.0, 0, 0], [2.0, 6.5, 0], [1.0, 1.5, 6.0]]), np.eye(3) * 5.0, np.eye(3) * 12.0]
    counts = [30, 3, 60]
    positions = torch.as_tensor(np.concatenate([rng.uniform(0, 1, (n, 3)) @ b
                                                for n, b in zip(counts, boxes, strict=True)]))
    cells = torch.as_tensor(np.stack(boxes))
    reference = _pair_set(neighbor_search("ase"), positions, cells, counts, 6.0)
    assert len(reference) > 1000
    assert _pair_set(neighbor_search(backend), positions, cells, counts, 6.0) == reference


def test_hippynn_inference_defaults_to_the_on_device_search():
    """"auto": ALCHEMI's cell list on NVIDIA GPUs, else TorchSim's linked cell, and ASE without TorchSim."""
    import inspect
    from alframework.ml_interfaces.hippynn import interface
    from alframework.ml_interfaces.hippynn.ntk_basis import load_hippynn_ground_state_ntk
    for loader in (interface.load_hippynn_batched_ensemble, interface.HippynnBatchedEnsemble,
                   interface.VerletPairs, load_hippynn_ground_state_ntk):
        parameters = inspect.signature(loader).parameters
        assert parameters.get("neighbor_backend", parameters.get("backend")).default == "auto", loader


def test_an_unknown_neighbor_backend_is_refused():
    from alframework.tools.geometry import neighbor_search
    with pytest.raises(ValueError, match="neighbor_backend must be one of"):
        neighbor_search("cells")


def test_alchemiops_without_its_toolkit_names_what_it_needs(monkeypatch):
    pytest.importorskip("torch_sim")
    from torch_sim.neighbors import alchemiops
    from alframework.tools.geometry import neighbor_search
    monkeypatch.setattr(alchemiops, "ALCHEMIOPS_AVAILABLE", False)
    with pytest.raises(ValueError, match="alchemiops' needs nvalchemi-toolkit-ops"):
        neighbor_search("alchemiops")


def test_a_missing_vesin_names_the_extra(monkeypatch):
    import sys
    from alframework.tools.geometry import neighbor_search
    monkeypatch.setitem(sys.modules, "vesin", None)
    with pytest.raises(ValueError, match="vesin extra"):
        neighbor_search("vesin")


class _NonFiniteWhenSwollen(Tether):
    """A tether whose energy is non-finite once its cell is larger than 10.5 Å."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if atoms.cell.lengths()[0] > 10.5:
            self.results = {"energy": float("nan"), "forces": np.full_like(self.results["forces"], np.inf)}


def _boxed_waters(count):
    waters = []
    for _ in range(count):
        water = Atoms("OH2", positions=[[5, 5, 5], [5.96, 5, 5], [4.76, 5.93, 5]], cell=[10, 10, 10], pbc=True)
        waters.append(water)
    return waters


def test_scaling_one_cell_re_evaluates_only_when_that_system_is_observed(engine_name):
    engine = engine_class(engine_name)(_boxed_waters(3), [Tether(1.)], .5, [300.] * 3,
                                       [np.random.RandomState(i) for i in range(3)])
    calls, evaluate = [], engine.evaluator.evaluate

    def counting(*arguments):
        calls.append(1)
        return evaluate(*arguments)

    engine.evaluator.evaluate = counting
    for index in range(3):  # As the sampler does: observe each trajectory, then scale its cell.
        engine.observe(index)
        engine.scale_cell(index, 1.01)
    assert len(calls) == 0, "the others keep their predictions; the next step refreshes the scaled ones"
    engine.observe(2)
    assert len(calls) == 1


def test_a_scaled_system_that_turns_non_finite_fails_alone(engine_name):
    engine = engine_class(engine_name)(_boxed_waters(2), [_NonFiniteWhenSwollen(1.)], .5, [300.] * 2,
                                       [np.random.RandomState(i) for i in range(2)])
    engine.scale_cell(0, 1.1)
    with pytest.raises(FloatingPointError, match="non-finite"):
        engine.observe(0)
    with np.errstate(invalid="raise"):
        prediction = engine.observe(1)["prediction"]
    np.testing.assert_array_equal(prediction["force_std"][0], np.zeros((3, 3)))
    failures = engine.step([0, 1], 1)
    assert set(failures) == {0} and isinstance(failures[0], FloatingPointError)


def _lammps_water(periodic):
    # Oxygen first, unlike the members' possible_species, and in a periodic cell one O-H pair across the boundary.
    return Atoms("OH2", positions=[[0.25, 0, 0], [7.30 if periodic else 1.20, 0, 0], [0.25, 0.96, 0]],
                 cell=[8, 8, 8], pbc=periodic)


def _worker_settings(**settings):
    from alframework.samplers.engines.lammps import DEFAULT_MLIAP_MEMBER, DEFAULT_OBSERVER

    defaults = dict(dt=0.5, temperature=0.0, seed=4321, friction=0.0, gpu=DEVICE != "cpu", kokkos=DEVICE != "cpu",
                    run_dir=".", trajectory_dir=".", commands=[], atom_properties=[],
                    mliap_member=DEFAULT_MLIAP_MEMBER, observer=dict(DEFAULT_OBSERVER))
    return dict(defaults, **settings)


@pytest.fixture(scope="module")
def lammps_library():
    """The LAMMPS libraries this module ran in-process. KOKKOS and MPI are finalized once, after the last test:
    they can't start again in the same process. ``lammps.finalize()`` would also end the Python interpreter."""
    require_lammps()
    libraries = []
    yield libraries
    if libraries:
        libraries[-1].lammps_kokkos_finalize()
        # With an MPI build and mpi4py installed, LAMMPS initializes MPI through mpi4py, which finalizes it at exit.
        if "mpi4py.MPI" not in sys.modules:
            libraries[-1].lammps_mpi_finalize()


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.parametrize("fixture, periodic", [
    ("trained_ensemble", False), ("trained_periodic_ensemble", True),
    pytest.param("stress_ensemble", True, marks=pytest.mark.slow)], ids=["molecular", "periodic", "stress_trained"])
def test_lammps_mean_matches_hippynn_ase_ensemble(fixture, periodic, lammps_library, request):
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    ensemble = request.getfixturevalue(fixture)
    atoms = _lammps_water(periodic)
    worker = Worker()
    try:
        worker.initialize(atoms, LammpsEnsemble.from_directory(ensemble).members, _worker_settings())
        reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(ensemble), device=DEVICE)).predict([atoms])
        assert worker.lmp.get_thermo("pe") == pytest.approx(reference["energies"].mean(), abs=1e-4)
        np.testing.assert_allclose(worker._gather("f"), reference["forces"][0].mean(axis=0), atol=1e-4)
        positions, velocities = worker.advance(2)
        assert np.isfinite(positions).all() and np.isfinite(velocities).all()
    finally:
        if worker.lmp is not None:
            worker.lmp.close()
            lammps_library.append(worker.lmp.lib)


@pytest.mark.slow
def test_lammps_meets_the_engine_contract(trained_ensemble):
    from alframework.samplers.engines.lammps import LammpsEngine
    from alframework.testing import check_engine

    require_lammps()
    built = check_engine("lammps", [_lammps_water(False)], LammpsEngine.load_models(trained_ensemble, "cpu"), steps=3)
    assert built._process is None, "finish ends the LAMMPS child process"


@pytest.mark.slow
def test_lammps_sampled_frame_reaches_the_labeler(trained_ensemble, monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    from parsl.app.errors import RemoteExceptionWrapper

    from alframework.samplers.batched_mlmd import mlmd_trajectories_task
    from alframework.tools.sampled_frames import label_sampled_frames

    require_lammps()
    config = dict(driver={"engine": "lammps"}, device=DEVICE, dt=0.1, maxt=0.0002, Ncheck=1, Escut=1.0, Fscut=1.0,
                  distcut=0.5, min_time=0.0, random_seed=42, srt_temp=[300.0, 300.0], end_temp=[250.0, 250.0],
                  amp_temp=[0.0, 0.0], per_temp=[1.0, 1.0], amp_dens=None, per_dens=None, end_dens=None,
                  acquisition={"selection": {"mode": "final_frame"}})

    def label(molecule_objects):
        for molecule in molecule_objects:
            molecule.update_metadata({"labeler_ran": True})
        return molecule_objects

    labeler = ModuleType("lammps_test_labeler")
    labeler.task = SimpleNamespace(func=label)
    monkeypatch.setitem(sys.modules, labeler.__name__, labeler)
    frames = mlmd_trajectories_task.func([MoleculesObject(_lammps_water(False), "selected")], config,
                                         str(trained_ensemble), 0, frame_spool=(tmp_path, "lammps-test"))
    if isinstance(frames, RemoteExceptionWrapper):
        frames.reraise()
    (result,) = label_sampled_frames(frames, "lammps_test_labeler.task", {})
    assert result.get_metadata()["labeler_ran"]
    assert result.get_atoms().get_chemical_symbols() == ["O", "H", "H"]


@pytest.fixture(scope="module")
def stress_ensemble(tmp_path_factory):
    """One periodic member trained by ALF's trainer on stress, whose energy graph scales its inputs by a strain."""
    require_lammps()  # Only LAMMPS tests use it; skip before training.
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    return train_tiny_member(tmp_path_factory.mktemp("stress") / "ensemble", cell=6.0, stress=True).parent


@pytest.fixture(scope="module")
def electrostatics_ensemble(tmp_path_factory):
    """One member trained by ALF's trainer with electrostatics: predicted charges and their screened Coulomb energy,
    and the member's ``lammps_model.pt``."""
    require_lammps()  # Only LAMMPS tests use it; skip before training.
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    return train_tiny_member(tmp_path_factory.mktemp("electrostatics") / "ensemble", electrostatics=True,
                             build_lammps_pickle=True).parent


# Plain LAMMPS and KOKKOS with a CPU back end, which multi-layer MACE members need on CPUs.
CPU_COUPLINGS = [pytest.param(False, id="plain"), pytest.param(True, id="kokkos-cpu")]


def _require_coupling(kokkos):
    if kokkos:
        if DEVICE != "cpu":
            pytest.skip("KOKKOS on the CPU runs with ALF_TEST_ENGINE_DEVICE=cpu")
        require_lammps_kokkos_cpu()


def _initialized_worker(ensemble, lammps_library, kokkos=False, **settings):
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    worker = Worker()
    try:
        worker.initialize(_lammps_water(False), LammpsEnsemble.from_directory(ensemble).members,
                          _worker_settings(gpu=False, kokkos=kokkos, **settings))
    except BaseException:
        _close_worker(worker, lammps_library)
        raise
    return worker


def _close_worker(worker, lammps_library):
    if worker.lmp is not None:
        worker.lmp.close()
        lammps_library.append(worker.lmp.lib)


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_loads_an_electrostatics_model(electrostatics_ensemble, lammps_library):
    worker = _initialized_worker(electrostatics_ensemble, lammps_library)
    try:
        reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(electrostatics_ensemble), device="cpu")).predict(
            [_lammps_water(False)])
        assert worker.lmp.get_thermo("pe") == pytest.approx(reference["energies"].mean(), abs=1e-4)
        np.testing.assert_allclose(worker._gather("f"), reference["forces"][0].mean(axis=0), atol=1e-4)
    finally:
        _close_worker(worker, lammps_library)


@pytest.fixture(scope="module")
def periodic_electrostatics_ensemble(tmp_path_factory):
    """The same in a periodic cell, from a fixed seed: its charges depend on each atom's neighbors, which changes the
    Coulomb forces between waters by far more than LAMMPS's start check allows."""
    require_lammps()  # Only LAMMPS tests use it; skip before training.
    pytest.importorskip("hippynn")
    import torch

    from tests.helpers.hippynn import train_tiny_member

    torch.manual_seed(3)
    np.random.seed(3)
    return train_tiny_member(tmp_path_factory.mktemp("periodic_charges") / "ensemble", electrostatics=True, cell=9.0,
                             epochs=1).parent


def _periodic_waters_for_charges():
    # Waters 3.1 angstroms apart, so ghosts within the Coulomb cutoff have neighbors beyond it.
    positions = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    corners = 3.1 * np.array(list(np.ndindex(3, 3, 3)))
    positions = (positions + corners[:, None]).reshape(-1, 3) + np.random.default_rng(0).normal(0, 0.05, (81, 3))
    return Atoms("OH2" * 27, positions=positions, cell=[9.3] * 3, pbc=True)


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.slow
def test_lammps_gives_ghost_atoms_the_neighbors_their_charges_need(periodic_electrostatics_ensemble, lammps_library):
    """An atom's Coulomb energy depends on neighbors of the atoms within r_coulomb_cut, periodic images included."""
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    waters = _periodic_waters_for_charges()
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(periodic_electrostatics_ensemble),
                                                             device="cpu")).predict([waters])
    worker = Worker()
    try:
        worker.initialize(waters, LammpsEnsemble.from_directory(periodic_electrostatics_ensemble).members,
                          _worker_settings(gpu=False, kokkos=False))
        np.testing.assert_allclose(worker._gather("f"), reference["forces"][0].mean(axis=0), atol=1e-4)
        assert worker.lmp.get_thermo("pe") == pytest.approx(reference["energies"].mean(), abs=1e-3)
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_refuses_a_periodic_charge_model_with_kokkos(periodic_electrostatics_ensemble, lammps_library):
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    worker = Worker()
    try:
        with pytest.raises(ValueError, match="predicts charges.*its cell is periodic.*'torchsim' or 'alchemi'"):
            worker.initialize(_lammps_water(True),
                              LammpsEnsemble.from_directory(periodic_electrostatics_ensemble).members,
                              _worker_settings(gpu=False, kokkos=True))
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_runs_the_model_file_hippynn_training_writes(electrostatics_ensemble, lammps_library):
    """``build_lammps_pickle`` saves the member for ``pair_style mliap unified`` in a LAMMPS input of the user's own,
    with the energy it was trained on, the Coulomb energy of its charges included."""
    import lammps
    import lammps.mliap

    water = _lammps_water(False)
    instance = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lammps.mliap.activate_mliappy(instance)
        instance.commands_list(["units metal", "atom_style atomic", "atom_modify map array", "boundary f f f",
                                "region box block -10 10 -10 10 -10 10", "create_box 2 box",
                                "mass 1 1.008", "mass 2 15.999"])
        instance.create_atoms(3, [1, 2, 3], [2, 1, 1], water.positions.reshape(-1).tolist())
        instance.commands_list([f"pair_style mliap unified {electrostatics_ensemble / 'model-00' / 'lammps_model.pt'} 0",
                                "pair_coeff * * H O", "run 0"])
        [water.calc] = HIPNN_ASE_load_ensemble(str(electrostatics_ensemble), device="cpu")
        assert instance.get_thermo("pe") == pytest.approx(water.get_potential_energy(), abs=1e-4)
        forces = np.array(instance.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(forces, water.get_forces(), atol=1e-4)
    finally:
        instance.close()
        lammps_library.append(instance.lib)


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_writes_model_charges_into_q(electrostatics_ensemble, lammps_library, kokkos):
    import inspect

    import torch
    from hippynn.graphs import Predictor
    from hippynn.interfaces.lammps_interface import MLIAPInterface

    if "atom_properties" not in inspect.signature(MLIAPInterface.__init__).parameters:
        pytest.skip("this HIPPYNN's MLIAPInterface takes no atom_properties")

    from alframework.ml_interfaces.hippynn.interface import load_hippynn_checkpoint_model

    _require_coupling(kokkos)
    field = "efield/kk" if kokkos else "efield"  # The KOKKOS fix reads KOKKOS's own copy of q.
    worker = _initialized_worker(
        electrostatics_ensemble, lammps_library, kokkos=kokkos, commands=[f"fix alf_test_field all {field} 0 0 0.1"],
        atom_properties=[("q", "charges", "mean", None), ("d_energy_std", "atom_energies", "std", None)])
    try:
        water = _lammps_water(False)
        predictor = Predictor.from_graph(load_hippynn_checkpoint_model(electrostatics_ensemble / "model-00"))
        charges = predictor(species=torch.tensor(water.numbers[None]),
                            coordinates=torch.tensor(water.positions[None], dtype=torch.float32))["charges"]
        charges = charges.detach().numpy().reshape(-1)
        np.testing.assert_allclose(worker.lmp.numpy.extract_atom("q")[:3], charges, atol=1e-6)
        np.testing.assert_array_equal(worker.lmp.numpy.extract_atom("d_energy_std")[:3], 0.0)  # One member.
        positions, velocities = worker.advance(2)  # fix efield acts on the model charges.
        assert np.isfinite(positions).all() and np.isfinite(velocities).all()
        # The field's force on each atom is its model charge times the field (V/Angstrom, so eV/Angstrom): LAMMPS's
        # forces with and without the field, at the same positions, so that both carry the same model forces.
        with_field, charges = worker._gather("f"), np.asarray(worker.lmp.gather_atoms("q", 1, 1))  # By atom ID.
        worker.lmp.command("unfix alf_test_field")
        worker._run("run 0")
        np.testing.assert_allclose(with_field - worker._gather("f"), np.outer(charges, [0, 0, 0.1]), atol=1e-5)
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.slow
def test_lammps_runs_colvars_metadynamics(trained_ensemble, tmp_path, monkeypatch):
    require_lammps()
    from lammps import lammps

    from alframework.samplers.engines.lammps import LammpsEngine

    instance = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    has_colvars = instance.has_style("fix", "colvars")
    instance.close()
    if not has_colvars:
        pytest.skip("this LAMMPS library has no COLVARS package")
    (tmp_path / "colvars.inp").write_text(
        "colvarsTrajFrequency 1\n"
        "colvar {\n  name oh\n  distance {\n    group1 { atomNumbers 1 }\n    group2 { atomNumbers 2 }\n  }\n}\n"
        "metadynamics {\n  colvars oh\n  hillWeight 0.01\n  hillWidth 1.0\n  newHillFrequency 2\n}\n")
    monkeypatch.chdir(tmp_path)  # alf_run_dir
    config = {"lammps": {"commands": ["fix meta all colvars ${alf_run_dir}/colvars.inp output meta seed ${alf_seed}"]}}
    engine = LammpsEngine([_lammps_water(False)], LammpsEngine.load_models(trained_ensemble, "cpu", config), 0.5,
                          [300.0], [np.random.RandomState(0)])
    engine.attach_directory(0, tmp_path / "dynamics-water")
    try:
        assert engine.step([0], 10) == {}
    finally:
        engine.close()
    trajectory = (tmp_path / "dynamics-water" / "meta.colvars.traj").read_text().split("\n")
    steps = [int(line.split()[0]) for line in trajectory if line.strip() and not line.startswith("#")]
    assert steps == list(range(11)), "colvars continues across ALF's chunks of the run"
    assert (tmp_path / "dynamics-water" / "log.lammps").is_file()


def _random_mace_ensemble(directory, num_interactions):
    """Two small random MACE members for water."""
    pytest.importorskip("mace")
    import torch

    from tests.helpers.mace import tiny_mace

    for seed in (0, 1):
        model = tiny_mace([1, 8], seed, r_max=3.0, max_ell=1, num_interactions=num_interactions, avg_num_neighbors=2.0)
        member = directory / f"model-{seed:02d}"
        member.mkdir(parents=True)
        torch.save(model, member / "mace.model")
    return directory


@pytest.fixture(scope="module")
def mace_ensemble(tmp_path_factory):
    """One interaction layer, so LAMMPS needs no KOKKOS."""
    require_lammps()  # Only a LAMMPS test uses it; skip before building it.
    return _random_mace_ensemble(tmp_path_factory.mktemp("mace") / "ensemble", num_interactions=1)


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_runs_a_mace_ensemble(mace_ensemble):
    from alframework.samplers.engines.lammps import LammpsEngine

    require_lammps()
    pytest.importorskip("torch_sim")
    config = {"lammps": {"mliap_member": "alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member"},
              "batched_calculator": "alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble",
              "batched_calculator_options": {"dtype": "float64"}}
    engine = LammpsEngine([_lammps_water(False)], LammpsEngine.load_models(mace_ensemble, "cpu", config), 0.5,
                          [300.0], [np.random.RandomState(0)], device="cpu")
    try:
        # Starting LAMMPS checks its energy and forces against the observation evaluator's member mean.
        assert engine.step([0], 5) == {}
        observation = engine.observe(0)
    finally:
        engine.close()
    assert observation["prediction"]["energies"].shape == (2, 1)
    assert np.isfinite(engine.atoms(0).positions).all()


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_runs_a_two_layer_mace_ensemble_with_kokkos_on_the_cpu(tmp_path):
    from alframework.samplers.engines.lammps import LammpsEngine

    _require_coupling(True)
    pytest.importorskip("torch_sim")
    # Two interaction layers in a periodic cell: LAMMPS's KOKKOS coupling exchanges the ghost atoms' features.
    ensemble = _random_mace_ensemble(tmp_path / "ensemble", num_interactions=2)
    config = {"lammps": {"mliap_member": "alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member",
                         "kokkos": True,
                         "atom_properties": {"d_energy_std": {"output": "atom_energies", "reduce": "std"}},
                         "commands": ["dump spread all custom 1 ${alf_trajectory_dir}/spread.dump id d_energy_std"]},
              "batched_calculator": "alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble",
              "batched_calculator_options": {"dtype": "float64"}}
    engine = LammpsEngine([_lammps_water(True)], LammpsEngine.load_models(ensemble, "cpu", config), 0.5,
                          [300.0], [np.random.RandomState(0)], device="cpu")
    engine.attach_directory(0, tmp_path / "dynamics-water")
    try:
        # Starting LAMMPS checks its energy and forces against the observation evaluator's member mean.
        assert engine.step([0], 3) == {}
    finally:
        engine.close()
    lines = (tmp_path / "dynamics-water" / "spread.dump").read_text().splitlines()
    spread = np.array([line.split()[1] for index, line in enumerate(lines)
                       if index >= 9 and not line.startswith("ITEM") and len(line.split()) == 2], dtype=float)
    assert len(spread) >= 3 and np.isfinite(spread).all() and (spread >= 0).all() and spread.any()


class _ScoredBatchedEvaluator:
    """A batched evaluator with an NTK-style ``observe_uncertainty_batch`` that needs selected force atoms."""

    n_models = 2
    requires_force_atom_indices = True

    def __init__(self):
        self.calls = []

    def evaluate(self, numbers, positions, cells, pbc, counts):
        import torch
        return torch.zeros(2, 1, dtype=torch.float64), torch.zeros(2, len(numbers), 3, dtype=torch.float64)

    def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces, *,
                                  force_atom_indices=None):
        self.calls.append((list(counts), tuple(energies.shape), force_atom_indices))
        return [{"uncertainty": {"ntk_energy": 0.5}}]


class _ScoredEvaluator:
    """An evaluator with ``predict`` and a per-structure ``observe_uncertainty``."""

    def predict(self, atoms_list):
        return {"energies": np.zeros((2, 1)), "forces": [np.zeros((2, len(atoms_list[0]), 3))]}

    def observe_uncertainty(self, numbers, positions, cell, pbc):
        return {"uncertainty": {"ntk_energy": 0.25}}


def test_lammps_observations_include_the_evaluators_uncertainty_scores():
    from alframework.samplers.engines._lammps_worker import BatchedObserver, add_uncertainty

    water = _lammps_water(False)
    batched = BatchedObserver(_ScoredBatchedEvaluator())
    prediction = batched.predict([water])
    add_uncertainty(prediction, batched, water, force_atom_indices=[1])
    assert prediction["uncertainty"] == [{"ntk_energy": 0.5}]
    assert batched.evaluator.calls == [([3], (2, 1), [[1]])]
    with pytest.raises(ValueError, match="force_atoms"):
        add_uncertainty(batched.predict([water]), batched, water)

    evaluator = _ScoredEvaluator()
    prediction = evaluator.predict([water])
    add_uncertainty(prediction, evaluator, water)
    assert prediction["uncertainty"] == [{"ntk_energy": 0.25}]


@pytest.mark.slow
def test_lammps_fails_a_trajectory_whose_periodic_box_changes(trained_periodic_ensemble, lammps_library):
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    worker = Worker()
    try:
        # A variable hides the fix style from lammps.commands' checks; the box check still sees the change.
        worker.initialize(_lammps_water(True), LammpsEnsemble.from_directory(trained_periodic_ensemble).members,
                          _worker_settings(commands=["variable style string deform",
                                                     "fix grow all ${style} 1 x scale 1.01"]))
        with pytest.raises(RuntimeError, match="changed the periodic box"):
            worker.advance(2)
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.slow
def test_lammps_refuses_an_evaluator_that_disagrees(trained_ensemble, lammps_library):
    with pytest.raises(ValueError, match="LAMMPS and the observation evaluator disagree"):
        _initialized_worker(trained_ensemble, lammps_library,
                            observer={"ase_calculator": "tests.helpers.fakes.load_spring_ensemble"})


@pytest.fixture
def atom_output_members(tmp_path, monkeypatch):
    """Random periodic HIPPYNN graphs with scalar and four-channel atom outputs."""
    import inspect

    import torch
    from hippynn.graphs import GraphModule, inputs, networks, targets
    from hippynn.interfaces.lammps_interface import MLIAPInterface

    from alframework.ml_interfaces.hippynn import interface

    if "atom_properties" not in inspect.signature(MLIAPInterface.__init__).parameters:
        pytest.skip("this HIPPYNN's MLIAPInterface takes no atom_properties")

    def graph(seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            species = inputs.SpeciesNode(db_name="species")
            positions = inputs.PositionsNode(db_name="coordinates")
            cell = inputs.CellNode(db_name="cell")
            network = networks.Hipnn("network", (species, positions, cell), periodic=True, module_kwargs=dict(
                possible_species=[0, 1, 8], n_features=4, n_sensitivities=4, n_interaction_layers=2,
                n_atom_layers=1, dist_soft_min=0.4, dist_soft_max=2.0, dist_hard_max=3.0,
                sensitivity_type="inverse", resnet=True))
            energy = targets.HEnergyNode("E", network).system_energy
            energy.db_name = "energy"
            charges = targets.HChargeNode("Q", network).atom_charges
            charges.db_name = "charges"
            scores = network.feature_nodes[-1]
            scores.db_name = "scores"
            return GraphModule([species, positions, cell], [energy, charges, scores])

    members = [tmp_path / f"model-{seed:02d}" for seed in (0, 1)]
    for member in members:
        member.mkdir()
    monkeypatch.setattr(interface, "load_hippynn_checkpoint_model", lambda member: graph(int(Path(member).name[-2:])))
    return members, [graph(seed).to(DEVICE) for seed in (0, 1)]


def _read_atom_output_dump(path):
    lines = path.read_text().splitlines()
    return [
        (int(lines[index - 7]), np.array([line.split() for line in lines[index + 1:index + 4]], dtype=float))
        for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS")
    ]


@pytest.mark.real_model
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_dumps_atom_output_arrays_by_id(atom_output_members, lammps_library, tmp_path, kokkos):
    import torch

    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEngine

    members, graphs = atom_output_members
    atoms = _lammps_water(True)
    dump = tmp_path / "scores.lammpstrj"
    fields = {
        "d2_scores": {"output": "scores", "columns": 4},
        "d2_spread": {"output": "scores", "columns": 4, "reduce": "std"},
        "d2_scalar": {"output": "charges", "columns": 1},
    }
    if DEVICE == "cpu":
        fields["d_charge"] = "charges"
    columns = " ".join(f"{name}[{i}]" for name in ("d2_scores", "d2_spread") for i in range(1, 5))
    columns += " d2_scalar[1] v_label"
    if DEVICE == "cpu":
        columns += " d_charge"
    _require_coupling(kokkos)
    coupling = {"kokkos": True} if kokkos else {}
    models = LammpsEngine.load_models(members[0].parent, DEVICE, {"lammps": {"atom_properties": fields, **coupling}})
    engine = LammpsEngine([atoms], models, 0.5, [0.0], [np.random.RandomState(0)], device=DEVICE, friction=0)
    engine.close()
    worker = Worker()
    try:
        worker.initialize(atoms, models.members, _worker_settings(atom_properties=models.atom_properties, **coupling))
        lmp = worker.lmp
        lmp.commands_list([
            "atom_modify sort 0 1.0",
            'variable label atom "1+(d2_scores[2]>d2_scores[1])"',
            f"dump outputs all custom 1 {dump} id x y z {columns}",
            "dump_modify outputs sort id format float %.12g",
            "run 0",
        ])
        initial_order = lmp.numpy.extract_atom("id")[:len(atoms)].copy()
        # Exchange the x bins of the hydrogens to require a change in storage order.
        lmp.commands_list([
            "group low id 3", "displace_atoms low move 6.4 0 0 units box",
            "group high id 2", "displace_atoms high move -6.1 0.2 0 units box",
            "atom_modify sort 1 1.0", "neigh_modify every 1 delay 0 check no",
            "run 2", "undump outputs",
        ])
        final_order = lmp.numpy.extract_atom("id")[:len(atoms)].copy()
        assert not np.array_equal(initial_order, final_order), (initial_order, final_order)
        frames = _read_atom_output_dump(dump)
        assert {step for step, frame in frames} >= {0, 2}
        for _, frame in frames:
            np.testing.assert_array_equal(frame[:, 0], [1, 2, 3])
            numbers = torch.tensor(atoms.numbers[None], device=DEVICE)
            positions = torch.tensor(frame[None, :, 1:4], device=DEVICE, dtype=torch.float32)
            cell = torch.tensor(atoms.cell.array[None], device=DEVICE, dtype=torch.float32)
            predictions = [graph(numbers, positions, cell) for graph in graphs]
            scores = torch.stack([result[2] for result in predictions]).detach().cpu().numpy()
            np.testing.assert_allclose(frame[:, 4:8], scores.mean(0), atol=1e-5)
            np.testing.assert_allclose(frame[:, 8:12], scores.std(0), atol=1e-5)
            charges = torch.stack([result[1] for result in predictions]).detach().cpu().numpy().mean(0).ravel()
            np.testing.assert_allclose(frame[:, 12], charges, atol=1e-5)
            predicted_labels = 1 + (scores.mean(0)[:, 1] > scores.mean(0)[:, 0])
            np.testing.assert_array_equal(frame[:, 13], predicted_labels)
            if DEVICE == "cpu":
                np.testing.assert_allclose(frame[:, 14], charges, atol=1e-5)
        assert not np.allclose(frames[0][1][:, 4:8], frames[-1][1][:, 4:8])
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.real_model
def test_lammps_reports_atom_output_width_mismatches(atom_output_members, lammps_library):
    members, _ = atom_output_members
    from alframework.samplers.engines._lammps_worker import Worker

    worker = Worker()
    try:
        with pytest.raises(ValueError, match="d2_scores.*scores.*needs 3.*returned 4"):
            worker.initialize(_lammps_water(True), members, _worker_settings(
                atom_properties=[("d2_scores", "scores", "mean", 3)]))
    finally:
        _close_worker(worker, lammps_library)


def _water_lattice(repeats, spacing=3.1):
    """Waters on a cubic lattice, in a periodic box of ``repeats`` waters a side."""
    positions = []
    for index in np.ndindex(*repeats):
        center = (np.asarray(index) + 0.25) * spacing
        positions += [center, center + [0.96, 0, 0], center + [-0.24, 0.93, 0]]
    return Atoms("OH2" * int(np.prod(repeats)), positions=positions, cell=np.asarray(repeats) * spacing, pbc=True)


@pytest.mark.slow
@pytest.mark.parametrize("options", [None, {"udd_bias_weight": 0.5, "well_params": {"r_start": 2.0, "force": 0.05}}],
                         ids=["mean", "udd-and-well"])
def test_lammps_runs_one_trajectory_across_mpi_ranks(trained_periodic_ensemble, monkeypatch, tmp_path, options):
    """Two ranks (``PARSL_MPI_PREFIX``, as Parsl's MPI mode sets it) follow the same trajectory as one process,
    including the biases whose energies sum over ranks. On GPUs (ALF_TEST_ENGINE_DEVICE), each rank uses one."""
    import torch

    from alframework.samplers.engines.lammps import LammpsEngine

    if DEVICE != "cpu" and torch.cuda.device_count() < 2:
        pytest.skip("Two-rank LAMMPS GPU sampling requires two visible GPUs.")
    launcher = require_lammps_mpi()  # Such as ALF_TEST_MPIEXEC=srun inside an allocation with two GPUs.
    atoms = _water_lattice((2, 2, 4))
    trajectories = {}
    for ranks in (None, 2):
        if ranks is None:
            monkeypatch.delenv("PARSL_MPI_PREFIX", raising=False)
        else:
            monkeypatch.setenv("PARSL_MPI_PREFIX", f"{launcher} -n {ranks}")
        models = LammpsEngine.load_models(trained_periodic_ensemble, DEVICE, {"driver": {"threads": 1}})
        engine = LammpsEngine([atoms.copy()], models, 0.5, [0.0], [np.random.RandomState(0)], options, device=DEVICE,
                              friction=0)
        engine.attach_directory(0, tmp_path / f"ranks-{ranks}")
        try:
            assert not engine.step([0], 5)
            trajectories[ranks] = engine.atoms(0).get_positions()
        finally:
            engine.close()
    # On GPUs, each rank runs on its own device, in float32 models with a different summation order.
    np.testing.assert_allclose(trajectories[2], trajectories[None], atol=1e-6 if DEVICE == "cpu" else 1e-4)
    log = (tmp_path / "ranks-2" / "log.lammps").read_text()
    assert "MPI processor grid" in log and "1 by 1 by 1 MPI" not in log  # LAMMPS split the box between ranks.



@pytest.fixture(scope="module")
def trained_two_layer_ensemble(tmp_path_factory):
    """HIPPYNN members with two interaction layers, whose ghost atoms need their own neighbors without KOKKOS."""
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_cpu_ensemble

    directory = tmp_path_factory.mktemp("trained-two-layer") / "ensemble"
    train_cpu_ensemble(directory, interaction_layers=2)
    return directory


@pytest.mark.real_model
@pytest.mark.slow
def test_lammps_splits_a_finite_molecule_across_mpi_ranks(trained_two_layer_ensemble, monkeypatch, tmp_path):
    """Ranks give a finite molecule ghost atoms too: four ranks follow the same trajectory as one process with members
    of two interaction layers, whose ghosts need their own neighbors without KOKKOS."""
    from alframework.samplers.engines.lammps import LammpsEngine

    if DEVICE != "cpu":
        pytest.skip("Plain ML-IAP ghost neighbors run on the CPU.")
    launcher = require_lammps_mpi()
    atoms = _water_lattice((2, 2, 4))
    atoms.pbc = False
    atoms.cell = np.zeros((3, 3))
    trajectories = {}
    for ranks in (None, 4):
        if ranks is None:
            monkeypatch.delenv("PARSL_MPI_PREFIX", raising=False)
        else:
            monkeypatch.setenv("PARSL_MPI_PREFIX", f"{launcher} -n {ranks}")
        models = LammpsEngine.load_models(trained_two_layer_ensemble, "cpu", {"driver": {"threads": 1}})
        engine = LammpsEngine([atoms.copy()], models, 0.5, [0.0], [np.random.RandomState(0)], device="cpu",
                              friction=0)
        engine.attach_directory(0, tmp_path / f"ranks-{ranks}")
        try:
            assert not engine.step([0], 5)
            trajectories[ranks] = engine.atoms(0).get_positions()
        finally:
            engine.close()
    np.testing.assert_allclose(trajectories[4], trajectories[None], atol=1e-6)
    log = (tmp_path / "ranks-4" / "log.lammps").read_text()
    assert "1 by 1 by 1 MPI" not in log  # LAMMPS split the molecule between ranks.


@pytest.mark.slow
def test_lammps_rank_without_atoms_joins_udd_and_keeps_atom_outputs(trained_periodic_ensemble, monkeypatch, tmp_path):
    """A rank that owns no atoms still joins UDD's energy sum over ranks, and the per-atom outputs dumped from two ranks
    match one process. With ``atom_properties`` in HIPPYNN, a named per-atom node's spread matches ALF's own."""
    import inspect

    from alframework.samplers.engines.lammps import LammpsEngine

    if DEVICE != "cpu":
        pytest.skip("Plain ML-IAP ghost neighbors run on the CPU.")
    launcher = require_lammps_mpi()
    from hippynn.interfaces.lammps_interface import MLIAPInterface  # Imports LAMMPS's ML-IAP.

    # One water in a 10 Angstrom box, a hydrogen across the x boundary: two ranks leave one rank without atoms.
    water = Atoms("OH2", positions=[[0.25, 2.0, 2.0], [9.30, 2.0, 2.0], [0.25, 2.96, 2.0]], cell=[10] * 3, pbc=True)
    water.set_velocities(np.random.default_rng(0).normal(scale=0.02, size=(3, 3)))
    fields = {"d_energy_std": {"output": "atom_energies", "reduce": "std"}}
    named = "atom_properties" in inspect.signature(MLIAPInterface.__init__).parameters
    if named:
        fields["d_named_std"] = {"output": "henergy.atom_energies", "reduce": "std"}
    columns = " ".join(["id", "proc", *fields])
    commands = [f"dump outputs all custom 1 ${{alf_trajectory_dir}}/outputs.dump {columns}",
                "dump_modify outputs sort id format float %.12g"]
    results = {}
    for ranks in (None, 2):
        if ranks is None:
            monkeypatch.delenv("PARSL_MPI_PREFIX", raising=False)
        else:
            monkeypatch.setenv("PARSL_MPI_PREFIX", f"{launcher} -n {ranks}")
        config = {"driver": {"threads": 1}, "lammps": {"atom_properties": fields, "commands": commands}}
        models = LammpsEngine.load_models(trained_periodic_ensemble, "cpu", config)
        engine = LammpsEngine([water.copy()], models, 0.5, [0.0], [np.random.RandomState(0)],
                              {"udd_bias_weight": 0.5}, device="cpu", friction=0)
        engine.attach_directory(0, tmp_path / f"ranks-{ranks}")
        try:
            # A rank that skipped UDD's energy sum would leave the other waiting, and the run would not finish.
            assert not engine.step([0], 5)
            positions = engine.atoms(0).get_positions()
        finally:
            engine.close()
        results[ranks] = positions, _read_atom_output_dump(tmp_path / f"ranks-{ranks}" / "outputs.dump")
    log = (tmp_path / "ranks-2" / "log.lammps").read_text()
    assert "MPI processor grid" in log and "1 by 1 by 1 MPI" not in log
    (single, single_frames), (split, split_frames) = results[None], results[2]
    assert [step for step, _ in split_frames] == [step for step, _ in single_frames] == list(range(6))
    for frame in (frame for _, frame in split_frames):
        assert len(set(frame[:, 1])) == 1  # One rank owns all three atoms; the other owns none.
    np.testing.assert_allclose(split, single, atol=1e-6)
    for (_, one), (_, two) in zip(single_frames, split_frames):
        np.testing.assert_array_equal(two[:, 0], [1, 2, 3])
        np.testing.assert_allclose(two[:, 2:], one[:, 2:], atol=1e-6)
    assert np.abs(single_frames[-1][1][:, 2]).max() > 0
    if named:
        for _, frame in split_frames:
            np.testing.assert_allclose(frame[:, 3], frame[:, 2], atol=1e-6)


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_ranks_without_local_atoms_keep_the_trajectory(trained_two_layer_ensemble, monkeypatch, tmp_path,
                                                               kokkos):
    """Four ranks split a long periodic box with one water: one rank owns it, one holds only its ghost atoms across the
    periodic boundary, and two hold nothing. With members of two interaction layers, which exchange features between
    ranks under KOKKOS and need ghost neighbors without it, and with UDD, whose energies sum over ranks, the ranks
    follow the trajectory of one process."""
    from alframework.samplers.engines.lammps import LammpsEngine

    if DEVICE != "cpu":
        pytest.skip("This test runs its four ranks on the CPU.")
    _require_coupling(kokkos)
    launcher = require_lammps_mpi()
    if kokkos:
        from tests.helpers.mliap import hippynn_exchanges_without_local_atoms

        if not hippynn_exchanges_without_local_atoms():
            pytest.skip("This HIPPYNN skips the feature exchange on KOKKOS ranks without local atoms, "
                        "so the other ranks would wait forever.")
    water = Atoms("OH2", positions=[[1.0, 5.0, 5.0], [1.96, 5.0, 5.0], [0.76, 5.93, 5.0]], cell=[60, 10, 10], pbc=True)
    water.set_velocities(np.random.default_rng(0).normal(scale=0.02, size=(3, 3)))
    trajectories = {}
    for ranks in (None, 4):
        if ranks is None:
            monkeypatch.delenv("PARSL_MPI_PREFIX", raising=False)
        else:
            monkeypatch.setenv("PARSL_MPI_PREFIX", f"{launcher} -n {ranks}")
        config = {"driver": {"threads": 1}, "lammps": {"kokkos": kokkos}}
        models = LammpsEngine.load_models(trained_two_layer_ensemble, "cpu", config)
        engine = LammpsEngine([water.copy()], models, 0.5, [0.0], [np.random.RandomState(0)],
                              {"udd_bias_weight": 0.5}, device="cpu", friction=0)
        engine.attach_directory(0, tmp_path / f"ranks-{ranks}")
        try:
            # A rank that skipped a collective, or failed alone, would leave the others waiting.
            assert not engine.step([0], 5)
            trajectories[ranks] = engine.atoms(0).get_positions()
        finally:
            engine.close()
    log = (tmp_path / "ranks-4" / "log.lammps").read_text()
    assert "4 by 1 by 1 MPI processor grid" in log
    # The first bins of LAMMPS's histograms over ranks count the ranks without local atoms and those without ghosts.
    # Three own nothing and two hold no ghosts; the owner holds ghosts of its periodic images, so one rank holds
    # ghosts only and two hold nothing at all.
    counts = {name: int(re.search(rf"^{name}:.*\nHistogram: (\d+)", log, re.M).group(1))
              for name in ("Nlocal", "Nghost")}
    assert counts == {"Nlocal": 3, "Nghost": 2}
    np.testing.assert_allclose(trajectories[4], trajectories[None], atol=1e-6)


def _triclinic_waters():
    """Waters in an oblique periodic cell, the third within 2.6 Angstrom of the first across tilted faces."""
    cell = np.array([[7.0, 0.0, 0.0], [-3.1, 6.6, 0.0], [1.2, 0.9, 7.4]])
    centers = np.array([[0.3, 0.2, 0.3], [0.7, 0.6, 0.4], [0.2, 0.85, 0.6]]) @ cell
    positions = np.concatenate([[center, center + [0.96, 0, 0], center + [-0.24, 0.93, 0]] for center in centers])
    atoms = Atoms("OH2" * 3, positions=positions, cell=cell, pbc=True)
    atoms.rotate(25, "z", rotate_cell=True)  # Off LAMMPS's axes, so the frame rotation matters.
    return atoms


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_matches_hippynn_in_a_triclinic_cell_and_keeps_fixed_atoms(trained_periodic_ensemble, lammps_library,
                                                                           kokkos):
    from ase.constraints import FixAtoms

    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    _require_coupling(kokkos)
    atoms = _triclinic_waters()
    atoms.set_velocities(np.random.default_rng(1).normal(scale=0.01, size=(len(atoms), 3)))
    # LAMMPS gets one hydrogen a tilted lattice vector outside the cell; the reference keeps it inside.
    unwrapped = atoms.copy()
    unwrapped.positions[4] += atoms.cell[1]
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(trained_periodic_ensemble), device=DEVICE))
    worker = Worker()
    try:
        worker.initialize(unwrapped, LammpsEnsemble.from_directory(trained_periodic_ensemble).members,
                          _worker_settings(fixed=[0, 1, 2],
                                           **({"gpu": False, "kokkos": kokkos} if DEVICE == "cpu" else {})))
        expected = reference.predict([atoms])
        assert worker.lmp.get_thermo("pe") == pytest.approx(expected["energies"].mean(), abs=1e-4)
        np.testing.assert_allclose(worker._gather("f"), expected["forces"][0].mean(axis=0), atol=1e-4)
        positions, velocities = worker.advance(20)
        np.testing.assert_allclose(positions[:3], atoms.positions[:3], atol=1e-10)
        np.testing.assert_allclose(velocities[:3], 0.0, atol=1e-10)
        assert np.abs(positions[3:] - unwrapped.positions[3:]).max() > 1e-4
        assert np.abs(positions - unwrapped.positions).max() < 0.5  # Unwrapped as given, not moved into the cell.
        # Unwrapped positions in ASE's frame: the members agree with LAMMPS at the new frame too (under NVE, LAMMPS's
        # forces are the model's alone).
        moved = atoms.copy()
        moved.set_positions(positions, apply_constraint=False)
        worker.advance(0)
        np.testing.assert_allclose(worker._gather("f"), reference.predict([moved])["forces"][0].mean(axis=0),
                                   atol=1e-4)
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.slow
@pytest.mark.parametrize("factors", [(1.08,), (0.999, 1.001, 1.0), (0.94, 0.94, 0.94)],
                         ids=["one-expansion", "small-steps", "compression"])
def test_lammps_scales_a_triclinic_cell_for_the_density_schedule(trained_periodic_ensemble, lammps_library, factors):
    """Small steps leave every atom within the neighbor skin, and a compression brings in periodic images that the
    starting cell didn't need."""
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble

    atoms = _triclinic_waters()
    reference = ASEEnsembleEvaluator(HIPNN_ASE_load_ensemble(str(trained_periodic_ensemble), device=DEVICE))
    worker = Worker()
    try:
        worker.initialize(atoms.copy(), LammpsEnsemble.from_directory(trained_periodic_ensemble).members,
                          _worker_settings())
        scaled = atoms.copy()
        for factor in factors:
            worker.scale_cell(factor)
            scaled.set_cell(scaled.cell.array * factor, scale_atoms=True)
            positions, _ = worker.advance(3)  # The box check accepts ALF's own change.
            np.testing.assert_allclose(worker.atoms.cell.array, scaled.cell.array)
            moved = scaled.copy()
            moved.set_positions(positions)
            np.testing.assert_allclose(worker._gather("f"), reference.predict([moved])["forces"][0].mean(axis=0),
                                       atol=1e-4)
            assert np.abs(positions - scaled.positions).max() < 0.5  # Scaled with the cell, then moved a little.
            scaled = moved
    finally:
        _close_worker(worker, lammps_library)


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_thermostat_holds_atoms_of_different_mass_at_the_target_temperature(trained_periodic_ensemble,
                                                                                   lammps_library, kokkos):
    """Removing the random forces' sum in equal shares, whatever each atom's mass, would hold this water near 765 K."""
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.lammps import LammpsEnsemble, ase_velocities

    _require_coupling(kokkos)
    atoms = _lammps_water(True)
    masses = atoms.get_masses()
    worker = Worker()
    try:
        # Strong friction, so that the velocities are nearly independent from one sample to the next.
        worker.initialize(atoms, LammpsEnsemble.from_directory(trained_periodic_ensemble).members,
                          _worker_settings(temperature=300.0, friction=0.2 / units.fs,
                                           **({"gpu": False, "kokkos": kokkos} if DEVICE == "cpu" else {})))
        worker.advance(100)
        velocities = ase_velocities([worker.advance(10)[1] for _ in range(200)])
    finally:
        _close_worker(worker, lammps_library)
    np.testing.assert_allclose(np.einsum("a,sax->sx", masses, velocities), 0.0, atol=1e-9)
    kinetic = 0.5 * np.einsum("a,sax->s", masses, velocities ** 2)
    # The center of mass is at rest, so 3N - 3 degrees of freedom remain.
    assert kinetic.mean() / (0.5 * 6 * units.kB) == pytest.approx(300.0, rel=0.15)


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("kokkos", CPU_COUPLINGS)
def test_lammps_applies_wells_and_udd_as_the_ase_calculator_does(trained_ensemble, lammps_library, kokkos):
    from alframework.samplers.engines._lammps_worker import Worker
    from alframework.samplers.engines.biases import calculator_options
    from alframework.samplers.engines.lammps import LammpsEnsemble

    _require_coupling(kokkos)
    options = {"udd_bias_weight": 0.5, "well_params": {"r_start": 0.5, "force": 0.2, "origin": [0.3, 0.1, 0.0]}}
    atoms = _lammps_water(False)
    calculator = MLMD_calculator(HIPNN_ASE_load_ensemble(str(trained_ensemble), device=DEVICE),
                                 **{**options, "well_params": dict(options["well_params"])})
    expected = atoms.copy()
    expected.calc = calculator
    worker = Worker()
    try:
        worker.initialize(atoms.copy(), LammpsEnsemble.from_directory(trained_ensemble).members,
                          _worker_settings(bias=calculator_options(options, "LAMMPS"),
                                           **({"gpu": False, "kokkos": kokkos} if DEVICE == "cpu" else {})))
        assert worker.lmp.get_thermo("pe") == pytest.approx(expected.get_potential_energy(), abs=1e-4)
        np.testing.assert_allclose(worker._gather("f"), expected.get_forces(), atol=1e-4)
    finally:
        _close_worker(worker, lammps_library)
