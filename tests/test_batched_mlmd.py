"""MLMD sampling of several trajectories at once on the ASE engine.

Checks that results match legacy mlmd_sampling, that batching doesn't change them, and that one
failed trajectory leaves the others alone. Some tests skip without torch, HIPPYNN, or RDKit.
"""

import copy
import gc
import json
import pickle
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from alframework.ml_interfaces.ensemble_inference import SelectedStateEvaluator, ensemble_statistics
from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble
from alframework.samplers import batched_mlmd
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator
from alframework.samplers.batched_mlmd import (
    ASEEngine,
    run_mlmd_trajectories,
    sample_trajectories,
    trajectory_seed,
)
from alframework.samplers.mlmd_sampling import mlmd_sampling
from alframework.tools.cohorts import CohortPool
from alframework.tools.molecules import MoleculesObject
from alframework.tools.annealing import annealing_schedule
from alframework.tools.velocities import seeded_rng
from tests.helpers.engines import require_engine
from tests.helpers.fakes import FixedCalculator, PairSpringCalculator, QuadraticStateEnsemble, StateMember
from tests.helpers.fakes import spring_ensemble as fake_ensemble
from tests.helpers.molecules import SPRING_WATER

BOX = SPRING_WATER.copy()
BOX.set_cell(np.eye(3) * 12.0)
BOX.set_pbc(True)
SCHEDULE = dict(Tamp=200.0, Tper=0.02, Tsrt=3000.0, Tend=2500.0, Ramp=None, Rper=None, Rend=None)
BASE = dict(dt=0.5, maxt=0.05, Ncheck=5, distcut=0.5, min_time=0.0, Fscut=100.0)
CASES = {
    "trigger": (dict(BASE, Escut=0.012), SCHEDULE),
    "trigger_at_start": (dict(BASE, Escut=-1.0), SCHEDULE),
    "never": (dict(BASE, Escut=100.0), SCHEDULE),
    "distcut": (dict(BASE, Escut=100.0, distcut=1.15), SCHEDULE),
    "min_time": (dict(BASE, Escut=0.005, min_time=0.03), SCHEDULE),
    "density": (dict(BASE, Escut=100.0), dict(SCHEDULE, Ramp=0.002, Rper=0.02, Rend=0.004)),
}


def run_legacy(atoms, config, schedule, seed):
    np.random.seed(seed)
    molecule = MoleculesObject(atoms.copy(), "legacy")
    return mlmd_sampling(molecule, MLMD_calculator(fake_ensemble()), **config, **schedule)


def run_new(atoms_list, config, schedules, rngs, models=None):
    temperatures = [
        annealing_schedule(0.0, config["maxt"], s["Tamp"], s["Tper"], s["Tsrt"], s["Tend"]) for s in schedules
    ]
    engine = ASEEngine([a.copy() for a in atoms_list], models or fake_ensemble(), config["dt"], temperatures, rngs)
    molecules = [MoleculesObject(engine.atoms(i), f"mol-{i}") for i in range(len(atoms_list))]
    return run_mlmd_trajectories(molecules, engine, schedules, config), engine


@pytest.mark.slow
@pytest.mark.parametrize("engine", ["ase", "torchsim", "alchemi"])
def test_selected_ensemble_forces_follow_trajectory_masks_and_cohort_frame(engine):
    require_engine(engine)
    signal = "ensemble_force_selected_max"
    selection = {"mode": "cohort_top_k", "cohort_size": 2, "k": 1}
    config = dict(BASE, maxt=0.001, Ncheck=1, device="cpu", random_seed=3,
                  srt_temp=[0, 0], end_temp=[0, 0], amp_temp=[0, 0], per_temp=[1, 1],
                  amp_dens=None, per_dens=None, end_dens=None,
                  driver={"strategy": "batched", "engine": engine},
                  batching={"batch_size": 2},
                  acquisition={"strategy": "largest", "force_atoms": {"array": "active_site"},
                               "terms": {"force": {"uncertainty": signal, "cutoff": 0.5}},
                               "eligibility": ["force"], "selection": selection})
    forces = np.array([[0.1, 0, 0], [0, 0.2, 0], [3, 4, 0]])
    masks = [np.array([True, True, False]), np.array([False, True, True])]
    molecules = []
    pool = CohortPool(selection)
    for index, mask in enumerate(masks):
        atoms = SPRING_WATER.copy()
        atoms.new_array("active_site", mask)
        molecule = MoleculesObject(atoms, f"mask-{index}")
        pool.admit(molecule, 0)
        molecules.append(molecule)
    results = sample_trajectories(molecules, [FixedCalculator(0, forces), FixedCalculator(0, -forces)], config)
    for result in results:
        pool.record(result)
    assert [m.get_metadata()["trajectory_outcome"] for m in results] == ["completed", "eligible"]
    assert results[0].get_metadata()["Fsmax"] == pytest.approx(4.0)
    assert results[0].get_metadata()[signal] == pytest.approx(0.2)
    [frame] = pool.ready()
    meta = frame.get_metadata()
    assert meta["force_atom_indices"] == [1, 2]
    assert meta[signal] == pytest.approx(5.0)
    np.testing.assert_allclose(meta["selected_force_uncertainty"][signal], [0.2, 5.0])
    np.testing.assert_array_equal(frame.get_atoms().arrays["active_site"], masks[1])


@pytest.mark.parametrize("mode", ["first_trigger", "cohort_top_k"])
def test_a_selected_frame_keeps_its_state_magnetic_moments_and_constraints(mode):
    """The same frame reaches QM with the same charge, spin, per-atom data and constraints, whichever selection
    picks it."""
    from ase.constraints import FixCartesian

    selection = {"mode": mode} if mode == "first_trigger" else {"mode": mode, "cohort_size": 1, "k": 1}
    config = dict(BASE, maxt=0.001, Ncheck=1, Escut=1.0, device="cpu", random_seed=3,
                  srt_temp=[0, 0], end_temp=[0, 0], amp_temp=[0, 0], per_temp=[1, 1],
                  amp_dens=None, per_dens=None, end_dens=None,
                  driver={"strategy": "batched", "engine": "ase"}, batching={"batch_size": 1},
                  acquisition={"selection": selection})
    atoms = Atoms("Fe2", positions=[[0, 0, 0], [2.4, 0, 0]], cell=[8.0] * 3, pbc=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    atoms.set_constraint(FixCartesian(0, mask=(True, False, False)))
    atoms.info.update(charge=2, mult=9)
    molecule = MoleculesObject(atoms, "fe2")
    pool = CohortPool(selection) if mode == "cohort_top_k" else None
    if pool is not None:
        pool.admit(molecule, 0)
    forces = np.zeros((2, 3))
    [result] = sample_trajectories([molecule], [FixedCalculator(0.0, forces), FixedCalculator(4.0, forces)], config)
    assert result.get_metadata()["Es"] == pytest.approx(2.0)
    if pool is None:
        frame = result
    else:
        pool.record(result)
        [frame] = pool.ready()
    labeled = frame.get_atoms()
    assert (labeled.info["charge"], labeled.info["mult"]) == (2, 9)
    np.testing.assert_allclose(labeled.get_initial_magnetic_moments(), [2.0, -2.0])
    [constraint] = labeled.constraints
    assert isinstance(constraint, FixCartesian)
    np.testing.assert_array_equal(constraint.index, [0])
    np.testing.assert_array_equal(constraint.mask, [True, False, False])


def test_scalar_ase_acquisition_records_selected_ensemble_forces():
    signal = "ensemble_force_selected_max"
    forces = np.array([[0.1, 0, 0], [0, 0.2, 0], [3, 4, 0]])
    calculator = MLMD_calculator([FixedCalculator(0, forces), FixedCalculator(0, -forces)])
    molecule = MoleculesObject(SPRING_WATER.copy(), "selected")
    config = dict(BASE, acquisition={"strategy": "largest", "force_atoms": {"indices": [2, 1]},
                                    "terms": {"force": {"uncertainty": signal, "cutoff": 0.5}},
                                    "eligibility": ["force"]})
    result = mlmd_sampling(molecule, calculator, **config, **SCHEDULE)
    assert result.get_atoms() is not None
    meta = result.get_metadata()
    assert meta["force_atom_indices"] == [2, 1]
    assert meta["uncertainty"][signal] == pytest.approx(5.0)
    np.testing.assert_allclose(meta["selected_force_uncertainty"][signal], [5.0, 0.2])


@pytest.mark.science
@pytest.mark.parametrize("case", sorted(CASES))
def test_single_trajectory_matches_legacy_mlmd_sampling(case):
    config, schedule = CASES[case]
    atoms = BOX if case == "density" else SPRING_WATER
    legacy = run_legacy(atoms, config, schedule, seed=11)
    # mlmd_sampling uses the global numpy stream, which RandomState(11) reproduces.
    (new,), _ = run_new([atoms], config, [schedule], [np.random.RandomState(11)])
    old_md, new_md = legacy.get_metadata(), new.get_metadata()

    assert (legacy.get_atoms() is None) == (new.get_atoms() is None)
    for key in (
        "Es",
        "Fs",
        "Fsmax",
        "distmin",
        "simulationtime",
        "Ecrit",
        "Fcrit",
        "Fmcrit",
        "distcrit",
        "Rsrt",
        "Tamp",
        "Tend",
    ):
        assert old_md[key] == new_md[key], key
    np.testing.assert_array_equal(old_md["temps"], new_md["temps"])
    np.testing.assert_array_equal(old_md["denss"], new_md["denss"])
    np.testing.assert_array_equal(old_md["positions"], new_md["positions"])
    np.testing.assert_array_equal(np.asarray(old_md["cell"]), np.asarray(new_md["cell"]))
    expected = {
        "trigger": "eligible",
        "trigger_at_start": "eligible",
        "never": "completed",
        "distcut": "rejected",
        "min_time": "eligible",
        "density": "completed",
    }[case]
    assert new_md["trajectory_outcome"] == expected
    if expected == "eligible":
        np.testing.assert_array_equal(legacy.get_atoms().get_positions(), new.get_atoms().get_positions())
        assert new_md["ranking_score"] > 1.0 or case == "trigger_at_start"
    if case == "density":
        assert len(new_md["denss"]) > 0 and new_md["denss"][0] != new_md["denss"][-1]


def mixed_inputs():
    """Eight trajectories that stop at different points (or never)."""
    molecules = []
    for index in range(8):
        atoms = SPRING_WATER.copy()
        if index == 6:
            atoms.positions[2] = atoms.positions[1] + [0.0, 0.3, 0.0]  # H-H close contact
        if index == 7:
            atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])  # one spring: low spread
        molecules.append(MoleculesObject(atoms, f"mol-0000-{index:010d}"))
    return molecules


GROUP_CONFIG = dict(
    BASE,
    Escut=0.012,
    maxt=0.05,
    random_seed=5,
    srt_temp=[2500.0, 3500.0],
    end_temp=[2500.0, 3500.0],
    amp_temp=[0.0, 200.0],
    per_temp=[0.01, 0.05],
    amp_dens=None,
    per_dens=None,
    end_dens=None,
)


def sample_in_groups(groups):
    results = {}
    for group in groups:
        molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in group]
        for molecule in sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG)):
            results[molecule.get_moleculeid()] = molecule
    return results


@pytest.mark.slow
def test_batching_does_not_change_results():
    inputs = mixed_inputs()
    reference = sample_in_groups([[m] for m in inputs])
    outcomes = sorted({r.get_metadata()["trajectory_outcome"] for r in reference.values()})
    assert outcomes == ["completed", "eligible", "rejected"]
    steps = {r.get_metadata()["step"] for r in reference.values()}
    assert len(steps) >= 3, "trajectories should stop at different steps"
    for groups in ([inputs], [inputs[:3], inputs[3:]], [list(reversed(inputs))]):
        grouped = sample_in_groups(groups)
        for name, expected in reference.items():
            got = grouped[name]
            assert (got.get_atoms() is None) == (expected.get_atoms() is None)
            if expected.get_atoms() is not None:
                np.testing.assert_array_equal(got.get_atoms().get_positions(), expected.get_atoms().get_positions())
            for key in ("trajectory_outcome", "step", "Es", "Fs", "temps", "random_seed", "frame_id"):
                assert got.get_metadata()[key] == expected.get_metadata()[key], (name, key)


def test_stopped_trajectory_stays_frozen():
    config = dict(BASE, Escut=0.012)
    atoms_list = [SPRING_WATER.copy() for _ in range(3)]
    atoms_list[0].positions *= 1.1  # starts strained: triggers at the first check
    rngs = [np.random.RandomState(seed) for seed in (1, 2, 3)]
    results, engine = run_new(atoms_list, config, [SCHEDULE] * 3, rngs)
    steps = [r.get_metadata()["step"] for r in results]
    assert results[0].get_metadata()["trajectory_outcome"] == "eligible"
    assert steps[0] == 1 and engine.steps[0] == 1
    assert min(steps[1:]) > steps[0]
    # The stopped member's frame equals its solo run.
    (solo,), _ = run_new([atoms_list[0]], config, [SCHEDULE], [np.random.RandomState(1)])
    np.testing.assert_array_equal(solo.get_atoms().get_positions(), results[0].get_atoms().get_positions())


class FailingEngine(ASEEngine):
    def observe(self, index):
        if index == 1 and self.steps[index] > 1:
            raise RuntimeError("model evaluation failed")
        return super().observe(index)


@pytest.mark.parametrize("ncheck", [1, 3, 20])
def test_final_frame_uses_exact_duration_and_keeps_first_violation_in_metadata(tmp_path, ncheck):
    class ScriptedDistances(ASEEngine):
        def observe(self, index):
            step = self.steps[index]
            if index == 3 and step > 1:
                raise RuntimeError("model evaluation failed")
            observation = super().observe(index)
            observation["min_distance"] = 0.8 if (index, step) in ((0, 1), (1, 8)) else 1.5
            return observation

    config = dict(BASE, Escut=100.0, distcut=1.1, maxt=0.004, Ncheck=ncheck, meta_dir=str(tmp_path),
                  metadata_files="per_task", returned_metadata="compact",
                  acquisition={"selection": {"mode": "final_frame"}})
    engine = ScriptedDistances([BOX.copy() for _ in range(4)], fake_ensemble(), config["dt"],
                               [300.0] * 4, [np.random.RandomState(11) for _ in range(4)])
    molecules = [MoleculesObject(engine.atoms(i), f"mol-{i}") for i in range(4)]
    results = run_mlmd_trajectories(molecules, engine, [SCHEDULE] * 4, config)
    with (tmp_path / "metadata-task-mol-0.p").open("rb") as handle:
        first, last, clean, failed = pickle.load(handle)

    assert first["first_threshold_violation"]["step"] == 1
    assert first["first_threshold_violation"]["distcrit"] is True
    assert first["distcrit"] is False
    assert not np.array_equal(first["first_threshold_violation"]["positions"], first["positions"])
    assert last["first_threshold_violation"]["step"] == 8
    assert "first_threshold_violation" not in clean
    for molecule, record in zip(results[:3], (first, last, clean), strict=True):
        assert record["trajectory_outcome"] == "eligible"
        assert record["step"] == 8 and record["simulationtime"] == pytest.approx(config["maxt"])
        np.testing.assert_allclose(molecule.get_atoms().get_positions(wrap=True), record["positions"])
        assert "first_threshold_violation" not in molecule.get_metadata()
    assert failed["trajectory_outcome"] == "failed"
    assert results[3].get_atoms() is None


class ScriptedContacts(ASEEngine):
    """Reports a close contact (0.8 Angstrom) at the listed steps of each trajectory, and 1.5 otherwise."""

    contacts = {}

    def observe(self, index):
        observation = super().observe(index)
        observation["min_distance"] = 0.8 if self.steps[index] in self.contacts.get(index, ()) else 1.5
        return observation


def run_scripted(config, contacts, count, engine_class=ScriptedContacts):
    engine = engine_class([BOX.copy() for _ in range(count)], fake_ensemble(), config["dt"], [300.0] * count,
                          [np.random.RandomState(11) for _ in range(count)])
    engine.contacts = contacts
    molecules = [MoleculesObject(engine.atoms(i), f"mol-{i}") for i in range(count)]
    return run_mlmd_trajectories(molecules, engine, [SCHEDULE] * count, config), engine


@pytest.mark.parametrize("distcut_frames", ["reject", "label"])
def test_first_trigger_labels_a_close_contact_only_when_asked(distcut_frames):
    config = dict(BASE, Escut=100.0, distcut=1.1, maxt=0.004, Ncheck=1, acquisition={"distcut_frames": distcut_frames})
    results, engine = run_scripted(config, {0: {3}}, 2)
    contact, clean = (molecule.get_metadata() for molecule in results)

    assert contact["distcrit"] is True and contact["step"] == engine.steps[0] == 3
    assert clean["trajectory_outcome"] == "completed" and results[1].get_atoms() is None
    if distcut_frames == "label":
        assert contact["trajectory_outcome"] == "eligible" and "ranking_score" in contact
        np.testing.assert_allclose(results[0].get_atoms().get_positions(wrap=True), contact["positions"])
        assert not results[0].get_atoms().constraints
    else:
        assert contact["trajectory_outcome"] == "rejected" and results[0].get_atoms() is None


@pytest.mark.parametrize("ncheck", [1, 3, 20])
def test_final_frame_labels_the_first_close_contact_without_changing_the_dynamics(ncheck):
    class ScoredContacts(ScriptedContacts):
        def observe(self, index):
            observation = super().observe(index)
            scores = np.full(len(self.atoms(index)), self.steps[index], dtype=float)
            observation["prediction"]["atomic_uncertainty"] = [{"ntk_force": scores}]
            return observation

    contacts = {0: {1, 5}, 1: {8}}  # trajectory 2 never comes close
    runs = {}
    for distcut_frames in ("reject", "label"):
        config = dict(BASE, Escut=100.0, distcut=1.1, maxt=0.004, Ncheck=ncheck,
                      acquisition={"selection": {"mode": "final_frame"}, "distcut_frames": distcut_frames})
        runs[distcut_frames] = run_scripted(config, contacts, 3, engine_class=ScoredContacts)
    (plain, plain_engine), (labeled, engine) = runs["reject"], runs["label"]
    for index in range(3):
        assert engine.steps[index] == plain_engine.steps[index] == 8
        np.testing.assert_array_equal(engine.atoms(index).get_positions(), plain_engine.atoms(index).get_positions())
        np.testing.assert_array_equal(labeled[index].get_metadata()["temps"], plain[index].get_metadata()["temps"])
        assert labeled[index].get_metadata()["trajectory_outcome"] == "eligible"
    first, last, clean = (molecule.get_metadata() for molecule in labeled)
    for metadata in (first, last, clean):
        np.testing.assert_array_equal(metadata["atomic_uncertainty"]["ntk_force"],
                                      np.full(len(BOX), metadata["step"]))

    assert first["step"] == 1 and first["frame_id"] == "mol-0:step-000000001" and first["trajectory_final_step"] == 8
    assert first["simulationtime"] == pytest.approx(BASE["dt"] / 1000)
    assert first["distmin"] == 0.8 and first["distcrit"] is True
    atoms = labeled[0].get_atoms()
    violation = plain[0].get_metadata()["first_threshold_violation"]
    np.testing.assert_allclose(atoms.get_positions(wrap=True), violation["positions"])
    assert not np.allclose(atoms.get_positions(), engine.atoms(0).get_positions())
    assert not atoms.constraints
    assert last["step"] == 8 and last["trajectory_final_step"] == 8 and last["distcrit"] is True
    assert clean["step"] == 8 and "trajectory_final_step" not in clean and clean["distcrit"] is False
    np.testing.assert_array_equal(labeled[2].get_atoms().get_positions(), plain[2].get_atoms().get_positions())


def test_final_frame_contact_labels_ignore_uncertainty_violations():
    config = dict(BASE, Escut=-1.0, distcut=1.1, maxt=0.004, Ncheck=1,
                  acquisition={"selection": {"mode": "final_frame"}, "distcut_frames": "label"})
    results, _ = run_scripted(config, {0: {4}}, 2)
    contact, uncertain = (molecule.get_metadata() for molecule in results)
    assert contact["first_threshold_violation"]["step"] == 1 and contact["step"] == 4
    assert uncertain["first_threshold_violation"]["step"] == 1 and uncertain["step"] == 8


def test_final_frame_random_eligibility_is_distinct_from_a_threshold_violation():
    config = dict(BASE, Escut=100.0, distcut=1.1, maxt=0.004, Ncheck=1,
                  acquisition={"strategy": "random", "selection": {"mode": "final_frame"},
                               "distcut_frames": "label"})
    results, _ = run_scripted(config, {0: {4}}, 2)
    contact, clean = (molecule.get_metadata() for molecule in results)
    assert contact["first_threshold_violation"]["step"] == contact["step"] == 4
    assert clean["step"] == 8 and "first_threshold_violation" not in clean


def test_final_frame_contact_labels_need_an_engine_snapshot():
    class NoSnapshot(ScriptedContacts):
        snapshot = None

    config = dict(BASE, Escut=100.0, distcut=1.1, maxt=0.004, Ncheck=1,
                  acquisition={"selection": {"mode": "final_frame"}, "distcut_frames": "label"})
    with pytest.raises(ValueError, match="needs an engine with snapshot"):
        run_scripted(config, {}, 1, engine_class=NoSnapshot)


class Evaluation:
    """Stands in for the tensors of a failed evaluation."""


class FailingEvaluationEngine(ASEEngine):
    """Trajectory 1's check fails while holding its evaluation; later checks of trajectory 0 look for it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.failed_evaluation, self.held_after_failure = None, []

    def observe(self, index):
        if index == 1 and self.steps[index] > 1 and self.failed_evaluation is None:
            evaluation = Evaluation()
            self.failed_evaluation = weakref.ref(evaluation)
            raise RuntimeError("model evaluation failed")
        if index == 0 and self.failed_evaluation is not None:
            self.held_after_failure.append(self.failed_evaluation() is not None)
        return super().observe(index)


def test_a_failed_trajectory_does_not_hold_its_evaluation(monkeypatch):
    engines = []

    class Recorded(FailingEvaluationEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)

    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:3]]
    enabled = gc.isenabled()
    gc.disable()  # Only reference counting, as between two runs of the cycle collector.
    try:
        failed = sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG), engine_class=Recorded)
    finally:
        if enabled:
            gc.enable()
    assert failed[1].get_metadata()["sampling_error"] == "RuntimeError: model evaluation failed"
    [engine] = engines
    assert engine.held_after_failure and not any(engine.held_after_failure)


def test_one_failed_trajectory_spares_the_others():
    inputs = mixed_inputs()[:3]
    clean = sample_in_groups([inputs])
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in inputs]
    failed = sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG), engine_class=FailingEngine)
    assert failed[1].get_metadata()["trajectory_outcome"] == "failed"
    assert failed[1].get_atoms() is None
    assert "model evaluation failed" in failed[1].get_metadata()["sampling_error"]
    for index in (0, 2):
        name = inputs[index].get_moleculeid()
        assert failed[index].get_metadata()["step"] == clean[name].get_metadata()["step"]
        assert failed[index].get_metadata()["Es"] == clean[name].get_metadata()["Es"]


class BrokenAfterSteps(PairSpringCalculator):
    """A model whose forces become NaN, as when a trajectory leaves the region it was trained on."""

    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        self.evaluations = getattr(self, "evaluations", 0) + 1
        if self.evaluations > 4:
            self.results["forces"] = self.results["forces"] * np.nan


@pytest.mark.parametrize("strategy", ["uncertainty", "random"])
@pytest.mark.parametrize("sampler", ["batched", "single"])
def test_a_trajectory_with_nonfinite_forces_is_never_labeled(sampler, strategy):
    config = dict(BASE, Escut=1e6, Fscut=1e6, min_time=0.02, acquisition={"strategy": strategy})
    models = [BrokenAfterSteps(k) for k in (1.0, 1.2)]
    if sampler == "single":
        with pytest.raises((FloatingPointError, ValueError), match="(?i)not finite|nonfinite"):
            mlmd_sampling(MoleculesObject(SPRING_WATER.copy(), "mol-0"), MLMD_calculator(models), **config, **SCHEDULE)
        return
    [result], _ = run_new([SPRING_WATER], config, [SCHEDULE], [np.random.RandomState(1)], models)
    metadata = result.get_metadata()
    assert metadata["trajectory_outcome"] == "failed" and result.get_atoms() is None
    assert "finite" in metadata["sampling_error"]


def test_udd_bias_does_not_affect_screening():

    def run(options):
        molecule = MoleculesObject(SPRING_WATER.copy(), "mol-0000-0000000000")
        return sample_trajectories([molecule], fake_ensemble(), dict(GROUP_CONFIG, MLMD_calculator_options=options))[0]

    plain, udd = run({}), run({"udd_bias_weight": 0.05})
    assert udd.get_metadata()["trajectory_outcome"] == "eligible"
    assert udd.get_metadata()["step"] != plain.get_metadata()["step"] or not np.array_equal(
        udd.get_atoms().get_positions(), plain.get_atoms().get_positions()
    )
    # The recorded Es is the unbiased ensemble spread at the returned (biased-trajectory) frame.
    engine = ASEEngine([udd.get_atoms().copy()], fake_ensemble(), 0.5, [300.0], [np.random.RandomState(0)])
    assert udd.get_metadata()["Es"] == pytest.approx(ensemble_statistics(engine.observe(0)["prediction"])[0]["Es"])


def test_each_trajectory_gets_its_own_reproducible_seed():
    assert trajectory_seed("a", 1) == trajectory_seed("a", 1) != trajectory_seed("b", 1)
    assert trajectory_seed("a", None) != trajectory_seed("a", None)
    assert seeded_rng(trajectory_seed("a", 1)).rand() == seeded_rng(trajectory_seed("a", 1)).rand()


def test_metadata_files_are_written_per_trajectory(tmp_path):
    config = dict(GROUP_CONFIG, meta_dir=str(tmp_path), meta_dir_layout="flat", trajectory_frequency=1.0,
                  trajectory_interval=1)
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), config)
    for molecule in molecules:
        assert (tmp_path / f"metadata-{molecule.get_moleculeid()}.p").exists()
        assert (tmp_path / f"metadata-{molecule.get_moleculeid()}.traj").stat().st_size > 0


def test_per_task_layout_puts_each_tasks_files_in_its_own_directory(tmp_path):
    config = dict(GROUP_CONFIG, meta_dir=str(tmp_path), meta_dir_layout="per_task", trajectory_frequency=1.0,
                  trajectory_interval=1)
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), config)
    task = tmp_path / f"task-{molecules[0].get_moleculeid()}"
    assert sorted(p.name for p in tmp_path.iterdir()) == [task.name], "nothing written to meta_dir itself"
    for molecule in molecules:
        assert (task / f"metadata-{molecule.get_moleculeid()}.p").exists()
        assert (task / f"metadata-{molecule.get_moleculeid()}.traj").stat().st_size > 0
    assert config["meta_dir"] == str(tmp_path), "the caller's config is unchanged"


@pytest.mark.parametrize("key,value", [("meta_dir_layout", "tree"), ("metadata_files", "all")])
def test_unknown_metadata_settings_are_refused(tmp_path, key, value):
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:1]]
    with pytest.raises(ValueError, match=key):
        sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG, meta_dir=str(tmp_path), **{key: value}))


def test_per_task_directories_are_the_default(tmp_path):
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG, meta_dir=str(tmp_path)))
    task = tmp_path / f"task-{molecules[0].get_moleculeid()}"
    assert sorted(p.name for p in task.iterdir()) == sorted(f"metadata-{m.get_moleculeid()}.p" for m in molecules)


def test_one_metadata_file_per_task_holds_the_same_records(tmp_path):
    import pickle
    per_trajectory, per_task = tmp_path / "per_trajectory", tmp_path / "per_task"
    for directory, files in ((per_trajectory, "per_trajectory"), (per_task, "per_task")):
        directory.mkdir()
        molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
        sample_trajectories(molecules, fake_ensemble(),
                            dict(GROUP_CONFIG, meta_dir=str(directory), meta_dir_layout="flat", metadata_files=files))
    [bundle] = per_task.iterdir()
    assert bundle.name == f"metadata-task-{molecules[0].get_moleculeid()}.p", "one file, no subdirectory"
    with open(bundle, "rb") as handle:
        records = pickle.load(handle)
    assert [r["moleculeid"] for r in records] == [m.get_moleculeid() for m in molecules]
    for record in records:
        with open(per_trajectory / f"metadata-{record['moleculeid']}.p", "rb") as handle:
            single = pickle.load(handle)
        assert set(record) - {"moleculeid"} == set(single)
        assert record["step"] == single["step"] and record["trajectory_outcome"] == single["trajectory_outcome"]


def test_no_metadata_files_but_the_metadata_still_returns(tmp_path):
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    results = sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG, meta_dir=str(tmp_path),
                                                                   metadata_files="none"))
    assert list(tmp_path.iterdir()) == [], "no files and no task directory"
    assert all("realtime_simulation" in m.get_metadata() for m in results)


def test_trajectory_files_still_go_to_the_task_directory_without_metadata_files(tmp_path):
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG, meta_dir=str(tmp_path), metadata_files="none",
                                                         trajectory_frequency=1.0, trajectory_interval=1))
    task = tmp_path / f"task-{molecules[0].get_moleculeid()}"
    assert sorted(p.suffix for p in task.iterdir()) == [".traj", ".traj"]


@pytest.mark.slow
@pytest.mark.parametrize("ncheck", [1, 5, 7, 10, 125])
def test_step_timing_is_recorded_every_100_steps(tmp_path, ncheck):
    """Timing analyses read delta_realtime_step_<n> (the 100 steps ending at step n) from these files."""
    import pickle

    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.125, Ncheck=ncheck, Escut=100.0, Fscut=100.0, meta_dir=str(tmp_path),
                  meta_dir_layout="flat")
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), config)
    for molecule in molecules:
        with open(tmp_path / f"metadata-{molecule.get_moleculeid()}.p", "rb") as handle:
            meta = pickle.load(handle)
        timed = sorted(int(key.rsplit("_", 1)[1]) for key in meta if key.startswith("delta_realtime_step_"))
        assert timed == [100, 200]
        assert all(meta[f"delta_realtime_step_{n}"] > 0 for n in timed)
        assert sum(meta[f"delta_realtime_step_{n}"] for n in timed) <= meta["realtime_simulation"] + 1e-6
    for step in (100, 200):
        assert molecules[0].get_metadata()[f"delta_realtime_step_{step}"] == \
            molecules[1].get_metadata()[f"delta_realtime_step_{step}"], "one timestamp for the whole batch"


def test_step_timing_records_a_boundary_on_the_final_step():
    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.05, Ncheck=3, Escut=100.0, Fscut=100.0)
    [result] = sample_trajectories(mixed_inputs()[:1], fake_ensemble(), config)
    meta = result.get_metadata()
    assert meta["step"] == 100
    assert meta["delta_realtime_step_100"] > 0
    assert "delta_realtime_step_200" not in meta


def test_step_timing_does_not_record_unfinished_intervals():
    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.125, Ncheck=7, Escut=-1.0, min_time=0.06)
    [result] = sample_trajectories(mixed_inputs()[:1], fake_ensemble(), config)
    meta = result.get_metadata()
    assert meta["trajectory_outcome"] == "eligible"
    assert 100 <= meta["step"] < 200
    assert meta["delta_realtime_step_100"] > 0
    assert "delta_realtime_step_200" not in meta


@pytest.mark.slow
@pytest.mark.parametrize("ncheck", [5, 7, 125])
def test_timing_boundaries_preserve_dynamics_and_selected_frames(monkeypatch, ncheck):
    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.125, Ncheck=ncheck, Escut=-1.0, min_time=0.10)

    def run():
        return sample_trajectories(mixed_inputs()[:2], fake_ensemble(), config)

    timed = run()
    monkeypatch.setattr(batched_mlmd, "STEP_TIMING_INTERVAL", 10**9)
    unsplit = run()
    for actual, expected in zip(timed, unsplit, strict=True):
        actual, expected = actual.get_metadata(), expected.get_metadata()
        for key in ("step", "frame_id", "trajectory_outcome", "Es", "Fs"):
            assert actual[key] == expected[key], key
        for key in ("positions", "temps", "cell"):
            np.testing.assert_array_equal(actual[key], expected[key])


def test_step_timing_waits_for_device_work_and_uses_a_monotonic_clock(monkeypatch):
    clock = dict(completed=0, pending=0)

    class QueuedEngine(ASEEngine):
        def step(self, indices, n):
            failures = super().step(indices, n)
            clock["pending"] += n
            return failures

        def synchronize(self):
            clock["completed"] += clock["pending"]
            clock["pending"] = 0

    monkeypatch.setattr(batched_mlmd, "time", SimpleNamespace(
        time=time.time, perf_counter=lambda: clock["completed"]))
    config = dict(BASE, dt=0.5, maxt=0.125, Ncheck=7, Escut=100.0, Fscut=100.0)
    atoms = [SPRING_WATER.copy() for _ in range(2)]
    engine = QueuedEngine(atoms, fake_ensemble(), config["dt"], [300.0] * 2,
                          [np.random.RandomState(i) for i in range(2)])
    molecules = [MoleculesObject(a, f"queued-{i}") for i, a in enumerate(atoms)]
    results = run_mlmd_trajectories(molecules, engine, [SCHEDULE] * 2, config)
    for result in results:
        meta = result.get_metadata()
        assert meta["delta_realtime_step_100"] == 100
        assert meta["delta_realtime_step_200"] == 100


@pytest.mark.parametrize("min_time", [0.0, 0.0005])
def test_a_frame_is_checked_at_the_time_it_has_reached(min_time):
    """The first check sees step 1, 0.5 fs in: min_time 0.5 fs selects it, as min_time 0 does, in both samplers."""
    config = dict(BASE, dt=0.5, maxt=0.0025, Ncheck=5, Escut=-1.0, min_time=min_time)
    [new], _ = run_new([SPRING_WATER], config, [SCHEDULE], [seeded_rng(trajectory_seed(0, "m"))])
    meta = new.get_metadata()
    assert meta["trajectory_outcome"] == "eligible" and meta["step"] == 1
    assert meta["simulationtime"] == pytest.approx(0.0005)
    legacy = run_legacy(SPRING_WATER, config, SCHEDULE, 0)
    assert legacy.get_atoms() is not None and legacy.get_metadata()["simulationtime"] == pytest.approx(0.0005)


@pytest.mark.slow
def test_fom_settings_label_the_frame_after_the_full_trajectory():
    """Labeling every trajectory after its full length: ALF does it with cutoffs that always trigger and
    min_time between its last two checks, which see steps 199 and 200, at 0.0995 and 0.1 ps (maxt)."""
    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.1, Ncheck=1, Escut=-1.0, min_time=0.09975)
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
    sample_trajectories(molecules, fake_ensemble(), config)
    for molecule in molecules:
        meta = molecule.get_metadata()
        assert meta["trajectory_outcome"] == "eligible" and meta["step"] == 200
        assert molecule.get_atoms() is not None
    late = dict(config, min_time=0.1001)  # past maxt
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:1]]
    sample_trajectories(molecules, fake_ensemble(), late)
    assert molecules[0].get_metadata()["trajectory_outcome"] == "completed", "min_time past maxt labels nothing"


@pytest.mark.science
@pytest.mark.slow
def test_trained_hippynn_gives_same_results_batched(trained_ensemble):

    models = HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu")
    config = dict(
        GROUP_CONFIG,
        Escut=0.5,
        Fscut=1.0,
        maxt=0.01,
        distcut=0.7,
        srt_temp=[250.0, 350.0],
        end_temp=[250.0, 350.0],
        amp_temp=[0.0, 20.0],
        per_temp=[5.0, 10.0],
        MLMD_calculator_options={"well_params": {"r_start": 3.0, "force": 0.1}},
    )
    inputs = mixed_inputs()[:4]

    def run(groups):
        out = {}
        for group in groups:
            for molecule in sample_trajectories(
                [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in group], models, dict(config)
            ):
                out[molecule.get_moleculeid()] = molecule.get_metadata()
        return out

    single, batched = run([[m] for m in inputs]), run([inputs])
    assert set(single) == set(batched) == {m.get_moleculeid() for m in inputs}
    for name in single:
        for key in ("trajectory_outcome", "step", "Es", "Fs", "Fsmax"):
            assert single[name][key] == batched[name][key], (name, key)
        np.testing.assert_array_equal(single[name]["positions"], batched[name]["positions"])


@pytest.mark.parametrize("gap", [{"pair": [1, 2]}, {"pairs": "adjacent"}], ids=["one_pair", "adjacent"])
def test_excited_ase_sampling_follows_the_selected_state(gap):
    pytest.importorskip("torch")
    a = SPRING_WATER.copy()
    a.set_array("topology_atom_ids", np.array([0, 2, 1]))
    models = SelectedStateEvaluator(QuadraticStateEnsemble(), 1, [1, 2])
    engine = ASEEngine([a], models, 0.25, [0.0], [np.random.RandomState(1)])
    expected = models.predict([a])
    # State 1's force constants are 1.0 and 1.2 for the two members, so the mean force is -2 * 1.1 * x.
    np.testing.assert_allclose(a.get_forces(apply_constraint=False), -2.2 * a.positions)
    assert ensemble_statistics(engine.observe(0)["prediction"]) == ensemble_statistics(expected)
    molecule = MoleculesObject(a.copy(), "excited")
    molecule.update_metadata(dict(selected_state=1, source="fixture"))
    config = dict(
        dt=0.25,
        maxt=0.001,
        Ncheck=1,
        Escut=0.001,
        Fscut=0.01,
        distcut=0.5,
        min_time=0.0,
        model_mode="excited_state",
        gap_uncertainty=gap,
        acquisition={"selection": {"mode": "cohort_top_k", "cohort_size": 1, "k": 1}},
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
    )
    pool = CohortPool({"cohort_size": 1, "k": 1})
    pool.admit(molecule, 0)
    result = sample_trajectories([molecule], QuadraticStateEnsemble(), config)[0]
    pool.record(result)
    (frame,) = pool.ready()
    assert frame.get_metadata()["selected_state"] == 1 and frame.get_metadata()["source"] == "fixture"
    np.testing.assert_array_equal(frame.atoms.arrays["topology_atom_ids"], [0, 2, 1])
    assert "dE12_stdev" in frame.get_metadata()
    assert frame.get_metadata()["gap_pair"] == gap.get("pair", "adjacent")
    assert ("gap_std_lower_state" in frame.get_metadata()) == ("pairs" in gap)
    for bad, reason in (
        ({"mode": "batch_cycle", "states": [0, 1]}, "state cycling"),
        ({"mode": "fixed", "state": 9}, "absent"),
    ):
        config["state_selection"] = bad
        with pytest.raises(ValueError, match=reason):
            sample_trajectories([MoleculesObject(SPRING_WATER.copy(), "bad")], QuadraticStateEnsemble(), config)


SELECTED_STATE_BIAS = {
    "well": {"well_params": {"r_start": 0.5, "force": 0.1}},
    "udd": {"udd_bias_weight": 0.3},
    "well_and_udd": {"well_params": {"r_start": 0.5, "force": 0.1}, "udd_bias_weight": 0.3},
}


@pytest.mark.science
@pytest.mark.parametrize("options", SELECTED_STATE_BIAS.values(), ids=SELECTED_STATE_BIAS.keys())
def test_ase_selected_state_bias_matches_mlmd_calculator(options):
    pytest.importorskip("torch")
    atoms = SPRING_WATER.copy()
    models = SelectedStateEvaluator(QuadraticStateEnsemble(), 1)
    ASEEngine([atoms], models, 0.25, [0.0], [np.random.RandomState(1)], calculator_options=options)
    reference = MLMD_calculator([StateMember(member, 1) for member in range(2)], **copy.deepcopy(options))
    reference.calculate(atoms, properties=["energy", "forces"])
    np.testing.assert_allclose(atoms.get_forces(apply_constraint=False), reference.results["forces"], atol=1e-10)
    assert atoms.get_potential_energy() == pytest.approx(reference.results["energy"])


def test_ase_selected_state_bias_leaves_observations_unbiased():
    pytest.importorskip("torch")
    atoms = SPRING_WATER.copy()
    models = SelectedStateEvaluator(QuadraticStateEnsemble(), 1)
    options = SELECTED_STATE_BIAS["well_and_udd"]
    engine = ASEEngine([atoms], models, 0.25, [0.0], [np.random.RandomState(1)], calculator_options=options)
    unbiased = models.predict([atoms])
    assert not np.allclose(atoms.get_forces(apply_constraint=False), unbiased["forces"][0].mean(0))
    observed = engine.observe(0)["prediction"]
    np.testing.assert_allclose(observed["forces"][0], unbiased["forces"][0])
    assert ensemble_statistics(observed) == ensemble_statistics(unbiased)


def test_ase_selected_state_bias_changes_the_trajectory():
    pytest.importorskip("torch")
    config = dict(
        dt=0.25,
        maxt=0.01,
        Ncheck=2,
        Escut=1000.0,
        Fscut=1000.0,
        distcut=0.1,
        min_time=0.0,
        model_mode="excited_state",
        state_selection={"mode": "fixed", "state": 1},
        random_seed=1,
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
    )

    def final_positions(**options):
        molecule = MoleculesObject(SPRING_WATER.copy(), "excited")
        result = sample_trajectories([molecule], QuadraticStateEnsemble(), dict(config, **options))[0]
        return result.get_metadata()["positions"]

    plain = final_positions()
    assert not np.allclose(plain, final_positions(MLMD_calculator_options={"udd_bias_weight": 0.3}))


def test_force_screen_on_selected_state_ignores_well_forces():
    pytest.importorskip("torch")
    config = dict(
        dt=0.1,
        maxt=0.001,
        Ncheck=1,
        Escut=1000.0,
        Fscut=1000.0,
        distcut=0.1,
        min_time=0.0,
        model_mode="excited_state",
        state_selection={"mode": "fixed", "state": 1},
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
        max_force_cutoff=1000.0,
        MLMD_calculator_options={"well_params": {"r_start": 0.1, "force": 1000.0, "mass_weighted": False}},
    )
    atoms = SPRING_WATER.copy()
    states = QuadraticStateEnsemble().predict_states([atoms])
    unbiased = float(np.linalg.norm(states["state_forces"][0].mean(0), axis=-1).max())
    result = sample_trajectories([MoleculesObject(atoms, "excited")], QuadraticStateEnsemble(), config)[0]
    assert result.get_metadata()["screen_audit"]["initial"]["diagnostics"]["Fmeanmax"] == pytest.approx(unbiased)
    assert result.get_metadata()["step"] > 0, "large well forces alone must not reject the first frame"


def recorded_screen_audit(molecule, on_disk):
    metadata = molecule.get_metadata()
    if on_disk:
        assert "screen_audit" not in metadata
        records = json.loads(Path(metadata["screen_audit_path"]).read_text())
        return records[molecule.get_moleculeid()]
    assert "screen_audit_path" not in metadata
    return metadata["screen_audit"]


@pytest.mark.parametrize("on_disk", [False, True], ids=["metadata", "json"])
def test_force_screen_ignores_well_forces(tmp_path, on_disk):
    a = Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])
    config = dict(
        dt=0.1,
        maxt=0.001,
        Ncheck=1,
        Escut=100.0,
        Fscut=100.0,
        min_time=0.0,
        distcut=0.1,
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
        max_force_cutoff=16.0,
        MLMD_calculator_options={"well_params": {"r_start": 0.1, "force": 1000.0, "mass_weighted": False}},
    )
    if on_disk:
        config["screen_audit_dir"] = str(tmp_path / "audit")
    out = sample_trajectories(
        [MoleculesObject(a, "well")], [PairSpringCalculator(1.0), PairSpringCalculator(1.0)], config
    )[0]
    audit = recorded_screen_audit(out, on_disk)
    assert audit["initial"]["diagnostics"]["Fmeanmax"] == pytest.approx(0.0)
    assert out.get_metadata()["step"] > 0  # Large well forces alone did not reject at step zero.


@pytest.mark.parametrize("on_disk", [False, True], ids=["metadata", "json"])
def test_earlier_candidate_survives_later_topology_rejection(tmp_path, on_disk):
    pytest.importorskip("rdkit")
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]])
    reference = tmp_path / "water.xyz"
    write(reference, atoms)
    atoms.set_array("topology_atom_ids", np.arange(3))

    class BreakBondEngine(ASEEngine):
        def step(self, indices, n):
            failures = super().step(indices, n)
            if self.steps[0] >= 2:
                self._atoms[0].positions[1] *= 2.0
            return failures

    config = dict(
        dt=0.1,
        maxt=0.001,
        Ncheck=1,
        Escut=0.001,
        Fscut=0.01,
        min_time=0.0,
        distcut=0.7,
        max_force_cutoff=16.0,
        srt_temp=[0.0, 0.0],
        end_temp=[0.0, 0.0],
        amp_temp=[0.0, 0.0],
        per_temp=[1.0, 1.0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
        model_mode="excited_state",
        state_selection={"mode": "fixed", "state": 1},
        topology_check=dict(
            enabled=True,
            reference_conformer_path=str(reference),
            reference_charge=0,
            bond_min_scale=0.85,
            bond_max_scale=1.5,
            connectivity_scale=1.25,
        ),
        acquisition=dict(trajectory_policy="continue", selection=dict(mode="cohort_top_k", cohort_size=1, k=1)),
    )
    if on_disk:
        config["screen_audit_dir"] = str(tmp_path / "audit")
    molecule = MoleculesObject(atoms, "late-rejection")
    pool = CohortPool(dict(cohort_size=1, k=1))
    pool.admit(molecule, 0)
    result = sample_trajectories([molecule], QuadraticStateEnsemble(), config, engine_class=BreakBondEngine)[0]
    assert result.get_metadata()["trajectory_outcome"] == "rejected"
    assert result.get_metadata()["topology_valid"] is False
    pool.record(result)
    (selected,) = pool.ready()
    assert selected.get_metadata()["topology_valid"] is True
    assert selected.get_metadata()["screen_reject_reason"] is None
    assert selected.get_metadata()["step"] == 1
    audit = recorded_screen_audit(result, on_disk)
    assert all(audit[k] is not None for k in ("initial", "last_valid", "rejected"))
    assert audit["rejected"]["diagnostics"]["screen_reject_reason"] == result.get_metadata()["screen_reject_reason"]


# Metadata for progress plots.


class StretchingEngine(ASEEngine):
    """Pulls a chosen trajectory's atoms apart from a chosen step, so the force screen rejects it."""

    stretch_from = {}

    def step(self, indices, n):
        failures = super().step(indices, n)
        for index in indices:
            if self.steps[index] >= self.stretch_from.get(index, np.inf):
                self._atoms[index].positions[1] *= 20.0
        return failures


def screened_config(**settings):
    return dict(BASE, dt=0.5, maxt=0.05, Ncheck=5, Escut=100.0, Fscut=100.0, distcut=0.01, max_force_cutoff=100.0, **settings)


def run_screened(stretch_from, count=1, config=None, engine_class=StretchingEngine, observed=None):
    config = config or screened_config()
    schedule = dict(SCHEDULE, Tamp=0.0, Tsrt=300.0, Tend=300.0)

    class Engine(engine_class):
        pass

    Engine.stretch_from = stretch_from
    engine = Engine([SPRING_WATER.copy() for _ in range(count)], fake_ensemble(), config["dt"], [300.0] * count,
                    [np.random.RandomState(index) for index in range(count)])
    if observed is not None:
        real_observe = engine.observe

        def observe(index):
            observation = real_observe(index)
            observed.append(ensemble_statistics(observation["prediction"])[0])
            return observation

        engine.observe = observe
    molecules = [MoleculesObject(engine.atoms(index), f"mol-0000-{index:010d}") for index in range(count)]
    return run_mlmd_trajectories(molecules, engine, [schedule] * count, config)


def test_rejected_trajectory_keeps_its_last_valid_uncertainty():
    observed = []
    metadata = run_screened({0: 11}, observed=observed)[0].get_metadata()
    assert metadata["trajectory_outcome"] == "rejected"
    # The first observation is the screen before dynamics, and the last is the rejected frame.
    valid = observed[1:-1]
    assert len(valid) >= 2
    assert metadata["Es"] == pytest.approx(valid[-1]["Es"])
    assert metadata["Fs"] == pytest.approx(valid[-1]["Fs"])
    assert metadata["Fsmax"] == pytest.approx(valid[-1]["Fsmax"])
    assert metadata["Es"] != pytest.approx(observed[-1]["Es"]), "the rejected frame is physically suspect"
    assert metadata["Fmeanmax"] > 100.0, "the screen's own values must stay"


def test_trajectory_rejected_on_its_first_check_has_no_uncertainty():
    metadata = run_screened({0: 1})[0].get_metadata()
    assert metadata["trajectory_outcome"] == "rejected"
    assert metadata["Es"] is None and metadata["peak_Es"] is None
    assert metadata["Fmeanmax"] > 100.0


def test_trajectory_rejected_before_dynamics_has_no_uncertainty():
    metadata = run_screened({}, config=screened_config() | {"max_force_cutoff": 1e-9})[0].get_metadata()
    assert metadata["trajectory_outcome"] == "rejected"
    assert metadata["Es"] is None and metadata["peak_Fsmax"] is None


def test_peak_uncertainty_is_the_highest_value_and_not_the_last(monkeypatch):
    values = iter([0.1, 0.9, 0.3, 0.2] + [0.2] * 100)

    def statistics(prediction):
        value = next(values)
        return [dict(Es=value, Fs=value / 2, Fsmax=value * 2, Fsrms=value, energy=0.0, gap_std=value * 3)]

    monkeypatch.setattr(batched_mlmd, "ensemble_statistics", statistics)
    metadata = run_screened({}, config=dict(BASE, Escut=100.0, Fscut=100.0))[0].get_metadata()
    assert metadata["Es"] == pytest.approx(0.2)
    assert metadata["peak_Es"] == pytest.approx(0.9)
    assert metadata["peak_Fs"] == pytest.approx(0.45)
    assert metadata["peak_Fsmax"] == pytest.approx(1.8)
    assert metadata["peak_gap_std"] == pytest.approx(2.7)


def test_peak_uncertainty_ignores_the_rejected_frame():
    observed = []
    metadata = run_screened({0: 11}, observed=observed)[0].get_metadata()
    assert metadata["peak_Es"] == pytest.approx(max(row["Es"] for row in observed[1:-1]))
    assert metadata["peak_Es"] < max(row["Es"] for row in observed)
    assert metadata["peak_gap_std"] is None, "no gap pair, so no gap uncertainty"


def test_trajectories_in_one_task_record_their_own_wall_time():
    class SlowEngine(StretchingEngine):
        def step(self, indices, n):
            time.sleep(0.01)
            return super().step(indices, n)

    early, late = run_screened({0: 6}, count=2, engine_class=SlowEngine)
    assert early.get_metadata()["trajectory_outcome"] == "rejected"
    assert late.get_metadata()["trajectory_outcome"] == "completed"
    early_time, late_time = early.get_metadata()["realtime_simulation"], late.get_metadata()["realtime_simulation"]
    # Records are written one after another at the end, so a small gap wouldn't show per-trajectory timing.
    assert early_time > 0 and late_time - early_time > 0.05


LOADS = []


@pytest.mark.parametrize("key, value", [("compile_networks", "false"), ("compile_networks", None),
                                         ("warn_low_distances", 0), ("warn_low_distances", "true")])
def test_hippynn_options_are_checked_before_loading_a_model(key, value):
    from alframework.ml_interfaces.hippynn import load_hippynn_batched_ensemble
    from alframework.tools.capabilities import validate_task_config

    options = {key: value}
    config = dict(batched_calculator="alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
                  batched_calculator_options=options)
    with pytest.raises(ValueError, match=key):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})
    with pytest.raises(ValueError, match=key):
        load_hippynn_batched_ensemble("missing", device="cpu", **options)


@pytest.mark.parametrize("value", [0, True, 1.5, "2", None])
def test_ntk_batch_size_is_checked_before_loading_the_basis(value):
    from alframework.ml_interfaces.hippynn.ntk_basis import load_hippynn_ground_state_ntk
    from alframework.tools.capabilities import validate_task_config

    options = {"ntk_batch_size": value}
    config = dict(batched_calculator="alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
                  batched_calculator_options=options)
    with pytest.raises(ValueError, match="ntk_batch_size.*positive integer"):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})
    with pytest.raises(ValueError, match="ntk_batch_size.*positive integer"):
        load_hippynn_ground_state_ntk("missing", device="cpu", **options)


@pytest.mark.parametrize("config, message", [
    ({"batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
      "ntk_batch_size": 4}, r"ntk_batch_size=4.*batched_calculator_options\.ntk_batch_size"),
    ({"ase_calculator": "unused", "batched_calculator_options": {"ntk_batch_size": 4}},
     r"batched_calculator_options\.ntk_batch_size=4.*requires batched_calculator"),
], ids=["top-level", "no-batched-loader"])
def test_ntk_batch_size_cannot_be_silently_ignored_at_startup_or_on_workers(config, message):
    from alframework.tools.capabilities import validate_task_config

    with pytest.raises(ValueError, match=message):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})
    with pytest.raises(ValueError, match=message):
        batched_mlmd.worker_ensemble(config, "missing", "cpu")


@pytest.mark.parametrize("loader, options, problem", [
    ("hippynn.load_hippynn_batched_ensemble", {"device": "cpu"}, "device"),
    ("hippynn.interface.load_hippynn_batched_ensemble", {"model_directory": "models"}, "model_directory"),
    ("hippynn.load_hippynn_excited_state_ensemble", {}, "properties_list"),
    ("fine_tuning.uma.load_uma_batched_ensemble", None, "task"),
    ("fine_tuning.uma.load_uma_batched_ensemble", {"task": "omat", "compile_networks": True}, "compile_networks"),
    ("fine_tuning.mace.load_mace_batched_ensemble", {"compile_networks": True}, "compile_networks"),
    ("hippynn.ntk_basis.load_hippynn_ground_state_ntk", {"compile_networks": True}, "compile_networks"),
    ("hippynn.ntk.load_hippynn_excited_state_ntk", {}, "properties_list"),
    ("ntk.mace.load_mace_ntk", {"ntk_batch_size": 2}, r"batched_calculator_options\.ntk_batch_size=2.*Remove"),
    ("ntk.mace.load_mace_ntk", {"warn_low_distances": False}, "warn_low_distances"),
    ("ntk.uma.load_uma_ntk", {"compile_networks": True}, "compile_networks"),
    ("ntk.uma.load_uma_ntk", {"device": "cuda"}, "device"),
])
def test_batched_options_belong_to_the_configured_loader(loader, options, problem):
    from alframework.tools.capabilities import validate_task_config

    config = dict(batched_calculator=f"alframework.ml_interfaces.{loader}")
    if options is not None:
        config["batched_calculator_options"] = options
    with pytest.raises(ValueError, match=f"{loader}.*{problem}"):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})


def test_local_novelty_checks_the_wrapped_loader_without_importing_worker_dependencies():
    from alframework.tools.capabilities import validate_task_config

    task = batched_mlmd.mlmd_trajectories_task
    options = dict(reference_path="reference.xyz",
                   base_loader="alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble")
    config = dict(batched_calculator="alframework.samplers.local_novelty.load_local_novelty_batched",
                  batched_calculator_options=options)
    with pytest.raises(ValueError, match="uma.*task"):
        validate_task_config(task, config, {})
    options["base_loader"] = "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"
    options["base_options"] = {"compile_networks": True, "warn_low_distances": None}
    validate_task_config(task, config, {})
    options["ntk_batch_size"] = 2
    with pytest.raises(ValueError, match=r"batched_calculator_options\.ntk_batch_size=2.*Remove"):
        validate_task_config(task, config, {})
    del options["ntk_batch_size"]
    options["compile_networks"] = True
    with pytest.raises(ValueError, match="base_options"):
        validate_task_config(task, config, {})


@pytest.mark.parametrize("wrapped", [False, True])
def test_batched_options_cannot_repeat_device_for_external_loaders(wrapped):
    from alframework.tools.capabilities import validate_task_config

    loader = "worker_only.custom_loader"
    options = {"device": "cpu"}
    if wrapped:
        options = dict(base_loader=loader, reference_path="reference.xyz", base_options=options)
        loader = "alframework.samplers.local_novelty.load_local_novelty_batched"
    config = dict(batched_calculator=loader, batched_calculator_options=options)
    with pytest.raises(ValueError, match="worker_only.custom_loader.*device"):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})


@pytest.mark.parametrize("loader, options", [
    ("alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble", {}),
    ("alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk", {"force_probes": 2}),
    ("alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk", {"ntk_batch_size": 2}),
    ("alframework.ml_interfaces.ntk.uma.load_uma_ntk", {"energy_score": True}),
    ("alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble", {"task": "omat"}),
    ("worker_only.custom_loader", {"compile_networks": True, "model_directory": "auxiliary"}),
    ("worker_only.custom_loader", {"ntk_batch_size": "auto"}),
])
def test_valid_batched_options_do_not_require_a_model_or_worker_dependencies(loader, options):
    from alframework.tools.capabilities import validate_task_config

    config = dict(batched_calculator=loader, batched_calculator_options=options)
    validate_task_config(batched_mlmd.mlmd_trajectories_task, config, {})


def _counting_loader(model_directory, device="cpu", **options):
    LOADS.append((model_directory, device, options))
    return object()


def test_worker_ensemble_loads_each_model_once_per_worker(monkeypatch):
    """Sampler tasks on one worker reuse the loaded ensemble until the model changes."""
    from alframework.samplers import batched_mlmd

    monkeypatch.setattr(batched_mlmd, "_WORKER_ENSEMBLE", batched_mlmd._LoadedEnsemble())
    LOADS.clear()
    config = {"batched_calculator": "tests.test_batched_mlmd._counting_loader",
              "batched_calculator_options": {"energy_key": "energy"}}
    first = batched_mlmd.worker_ensemble(config, "models/model-0001/", "cpu")
    assert batched_mlmd.worker_ensemble(config, "models/model-0001/", "cpu") is first
    second = batched_mlmd.worker_ensemble(config, "models/model-0002/", "cpu")
    assert second is not first and len(batched_mlmd._WORKER_ENSEMBLE.models) == 1, "only the current model is held"
    batched_mlmd.worker_ensemble(dict(config, batched_calculator_options={"energy_key": "E0"}), "models/model-0002/", "cpu")
    assert [load[0] for load in LOADS] == ["models/model-0001/", "models/model-0002/", "models/model-0002/"]


def test_sampler_tasks_in_two_threads_load_an_ensemble_each():
    """ASE calculators hold their latest results, so a shared one would mix up two trajectories."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    LOADS.clear()
    config = {"batched_calculator": "tests.test_batched_mlmd._counting_loader"}
    both_running = Barrier(2, timeout=30)

    def two_tasks(_):
        both_running.wait()
        return [batched_mlmd.worker_ensemble(config, "models/two-threads/", "cpu") for _ in range(2)]

    with ThreadPoolExecutor(2) as pool:
        (first, first_again), (second, second_again) = pool.map(two_tasks, range(2))
    assert first is first_again and second is second_again and first is not second
    assert len(LOADS) == 2


def test_compact_returned_metadata_leaves_out_only_what_the_file_keeps(tmp_path):
    import pickle
    results, records = {}, {}
    for mode in ("full", "compact"):
        directory = tmp_path / mode
        directory.mkdir()
        molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
        results[mode] = sample_trajectories(molecules, fake_ensemble(), dict(
            GROUP_CONFIG, meta_dir=str(directory), meta_dir_layout="flat", metadata_files="per_task",
            returned_metadata=mode))
        [bundle] = directory.iterdir()
        with open(bundle, "rb") as handle:
            records[mode] = pickle.load(handle)
    assert [set(r) for r in records["compact"]] == [set(r) for r in records["full"]], "the file keeps every field"
    for full, compact, record in zip(results["full"], results["compact"], records["compact"], strict=True):
        full_fields = set(full.get_metadata())
        assert full_fields - set(compact.get_metadata()) == full_fields.intersection(batched_mlmd.COMPACT_DROPPED)
        for key in ("positions", "temps", "chemical_symbols"):
            assert key in record
        assert compact.get_metadata()["step"] == record["step"] == full.get_metadata()["step"]
        assert compact.get_metadata()["trajectory_outcome"] == full.get_metadata()["trajectory_outcome"]
        assert (compact.get_atoms() is None) == (full.get_atoms() is None)


@pytest.mark.parametrize("settings,match", [
    (dict(returned_metadata="slim"), "returned_metadata must be one of"),
    (dict(returned_metadata="compact", metadata_files="none"), "metadata files must keep them"),
    (dict(returned_metadata="compact", meta_dir=None), "metadata files must keep them"),
])
def test_compact_returned_metadata_needs_a_metadata_file(tmp_path, settings, match):
    molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:1]]
    with pytest.raises(ValueError, match=match):
        sample_trajectories(molecules, fake_ensemble(), {**GROUP_CONFIG, "meta_dir": str(tmp_path), **settings})


def test_the_coordinator_checks_returned_metadata_before_any_task_runs(tmp_path):
    from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
    from alframework.tools.sampler_coordinator import SamplerCoordinator

    with pytest.raises(ValueError, match="metadata files must keep them"):
        SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched",
                           {"returned_metadata": "compact", "metadata_files": "none", "meta_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="tasks that declare 'returned_metadata'"):
        SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", {"returned_metadata": "compact", "meta_dir": str(tmp_path)})


def test_returned_momenta_false_drops_only_the_momenta(tmp_path):
    """Without momenta a returned structure keeps the same positions, cell, numbers and metadata."""
    results = {}
    for keep in (True, False):
        molecules = [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in mixed_inputs()[:2]]
        results[keep] = sample_trajectories(molecules, fake_ensemble(), dict(GROUP_CONFIG, returned_momenta=keep))
    assert any(m.get_atoms() is not None for m in results[True]), "at least one structure returns for labeling"
    for kept, dropped in zip(results[True], results[False], strict=True):
        assert (kept.get_atoms() is None) == (dropped.get_atoms() is None)
        if kept.get_atoms() is None:
            continue
        assert kept.get_atoms().has("momenta") and not dropped.get_atoms().has("momenta")
        np.testing.assert_array_equal(kept.get_atoms().get_positions(), dropped.get_atoms().get_positions())
        np.testing.assert_array_equal(kept.get_atoms().numbers, dropped.get_atoms().numbers)
        np.testing.assert_array_equal(kept.get_atoms().cell[:], dropped.get_atoms().cell[:])
        assert set(kept.get_metadata()) == set(dropped.get_metadata())


def test_returned_momenta_is_checked_before_any_task_runs(tmp_path):
    from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
    from alframework.tools.sampler_coordinator import SamplerCoordinator

    with pytest.raises(ValueError, match="returned_momenta must be true or false"):
        SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", {"returned_momenta": "no"})
    with pytest.raises(ValueError, match="tasks that declare 'returned_momenta'"):
        SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", {"returned_momenta": False})



@pytest.mark.science
@pytest.mark.parametrize('frozen', [False, True])
def test_the_ase_engine_keeps_fixed_atoms_or_holds_the_center_of_mass(frozen):
    from ase.constraints import FixAtoms
    atoms = SPRING_WATER.copy()
    fixed_position = atoms.positions[0].copy()
    if frozen:
        atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.set_momenta(np.random.default_rng(2).normal(size=(len(atoms), 3)))
    engine = ASEEngine([atoms], fake_ensemble(), 0.5, [300.0], [np.random.RandomState(3)])
    assert not engine.step([0], 20)
    if frozen:
        np.testing.assert_array_equal(engine.atoms(0).positions[0], fixed_position)
        np.testing.assert_array_equal(engine.atoms(0).get_momenta()[0], np.zeros(3))
    else:
        np.testing.assert_allclose(engine.atoms(0).get_momenta().sum(axis=0), 0.0, atol=1e-9)
    engine.finish(0)
    assert [type(c) for c in engine.atoms(0).constraints] == ([FixAtoms] if frozen else [])


def test_the_scalar_sampler_returns_the_original_constraints():
    from ase.constraints import FixCom
    from ase.constraints import FixAtoms
    config, schedule = CASES["trigger_at_start"]  # a case that returns its structure for labeling
    start = SPRING_WATER.copy()
    start.set_constraint(FixAtoms(indices=[0]))
    atoms = run_legacy(start, config, schedule, seed=5).get_atoms()
    assert atoms is not None
    assert [type(c) for c in atoms.constraints] == [FixAtoms], "only the structure's own constraint comes back"


def anchored_water():
    from ase.constraints import FixAtoms

    atoms = SPRING_WATER.copy()
    atoms.set_constraint(FixAtoms(indices=[0]))
    return MoleculesObject(atoms, "anchored")


def test_the_batched_sampler_refuses_a_changing_cell_with_fixed_atoms():
    config = dict(GROUP_CONFIG, end_dens=[0.004, 0.004])
    with pytest.raises(ValueError, match="Set end_dens to null"):
        sample_trajectories([anchored_water()], fake_ensemble(), config)


def test_the_batched_sampler_refuses_to_center_fixed_atoms():
    with pytest.raises(ValueError, match="translate_to_center=false"):
        sample_trajectories([anchored_water()], fake_ensemble(), dict(GROUP_CONFIG, translate_to_center=True))


class FixedStateSprings(list):
    """Spring ensemble with the ``charge`` and ``spin`` attributes of a fixed-state UMA ``omol`` evaluator."""

    charge, spin = 0, 1


def water_in_state(name, **state):
    molecule = MoleculesObject(SPRING_WATER.copy(), name)
    molecule.update_metadata(state)
    return molecule


@pytest.mark.parametrize("state", [{"charge": -1}, {"mult": 3}, {"charge": 1, "mult": 2}])
def test_the_batched_sampler_refuses_seeds_in_another_state_than_its_fixed_state_evaluator(state):
    seeds = [water_in_state("neutral", charge=0, mult=1), water_in_state("other", **state)]
    with pytest.raises(ValueError, match="other records .* batched_calculator_options"):
        sample_trajectories(seeds, FixedStateSprings(fake_ensemble()), GROUP_CONFIG)


def test_the_batched_sampler_samples_seeds_in_its_fixed_state_evaluators_state_or_without_one():
    seeds = [water_in_state("neutral", charge=0, mult=1), water_in_state("unrecorded")]
    returned = sample_trajectories(seeds, FixedStateSprings(fake_ensemble()), GROUP_CONFIG)
    assert [molecule.get_moleculeid() for molecule in returned] == ["neutral", "unrecorded"]
    assert all(molecule.get_metadata()["step"] > 0 for molecule in returned), "both seeds ran dynamics"


def test_an_engine_of_your_own_is_named_by_its_import_path():
    from alframework.tools.sampler_coordinator import driver_settings
    from tests.helpers.engines import CountingASEEngine

    CountingASEEngine.constructed.clear()
    path = "tests.helpers.engines.CountingASEEngine"
    config = dict(GROUP_CONFIG, driver={"engine": path})
    assert driver_settings(config)["engine"] == path
    inputs = mixed_inputs()[:3]
    copies = lambda: [MoleculesObject(m.get_atoms().copy(), m.get_moleculeid()) for m in inputs]
    plugin = sample_trajectories(copies(), fake_ensemble(), config)
    built_in = sample_trajectories(copies(), fake_ensemble(), dict(GROUP_CONFIG))
    assert CountingASEEngine.constructed == [3]
    assert [m.get_metadata()["trajectory_outcome"] for m in plugin] == \
        [m.get_metadata()["trajectory_outcome"] for m in built_in]


@pytest.mark.parametrize("engine, message", [
    ("no_such_package.Engine", "could not be imported"),
    ("tests.helpers.engines.require_engine", "not an engine class"),
    ("verlet", "or the import path of an engine class"),
])
def test_an_engine_that_cannot_be_used_is_refused_at_startup(engine, message):
    from alframework.tools.sampler_coordinator import driver_settings
    with pytest.raises(ValueError, match=message):
        driver_settings({"driver": {"engine": engine}})


def test_a_batched_calculator_needs_an_engine_that_accepts_one():
    from alframework.tools.sampler_coordinator import driver_settings
    with pytest.raises(ValueError, match="batched_calculator needs an engine that evaluates batches"):
        driver_settings({"driver": {"engine": "tests.helpers.engines.CountingASEEngine"}, "batched_calculator": "x.y"})


def test_the_batched_sampler_refuses_a_density_schedule_for_a_cluster():
    with pytest.raises(ValueError, match="Set end_dens to null for clusters"):
        sample_trajectories([MoleculesObject(SPRING_WATER.copy(), "cluster")], fake_ensemble(),
                            dict(GROUP_CONFIG, end_dens=[0.004, 0.004]))


def test_a_trajectory_that_never_triggers_ends_on_its_last_checked_frame():
    """The returned positions and the recorded step, time and uncertainty all describe one frame: the final one,
    at maxt, which is checked too. Previously Ncheck more steps ran after the last check."""
    config = dict(GROUP_CONFIG, dt=0.5, maxt=0.05, Ncheck=30, Escut=100.0, Fscut=100.0)
    [result] = sample_trajectories(mixed_inputs()[:1], fake_ensemble(), config)
    meta = result.get_metadata()
    assert meta["trajectory_outcome"] == "completed"
    assert meta["step"] == 100 and meta["simulationtime"] == pytest.approx(0.05)


@pytest.mark.parametrize("dt, maxt, Ncheck, final_step, checks", [
    (0.5, 0.05, 30, 100, 5), (0.5, 0.0455, 30, 91, 4), (0.1, 0.3, 1, 3000, 3000), (2.0, 0.001, 5, 1, 1)])
def test_md_steps_end_every_trajectory_on_a_checked_final_step(dt, maxt, Ncheck, final_step, checks):
    from alframework.tools.annealing import check_step, md_steps

    assert md_steps(dt, maxt, Ncheck) == (final_step, checks)
    assert check_step(checks - 1, Ncheck, final_step) == final_step


@pytest.mark.parametrize("settings, message", [({"maxt": 0}, "maxt must be a finite positive number in ps"),
                                               ({"dt": -0.5}, "dt must be a finite positive number in fs"),
                                               ({"Ncheck": 0}, "Ncheck must be a positive integer"),
                                               ({"Ncheck": 2.5}, "Ncheck must be a positive integer")])
def test_md_settings_no_trajectory_could_run_with_are_refused(settings, message):
    from alframework.tools.annealing import md_steps

    with pytest.raises(ValueError, match=message):
        md_steps(**{"dt": 0.5, "maxt": 0.05, "Ncheck": 5, **settings})
