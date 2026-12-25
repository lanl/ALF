"""Sampling through the real ALF coordinator, with local stand-ins for its tasks.

Covers the full active learning loop, whether a round of it lowers the model's error, batching, cohorts, and
finite bootstrap. TorchSim and ALCHEMI cases skip if not installed.
"""

import json
import os

import numpy as np
import pytest
from ase import Atoms
from parsl import python_app

from alframework.samplers import batched_mlmd
from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
from alframework.tools.parsl_tasks import ParslTaskQueue
from alframework.tools.config import coordinator_poll_interval
from alframework.tools.molecules import MoleculesObject
from alframework.tools.sampler_coordinator import SamplerCoordinator, driver_settings
from tests.helpers import fitted_potential
from tests.helpers.driver import MODEL_PATTERN, fixed_label, loaded_parsl, run_alf_driver, stored_ids
from tests.helpers.engines import require_engine
from tests.helpers.molecules import SPRING_WATER

SAMPLER = dict(
    dt=0.5,
    maxt=0.05,
    Escut=0.012,
    Fscut=100.0,
    Ncheck=5,
    distcut=0.5,
    random_seed=3,
    srt_temp=[2500.0, 3500.0],
    end_temp=[2500.0, 3500.0],
    amp_temp=[0.0, 200.0],
    per_temp=[0.01, 0.05],
    amp_dens=None,
    per_dens=None,
    end_dens=None,
    device="cpu",
    ase_calculator="tests.helpers.fakes.load_spring_ensemble",
)
TORCHSIM = {"strategy": "batched", "engine": "torchsim"}
ALCHEMI = {"strategy": "batched", "engine": "alchemi"}
PARALLEL_SAMPLERS = 4


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "driver,policy",
    [
        ({"strategy": "single"}, None),
        ({"strategy": "batched"}, None),
        ({"strategy": "batched"}, "stop"),
        ({"strategy": "batched"}, "continue"),
        (TORCHSIM, None),
        (TORCHSIM, "continue"),
        (ALCHEMI, None),
        (ALCHEMI, "stop"),
        (ALCHEMI, "continue"),
        ({"strategy": "single", "engine": "alchemi"}, None),
    ],
    ids=[
        "single",
        "batched",
        "cohort-stop",
        "cohort-continue",
        "torchsim",
        "torchsim-cohort-continue",
        "alchemi",
        "alchemi-cohort-stop",
        "alchemi-cohort-continue",
        "alchemi-single",
    ],
)
def test_active_learning_loop_completes_a_full_cycle(tmp_path, monkeypatch, driver, policy):
    require_engine(driver.get("engine"))
    training_calls, sampler_widths, labeled, engines = [], [], [], []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(SPRING_WATER.copy(), moleculeid)

    original_sample = batched_mlmd.sample_trajectories

    def recording_sample(molecule_objects, models, sampler_config, engine_class=None, device=None):
        sampler_widths.append(len(molecule_objects))
        engines.append(batched_mlmd.driver_settings(sampler_config)["engine"])
        return original_sample(molecule_objects, models, sampler_config, engine_class, device)

    monkeypatch.setattr(batched_mlmd, "sample_trajectories", recording_sample)

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        labeled.append((molecule_object.get_moleculeid(), molecule_object.get_metadata().get("cohort_id")))
        return fixed_label(molecule_object)

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        training_calls.append((current_training_id, stored_ids(tmp_path / "h5")))
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    sampler_config = dict(SAMPLER, driver=driver)
    if driver.get("engine") in {"torchsim", "alchemi"}:
        sampler_config["device"] = os.environ.get("ALF_TEST_ENGINE_DEVICE", "cpu")
    if policy is not None:
        # Cohorts of 6 with capacity 4: admission must continue while members run.
        sampler_config["acquisition"] = {
            "trajectory_policy": policy,
            "selection": {"mode": "cohort_top_k", "cohort_size": 6, "k": 2},
        }
    if policy == "continue" and driver.get("engine") == "alchemi":
        sampler_config["acquisition"].update(strategy="summed", weights={"energy": 1.0, "force_rms": 1.0})
    if driver["strategy"] == "batched":
        sampler_config["batching"] = {"batch_size": 3, "max_wait_seconds": 0.05}

    run = run_alf_driver(
        tmp_path,
        monkeypatch,
        builder=builder,
        sampler=batched_mlmd.mlmd_trajectories_task,
        qm=qm,
        ml=ml,
        sampler_config=sampler_config,
        bootstrap_set=2,
        parallel_samplers=PARALLEL_SAMPLERS,
        target_queued_QM=4,
        save_h5_threshold=3,
        maximum_completed_QM=8,
        gpus_per_node=0,
        poll_interval=0.25,
    )

    assert run.sleeps and max(run.sleeps) <= 0.25
    assert run.status["lifetime_failed_sampler_tasks"] == 0 and run.status["lifetime_failed_QM_tasks"] == 0
    assert training_calls[0][0] == 0 and training_calls[1][0] == 1
    sampled_ids = [value for value in training_calls[1][1] if value.startswith("mol-0000-")]
    assert sampled_ids, "sampled frames must reach the second HDF5 shard"
    if policy is not None:
        # Only cohort selections are labeled: k per cohort, named <trajectory>-s<step>.
        active = [(name, cohort) for name, cohort in labeled if name.startswith("mol-0000-")]
        assert active and all("-s" in name and cohort for name, cohort in active)
        assert len(active) == len(set(active))
        per_cohort = {}
        for name, cohort in active:
            per_cohort.setdefault(cohort, []).append(name)
        assert all(len(frames) <= 2 for frames in per_cohort.values()), per_cohort
        assert any(len(frames) == 2 for frames in per_cohort.values()), per_cohort
    assert set(engines) == {driver.get("engine", "ase")}
    assert max(run.sampler_queue_sizes) <= PARALLEL_SAMPLERS
    if driver["strategy"] == "single":
        assert set(sampler_widths) == {1}
    else:
        assert max(sampler_widths) > 1 and max(sampler_widths) <= 3


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.science
def test_a_round_of_active_learning_lowers_the_force_error_on_the_frames_it_selected(tmp_path, monkeypatch):
    """The labeler answers in a unit of its own, so the models learn only if its multiplier is applied once, and
    atoms, forces and frames stay matched from the sampler to the trainer."""
    unit = 27.0
    labeled = {}

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        atoms = SPRING_WATER.copy()
        atoms.positions += np.random.default_rng(int(moleculeid.split("-")[-1])).normal(0.0, 0.01, (3, 3))
        return MoleculesObject(atoms, moleculeid)

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        energy, forces = fitted_potential.reference_label(molecule_object.get_atoms())
        labeled[molecule_object.get_moleculeid()] = molecule_object.get_atoms().copy()
        molecule_object.store_results({"energy": energy / unit, "forces": forces / unit})
        molecule_object.set_converged_flag(True)
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        fitted_potential.train(tmp_path / "h5", tmp_path / MODEL_PATTERN.format(current_training_id),
                               seed=current_training_id)
        return [True] * 4, current_training_id

    run = run_alf_driver(
        tmp_path,
        monkeypatch,
        builder=builder,
        sampler=batched_mlmd.mlmd_trajectories_task,
        qm=qm,
        ml=ml,
        sampler_config=dict(SAMPLER, maxt=0.2, Escut=0.02, Fscut=0.1, distcut=0.4, srt_temp=[3000.0, 3000.0],
                            end_temp=[3000.0, 3000.0], amp_temp=[0.0, 0.0], per_temp=[1.0, 1.0],
                            ase_calculator="tests.helpers.fitted_potential.load", driver={"strategy": "batched"},
                            batching={"batch_size": 3, "max_wait_seconds": 0.05}),
        properties_list={"energy": ["energy", "system", unit], "forces": ["forces", "atomic", unit]},
        bootstrap_set=8,
        parallel_samplers=PARALLEL_SAMPLERS,
        target_queued_QM=8,
        save_h5_threshold=8,
        gpus_per_node=0,
        poll_interval=0.1,
    )

    assert run.status["lifetime_failed_sampler_tasks"] == 0 and run.status["lifetime_failed_QM_tasks"] == 0
    selected = [name for name in stored_ids(tmp_path / "h5" / "data-0001.h5") if name.startswith("mol-0000-")]
    assert len(selected) >= 4, "the sampler must select the frames of the second training"
    before, after = (fitted_potential.load(tmp_path / MODEL_PATTERN.format(training)) for training in (0, 1))

    def median_errors(models):
        """The ensemble's median error over the selected frames: energy in eV, and mean force component in eV/Å."""
        errors = []
        for name in selected:
            atoms = labeled[name]
            energy, forces = fitted_potential.reference_label(atoms)
            predicted_energy = np.mean([model.get_potential_energy(atoms) for model in models])
            predicted_forces = np.mean([model.get_forces(atoms) for model in models], axis=0)
            errors.append((abs(predicted_energy - energy), np.abs(predicted_forces - forces).mean()))
        return np.median(errors, axis=0)

    # Fixed bounds: corrupted labels also make the first model far worse, so a ratio could still look good. A first
    # model that is already right means that the sampler didn't select the frames by its uncertainty.
    energy_error, force_error = median_errors(after)
    assert median_errors(before)[1] > 0.1
    assert force_error < 0.01
    assert energy_error < 0.01


# The full set of bad values is tested on finite_float() itself.
@pytest.mark.parametrize('interval', [0, None])
def test_invalid_coordinator_poll_interval(interval):
    with pytest.raises(ValueError, match='poll_interval'):
        coordinator_poll_interval({'poll_interval': interval})


def test_default_coordinator_poll_interval():
    assert coordinator_poll_interval({}) == 60


def test_driver_settings_are_validated():
    assert driver_settings({})["strategy"] == "single"
    with pytest.raises(ValueError, match="requires a sampler 'batching'"):
        driver_settings({"driver": {"strategy": "batched"}})
    # A batching block means batched sampling; only an explicit "single" contradicts it.
    assert driver_settings({"batching": {"batch_size": 2}})["strategy"] == "batched"
    with pytest.raises(ValueError, match="requires driver.strategy 'batched'"):
        driver_settings({"driver": {"strategy": "single"}, "batching": {"batch_size": 2}})
    assert driver_settings({"driver": {"engine": "torchsim"}})["engine"] == "torchsim"
    assert driver_settings({"driver": {"engine": "alchemi"}})["engine"] == "alchemi"
    assert driver_settings({"driver": {"engine": "alchemi"}, "batched_calculator": "x.y"})["engine"] == "alchemi"
    with pytest.raises(ValueError, match="batched_calculator needs an engine that evaluates batches"):
        driver_settings({"batched_calculator": "x.y"})
    lammps = {"driver": {"engine": "lammps"}}
    assert driver_settings(lammps)["engine"] == "lammps"
    assert driver_settings(dict(lammps, batched_calculator="x.y"))["engine"] == "lammps"  # Observations may batch.
    with pytest.raises(ValueError, match="driver.strategy must be 'single'"):
        driver_settings(dict(lammps, batching={"batch_size": 2}))
    # Wells and UDD work as in the other engines; unknown options are refused as they are.
    driver_settings(dict(lammps, MLMD_calculator_options={"well_params": None, "udd_bias_weight": 0.1}))
    with pytest.raises(ValueError, match="Unknown MLMD_calculator_options for the LAMMPS engine"):
        driver_settings(dict(lammps, MLMD_calculator_options={"udd_weight": 0.1}))
    with pytest.raises(ValueError, match="Unknown driver"):
        driver_settings({"driver": {"stratgy": "single"}})



@pytest.mark.parametrize("lammps, message", [
    ({"comands": []}, "Unknown lammps settings"),
    ({"atom_properties": {"charges": "charges"}}, "targets are 'q', 'd_<name>' or 'd2_<name>'"),
    ({"atom_properties": {"d2_scores": {"output": "scores", "columns": True}}}, "positive integer columns"),
    ({"atom_properties": {"d2_scores": "scores"}}, "positive integer columns"),
    ({"atom_properties": {"d_scores": "scores", "d2_scores": {"output": "scores", "columns": 4}}}, "repeats"),
    ({"atom_properties": {"q": {"output": "charges", "columns": 1}}}, "scalar per atom"),
    ({"atom_properties": {"d_e": "atom_energies"}}, "compute pe/atom"),
    ({"atom_properties": {"q": {"output": "charges", "reduce": "max"}}}, "reduce must be"),
])
def test_lammps_refuses_unknown_settings(lammps, message):
    with pytest.raises(ValueError, match=message):
        driver_settings({"driver": {"engine": "lammps"}, "lammps": lammps})
    with pytest.raises(ValueError, match="need driver.engine 'lammps'"):
        driver_settings({"lammps": {"commands": []}})

def test_legacy_sampler_rejects_batching_settings():
    coordinator = SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", {"dt": 0.5})
    assert type(coordinator.queue) is ParslTaskQueue and not coordinator.batched
    for key in ("driver", "batching"):
        with pytest.raises(ValueError, match="molecule_objects"):
            SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", {key: {}})


@pytest.mark.parametrize("screen", [
    {"topology_check": {"enabled": True}},
    {"anomaly_check": {"enabled": True}},
    {"max_force_cutoff": 10.0},
], ids=["topology", "anomaly", "force"])
def test_legacy_sampler_refuses_screens_it_would_skip(screen):
    with pytest.raises(ValueError, match=f"{next(iter(screen))} run only in .*mlmd_trajectories_task"):
        SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", dict(SAMPLER, **screen))


TOPOLOGY = {"enabled": True, "reference_conformer_path": "seeds/reference.xyz", "bond_min_scale": 0.85,
            "bond_max_scale": 1.5, "connectivity_scale": 1.25}


@pytest.mark.parametrize("sampler_task", [simple_mlmd_sampling_task, batched_mlmd.mlmd_trajectories_task],
                         ids=["single-structure", "multi-trajectory"])
@pytest.mark.parametrize("screen, message", [
    ({"topology_check": {**TOPOLOGY, "enable": True}}, "Unknown topology_check options: enable. The options are"),
    ({"topology_check": {**TOPOLOGY, "enabled": "false"}}, "topology_check.enabled must be true or false; received 'f"),
    ({"topology_check": {**TOPOLOGY, "enabled": 1}}, "topology_check.enabled must be true or false; received 1"),
    ({"anomaly_check": {"enable": True}}, "Unknown anomaly_check settings: enable"),
    ({"anomaly_check": {"enabled": "false"}}, "Boolean enabled"),
], ids=["topology-misspelled", "topology-string", "topology-number", "anomaly-misspelled", "anomaly-string"])
def test_a_mistake_in_enabling_a_screen_stops_the_run_at_startup(sampler_task, screen, message):
    """A misspelled ``enabled`` left the bond check off without a word, and ``"false"`` turned it on."""
    from alframework.tools.capabilities import validate_task_config

    config = dict(SAMPLER, **screen)
    with pytest.raises(ValueError, match=message):
        validate_task_config(sampler_task, config, {})
        SamplerCoordinator(sampler_task, "sampler", config)


@pytest.mark.parametrize("change, message", [
    ({"bond_min_scale": 1.2}, "bond_min_scale <= 1"),
    ({"connectivity_scale": ...}, "connectivity_scale is required"),
    ({"reference_conformer_path": ...}, "reference_conformer_path is required"),
], ids=["window", "scale", "reference"])
def test_an_enabled_topology_check_is_complete_before_the_run_starts(change, message):
    """Neither RDKit nor the reference file is needed: both can exist only where the samplers run."""
    from alframework.tools.capabilities import validate_task_config

    def check(topology):
        validate_task_config(batched_mlmd.mlmd_trajectories_task, dict(SAMPLER, topology_check=topology), {})

    check(TOPOLOGY)
    check({**{key: TOPOLOGY[key] for key in TOPOLOGY if key != "reference_conformer_path"},
           "references": {"water": "seeds/water.xyz"}})
    with pytest.raises(ValueError, match=message):
        check({key: value for key, value in {**TOPOLOGY, **change}.items() if value is not ...})


def test_legacy_sampler_accepts_disabled_screens():
    config = dict(SAMPLER, topology_check={"enabled": False}, anomaly_check={"enabled": False})
    assert not SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", config).batched


@pytest.mark.parametrize(
    "policy,capacity,rejected",
    [("full_only", 3, True), ("full_only", 4, False), ("timeout", 3, False)],
    ids=["cannot_fill", "can_fill", "timeout_releases_partial_batches"],
)
def test_sampler_full_only_batch_must_be_able_to_fill(policy, capacity, rejected):
    config = dict(
        SAMPLER,
        driver={"strategy": "batched"},
        batching={"batch_size": 4, "partial_policy": policy, "max_wait_seconds": 1.0},
    )
    master = {"parallel_samplers": capacity}
    if rejected:
        with pytest.raises(ValueError, match="parallel_samplers"):
            SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", config, master)
    else:
        SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", config, master)


def test_reload_keeps_sampler_settings_fixed_at_startup(capsys):
    config = dict(SAMPLER, driver={"strategy": "batched"}, batching={"batch_size": 4, "max_wait_seconds": 1.0},
                  velocity_initialization="maxwell_boltzmann_if_missing", initial_velocity_temperature_K=600.)
    coordinator = SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", config)
    reloaded = dict(config, batching={"batch_size": 8, "max_wait_seconds": 1.0}, acquisition={"strategy": "summed"},
                    Escut=1.0, initial_velocity_temperature_K=800.)

    restored = coordinator.keep_startup_settings(reloaded)
    assert restored["batching"] == config["batching"]
    assert "acquisition" not in restored
    assert restored["initial_velocity_temperature_K"] == 600.
    assert restored["Escut"] == 1.0, "outside cohort mode, cutoffs can still be tuned during a run"
    output = capsys.readouterr().out
    assert "'batching'" in output and "'acquisition'" in output

    coordinator.keep_startup_settings(reloaded)
    assert capsys.readouterr().out == "", "each changed setting warns once"


def test_reload_keeps_cutoffs_fixed_during_cohort_selection():
    config = dict(SAMPLER, acquisition={"selection": {"mode": "cohort_top_k", "cohort_size": 2, "k": 1}})
    coordinator = SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", config)
    assert coordinator.keep_startup_settings(dict(config, Escut=1.0))["Escut"] == SAMPLER["Escut"]


def test_reload_leaves_legacy_sampler_settings_alone():
    coordinator = SamplerCoordinator(simple_mlmd_sampling_task, "mlmd", dict(SAMPLER))
    reloaded = dict(SAMPLER, acquisition={"strategy": "summed"})
    assert coordinator.keep_startup_settings(reloaded) == reloaded


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_loop_applies_fixed_settings_on_reload(tmp_path, monkeypatch):
    fixed = {"batch_size": 2, "max_wait_seconds": 0.05}
    start = dict(driver={"strategy": "batched"}, batching=fixed, Escut=1.0, Fscut=1.0)
    seen = []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(SPRING_WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_objects, sampler_config):
        seen.append(sampler_config)
        return molecule_objects

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        return fixed_label(molecule_object)

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        # Edit the sampler file mid-run, as a user might.
        changed = dict(start, batching={"batch_size": 9, "max_wait_seconds": 0.05}, Escut=2.0)
        (tmp_path / "sampler.json").write_text(json.dumps(changed))
        return [True] * 4, current_training_id

    run_alf_driver(
        tmp_path,
        monkeypatch,
        builder=builder,
        sampler=sampler,
        qm=qm,
        ml=ml,
        sampler_config=start,
        bootstrap_set=2,
        parallel_samplers=4,
        target_queued_QM=4,
        save_h5_threshold=3,
        maximum_completed_QM=8,
    )

    assert seen and all(config["batching"] == fixed for config in seen)
    assert any(config["Escut"] == 2.0 for config in seen), "the reload must reach the sampler"
    cutoffs = {"Escut": 0.5, "Fscut": 0.3}
    single = SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", cutoffs)
    assert single.batched and single.settings["batch_size"] == 1 and single.poll_delay(60) == 60
    batched = SamplerCoordinator(
        batched_mlmd.mlmd_trajectories_task,
        "batched",
        {**cutoffs, "driver": {"strategy": "batched"}, "batching": {"batch_size": 4}},
    )
    batched.submit(MoleculesObject(SPRING_WATER.copy(), "a"), [{"current_model_id": 0}])
    assert batched.queue.get_number() == 1 and batched.poll_delay(60) == pytest.approx(5.0, abs=0.1)


@pytest.mark.integration
def test_cohort_stays_on_the_model_it_started_with(tmp_path):
    @python_app(executors=["pinning"])
    def sampler(molecule_objects, sampler_config, current_model_id):
        for m in molecule_objects:
            m.update_metadata(
                dict(executed_model_id=current_model_id, trajectory_outcome="completed", acquisition_candidates=[])
            )
        return molecule_objects

    config = dict(
        driver=dict(engine="ase", strategy="batched"),
        batching=dict(batch_size=2, partial_policy="timeout", max_wait_seconds=0),
        acquisition=dict(selection=dict(mode="cohort_top_k", cohort_size=3, k=1)),
        Escut=20,
        Fscut=0.3,
    )
    with loaded_parsl(tmp_path / "parsl", "pinning") as dfk:
        coordinator = SamplerCoordinator(sampler, "test.sampler", config)
        for name, model in [("a", 0), ("b", 0), ("c", 1), ("d", 1)]:
            coordinator.submit(MoleculesObject(Atoms("H"), name), [dict(sampler_config=config, current_model_id=model)])
        coordinator.submit_ready([dict(sampler_config=config, current_model_id=1)])
        # Wait through actual Parsl results, then use the normal harvest path.
        for task in list(dfk.tasks.values()):
            task["app_fu"].result()
        results, failed = coordinator.queue.get_task_results()
        assert failed == 0
        assert {m.get_moleculeid(): m.get_metadata()["executed_model_id"] for m in results} == dict(a=0, b=0, c=0, d=1)
        assert coordinator.harvest(results) == []
        assert coordinator.pool.finished[0]["model_id"] == 0
        assert coordinator.status()["open"][0]["model_id"] == 1


@pytest.mark.integration
def test_state_assignment_ignores_batch_size(tmp_path):
    @python_app(executors=["state_admission"])
    def capture(molecule_objects, current_model_id):
        assert len({m.get_metadata()["selected_state"] for m in molecule_objects}) == 1
        assert all(m.get_metadata()["sampling_model_id"] == current_model_id for m in molecule_objects)
        return molecule_objects

    with loaded_parsl(tmp_path / "parsl", "state_admission"):
        snapshots = []
        for width in (1, 2, 4):
            config = dict(
                Escut=1.0,
                Fscut=1.0,
                model_mode="excited_state",
                state_selection={"mode": "batch_cycle", "states": [0, 1]},
                driver={"strategy": "single" if width == 1 else "batched"},
            )
            if width > 1:
                config["batching"] = {"batch_size": width, "partial_policy": "timeout", "max_wait_seconds": 60}
            coordinator = SamplerCoordinator(capture, "test.capture", config)
            for index in range(8):
                molecule = MoleculesObject(SPRING_WATER.copy(), f"state-{index}")
                if index == 2:
                    molecule.update_metadata({"selected_state": 1})
                coordinator.submit(molecule, [{"current_model_id": 7}])
            coordinator.submit_ready([{"current_model_id": 7}], flush=True)
            results = [m for future in reversed(coordinator.queue.task_list) for m in future.result()]
            snapshots.append(
                sorted(
                    (
                        m.get_moleculeid(),
                        m.get_metadata()["selected_state"],
                        m.get_metadata()["sampling_admission_ordinal"],
                    )
                    for m in results
                )
            )
        assert snapshots[0] == snapshots[1] == snapshots[2]
        assert [state for _, state, _ in snapshots[0]] == [0, 1, 1, 1, 0, 1, 0, 1]


@pytest.mark.integration
def test_state_cycling_in_blocks_fills_one_state_per_batch(tmp_path):
    @python_app(executors=["state_blocks"])
    def capture(molecule_objects, current_model_id):
        return molecule_objects

    config = dict(Escut=1.0, Fscut=1.0, model_mode="excited_state",
                  state_selection={"mode": "batch_cycle", "states": [0, 1, 2, 3], "block_size": 4},
                  driver={"strategy": "batched"},
                  batching={"batch_size": 4, "partial_policy": "timeout", "max_wait_seconds": 60})

    def batch_states(coordinator, start, count):
        for index in range(start, start + count):
            coordinator.submit(MoleculesObject(SPRING_WATER.copy(), f"block-{index}"), [{"current_model_id": 0}])
        coordinator.submit_ready([{"current_model_id": 0}])  # No flush: only full batches leave.
        return [[m.get_metadata()["selected_state"] for m in future.result()] for future in coordinator.queue.task_list]

    with loaded_parsl(tmp_path / "parsl", "state_blocks"):
        coordinator = SamplerCoordinator(capture, "test.capture", config)
        assert batch_states(coordinator, 0, 16) == [[0] * 4, [1] * 4, [2] * 4, [3] * 4]
        # A refill of one block, as after one batch finishes, is one more full batch.
        assert batch_states(coordinator, 16, 4)[-1] == [0] * 4
        assert coordinator.queue.get_waiting_number() == 0


@pytest.mark.parametrize("policy", [
    {"mode": "batch_cycle", "states": [0, 1], "block_size": 0},
    {"mode": "batch_cycle", "states": [0, 1], "block_size": -1},
    {"mode": "batch_cycle", "states": [0, 1], "block_size": True},
    {"mode": "batch_cycle", "states": [0, 1], "block_size": 1.5},
    {"mode": "fixed", "state": 1, "block_size": 4},
    {"mode": "batch_cycle", "states": [0, 1], "blocks": 4},
], ids=["zero", "negative", "bool", "float", "fixed_mode", "unknown_key"])
def test_state_block_size_needs_batch_cycle_and_a_positive_integer(policy):
    from alframework.tools.sampler_coordinator import state_settings

    with pytest.raises(ValueError, match="block_size|Unknown state_selection"):
        state_settings(dict(model_mode="excited_state", state_selection=policy))


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("failure", [None, "builder", "qm"], ids=["all_succeed", "builder_fails", "qm_fails"])
def test_finite_bootstrap_stops_when_structures_run_out(tmp_path, monkeypatch, failure):
    requested, training, sampled = [], [], []

    @python_app(executors=["finite_executor"])
    def builder(moleculeid=None, moleculeids=None):
        ids = moleculeids if moleculeids is not None else [moleculeid]
        requested.extend(ids)
        if failure == "builder":
            raise RuntimeError("deliberate builder failure")
        return [MoleculesObject(SPRING_WATER.copy(), name) for name in ids]

    @python_app(executors=["finite_executor"])
    def label(molecule_objects):
        if failure == "qm":
            raise RuntimeError("deliberate label failure")
        for m in molecule_objects:
            m.store_results(dict(energy=-1.0, forces=np.zeros((3, 3))))
            m.set_converged_flag(True)
        return molecule_objects

    @python_app(executors=["finite_executor"])
    def train(current_training_id):
        training.extend(stored_ids(tmp_path / "h5"))
        return [True] * 4, current_training_id

    @python_app(executors=["finite_executor"])
    def sampler(molecule_object):
        sampled.append(molecule_object.get_moleculeid())
        return molecule_object

    settings = dict(
        builder=builder,
        sampler=sampler,
        qm=label,
        ml=train,
        executors=("finite_executor",),
        qm_config={
            "batching": {"mode": "native", "batch_size": 4, "partial_policy": "timeout", "max_wait_seconds": 0.001}
        },
        # Run until a list returned by the builder has also reached the sampler.
        stop_when=lambda status: status["current_model_id"] >= 0 and bool(sampled),
        bootstrap_set=5,
        finite_bootstrap=True,
        maximum_builder_structures=4,
        parallel_samplers=8,
        target_queued_QM=8,
        save_h5_threshold=7,
        gpus_per_node=0,
    )
    if failure:
        # Every seed failed, so there is nothing to train on, even with spares.
        with pytest.raises(RuntimeError, match="no seed gave a converged label"):
            run_alf_driver(tmp_path, monkeypatch, **settings)
    else:
        run_alf_driver(tmp_path, monkeypatch, **settings)

    bootstrap = [name for name in requested if name.startswith("mol-boot-")]
    assert sorted(bootstrap) == [f"mol-boot-{i:010d}" for i in range(5)]
    assert len(training) == (0 if failure else 5)


def test_a_reload_that_would_strand_a_full_only_batch_is_refused():
    config = dict(SAMPLER, driver={"strategy": "batched"},
                  batching={"batch_size": 4, "partial_policy": "full_only", "max_wait_seconds": 1.0})
    coordinator = SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", config, {"parallel_samplers": 8})
    coordinator.check_reloaded({"parallel_samplers": 4})
    with pytest.raises(ValueError, match="requires parallel_samplers >= batching.batch_size"):
        coordinator.check_reloaded({"parallel_samplers": 3})
    SamplerCoordinator(batched_mlmd.mlmd_trajectories_task, "batched", SAMPLER).check_reloaded({"parallel_samplers": 1})


@pytest.mark.parametrize("threads", [0, -2, 1.5, "4", True])
def test_driver_threads_must_be_a_positive_integer(threads):
    with pytest.raises(ValueError, match="driver.threads must be a positive integer"):
        driver_settings({"driver": {"threads": threads}})


def test_driver_threads_reach_every_engine_the_same_way():
    torch = pytest.importorskip("torch")
    from alframework.tools.sampler_coordinator import apply_driver_threads

    assert driver_settings({})["threads"] is None
    assert driver_settings({"driver": {"threads": 3}})["threads"] == 3
    before = torch.get_num_threads()
    try:
        apply_driver_threads({})
        assert torch.get_num_threads() == before
        apply_driver_threads({"driver": {"threads": 2}})
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


@pytest.mark.integration
def test_a_full_only_batch_pinned_to_an_older_model_is_submitted_after_a_promotion(tmp_path):
    """Structures sampled after a promotion are pinned to the new model, so the old model's partial batch can't fill;
    left waiting, it would hold parallel_samplers places for good."""
    @python_app(executors=["stale_model"])
    def capture(molecule_objects, current_model_id):
        return molecule_objects

    config = dict(SAMPLER, driver={"strategy": "batched"},
                  batching={"batch_size": 4, "partial_policy": "full_only", "max_wait_seconds": 1.0})
    with loaded_parsl(tmp_path / "parsl", "stale_model"):
        coordinator = SamplerCoordinator(capture, "test.capture", config, {"parallel_samplers": 8})
        for name in ("a", "b"):
            coordinator.submit(MoleculesObject(Atoms("H"), name), [{"current_model_id": 0}])
        assert coordinator.submit_ready([{"current_model_id": 0}]) == 0
        assert coordinator.only_waiting()
        assert coordinator.submit_ready([{"current_model_id": 1}]) == 1
        assert [m.get_moleculeid() for m in coordinator.queue.task_list[0].result()] == ["a", "b"]
        assert not coordinator.only_waiting()


@pytest.mark.integration
@pytest.mark.slow
def test_a_coordinator_whose_partial_batches_fill_parallel_samplers_submits_them(tmp_path, monkeypatch):
    """A periodic and a non-periodic structure each start a batch of two, and together fill parallel_samplers 2: no
    builder starts, so neither batch could fill."""
    from tests.helpers.driver import restart_tasks, run_alf_driver

    tasks = restart_tasks(tmp_path, [])

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        atoms = SPRING_WATER.copy()
        if int(moleculeid[-10:]) % 2:
            atoms.set_cell([8.0, 8.0, 8.0])
            atoms.pbc = True
        return MoleculesObject(atoms, moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_objects):
        return molecule_objects

    tasks.update(builder=builder, sampler=sampler)
    run = run_alf_driver(tmp_path, monkeypatch, **tasks, bootstrap_set=2, parallel_samplers=2, target_queued_QM=2,
                         save_h5_threshold=3, timeout=60,
                         sampler_config={**SAMPLER, "batching": {"batch_size": 2, "partial_policy": "full_only",
                                                      "max_wait_seconds": 1.0}})
    assert run.status["current_model_id"] >= 1


@pytest.mark.integration
@pytest.mark.slow
def test_a_coordinator_harvests_samplers_once_all_finished_below_minimum_qm(tmp_path, monkeypatch):
    """minimum_QM above parallel_samplers: no more samplers can start while finished ones hold their places."""
    from tests.helpers.driver import LOOP, restart_tasks

    run = run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **{**LOOP, "minimum_QM": 5},
                         timeout=60)
    assert run.status["current_model_id"] >= 1


@pytest.mark.parametrize("task, path", [(simple_mlmd_sampling_task, "mlmd"),
                                        (batched_mlmd.mlmd_trajectories_task, "batched")])
def test_a_sampler_refuses_a_zero_maxt_at_startup(task, path):
    with pytest.raises(ValueError, match="maxt must be a finite positive number in ps"):
        SamplerCoordinator(task, path, dict(SAMPLER, maxt=0))
