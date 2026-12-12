"""Reference labeling through the real ALF coordinator, with local stand-ins for its tasks.

Covers batching modes, timeouts, and keeping good labels when one molecule fails.
"""

import json
import time

import h5py
import numpy as np
import pytest
from ase import Atoms
from parsl import python_app

from alframework.tools import labeling_coordinator as labeling_module
from alframework.tools.parsl_tasks import ParslTaskQueue
from alframework.tools.batching import BatchBuffer, BatchedSubmitter, BatchedTaskQueue
from alframework.tools.labeling_coordinator import LabelingCoordinator, labeling_batch_settings
from alframework.tools.molecules import MoleculesObject
from alframework.tools.restarts import STORED_AT_BUDGET_STOP
from alframework.tools.config import stored_label_budget
from tests.helpers.driver import MODEL_PATTERN, loaded_parsl, run_alf_driver, stored_ids
from tests.helpers.fakes import FakeTask
from tests.helpers.molecules import WATER

FAILING_ID = "mol-boot-0000000001"
NATIVE_CALLS = []


def label(molecule_object):
    molecule_object.store_results({"energy": -1.0, "forces": np.zeros((len(molecule_object), 3))})
    molecule_object.set_converged_flag(True)
    return molecule_object


@python_app(executors=["alf_QM_executor"])
def single_qm(molecule_object, QM_config):
    assert isinstance(molecule_object, MoleculesObject)
    if molecule_object.get_moleculeid() == FAILING_ID:
        raise RuntimeError("mock SCF failure")
    return label(molecule_object)


@python_app(executors=["alf_QM_executor"])
def native_qm(molecule_objects, QM_config):
    NATIVE_CALLS.append([mol.get_moleculeid() for mol in molecule_objects])
    labeled = [label(mol) for mol in molecule_objects]
    for mol in labeled:
        if mol.get_moleculeid() == FAILING_ID:
            mol.set_converged_flag(False)
    return labeled


@python_app(executors=["alf_QM_executor"])
def native_qm_failing_whole_batch(molecule_objects, QM_config):
    if FAILING_ID in [mol.get_moleculeid() for mol in molecule_objects]:
        raise RuntimeError("mock worker loss")
    return [label(mol) for mol in molecule_objects]


@pytest.mark.parametrize(
    "mode,batch_size",
    [(None, None), ("sequential", 2), ("sequential", 5), ("native", 2), ("native", 5)],
    ids=["unbatched", "sequential_2", "sequential_5", "native_2", "native_5"],
)
def test_labeling_completes_a_full_training_cycle(tmp_path, monkeypatch, mode, batch_size):
    # Waiting structures count as queued QM, so with target_queued_QM=2 a batch of 5
    # cannot fill during bootstrap; bootstrap can only finish through timed-out partial batches.
    training_calls, sampler_calls, packed_calls = [], [], []
    native_calls = NATIVE_CALLS
    native_calls.clear()

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object, current_model_id):
        sampler_calls.append(molecule_object.get_moleculeid())
        molecule_object.update_metadata({"sampled_with": current_model_id})
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        training_calls.append((current_training_id, stored_ids(tmp_path / "h5")))
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    original_pack = labeling_module.label_sequentially

    def recording_pack(molecule_objects, label_one, task_inputs):
        packed_calls.append([mol.get_moleculeid() for mol in molecule_objects])
        return original_pack(molecule_objects, label_one, task_inputs)

    monkeypatch.setattr(labeling_module, "label_sequentially", recording_pack)

    qm_config = {}
    if mode is not None:
        qm_config["batching"] = {"mode": mode, "batch_size": batch_size, "max_wait_seconds": 0.05}

    run = run_alf_driver(
        tmp_path,
        monkeypatch,
        builder=builder,
        sampler=sampler,
        ml=ml,
        qm=native_qm if mode == "native" else single_qm,
        qm_config=qm_config,
        bootstrap_set=4,
        parallel_samplers=2,
        target_queued_QM=2,
        save_h5_threshold=3,
        maximum_completed_QM=8,
    )

    bootstrap_ids = training_calls[0][1]
    assert training_calls[0][0] == 0 and len(bootstrap_ids) >= 3
    assert all(value.startswith("mol-boot-") for value in bootstrap_ids)
    assert len(bootstrap_ids) == len(set(bootstrap_ids))
    retrained_ids = training_calls[1][1]
    assert training_calls[1][0] == 1 and any(value.startswith("mol-0000-") for value in retrained_ids)
    assert set(value for value in retrained_ids if value.startswith("mol-0000-")) <= set(sampler_calls)
    assert (tmp_path / "h5/data-0001.h5").exists()

    stored = stored_ids(tmp_path / "h5")
    if mode is None:
        # The single-structure labeler fails one whole task, as before.
        assert run.status["lifetime_failed_QM_tasks"] >= 1
        assert run.status["lifetime_failed_QM_structures"] == run.status["lifetime_failed_QM_tasks"]
        assert not packed_calls and not native_calls
        assert any(seconds == 60 for seconds in run.sleeps)
    else:
        # The failed member is recorded but does not discard its batch-mates' labels.
        assert run.status["lifetime_failed_QM_tasks"] == 0
        assert run.status["lifetime_failed_QM_structures"] == 0
        batches = packed_calls if mode == "sequential" else native_calls
        assert not (packed_calls and native_calls)
        assert batches and all(1 <= len(batch) <= batch_size for batch in batches)
        if batch_size == 5:
            assert all(len(batch) < 5 for batch in batches if batch[0].startswith("mol-boot-"))
            # The waiting partial batch shortens the coordinator's sleep.
            assert any(seconds < 60 for seconds in run.sleeps)
        labeled = [value for batch in batches for value in batch]
        assert len(labeled) == len(set(labeled))
        failed_batch = next(batch for batch in batches if FAILING_ID in batch)
        assert set(failed_batch) - {FAILING_ID} <= set(stored)
    assert FAILING_ID not in stored
    with h5py.File(tmp_path / "h5/data-0000.h5") as handle:
        group = next(iter(handle.values()))
        assert group["species"].asstr()[()].tolist() == ["H", "H", "O"]


def stop_rule_tasks(tmp_path, training_calls, builder_calls, training_seconds=0.0):
    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        builder_calls.append(moleculeid)
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object, QM_config):
        return label(molecule_object)

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        training_calls.append(current_training_id)
        if current_training_id > 0:
            time.sleep(training_seconds)
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    return dict(builder=builder, sampler=sampler, qm=qm, ml=ml)


def test_coordinator_stops_after_maximum_stored_labels(tmp_path, monkeypatch, capfd):
    training_calls, builder_calls = [], []
    run = run_alf_driver(
        tmp_path,
        monkeypatch,
        **stop_rule_tasks(tmp_path, training_calls, builder_calls),
        stop_when=lambda status: False,  # Only the budget can end this run.
        bootstrap_set=2,
        parallel_samplers=2,
        target_queued_QM=2,
        save_h5_threshold=3,
        maximum_completed_QM=8,
        maximum_stored_labels=5,
    )

    status = json.loads((tmp_path / "status.json").read_text())
    assert status["lifetime_stored_labels"] >= 5
    assert status["lifetime_stored_labels"] == len(stored_ids(tmp_path / "h5"))
    assert status["current_model_id"] == training_calls[-1], "the last training must finish and be promoted"
    assert "Stopping: stored" in capfd.readouterr().out
    assert run.coordinator_cleaned_up, "stopping must release the allocations"


@pytest.mark.parametrize("training_seconds", [0.0, 0.3], ids=["fast_training", "slow_training"])
def test_coordinator_finishes_running_training_but_starts_no_more_after_the_budget(
    tmp_path, monkeypatch, training_seconds
):
    training_calls, builder_calls = [], []
    run_alf_driver(
        tmp_path,
        monkeypatch,
        **stop_rule_tasks(tmp_path, training_calls, builder_calls, training_seconds=training_seconds),
        stop_when=lambda status: False,
        bootstrap_set=2,
        parallel_samplers=4,
        target_queued_QM=4,
        save_h5_threshold=0,
        maximum_stored_labels=12,
    )

    status = json.loads((tmp_path / "status.json").read_text())
    assert training_calls[-1] > 0, "the budget must be reached during active learning, not the bootstrap"
    assert status["current_model_id"] == training_calls[-1], "the running training must finish and be promoted"
    # Labels that finish while that training runs wait outside h5_dir, so only the last trained shard crossed
    # the budget. They're stored in one more shard at the stop, which no model trained on.
    shards = sorted((tmp_path / "h5").glob("data-*.h5"))
    if stored_at_stop(shards[-1]):
        shards = shards[:-1]
    assert not any(stored_at_stop(shard) for shard in shards)
    before_last = sum(len(stored_ids_in(shard)) for shard in shards[:-1])
    assert before_last < 12 <= before_last + len(stored_ids_in(shards[-1]))


def stored_at_stop(shard):
    with h5py.File(shard) as handle:
        return handle.attrs.get(STORED_AT_BUDGET_STOP) == "true"


def stored_ids_in(shard):
    with h5py.File(shard) as handle:
        return [name for group in handle.values() for name in group["_id"].asstr()[()]]


def test_coordinator_stops_right_after_bootstrap_when_it_meets_the_budget(tmp_path, monkeypatch):
    training_calls, builder_calls = [], []
    run_alf_driver(
        tmp_path,
        monkeypatch,
        **stop_rule_tasks(tmp_path, training_calls, builder_calls),
        stop_when=lambda status: False,
        bootstrap_set=2,
        parallel_samplers=2,
        target_queued_QM=2,
        save_h5_threshold=3,
        maximum_stored_labels=1,
    )

    assert training_calls == [0]
    assert all(name.startswith("mol-boot-") for name in builder_calls), "active learning must not start"


# The full set of bad values is tested on integer() itself.
@pytest.mark.parametrize("budget", [0, True], ids=["zero", "boolean"])
def test_maximum_stored_labels_must_be_a_positive_integer(budget):
    with pytest.raises(ValueError, match="maximum_stored_labels"):
        stored_label_budget({"maximum_stored_labels": budget})


def test_maximum_stored_labels_is_optional():
    assert stored_label_budget({}) is None
    assert stored_label_budget({"maximum_stored_labels": 5}) == 5


def test_status_counts_every_structure_in_a_failed_batch(tmp_path, monkeypatch):
    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    run = run_alf_driver(
        tmp_path,
        monkeypatch,
        builder=builder,
        sampler=sampler,
        ml=ml,
        qm=native_qm_failing_whole_batch,
        qm_config={"batching": {"mode": "native", "batch_size": 2, "partial_policy": "full_only"}},
        bootstrap_set=4,
        parallel_samplers=2,
        target_queued_QM=2,
        save_h5_threshold=3,
        maximum_completed_QM=8,
    )

    assert run.status["lifetime_failed_QM_tasks"] == 1
    assert run.status["lifetime_failed_QM_structures"] == 2


def test_reload_keeps_qm_batching_fixed_at_startup():
    settings = {"mode": "native", "batch_size": 2}
    coordinator = LabelingCoordinator(native_qm, "test.native_qm", {"batching": settings, "cis_tol": 1e-8})
    restored = coordinator.keep_startup_settings({"batching": {"mode": "native", "batch_size": 8}, "cis_tol": 1e-6})
    assert restored == {"batching": settings, "cis_tol": 1e-6}


def test_failed_structures_are_only_counted_once():
    submitter = BatchedSubmitter(FakeTask("exec_done"), {"batch_size": 2, "partial_policy": "timeout", "max_wait_seconds": 1.0})
    submitter.queue.add_task(FakeTask("failed", exception=RuntimeError("worker lost")), width=3)
    _, failed = submitter.queue.get_task_results()
    assert submitter.take_failed_structures(failed) == 3
    assert submitter.take_failed_structures(0) == 0


def test_one_failed_label_keeps_the_others():
    molecules = [MoleculesObject(WATER.copy(), name) for name in ("mol-boot-0000000000", FAILING_ID, "c")]
    labeled = labeling_module.label_sequentially(molecules, single_qm.func, {"QM_config": {}})
    assert [mol.get_moleculeid() for mol in labeled] == ["mol-boot-0000000000", FAILING_ID, "c"]
    assert [mol.check_convergence() for mol in labeled] == [True, False, True]
    assert "mock SCF failure" in labeled[1].get_metadata()["qm_error"]
    assert labeled[0].get_results()["energy"] == -1.0


def test_batching_requires_an_explicit_mode():
    assert labeling_batch_settings({}) is None
    assert labeling_batch_settings({"batching": {"mode": "native", "batch_size": 2}})["mode"] == "native"
    for bad, reason in (
        ({"batch_size": 2}, "mode"),
        ({"mode": "packed", "batch_size": 2}, "mode"),
        ({"mode": "native"}, "batch_size"),
        ([], "dictionary"),
    ):
        with pytest.raises(ValueError, match=reason):
            labeling_batch_settings({"batching": bad})


def test_labeler_must_match_the_batching_mode():
    with pytest.raises(ValueError, match="molecule_objects"):
        LabelingCoordinator(single_qm, "mock.qm", {"batching": {"mode": "native", "batch_size": 2}})
    with pytest.raises(ValueError, match="molecule_object"):
        LabelingCoordinator(native_qm, "mock.qm", {"batching": {"mode": "sequential", "batch_size": 2}})


@pytest.mark.parametrize("task, mode", [("native", "native"), ("single", "sequential")])
def test_the_mode_comes_from_the_qm_task_when_not_given(task, mode):
    qm = native_qm if task == "native" else single_qm
    coordinator = LabelingCoordinator(qm, "mock.qm", {"batching": {"batch_size": 2}})
    assert coordinator.settings["mode"] == mode and coordinator.batched
    assert coordinator.describe().endswith("(mode from the QM task)")
    explicit = LabelingCoordinator(qm, "mock.qm", {"batching": {"mode": mode, "batch_size": 2}})
    assert "mode from" not in explicit.describe()


def test_full_only_needs_a_queue_that_can_fill():
    settings = {"batching": {"mode": "native", "batch_size": 4, "partial_policy": "full_only"}}
    with pytest.raises(ValueError, match="target_queued_QM"):
        LabelingCoordinator(native_qm, "mock.qm", settings, {"target_queued_QM": 3})
    assert LabelingCoordinator(native_qm, "mock.qm", settings, {"target_queued_QM": 4}).batched


def test_no_batching_keeps_the_ordinary_queue():
    coordinator = LabelingCoordinator(single_qm, "mock.qm", {})
    assert type(coordinator.queue) is ParslTaskQueue
    assert coordinator.poll_delay(60) == 60
    assert coordinator.submit_ready([]) == 0


def test_batched_queue_counts_molecules_not_tasks():
    buffer = BatchBuffer(4)
    queue = BatchedTaskQueue(buffer)
    first, second = MoleculesObject(WATER.copy(), "a"), MoleculesObject(WATER.copy(), "b")
    queue.add_task(FakeTask("exec_done", result=[first, [second]]), width=2)
    queue.add_task(FakeTask("failed", exception=RuntimeError("worker lost")), width=3)
    queue.add_task(FakeTask("running", running=True, done=False), width=4)
    buffer.add(MoleculesObject(WATER.copy(), "waiting"))

    assert queue.get_number() == 10 and queue.get_task_number() == 3
    assert queue.get_completed_number() == 5
    assert queue.get_exec_done_number() == 2
    assert queue.get_failed_number() == 3
    assert queue.get_running_number() == 4
    assert queue.get_queued_number() == 1

    results, failed = queue.get_task_results()
    assert [mol.get_moleculeid() for mol in results] == ["a", "b"]
    assert failed == 1 and queue.failed_structures == 3
    assert queue.get_number() == 5 and queue.get_task_number() == 1


@pytest.mark.parametrize("width", [1, 2])
def test_leftover_molecules_submit_after_timeout(tmp_path, width):
    @python_app(executors=["tail"])
    def label(molecule_object):
        return molecule_object

    with loaded_parsl(tmp_path / "parsl", "tail") as dfk:
        coordinator = LabelingCoordinator(
            label,
            "test.label",
            dict(batching=dict(mode="sequential", batch_size=4, partial_policy="timeout", max_wait_seconds=0)),
        )
        for i in range(width):
            coordinator.submit(MoleculesObject(Atoms("H"), str(i)), [])
        assert coordinator.submit_ready([]) == 1
        for task in list(dfk.tasks.values()):
            task["app_fu"].result()
        results, failures = coordinator.queue.get_task_results()
        assert failures == 0 and len(results) == width


def test_a_reload_that_would_strand_a_full_only_qm_batch_is_refused():
    settings = {"batching": {"mode": "native", "batch_size": 4, "partial_policy": "full_only"}}
    coordinator = LabelingCoordinator(native_qm, "test.native_qm", settings, {"target_queued_QM": 8})
    coordinator.check_reloaded({"target_queued_QM": 4})
    with pytest.raises(ValueError, match="requires target_queued_QM >= batching.batch_size"):
        coordinator.check_reloaded({"target_queued_QM": 2})
