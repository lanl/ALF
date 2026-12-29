"""Restarting after a crash: whatever a crash leaves on disk must let the same command continue.

Status and HDF5 shards are written to a temporary name and renamed when complete, so a crash leaves
either the old file or the new one, never half of one.
"""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from parsl import python_app

from alframework.tools import files, restarts, training_results
from alframework.tools.data_shards import store_current_data
from alframework.tools.label_hdf5 import LabelH5Writer
from alframework.tools.label_sources import LABEL_SOURCE, write_label_sources
from alframework.tools.molecules import MoleculesObject
from alframework.tools.restarts import find_empty_directory, write_status
from tests.helpers.driver import LOOP, fixed_label, restart_tasks, run_alf_driver, stored_ids
from tests.helpers.labels import PROPERTIES, labeled
from tests.helpers.molecules import WATER

MAIN = Path(__file__).resolve().parents[1] / "alframework" / "__main__.py"


def crash_inside_store_data(monkeypatch):
    """Fail after the first group is written, as a crash partway through a store would."""
    original = LabelH5Writer.store_data

    def store_then_crash(self, store_loc, **kwargs):
        original(self, store_loc, **kwargs)
        raise OSError("disk quota exceeded")

    monkeypatch.setattr(LabelH5Writer, "store_data", store_then_crash)


def test_write_status_replaces_the_file(tmp_path):
    path = tmp_path / "status.json"
    write_status(str(path), {"current_h5_id": 1})
    write_status(str(path), {"current_h5_id": 2})
    assert json.loads(path.read_text()) == {"current_h5_id": 2}
    assert os.listdir(tmp_path) == ["status.json"]


def test_write_status_keeps_the_old_status_when_a_write_fails(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    write_status(str(path), {"current_h5_id": 1})

    def fail_after_writing(descriptor):
        raise OSError("node lost")

    # The temporary file is written in full, then the flush to disk fails.
    monkeypatch.setattr(files.os, "fsync", fail_after_writing)
    with pytest.raises(OSError, match="node lost"):
        write_status(str(path), {"current_h5_id": 2})
    assert json.loads(path.read_text()) == {"current_h5_id": 1}
    assert os.listdir(tmp_path) == ["status.json"]


def test_coordinator_writes_status_only_through_write_status():
    """A direct ``open(..., "w")`` on the status file would bring back truncated status after a crash."""
    direct = [node.lineno for node in ast.walk(ast.parse(MAIN.read_text()))
              if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open"
              and "status_path" in ast.unparse(node.args[0])
              and "w" in ast.unparse(node.args[1:2] or [ast.Constant("r")])]
    assert direct == []


def test_store_current_data_leaves_nothing_when_a_store_fails(tmp_path, monkeypatch):
    crash_inside_store_data(monkeypatch)
    with pytest.raises(OSError, match="disk quota"):
        store_current_data(str(tmp_path / "data-0000.h5"), [labeled()], PROPERTIES)
    assert os.listdir(tmp_path) == []


def test_store_current_data_refuses_to_replace_a_shard(tmp_path):
    path = tmp_path / "data-0000.h5"
    store_current_data(str(path), [labeled(energy=-1.0)], PROPERTIES)
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="ALF never replaces a shard"):
        store_current_data(str(path), [labeled(energy=-2.0)], PROPERTIES)
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["data-0000.h5"]


def test_store_current_data_overwrites_a_partial_shard_left_by_a_crash(tmp_path):
    path = tmp_path / "data-0000.h5"
    Path(str(path) + ".partial").write_bytes(b"half a shard")
    assert store_current_data(str(path), [labeled()], PROPERTIES) == 1
    assert os.listdir(tmp_path) == ["data-0000.h5"]
    with h5py.File(path) as handle:
        np.testing.assert_allclose(handle["H02_O01"]["energy"][()], [-1.0])


def test_readers_ignore_a_partial_shard(tmp_path):
    h5 = tmp_path / "h5"
    h5.mkdir()
    store_current_data(str(h5 / "data-0000.h5"), [labeled()], PROPERTIES)
    (h5 / "data-0001.h5.partial").write_bytes(b"half a shard")

    assert find_empty_directory(str(h5 / "data-{:04d}.h5")) == 1
    write_label_sources(str(tmp_path / "model"), str(h5))
    assert json.loads((tmp_path / "model" / "label_sources.json").read_text()) == {
        "label_sources": [], "shards_without_label_sources": ["data-0000.h5"], "shards": 1}

    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB, _h5_shards

    assert _h5_shards(str(h5)) == [str(h5 / "data-0000.h5")]
    database = ALFPyAniDirectoryDB(directory=str(h5), inputs=["species", "coordinates"],
                                   targets=["energy", "forces"], quiet=True, seed=0)
    assert len(database.arr_dict["energy"]) == 1


def coordinator_tasks():
    from parsl import python_app

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        return fixed_label(molecule_object)

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        return [True, True], current_training_id

    return dict(builder=builder, sampler=sampler, qm=qm, ml=ml, bootstrap_set=2, parallel_samplers=2,
                target_queued_QM=2, save_h5_threshold=3)


def shard_names(tmp_path):
    """The label directory's files other than the label settings record the coordinator writes at startup."""
    from alframework.tools.label_settings import RECORD

    return sorted(name for name in os.listdir(tmp_path / "h5") if name != RECORD)


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_restarts_after_a_crash_during_the_first_store(tmp_path, monkeypatch):
    with monkeypatch.context() as crash:
        crash_inside_store_data(crash)
        with pytest.raises(OSError, match="disk quota"):
            run_alf_driver(tmp_path, monkeypatch, **coordinator_tasks())
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["current_h5_id"] == 0 and status["current_model_id"] == -1
    assert shard_names(tmp_path) == []

    run = run_alf_driver(tmp_path, monkeypatch, **coordinator_tasks())
    assert run.status["current_model_id"] >= 1
    assert stored_ids(tmp_path / "h5")
    assert not list((tmp_path / "h5").glob("*.partial"))


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_starts_with_a_partial_shard_left_by_a_crash(tmp_path, monkeypatch):
    (tmp_path / "h5").mkdir()
    (tmp_path / "h5" / "data-0000.h5.partial").write_bytes(b"half a shard")
    run = run_alf_driver(tmp_path, monkeypatch, **coordinator_tasks())
    assert run.status["current_model_id"] >= 1
    assert shard_names(tmp_path)[0] == "data-0000.h5"
    assert not list((tmp_path / "h5").glob("*.partial"))


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('phase', ['bootstrap', 'sampling'])
def test_coordinator_recovers_when_every_builder_in_a_wave_fails(tmp_path, monkeypatch, phase):
    """A lost worker must free builder capacity even when it leaves no successful result."""
    from parsl import python_app
    from parsl.executors.high_throughput.errors import ManagerLost
    from threading import Lock

    affected_wave = []
    wave_lock = Lock()

    @python_app(executors=['alf_builder_executor'])
    def builder(moleculeid):
        initial = moleculeid.startswith('mol-boot-')
        if initial == (phase == 'bootstrap'):
            with wave_lock:
                affected_wave.append(moleculeid)
                fail = len(affected_wave) <= 2
            if fail:
                raise ManagerLost(b'expired-allocation', 'worker')
        return MoleculesObject(WATER.copy(), moleculeid)

    tasks = coordinator_tasks()
    tasks.update(builder=builder, save_h5_threshold=1)
    run = run_alf_driver(tmp_path, monkeypatch, **tasks, timeout=8)
    assert run.status['current_model_id'] >= 1, 'sampling and retraining must resume'
    assert run.status['lifetime_failed_builder_tasks'] == 2
    failed = affected_wave[:2]
    assert len(failed) == 2, 'the test must lose the entire two-builder wave'
    ids = stored_ids(tmp_path/'h5')
    assert len(ids) >= 4 and len(ids) == len(set(ids))
    assert not set(failed) & set(ids), 'a failed builder must not create a stored label'


# --- The coordinator lock ---------------------------------------------------------------------------

HOLDER = """
import sys, time
from alframework.tools.files import hold_lock
hold_lock(sys.argv[1])
print("locked", flush=True)
time.sleep(float(sys.argv[2]))
"""


def start_holder(lock, seconds=60):
    import subprocess
    import sys

    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(lock), str(seconds)], stdout=subprocess.PIPE,
                              text=True, cwd=Path(__file__).resolve().parents[1])
    assert holder.stdout.readline().strip() == "locked"
    return holder


def lock_is_free(lock):
    """Try the lock from a fresh process, which holds it only while checking."""
    import subprocess
    import sys

    check = subprocess.run([sys.executable, "-c", HOLDER, str(lock), "0"], capture_output=True, text=True,
                           cwd=Path(__file__).resolve().parents[1])
    return check.returncode == 0


@pytest.mark.slow
def test_lock_refuses_a_second_holder_and_names_the_first(tmp_path):
    lock = tmp_path / "status.json.lock"
    holder = start_holder(lock)
    try:
        assert not lock_is_free(lock)
        with pytest.raises(RuntimeError, match=f"locked by host .*, process {holder.pid}"):
            files.hold_lock(lock)
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()


@pytest.mark.slow
@pytest.mark.parametrize("ending", ["exits", "is_killed"])
def test_lock_is_released_when_its_holder_ends(tmp_path, ending):
    import signal

    lock = tmp_path / "status.json.lock"
    holder = start_holder(lock, seconds=0.2 if ending == "exits" else 60)
    if ending == "is_killed":
        os.kill(holder.pid, signal.SIGKILL)
    holder.wait()
    holder.stdout.close()
    assert lock_is_free(lock)


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_refuses_to_start_while_another_holds_the_run(tmp_path, monkeypatch):
    holder = start_holder(tmp_path / "status.json.lock")
    try:
        with pytest.raises(RuntimeError, match="Another ALF coordinator is using this run"):
            run_alf_driver(tmp_path, monkeypatch, **coordinator_tasks())
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()
    assert not (tmp_path / "runinfo").exists(), "a refused coordinator must not start Parsl"
    assert not (tmp_path / "status.json").exists()


# --- Held labels ----------------------------------------------------------------------------------

def test_held_labels_survive_a_new_process(tmp_path):
    from alframework.tools.restarts import HeldLabels

    held = HeldLabels(tmp_path / "held")
    held.hold([labeled("a"), labeled("b")], failed=3)
    held.hold([], failed=1)
    held.hold([labeled("c")])
    assert (held.successful(), held.finished()) == (3, 7)

    again = HeldLabels(tmp_path / "held")  # As after a restart: failures aren't carried over.
    assert (again.successful(), again.finished()) == (3, 3)
    assert again.molecule_ids() == {"a", "b", "c"}
    results, pieces = again.take()
    assert [result.get_moleculeid() for result in results] == ["a", "b", "c"]
    again.discard(pieces[:1])
    assert again.molecule_ids() == {"c"} and again.finished() == 1
    again.hold([labeled("d")])
    assert again.pieces() == ["held-00000001.pkl", "held-00000002.pkl"], "numbering continues after a discard"


def test_held_labels_count_converged_labels_apart_from_failed_ones(tmp_path):
    from alframework.tools.restarts import HeldLabels

    failed = MoleculesObject(WATER.copy(), "failed")
    failed.set_converged_flag(False)
    held = HeldLabels(tmp_path / "held")
    held.hold([labeled("a"), failed])
    held.hold([labeled("b")])
    assert (held.successful(), held.converged()) == (3, 2)
    assert HeldLabels(tmp_path / "held").converged() == 2, "a new process counts the same"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('failure', ['unconverged', 'exception'])
def test_retraining_waits_for_new_converged_labels(tmp_path, monkeypatch, failure):
    import threading
    import time
    from parsl import python_app

    tasks = restart_tasks(tmp_path, [])
    attempts, training_sizes = [], []
    lock = threading.Lock()

    @python_app(executors=['alf_QM_executor'])
    def qm(molecule_object):
        if not molecule_object.get_moleculeid().startswith('mol-boot-'):
            with lock:
                attempts.append(molecule_object.get_moleculeid())
                fail = len(attempts) <= 4
            time.sleep(0.01)
            if fail:
                if failure == 'exception':
                    raise RuntimeError('QM task failed')
                molecule_object.set_converged_flag(False)
                return molecule_object
        molecule_object.store_results({'energy': -1., 'forces': np.zeros((len(molecule_object), 3))})
        molecule_object.set_converged_flag(True)
        return molecule_object

    @python_app(executors=['alf_ML_executor'])
    def ml(current_training_id):
        training_sizes.append(len(stored_ids(tmp_path / 'h5')))
        (tmp_path / 'models' / f'model-{current_training_id:04d}').mkdir(parents=True)
        return [True, True], current_training_id

    run_alf_driver(tmp_path, monkeypatch, **dict(tasks, qm=qm, ml=ml),
                   bootstrap_set=2, parallel_samplers=2, target_queued_QM=2, save_h5_threshold=3)
    assert training_sizes[0] == 2
    assert training_sizes[1] >= 6, 'retraining needs four new converged labels beyond the bootstrap'


def test_bootstrap_spares_need_a_finite_bootstrap_and_a_count():
    from alframework.tools.bootstrap import bootstrap_spare_count

    assert bootstrap_spare_count({}) == 0
    assert bootstrap_spare_count({"finite_bootstrap": True, "bootstrap_spares": 3}) == 3
    for spares in (-1, True):  # The full set of bad values is tested on integer() itself.
        with pytest.raises(ValueError, match="bootstrap_spares must be a nonnegative integer"):
            bootstrap_spare_count({"finite_bootstrap": True, "bootstrap_spares": spares})
    with pytest.raises(ValueError, match="needs finite_bootstrap"):
        bootstrap_spare_count({"bootstrap_spares": 3})


def test_held_labels_directory_defaults_beside_h5_dir_and_never_inside_it(tmp_path):
    from alframework.tools.restarts import held_labels_directory

    assert held_labels_directory({"h5_dir": str(tmp_path / "h5store_teacher")}) == tmp_path / "h5store_teacher_held"
    assert held_labels_directory({"h5_dir": str(tmp_path / "h5"), "held_labels_dir": str(tmp_path / "x")}) \
        == tmp_path / "x"
    for inside in ("h5", "h5/held"):
        with pytest.raises(ValueError, match="must be outside h5_dir"):
            held_labels_directory({"h5_dir": str(tmp_path / "h5"), "held_labels_dir": str(tmp_path / inside)})


def test_next_bootstrap_ids_skips_held_ids_and_reaches_the_end():
    from alframework.tools.bootstrap import bootstrap_molecule_ids, next_bootstrap_ids

    skip = {f"mol-boot-{index:010d}" for index in (0, 1, 3, 4, 5)}
    assert next_bootstrap_ids(0, 6, 2, True, skip) == (["mol-boot-0000000002"], 6)
    assert next_bootstrap_ids(6, 6, 2, True, skip) == ([], 6)
    assert next_bootstrap_ids(0, 6, 2, False, skip) == (["mol-boot-0000000002", "mol-boot-0000000006"], 7)
    assert bootstrap_molecule_ids(4, 6, 4, True) == ["mol-boot-0000000004", "mol-boot-0000000005"]


def test_ase_task_moves_aside_a_scratch_directory_left_by_an_earlier_attempt(tmp_path):
    from alframework.qm_interfaces.ase.generic import fresh_scratch_directory

    directory = tmp_path / "mol-boot-0000000003"
    directory.mkdir()
    (directory / "orca.out").write_text("from the crashed run")
    (tmp_path / "mol-boot-0000000003.previous-0").mkdir()
    fresh_scratch_directory(str(directory))
    assert list(directory.iterdir()) == []
    assert (tmp_path / "mol-boot-0000000003.previous-1" / "orca.out").read_text() == "from the crashed run"


# --- Crashing and restarting the real coordinator ----------------------------------------------------

def held_ids(tmp_path):
    from alframework.tools.restarts import HeldLabels

    return HeldLabels(tmp_path / "h5_held").molecule_ids()


def assert_stored_once(tmp_path):
    ids = stored_ids(tmp_path / "h5")
    assert len(ids) == len(set(ids)), "a label was stored twice"
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["lifetime_stored_labels"] == len(ids)
    return set(ids)


@pytest.mark.integration
@pytest.mark.slow
def test_restart_during_a_bootstrap_keeps_its_finished_labels(tmp_path, monkeypatch):
    built = []
    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP,
                   stop_when=lambda status: len(held_ids(tmp_path)) >= 3)
    kept = held_ids(tmp_path)
    assert len(kept) >= 3 and not list((tmp_path / "h5").glob("*.h5"))

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP)
    with h5py.File(tmp_path / "h5" / "data-0000.h5") as bootstrap:
        bootstrap_ids = {name for group in bootstrap.values() for name in group["_id"].asstr()[()]}
    assert kept <= bootstrap_ids, "labels finished before the crash must be in the bootstrap"
    assert_stored_once(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
def test_restarted_finite_bootstrap_rebuilds_exactly_what_it_lacks(tmp_path, monkeypatch, capsys):
    built = []
    finite = dict(LOOP, finite_bootstrap=True)
    # Stop once every ID has been handed out, while some are still being labeled. Before restarts
    # were reconciled, this stopped the next run with "Finite bootstrap exhausted".
    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built, qm_seconds=0.05), **finite,
                   stop_when=lambda status: status["current_molecule_id"] >= 6 and len(held_ids(tmp_path)) < 6)
    kept = held_ids(tmp_path)
    assert 0 < len(kept) < 6

    first_run = len(built)
    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **finite)
    assert "finite bootstrap" in capsys.readouterr().out
    expected = {f"mol-boot-{index:010d}" for index in range(6)}
    with h5py.File(tmp_path / "h5" / "data-0000.h5") as bootstrap:
        bootstrap_ids = sorted(name for group in bootstrap.values() for name in group["_id"].asstr()[()])
    assert bootstrap_ids == sorted(expected), "the bootstrap must hold exactly the IDs a run without a crash would"
    rebuilt = [name for name in built[first_run:] if name.startswith("mol-boot-")]
    assert set(rebuilt) == expected - kept


def boot(*indices):
    return {f"mol-boot-{index:010d}" for index in indices}


def failing_seeds(tmp_path, built, unconverged=(), raises=(), qm_seconds=0.0):
    """``restart_tasks`` whose QM gives an unconverged label for some seeds and loses the task for others."""
    import time

    from parsl import python_app

    tasks = restart_tasks(tmp_path, built, qm_seconds=qm_seconds)
    unconverged, raises = boot(*unconverged), boot(*raises)

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        time.sleep(qm_seconds)
        if molecule_object.get_moleculeid() in raises:
            raise RuntimeError("worker lost at walltime")
        if molecule_object.get_moleculeid() in unconverged:
            molecule_object.set_converged_flag(False)
            return molecule_object
        return fixed_label(molecule_object)

    return dict(tasks, qm=qm)


def bootstrap_shard_ids(tmp_path):
    return set(stored_ids(tmp_path / "h5" / "data-0000.h5"))


def built_seeds(built):
    return {name for name in built if name.startswith("mol-boot-")}


@pytest.mark.integration
@pytest.mark.slow
def test_finite_bootstrap_without_failures_labels_no_spares(tmp_path, monkeypatch):
    built = []
    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built),
                   **dict(LOOP, finite_bootstrap=True, bootstrap_spares=3))
    assert built_seeds(built) == boot(*range(6))
    assert bootstrap_shard_ids(tmp_path) == boot(*range(6))


@pytest.mark.integration
@pytest.mark.slow
def test_failed_seeds_are_replaced_by_spares(tmp_path, monkeypatch, capsys):
    built = []
    run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, built, unconverged=[1], raises=[3]),
                   **dict(LOOP, finite_bootstrap=True, bootstrap_spares=3))
    assert bootstrap_shard_ids(tmp_path) == boot(0, 2, 4, 5, 6, 7), "six converged labels, two of them spares"
    assert built_seeds(built) == boot(*range(8)), "a spare is handed out only for a failure"
    assert "Finite bootstrap finished: 6 of 6 labels converged, 2 seeds failed, 2 spare seeds handed out" \
        in capsys.readouterr().out


@pytest.mark.integration
@pytest.mark.slow
def test_bootstrap_trains_on_what_it_has_once_the_spares_are_used(tmp_path, monkeypatch, capsys):
    built = []
    result = run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, built, unconverged=[1], raises=[3]),
                            **dict(LOOP, finite_bootstrap=True, bootstrap_spares=1))
    assert bootstrap_shard_ids(tmp_path) == boot(0, 2, 4, 5, 6)
    assert built_seeds(built) == boot(*range(7))
    output = capsys.readouterr().out
    assert "1 of 1 spare seeds used and 2 seeds failed, so it trains on 5 labels, fewer than bootstrap_set (6)" \
        in output
    assert "Finite bootstrap finished: 5 of 6 labels converged, 2 seeds failed, 1 spare seeds handed out" in output
    assert result.status["current_model_id"] >= 0, "the run went on to train"


def losing_builders(tmp_path, built, lost):
    """``restart_tasks`` whose builder loses its worker the first time it builds a seed in ``lost``."""
    from parsl import python_app
    from parsl.executors.high_throughput.errors import ManagerLost

    lost = boot(*lost)

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        first_time = moleculeid not in built
        built.append(moleculeid)
        if moleculeid in lost and first_time:
            raise ManagerLost(b"expired-allocation", "worker")
        return MoleculesObject(WATER.copy(), moleculeid)

    return dict(restart_tasks(tmp_path, built), builder=builder)


@pytest.mark.integration
@pytest.mark.slow
def test_a_seed_lost_with_its_builder_is_replaced_by_a_spare(tmp_path, monkeypatch, capsys):
    built = []
    result = run_alf_driver(tmp_path, monkeypatch, **losing_builders(tmp_path, built, lost=[2]),
                            **dict(LOOP, finite_bootstrap=True, bootstrap_spares=2))
    assert bootstrap_shard_ids(tmp_path) == boot(0, 1, 3, 4, 5, 6), "the spare replaces the lost seed"
    assert built_seeds(built) == boot(*range(7))
    assert result.status["lifetime_failed_builder_tasks"] == 1
    assert "Finite bootstrap finished: 6 of 6 labels converged, 1 seeds failed, 1 spare seeds handed out" \
        in capsys.readouterr().out


FULL_ONLY_QM = {"batching": {"mode": "sequential", "batch_size": 2, "partial_policy": "full_only"}}


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("bootstrap_set, lost, labels", [(5, [], boot(*range(5))),
                                                         (6, [1], boot(0, 2, 3, 4, 5))],
                         ids=["seeds-not-a-multiple-of-the-batch", "seed-lost-with-its-builder"])
def test_finite_bootstrap_sends_a_partial_full_only_batch_once_every_seed_is_built(
        tmp_path, monkeypatch, bootstrap_set, lost, labels):
    """A "full_only" batch can't fill once the seeds run out; waiting for it would stall the bootstrap."""
    built = []
    result = run_alf_driver(tmp_path, monkeypatch, **losing_builders(tmp_path, built, lost=lost),
                            qm_config=FULL_ONLY_QM, timeout=60,
                            **dict(LOOP, bootstrap_set=bootstrap_set, finite_bootstrap=True))
    assert bootstrap_shard_ids(tmp_path) == labels
    assert result.status["current_model_id"] >= 0, "the bootstrap finished and trained"


@pytest.mark.integration
@pytest.mark.slow
def test_a_bootstrap_sends_partial_full_only_batches_that_hold_its_builders_back(tmp_path, monkeypatch):
    """Periodic and nonperiodic structures never share a batch. One of each fills target_queued_QM, so nothing more is
    built, and neither batch can fill."""
    from ase import Atoms
    from parsl import python_app

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        crystal = Atoms("Ne", cell=[4.0, 4.0, 4.0], pbc=True)
        return MoleculesObject(crystal if int(moleculeid[-1]) % 2 else WATER.copy(), moleculeid)

    result = run_alf_driver(tmp_path, monkeypatch, **dict(restart_tasks(tmp_path, []), builder=builder),
                            qm_config=FULL_ONLY_QM, timeout=30, **LOOP,
                            stop_when=lambda status: status["current_model_id"] >= 0)
    assert len(bootstrap_shard_ids(tmp_path)) >= LOOP["bootstrap_set"]
    assert result.status["current_model_id"] == 0


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("storage", [{}, {"label_storage_batch_size": 2}], ids=["pieces", "bounded-parts"])
@pytest.mark.parametrize("finite, failures", [({}, 6), ({"finite_bootstrap": True, "bootstrap_spares": 2}, 8)],
                         ids=["ordinary", "finite"])
def test_a_bootstrap_whose_labels_all_failed_stores_nothing_and_a_restart_labels_it_again(
        tmp_path, monkeypatch, capsys, finite, failures, storage):
    settings = dict(LOOP, **finite, **storage)
    with pytest.raises(RuntimeError, match=r"none of its \d+ labels converged"):
        run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, [], unconverged=range(50)), **settings,
                       timeout=30)
    assert not list((tmp_path / "h5").glob("*.h5")), "an empty shard would end the bootstrap for every restart"

    built = []
    capsys.readouterr()
    result = run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, built), **settings, timeout=30)
    [discarded] = [line for line in capsys.readouterr().out.splitlines() if "bootstrap labels converged" in line]
    assert discarded.startswith("Restart: none of the ") and int(discarded.split()[4]) >= failures
    assert len(bootstrap_shard_ids(tmp_path)) >= 6 and bootstrap_shard_ids(tmp_path) <= set(built)
    if finite:
        assert bootstrap_shard_ids(tmp_path) == boot(*range(6)), "the same seeds, and no spares"
    assert result.status["current_model_id"] >= 0


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["builder", "qm"])
def test_an_ordinary_bootstrap_whose_tasks_all_crash_stops(tmp_path, monkeypatch, stage):
    """It replaces each failure, so without a limit it would build and lose structures forever."""
    from parsl import python_app

    built = []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        built.append(moleculeid)
        raise RuntimeError("the program is not installed on this node")

    tasks = restart_tasks(tmp_path, built)
    tasks = dict(tasks, builder=builder) if stage == "builder" else failing_seeds(tmp_path, built, raises=range(1000))
    with pytest.raises(RuntimeError, match=r"none of its \d+ labels converged"):
        run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, timeout=30)
    assert 6 <= len(built) <= 10, "six failures, and what was running or waiting when the sixth was counted"


@pytest.mark.integration
@pytest.mark.slow
def test_an_ordinary_bootstrap_waits_for_the_labels_still_running_before_it_stops(tmp_path, monkeypatch):
    """A node that loses its tasks at once can fail more of them than bootstrap_set while a good one labels."""
    import threading

    from parsl import python_app

    built, lost, crashed = [], [], threading.Event()

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        if molecule_object.get_moleculeid() in boot(0):
            assert crashed.wait(20)
        elif len(lost) < LOOP["bootstrap_set"]:
            lost.append(molecule_object.get_moleculeid())
            if len(lost) == LOOP["bootstrap_set"]:
                crashed.set()
            raise RuntimeError("worker lost")
        return fixed_label(molecule_object)

    result = run_alf_driver(tmp_path, monkeypatch, **dict(restart_tasks(tmp_path, built), qm=qm), **LOOP, timeout=60)
    assert len(lost) == 6 and result.status["current_model_id"] >= 0
    assert boot(0) < bootstrap_shard_ids(tmp_path) and not bootstrap_shard_ids(tmp_path) & set(lost)


@pytest.mark.integration
@pytest.mark.slow
def test_restarted_bootstrap_keeps_counting_failed_seeds(tmp_path, monkeypatch):
    built = []
    finite = dict(LOOP, finite_bootstrap=True, bootstrap_spares=2)
    run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, built, unconverged=[1], qm_seconds=0.05),
                   **finite, stop_when=lambda status: 3 <= len(held_ids(tmp_path)) < 6)
    assert not (tmp_path / "h5" / "data-0000.h5").exists(), "the crash came during the bootstrap"

    run_alf_driver(tmp_path, monkeypatch, **failing_seeds(tmp_path, built, unconverged=[1]), **finite)
    assert bootstrap_shard_ids(tmp_path) == boot(0, 2, 3, 4, 5, 6)
    assert "mol-boot-0000000007" not in built, "one failure, so one spare"


@pytest.mark.integration
@pytest.mark.slow
def test_labels_finished_during_training_survive_a_crash(tmp_path, monkeypatch):
    import threading

    built, release = [], threading.Event()

    def crash_while_training_with_labels_held(status):
        if status["current_training_id"] >= 2 and status["current_model_id"] == 0 and held_ids(tmp_path):
            release.set()  # Let the stand-in training thread end, as the real process would be gone.
            return True
        return False

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built, release), **LOOP,
                   stop_when=crash_while_training_with_labels_held)
    kept = held_ids(tmp_path)
    assert kept and not kept & set(stored_ids(tmp_path / "h5"))

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built, release), **LOOP,
                   stop_when=lambda status: status["current_h5_id"] >= 3)
    assert kept <= assert_stored_once(tmp_path)


STORAGE = pytest.mark.parametrize("storage", [{}, {"label_storage_batch_size": 2}], ids=["pieces", "bounded-parts"])


@pytest.mark.integration
@pytest.mark.slow
@STORAGE
def test_a_stopped_run_keeps_the_labels_and_the_model_that_finished_since_the_last_poll(tmp_path, monkeypatch, capsys,
                                                                                         storage):
    import threading
    import time

    monkeypatch.setattr(restarts.HeldLabels, "PIECE_SIZE", 1)  # So saving takes several parts.
    waiting, finished, release = [], [], threading.Event()

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        if (tmp_path / "models" / "model-0001").exists():  # Labels computed during the second training wait with it.
            waiting.append(molecule_object.get_moleculeid())
            release.wait(30)
        finished.append(molecule_object.get_moleculeid())
        return fixed_label(molecule_object)

    def stopped_between_polls(status):
        if len(waiting) < 2 or status["current_model_id"] != 0:
            return False
        release.set()
        time.sleep(0.5)  # The labels and the training finish, and the coordinator doesn't poll again.
        return True

    tasks = dict(restart_tasks(tmp_path, [], release), qm=qm)
    run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, **storage, stop_when=stopped_between_polls, killed=False)
    late = len(waiting)
    status = json.loads((tmp_path / "status.json").read_text())
    assert (status["current_model_id"], status["current_training_id"]) == (1, 2)
    assert f"Stopped: saved {late} labels and model 0001 that finished since the last poll." in capsys.readouterr().out

    kept = set(finished)
    run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, **storage,
                   stop_when=lambda status: status["current_h5_id"] >= 3)
    assert kept <= assert_stored_once(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
@STORAGE
def test_a_run_stopped_right_after_publishing_a_shard_keeps_the_labels_that_finish_then(tmp_path, monkeypatch, storage):
    """The published shard lists the held files it replaced, and a restart deletes files with those names. Labels
    saved while stopping must not take one of them."""
    import threading
    import time

    from alframework.tools import data_shards, label_parts

    finished, kept = [], set()
    enough, published_second = [], threading.Event()  # how many labels fill the second shard, and when it's there

    def stop_after_publishing(publish):
        def published(path, *args, **kwargs):
            result = publish(path, *args, **kwargs)
            if Path(path).name == "data-0000.h5":
                enough.append(len(stored_ids(tmp_path / "h5")) + LOOP["save_h5_threshold"] + 1)
            if Path(path).name == "data-0001.h5":
                published_second.set()
                time.sleep(0.5)  # Labels still running finish.
                kept.update(finished)
                time.sleep(0.05)  # The last of them reach the queue. Labels that finish later may be lost.
                raise SystemExit(143)
            return result
        return published

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        time.sleep(0.1)
        if enough and len(finished) >= enough[0]:
            published_second.wait(30)  # Otherwise a slow poll could take every label before the shard is published.
        finished.append(molecule_object.get_moleculeid())
        return fixed_label(molecule_object)

    tasks = dict(restart_tasks(tmp_path, []), qm=qm)
    loop = dict(LOOP, parallel_samplers=6, target_queued_QM=6, **storage)
    with monkeypatch.context() as stop:
        stop.setattr(data_shards, "store_current_data", stop_after_publishing(data_shards.store_current_data))
        stop.setattr(label_parts, "publish_snapshot", stop_after_publishing(label_parts.publish_snapshot))
        with pytest.raises(SystemExit):
            run_alf_driver(tmp_path, monkeypatch, **tasks, **loop, killed=False)
    assert json.loads((tmp_path / "status.json").read_text())["current_h5_id"] == 2, "the shard is counted"
    assert kept - set(stored_ids(tmp_path / "h5")), "labels finished after the shard was published"

    run_alf_driver(tmp_path, monkeypatch, **tasks, **loop, stop_when=lambda status: status["current_h5_id"] >= 3)
    assert kept <= assert_stored_once(tmp_path)


def crash_saving_status(monkeypatch, when, settle=0.0):
    """Fail the first status write for which ``when(status)`` holds, as if the node died just before it.

    ``settle`` lets tasks already submitted run first, as they would on their own workers.
    """
    import time

    original = restarts.write_status

    def write_or_crash(path, status):
        if when(status):
            time.sleep(settle)
            raise OSError("node lost")
        original(path, status)

    monkeypatch.setattr(restarts, "write_status", write_or_crash)


def test_recovering_a_published_shard_resets_the_previous_round_of_trajectories(tmp_path):
    from alframework.tools.retraining import MULTI_FRAME, SAMPLED_WITHOUT_LABEL

    store_current_data(str(tmp_path / 'data-0.h5'), [labeled()], PROPERTIES)
    master = dict(h5_path=str(tmp_path / 'data-{}.h5'), model_path=str(tmp_path / 'model-{}'))
    status = dict(current_h5_id=0, current_training_id=1, current_model_id=0, current_molecule_id=10)
    status.update({SAMPLED_WITHOUT_LABEL: 9, MULTI_FRAME: [['a', 'b']]})
    restarts.reconcile_status(status, master, restarts.HeldLabels(tmp_path / 'held'))
    assert status[SAMPLED_WITHOUT_LABEL] == 0 and MULTI_FRAME not in status


@pytest.mark.integration
@pytest.mark.slow
def test_restart_after_a_crash_between_a_store_and_saving_status(tmp_path, monkeypatch, capsys):
    built = []
    with monkeypatch.context() as crash:
        crash_saving_status(crash, lambda status: status["current_h5_id"] >= 2)
        with pytest.raises(OSError, match="node lost"):
            run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["current_h5_id"] == 1 and (tmp_path / "h5" / "data-0001.h5").exists()
    assert (tmp_path / "models" / f"model-{status['current_training_id']:04d}").exists(), \
        "the training submitted with that store started under an ID status doesn't know about"

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP,
                   stop_when=lambda status: status["current_h5_id"] >= 3)
    output = capsys.readouterr().out
    assert "data-0001.h5 was stored before the crash" in output
    assert "already started" in output
    assert_stored_once(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
def test_restart_after_a_crash_between_a_store_and_clearing_its_held_labels(tmp_path, monkeypatch):
    from alframework.tools.restarts import HeldLabels

    built = []
    with monkeypatch.context() as crash:
        def crash_on_second_store(self, names):
            if (tmp_path / "h5" / "data-0001.h5").exists():
                raise OSError("node lost")
            original(self, names)

        original = HeldLabels.discard
        crash.setattr(HeldLabels, "discard", crash_on_second_store)
        with pytest.raises(OSError, match="node lost"):
            run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP)
    assert held_ids(tmp_path), "the stored labels are still held"

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **LOOP,
                   stop_when=lambda status: status["current_h5_id"] >= 3)
    assert_stored_once(tmp_path)


# Several builders per loop, so one unsaved loop can use several IDs.
WIDE = dict(LOOP, parallel_samplers=4, target_queued_QM=4, save_h5_threshold=6)


@pytest.mark.integration
@pytest.mark.slow
def test_restart_never_reuses_a_molecule_id(tmp_path, monkeypatch):
    built = []
    with monkeypatch.context() as crash:
        # Status is saved once per loop, so IDs handed out in the loop that crashes are never saved.
        # Crash in a later loop with model 0, so the restart continues with the same ID prefix.
        last_saved = {}

        def loop_used_two_unsaved_ids(status):
            if last_saved.get("current_model_id") == 0 and status["current_model_id"] == 0 \
                    and status["current_molecule_id"] - last_saved["current_molecule_id"] >= 2:
                return True
            last_saved.update(status)
            return False

        crash_saving_status(crash, loop_used_two_unsaved_ids, settle=0.3)
        with pytest.raises(OSError, match="node lost"):
            run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **WIDE)
    saved = json.loads((tmp_path / "status.json").read_text())
    assert saved["current_model_id"] == 0
    unsaved = {f"mol-0000-{index:010d}" for index in range(saved["current_molecule_id"], saved["current_molecule_id"] + 2)}
    assert unsaved <= set(built), "the crash must come after builders used IDs that status doesn't know about"

    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, built), **WIDE,
                   stop_when=lambda status: status["current_h5_id"] >= 3)
    assert len(built) == len(set(built)), "a molecule ID was used twice"
    assert_stored_once(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
def test_budget_stop_stores_the_labels_it_holds(tmp_path, monkeypatch, capsys):
    from alframework.tools.restarts import STORED_AT_BUDGET_STOP

    import threading
    import time

    from parsl import python_app

    built, started = [], []
    lock, training = threading.Lock(), threading.Event()

    def wait_for(condition):
        deadline = time.time() + 30
        while not condition() and time.time() < deadline:
            time.sleep(0.01)

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        # A sampled label finishes only once the next one is running, or once the last training has
        # started. So whichever store reaches the budget, a label is still running and finishes during
        # that training. The QM executor has two threads, so the next label can always start.
        if not molecule_object.get_moleculeid().startswith("mol-boot-"):
            with lock:
                started.append(molecule_object.get_moleculeid())
                position = len(started)
            wait_for(lambda: len(started) > position or training.is_set())
        return fixed_label(molecule_object)

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / "models" / f"model-{current_training_id:04d}").mkdir(parents=True)
        if current_training_id > 0:
            training.set()
            wait_for(lambda: held_ids(tmp_path))  # The labels it didn't include finish while it runs.
        return [True, True], current_training_id

    tasks = dict(restart_tasks(tmp_path, built), qm=qm, ml=ml)
    run_alf_driver(tmp_path, monkeypatch, **tasks, **dict(LOOP, maximum_stored_labels=8),
                   stop_when=lambda status: False)
    assert not held_ids(tmp_path)
    ids = assert_stored_once(tmp_path)
    shards = sorted((tmp_path / "h5").glob("data-*.h5"))
    with h5py.File(shards[-1]) as handle:
        assert handle.attrs.get(STORED_AT_BUDGET_STOP) == "true"
        at_stop = {name for group in handle.values() for name in group["_id"].asstr()[()]}
    assert at_stop and len(shards) == 3, "bootstrap, one training shard, then the labels held at the stop"
    stopped = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Stopping:")]
    assert f"including {len(at_stop)} finished labels stored at the stop without training" in stopped[0]
    assert len(ids) > 8


def budget_tasks(tmp_path, outcomes):
    """Tasks for a run whose label budget is met by its first retraining. ``outcomes`` maps a training ID to its
    members' results, or to an exception; ``trained`` in the returned namespace maps each to the labels it saw."""
    from parsl import python_app

    trained = {}

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / "models" / f"model-{current_training_id:04d}").mkdir(parents=True)
        trained[current_training_id] = set(stored_ids(tmp_path / "h5"))
        outcome = outcomes.get(current_training_id, [True, True])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, current_training_id

    return SimpleNamespace(tasks=dict(restart_tasks(tmp_path, []), ml=ml), trained=trained)


@pytest.mark.integration
@pytest.mark.slow
def test_a_restart_repeats_the_last_training_that_a_stop_interrupted_after_the_label_budget(tmp_path, monkeypatch,
                                                                                            capsys):
    run = budget_tasks(tmp_path, {})
    settings = dict(LOOP, finite_bootstrap=True, maximum_stored_labels=8)  # Six labels, then at least three.
    # Training 1 meets the budget. The first process stops before it collects that training.
    collect = training_results.collect_trainings
    with monkeypatch.context() as patch:
        patch.setattr(training_results, "collect_trainings",
                      lambda queue, status: 0 if status["current_training_id"] == 2 else collect(queue, status))
        run_alf_driver(tmp_path, patch, **run.tasks, **settings,
                       stop_when=lambda status: status["current_training_id"] == 2 and status["current_h5_id"] == 2)
    assert json.loads((tmp_path / "status.json").read_text())["current_model_id"] == 0

    run_alf_driver(tmp_path, monkeypatch, **run.tasks, **settings, stop_when=lambda status: False)
    assert "The label budget is met, but training 0001 gave no model" in capsys.readouterr().out
    saved = json.loads((tmp_path / "status.json").read_text())
    assert (saved["current_model_id"], saved["current_training_id"]) == (2, 3)
    assert run.trained[2] == assert_stored_once(tmp_path), "the final model must see every stored label"

    # A run that has its final model starts nothing when it is started again.
    run_alf_driver(tmp_path, monkeypatch, **run.tasks, **settings, stop_when=lambda status: False)
    assert sorted(run.trained) == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("outcome, reason", [([True, False], "ensemble member 1 of 2 did not complete"),
                                             (RuntimeError("out of memory"), "its task raised the error logged above")],
                         ids=["one-member", "whole-task"])
def test_a_failed_last_training_ends_the_run_with_an_error_and_a_restart_repeats_it(tmp_path, monkeypatch, capsys,
                                                                                   outcome, reason):
    run = budget_tasks(tmp_path, {1: outcome})
    settings = dict(LOOP, finite_bootstrap=True, maximum_stored_labels=8)  # Six labels, then at least three.
    with pytest.raises(SystemExit) as stopped:
        run_alf_driver(tmp_path, monkeypatch, **run.tasks, **settings, stop_when=lambda status: False)
    out = capsys.readouterr().out
    assert stopped.value.code == 1
    assert f"Training 0001 failed: {reason}. Sampling keeps model 0000. Failed trainings so far: 1." in out
    assert "The last training, 0001, failed, so the newest model is 0000" in out
    assert sorted(run.trained) == [0, 1], "one start must not repeat the training"

    run_alf_driver(tmp_path, monkeypatch, **run.tasks, **settings, stop_when=lambda status: False)
    saved = json.loads((tmp_path / "status.json").read_text())
    assert saved["current_model_id"] == 2 and saved["lifetime_failed_ML_tasks"] == 1
    assert run.trained[2] == assert_stored_once(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
def test_failed_labels_do_not_trigger_retraining(tmp_path, monkeypatch):
    """A stream of failed calculations must not retrain on the unchanged bootstrap."""
    from parsl import python_app

    built = []
    tasks = restart_tasks(tmp_path, built)

    @python_app(executors=["alf_QM_executor"])
    def fails_in_active_learning(molecule_object):
        if not molecule_object.get_moleculeid().startswith("mol-boot-"):
            raise RuntimeError("SCF did not converge")
        return fixed_label(molecule_object)

    run = run_alf_driver(tmp_path, monkeypatch, **dict(tasks, qm=fails_in_active_learning), **LOOP,
                         stop_when=lambda status: status['lifetime_failed_QM_tasks'] >= 6)
    assert run.status['current_h5_id'] == 1
    assert run.status['current_training_id'] == 1
    assert not (tmp_path / 'h5/data-0001.h5').exists()


def _shard_contents(path):
    with h5py.File(path, "r") as handle:
        return ({name: {key: group[key][()].tolist() for key in group} for name, group in handle.items()},
                dict(handle.attrs))


def test_a_shard_stored_from_a_generator_matches_one_stored_from_a_list(tmp_path):
    """Held labels are stored one piece at a time, so store_current_data reads its input once, as a generator."""
    def structures():
        for i in range(4):
            molecule = labeled(f"water-{i}", energy=-1.0 - i)
            molecule.update_metadata({LABEL_SOURCE: {"teacher": "test", "level": i % 2}})
            molecule.set_converged_flag(i != 2)
            yield molecule

    assert store_current_data(str(tmp_path / "list.h5"), list(structures()), PROPERTIES) == 3
    assert store_current_data(str(tmp_path / "generator.h5"), structures(), PROPERTIES) == 3
    assert _shard_contents(tmp_path / "list.h5") == _shard_contents(tmp_path / "generator.h5")


def test_held_labels_are_read_back_one_piece_at_a_time(tmp_path, monkeypatch):
    from alframework.tools.restarts import HeldLabels

    held = HeldLabels(tmp_path / "held")
    held.hold([labeled("water-0"), labeled("water-1")])
    held.hold([labeled("water-2")])
    names = held.pieces()
    reads = []
    original = HeldLabels._read
    monkeypatch.setattr(HeldLabels, "_read", lambda self, name: reads.append(name) or original(self, name))
    results = held.iter_results(names)
    assert reads == [], "nothing is read until the results are asked for"
    assert next(results).get_moleculeid() == "water-0" and reads == names[:1]
    assert [r.get_moleculeid() for r in results] == ["water-1", "water-2"] and reads == names
    assert [r.get_moleculeid() for r in held.take()[0]] == ["water-0", "water-1", "water-2"]


def test_the_coordinator_releases_each_harvest_once_it_is_handed_on():
    """The coordinator's loop runs at module level, so a harvest left in a name stays in memory until the next
    harvest: with one harvest per cycle, every sampled structure stayed alive for the rest of the run."""
    source = MAIN.read_text()
    assert "sampler_results = structure = None" in source
    assert "structure_list = result = structure = None" in source


def test_a_large_hold_is_written_as_bounded_pieces(tmp_path, monkeypatch):
    """When most QM tasks finish together one hold gets nearly every label; bounded pieces keep a store's memory
    bounded, since it reads one piece at a time."""
    from alframework.tools.restarts import HeldLabels

    monkeypatch.setattr(HeldLabels, "PIECE_SIZE", 2)
    held = HeldLabels(tmp_path / "held")
    held.hold([labeled(f"water-{i}") for i in range(5)])
    held.hold([labeled("water-5")])
    assert len(held.pieces()) == 4
    assert held.successful() == held.converged() == 6
    names = held.pieces()
    assert [r.get_moleculeid() for r in held.iter_results(names)] == [f"water-{i}" for i in range(6)]
    assert HeldLabels(tmp_path / "held").successful() == 6, "a restart counts the same"


@pytest.mark.integration
@pytest.mark.slow
def test_a_fresh_run_makes_its_status_directory_before_taking_the_lock(tmp_path, monkeypatch):
    run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **LOOP, status_path="run/status.json",
                   stop_when=lambda status: True)
    assert (tmp_path / "run" / "status.json.lock").exists() and (tmp_path / "run" / "status.json").exists()
