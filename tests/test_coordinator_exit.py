"""How the coordinator ends: every exit must stop Parsl's interchange and release its allocations.

Runs ``python -m alframework`` as a subprocess, because Python's exit handling can only be seen from
outside the process. The tasks are small stand-ins. Tests that kill training use real Parsl workers on
this machine, so they need ``pgrep``, and they can't show that Slurm releases a real allocation.
"""

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import parsl
import pytest
from parsl import python_app

from alframework.tools import parsl_tasks
from alframework.tools.molecules import MoleculesObject
from alframework.tools.parsl_tasks import (
    cancel_blocks, interrupts_deferred, release_allocations_at_exit, save_at_exit, stop_if_executor_failed,
)
from tests.helpers.driver import fixed_label, run_alf_driver
from tests.helpers.molecules import WATER

REPOSITORY = Path(__file__).resolve().parents[1]
CLEANED_UP = "Terminated executors"
NOT_CLEANED_UP = "Python is exiting with a DFK still running"

HARNESS = """
import os
from parsl import join_app, python_app
from parsl.config import Config
from parsl.executors import HighThroughputExecutor, ThreadPoolExecutor
from parsl.providers import LocalProvider
from alframework.tools import ensemble_training

root = os.environ['HARNESS_ROOT']
threads = [ThreadPoolExecutor(label=label, max_threads=1) for label in ('alf_builder_executor', 'alf_sampler_executor', 'alf_QM_executor')]
local = Config(run_dir=root + '/runinfo', executors=threads + [ThreadPoolExecutor(label='alf_ML_executor', max_threads=1)])
real_workers = Config(run_dir=root + '/runinfo', retries=0, strategy_period=1, executors=threads + [HighThroughputExecutor(
    label='alf_ML_executor', address='127.0.0.1', max_workers_per_node=2, cores_per_worker=1, heartbeat_period=2,
    heartbeat_threshold=10, provider=LocalProvider(init_blocks=1, min_blocks=0, max_blocks=1))])

@python_app(executors=['alf_builder_executor'])
def builder(moleculeid): raise RuntimeError('unused')

@python_app(executors=['alf_sampler_executor'])
def sampler(molecule_object): raise RuntimeError('unused')

@python_app(executors=['alf_QM_executor'])
def qm(molecule_object): raise RuntimeError('unused')

@python_app(executors=['alf_ML_executor'])
def trains(current_training_id): return [True, True], current_training_id

@python_app(executors=['alf_builder_executor'])
def water(moleculeid):
    from ase import Atoms
    from alframework.tools.molecules import MoleculesObject
    return MoleculesObject(Atoms('OH2', positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), moleculeid)

@python_app(executors=['alf_sampler_executor'])
def unchanged(molecule_object): return molecule_object

@python_app(executors=['alf_QM_executor'])
def scf_fails(molecule_object):
    molecule_object.set_converged_flag(False)
    molecule_object.update_metadata({'qm_error': 'SCF did not converge in 1 cycles.', 'qm_failed_stage': 'scf'})
    return molecule_object

@python_app(executors=['alf_QM_executor'])
def labels(molecule_object):
    import time
    from tests.helpers.driver import fixed_label
    time.sleep(0.1)  # The pass that submitted it has ended.
    with open(os.path.join(root, 'labeled.txt'), 'a') as record:
        record.write(molecule_object.get_moleculeid() + '\\n')
    return fixed_label(molecule_object)

@python_app(executors=['alf_ML_executor'])
def fails_to_train(current_training_id): return [True, False], current_training_id

@python_app(executors=['alf_ML_executor'])
def crashes(current_training_id): raise RuntimeError('mock training error')

@python_app(executors=['alf_ML_executor'])
def slow_member(root):
    import pathlib, time
    pathlib.Path(root, 'member_started').touch()
    time.sleep(300)
    return True

@join_app
def slow_multinode(current_training_id):
    return ensemble_training.train_ensemble_across_nodes(
        lambda member, attempt: slow_member(root), 2, root, current_training_id, 0, 'cpu', 0, None)
"""


def start_coordinator(tmp_path, ml_task, parsl_config="local", arguments=(), trained_labels=True,
                      builder="builder", sampler="sampler", qm="qm", new_session=False, environ=(), master_extra=()):
    """Start a coordinator. ``trained_labels`` skips the bootstrap by pretending data is already stored;
    ``master_extra`` adds master config entries."""
    (tmp_path / "exit_harness.py").write_text(HARNESS)
    master = {
        "master_directory": str(tmp_path),
        "builder_task": f"exit_harness.{builder}",
        "sampler_task": f"exit_harness.{sampler}",
        "QM_task": f"exit_harness.{qm}",
        "ML_task": f"exit_harness.{ml_task}",
        "parsl_configuration": f"exit_harness.{parsl_config}",
        "builder_config_path": "builder.json",
        "sampler_config_path": "sampler.json",
        "QM_config_path": "qm.json",
        "ML_config_path": "ml.json",
        "status_path": "status.json",
        "model_path": "models/model-{:04d}",
        "h5_path": "h5/data-{:04d}.h5",
        "properties_list": {"energy": ["energy", "system", 1.0]},
        "bootstrap_set": 2,
        "parallel_samplers": 2,
        "target_queued_QM": 2,
        "minimum_QM": 0,
        "retraining": {"after": 4},
        **dict(master_extra),
    }
    master = {key: value for key, value in master.items() if value is not None}  # an extra of None removes a key
    (tmp_path / "master.json").write_text(json.dumps(master))
    for name in ("builder", "sampler", "qm", "ml"):
        (tmp_path / f"{name}.json").write_text("{}")
    if trained_labels:
        status = {"current_training_id": 0, "current_model_id": -1, "current_h5_id": 1, "current_molecule_id": 0,
                  "lifetime_failed_builder_tasks": 0, "lifetime_failed_sampler_tasks": 0,
                  "lifetime_failed_ML_tasks": 0, "lifetime_failed_QM_tasks": 0}
        (tmp_path / "status.json").write_text(json.dumps(status))
    environment = dict(os.environ, HARNESS_ROOT=str(tmp_path), PYTHONPATH=f"{tmp_path}{os.pathsep}{REPOSITORY}",
                       PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", **dict(environ))
    # new_session: its own process group, as in a terminal, so a test can signal the whole group.
    return subprocess.Popen(
        [sys.executable, "-m", "alframework", "--master", str(tmp_path / "master.json"), *arguments],
        cwd=tmp_path, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=new_session)


@pytest.mark.integration
@pytest.mark.slow
def test_test_qm_reports_why_a_label_failed(tmp_path):
    """A failed label has no results to print; --test_qm says why it failed and exits with an error."""
    coordinator = start_coordinator(tmp_path, "trains", arguments=["--test_qm"], builder="water", sampler="unchanged",
                                    qm="scf_fails")
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == 1, output
    assert "Labeling failed at stage 'scf': SCF did not converge in 1 cycles." in output
    assert "KeyError" not in output and not (tmp_path / "qm_test.h5").exists()
    assert_cleaned_up(tmp_path)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('extra,error', [
    ({'label_units': {'energy': 'eV'}}, None),
    ({'label_units': {'missing': 'eV'}}, 'must name a stored dataset'),
    ({'label_storage_batch_size': 0}, 'label_storage_batch_size must be a positive integer'),
    ({'retraining': None}, 'Set retraining.after in the master configuration'),
    ({'retraining': {'after': 0}}, 'retraining.after must be a positive integer'),
    ({'target_queued_QM': None}, 'needs target_queued_QM'),
])
def test_check_config_never_starts_the_run(tmp_path, extra, error):
    coordinator = start_coordinator(tmp_path, 'trains', arguments=['--check_config'],
                                    trained_labels=False, master_extra=extra)
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == int(error is not None), output
    assert (error or 'Configuration check passed.') in output
    assert not {'status.json', 'status.json.lock', 'runinfo', 'h5', 'models'} & {
        path.name for path in tmp_path.iterdir()}


@pytest.mark.integration
@pytest.mark.slow
def test_check_config_warns_about_separate_methods_and_names_the_selected_target(tmp_path):
    extra = dict(properties_list={"energy": ["energy", "system", 1.0], "other": ["cc", "system", 1.0]},
                 label_references={"energy": "DFT", "cc": "CC"})
    process = start_coordinator(tmp_path, "trains", arguments=["--check_config"], trained_labels=False,
                                master_extra=extra)
    output = process.communicate(timeout=120)[0]
    assert process.returncode == 0, output
    assert "Warning: multiple label references" in output and "Training reads ['energy'] from DFT" in output
    assert not (tmp_path / "h5").exists()


@pytest.mark.integration
@pytest.mark.slow
def test_check_config_checks_the_stored_schema_without_changing_it(tmp_path):
    path = tmp_path / 'h5' / 'alf_label_settings.json'
    path.parent.mkdir()
    record = json.dumps({'label_properties': {'energy': ['energy', 'system', 627.5]}})
    path.write_text(record)
    process = start_coordinator(tmp_path, 'trains', arguments=['--check_config'], trained_labels=False)
    output = process.communicate(timeout=120)[0]
    assert process.returncode == 1 and '627.5' in output and 'label_properties' in output
    assert path.read_text() == record and not (tmp_path / 'runinfo').exists()


@pytest.mark.integration
@pytest.mark.slow
def test_check_config_warns_about_a_master_key_nothing_reads(tmp_path):
    coordinator = start_coordinator(tmp_path, 'trains', arguments=['--check_config'], trained_labels=False,
                                    master_extra={'target_queued_qm': 5})
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == 0, output
    assert ("Warning: Nothing in ALF or the configured tasks reads these keys in the master configuration, so they "
            "have no effect: 'target_queued_qm' (did you mean 'target_queued_QM'?).") in output
    assert output.count('Nothing in ALF or the configured tasks reads') == 1


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("arguments,recorded", [([], True), (["--test_ml"], False)], ids=["run", "test_ml"])
def test_a_coordinator_run_records_its_alf_version(tmp_path, arguments, recorded):
    import alframework

    coordinator = start_coordinator(tmp_path, "fails_to_train" if recorded else "trains", arguments=arguments)
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == int(recorded), output  # The run fails its first training.
    assert any(line.startswith(f"ALF {alframework.__version__}") for line in output.splitlines()), output
    record = tmp_path / "alf_versions.jsonl"
    assert record.exists() is recorded
    if recorded:
        [start] = [json.loads(line) for line in record.read_text().splitlines()]
        assert start["alf_version"] == alframework.__version__ and "time" in start


def parsl_log(tmp_path):
    return next(tmp_path.glob("runinfo/*/parsl.log")).read_text()


def assert_cleaned_up(tmp_path):
    log = parsl_log(tmp_path)
    assert CLEANED_UP in log
    assert NOT_CLEANED_UP not in log


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "ml_task,arguments,expected_code,expected_output",
    [
        ("trains", ["--test_ml"], 0, "New Model: 0000"),
        ("fails_to_train", [], 1, "Bootstrap network failed to train"),
        ("crashes", [], 1, "mock training error"),
    ],
    ids=["test_ml", "failed_bootstrap_training", "uncaught_error"],
)
def test_coordinator_exit_cleans_up_parsl(tmp_path, ml_task, arguments, expected_code, expected_output):
    coordinator = start_coordinator(tmp_path, ml_task, arguments=arguments)
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == expected_code, output
    assert expected_output in output
    assert_cleaned_up(tmp_path)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="the memory sampler reads /proc")
@pytest.mark.integration
@pytest.mark.slow
def test_a_coordinator_samples_its_memory_when_asked(tmp_path):
    coordinator = start_coordinator(tmp_path, "trains", arguments=["--test_ml"],
                                    master_extra={"coordinator_memory_sample": 0.2,
                                                  "coordinator_memory_path": "records/memory.csv"})
    output, _ = coordinator.communicate(timeout=120)
    assert coordinator.returncode == 0, output
    deadline = time.monotonic() + 30
    rows = []
    while time.monotonic() < deadline:  # The sampler stops on its own once the coordinator has gone.
        with open(tmp_path / "records" / "memory.csv") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            break
        time.sleep(0.2)
    assert str(coordinator.pid) in {row["pid"] for row in rows}
    assert_cleaned_up(tmp_path)


def _process_alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _workers_for(tmp_path):
    rows = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
    return [row.split()[0] for row in rows if str(tmp_path) in row and "process_worker_pool" in row]


@pytest.fixture
def real_coordinator(tmp_path):
    """Yield a function that starts a coordinator on real workers, and always stop what it started."""
    if shutil.which("pgrep") is None:
        pytest.skip("needs pgrep")
    started = SimpleNamespace(coordinator=None, children=[])

    def start(ml_task, **options):
        started.coordinator = start_coordinator(tmp_path, ml_task, "real_workers", **options)
        deadline = time.monotonic() + 120
        while not (tmp_path / "member_started").exists():
            assert started.coordinator.poll() is None, started.coordinator.communicate()[0]
            assert time.monotonic() < deadline, "training never started"
            time.sleep(0.2)
        started.children = subprocess.run(["pgrep", "-P", str(started.coordinator.pid)],
                                          capture_output=True, text=True).stdout.split()
        assert started.children, "the interchange should be a child of the coordinator"
        return started

    yield start
    if started.coordinator is not None and started.coordinator.poll() is None:
        started.coordinator.kill()
    for pid in [*started.children, *_workers_for(tmp_path)]:
        subprocess.run(["kill", "-9", pid], capture_output=True)


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_sigterm_during_multinode_training_releases_everything(tmp_path, real_coordinator):
    """Slurm sends SIGTERM for ``scancel`` and at walltime. Training would otherwise last 300 s."""
    started = real_coordinator("slow_multinode")
    started.coordinator.send_signal(signal.SIGTERM)
    started.coordinator.communicate(timeout=60)
    assert started.coordinator.returncode == 128 + signal.SIGTERM
    assert_cleaned_up(tmp_path)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and (
        any(_process_alive(pid) for pid in started.children) or _workers_for(tmp_path)
    ):
        time.sleep(0.5)
    assert not any(_process_alive(pid) for pid in started.children), "the interchange outlived the coordinator"
    assert not _workers_for(tmp_path), "the worker pool outlived the coordinator"


@pytest.mark.integration
@pytest.mark.slow
def test_coordinator_ctrl_c_in_a_terminal_releases_everything(tmp_path, real_coordinator):
    """Ctrl-C signals the terminal's whole foreground process group, so Parsl's interchanges stop along with
    the coordinator. Parsl's cleanup then waits forever for an interchange's answer (seen on an HPC system, with
    the blocks left running), so the coordinator must cancel the blocks itself and still exit."""
    started = real_coordinator("slow_multinode", new_session=True, environ={"ALF_PARSL_CLEANUP_TIMEOUT": "5"})
    os.killpg(started.coordinator.pid, signal.SIGINT)
    output = started.coordinator.communicate(timeout=60)[0]
    assert started.coordinator.returncode != 0, "a coordinator stopped by Ctrl-C exits with an error"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and _workers_for(tmp_path):
        time.sleep(0.5)
    assert not _workers_for(tmp_path), "the worker pool outlived the coordinator:\n" + output[-2000:]


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT], ids=["sigterm", "ctrl-c"])
def test_a_stopped_coordinator_saves_the_labels_that_finished_since_its_last_poll(tmp_path, stop):
    """The labels finish soon after a poll, and the run is stopped seconds before the next one."""
    from alframework.tools.restarts import HeldLabels

    coordinator = start_coordinator(
        tmp_path, "trains", trained_labels=False, builder="water", sampler="unchanged", qm="labels",
        master_extra={"bootstrap_set": 4, "parallel_samplers": 4, "target_queued_QM": 4, "poll_interval": 4,
                      "finite_bootstrap": True})
    record, deadline = tmp_path / "labeled.txt", time.monotonic() + 120
    try:
        while not (record.exists() and len(record.read_text().split()) == 4):
            assert coordinator.poll() is None and time.monotonic() < deadline, coordinator.communicate()[0]
            time.sleep(0.01)
        time.sleep(0.3)
        coordinator.send_signal(stop)
        output = coordinator.communicate(timeout=60)[0]
    finally:
        coordinator.kill()
    assert coordinator.returncode in (128 + stop, -stop), output
    assert HeldLabels(tmp_path / "h5_held").molecule_ids() == set(record.read_text().split())
    assert output.count("Stopped: saved ") == 1, output
    assert_cleaned_up(tmp_path)


# The handler itself.


class FakeDataFlowKernel:
    def __init__(self, cleanup_called=False, error=None, executors=None, hang=None):
        self.cleanup_called, self.error, self.calls = cleanup_called, error, 0
        self.executors, self.hang = executors or {}, hang

    def cleanup(self):
        self.calls += 1
        if self.hang:
            self.hang.wait()
        if self.error:
            raise self.error


class FakeProvider:
    def __init__(self, error=None):
        self.cancelled, self.error = [], error

    def cancel(self, job_ids):
        if self.error:
            raise self.error
        self.cancelled.append(list(job_ids))


@pytest.fixture
def registered_handler(monkeypatch):
    handlers = []
    monkeypatch.setattr("atexit.register", handlers.append)
    original = signal.getsignal(signal.SIGTERM)
    yield handlers
    signal.signal(signal.SIGTERM, original)


def test_release_allocations_runs_cleanup_at_exit(registered_handler):
    dfk = FakeDataFlowKernel()
    release_allocations_at_exit(dfk)
    registered_handler[0]()
    assert dfk.calls == 1


def test_release_allocations_does_not_repeat_a_finished_cleanup(registered_handler):
    """``parsl.dfk().cleanup()`` raises if it runs twice, and a budget stop has already called it."""
    dfk = FakeDataFlowKernel(cleanup_called=True)
    release_allocations_at_exit(dfk)
    registered_handler[0]()
    assert dfk.calls == 0


def test_release_allocations_reports_a_failed_cleanup_without_raising(registered_handler, capsys):
    release_allocations_at_exit(FakeDataFlowKernel(error=RuntimeError("scheduler is down")))
    registered_handler[0]()
    assert "Could not release Parsl allocations: RuntimeError: scheduler is down" in capsys.readouterr().out


def test_release_allocations_turns_sigterm_into_a_normal_exit(registered_handler):
    release_allocations_at_exit(FakeDataFlowKernel())
    with pytest.raises(SystemExit) as stopped:
        signal.raise_signal(signal.SIGTERM)
    assert stopped.value.code == 128 + signal.SIGTERM


@pytest.mark.parametrize("stop, raised", [(signal.SIGTERM, SystemExit), (signal.SIGINT, KeyboardInterrupt)],
                         ids=["sigterm", "ctrl-c"])
def test_a_stop_waits_until_a_deferred_block_ends(registered_handler, stop, raised):
    """Results taken from a queue exist only in memory until they're written, so a stop must not fall in between."""
    release_allocations_at_exit(FakeDataFlowKernel())
    written = []

    @interrupts_deferred()
    def write():
        signal.raise_signal(stop)
        written.append("label")

    for _ in range(2):  # The handlers are back in place after each block.
        with pytest.raises(raised):
            write()
    assert written == ["label", "label"]
    with pytest.raises(raised):
        signal.raise_signal(stop)


def test_finished_work_is_saved_before_the_allocations_are_released(registered_handler, capsys):
    dfk, order = FakeDataFlowKernel(), []
    release_allocations_at_exit(dfk)
    save_at_exit(dfk, lambda: order.append(dfk.calls))
    for function in reversed(registered_handler):  # The order in which Python runs them.
        function()
    assert order == [0] and dfk.calls == 1


def test_a_failed_save_is_reported_and_the_allocations_are_still_released(registered_handler, capsys):
    def full_disk():
        raise OSError("no space left on device")

    dfk = FakeDataFlowKernel()
    release_allocations_at_exit(dfk)
    save_at_exit(dfk, full_disk)
    for function in reversed(registered_handler):
        function()
    assert "finished since the last poll: OSError: no space left on device" in capsys.readouterr().out
    assert dfk.calls == 1


def test_a_run_that_ended_by_itself_saves_nothing_at_exit(registered_handler):
    save_at_exit(FakeDataFlowKernel(cleanup_called=True), lambda: pytest.fail("the run had finished"))
    registered_handler[0]()


def test_release_allocations_cancels_the_blocks_when_parsl_cleanup_hangs(registered_handler, capsys):
    stuck, provider = threading.Event(), FakeProvider()
    blocks = {"0": "5919430", "1": "5919528", "2": None}  # block 2 was never submitted
    dfk = FakeDataFlowKernel(executors={"alf_sampler_executor": SimpleNamespace(provider=provider,
                                                                                blocks_to_job_id=blocks)},
                             hang=stuck)
    release_allocations_at_exit(dfk, cleanup_timeout=0.2)
    start = time.monotonic()
    registered_handler[0]()
    assert time.monotonic() - start < 5
    assert provider.cancelled == [["5919430", "5919528"]]
    assert "did not finish within 0.2 s" in capsys.readouterr().out
    stuck.set()


def test_cancel_blocks_goes_on_past_a_provider_that_fails(capsys):
    failing, working = FakeProvider(error=RuntimeError("scancel timed out")), FakeProvider()
    cancel_blocks(FakeDataFlowKernel(executors={
        "alf_QM_executor": SimpleNamespace(provider=failing, blocks_to_job_id={"0": "11"}),
        "alf_ML_executor": SimpleNamespace(provider=working, blocks_to_job_id={"0": "12"}),
        "threads": SimpleNamespace()}))  # an executor without blocks, such as a ThreadPoolExecutor
    assert working.cancelled == [["12"]]
    assert "Could not cancel alf_QM_executor's blocks ['11']: RuntimeError: scancel timed out" in capsys.readouterr().out


# A dead executor.


def dead(reason="block failed"):
    return SimpleNamespace(bad_state_is_set=True, executor_exception=RuntimeError(reason))


def test_stop_if_executor_failed_names_the_executor_and_its_cause():
    executors = {"alf_sampler_executor": SimpleNamespace(bad_state_is_set=False), "alf_ML_executor": dead("node failure")}
    with pytest.raises(RuntimeError, match="alf_ML_executor.*node failure"):
        stop_if_executor_failed(SimpleNamespace(executors=executors))


@pytest.mark.parametrize(
    "executors",
    [
        {"alf_ML_executor": SimpleNamespace(bad_state_is_set=False)},
        {"_parsl_internal": SimpleNamespace()},
        {"alf_QM_executor": SimpleNamespace(bad_state_is_set=False), "alf_QM_standby_executor": dead()},
    ],
    ids=["healthy", "thread_executor_has_no_state", "dead_standby"],
)
def test_stop_if_executor_failed_lets_a_working_run_continue(executors):
    stop_if_executor_failed(SimpleNamespace(executors=executors))


def coordinator_tasks():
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
                target_queued_QM=2, save_h5_threshold=3, maximum_completed_QM=8)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "ready,trained",
    [(lambda status: True, False), (lambda status: status["current_model_id"] >= 0, True)],
    ids=["bootstrap_loop", "active_learning_loop"],
)
def test_coordinator_stops_with_status_saved_when_an_executor_dies(tmp_path, monkeypatch, ready, trained):
    real_check, saved = stop_if_executor_failed, []

    def check_after_comparing_status(dfk):
        status_on_disk = json.loads((tmp_path / "status.json").read_text())
        saved.append(status_on_disk == sys._getframe(1).f_globals["status"])
        real_check(dfk)

    monkeypatch.setattr(parsl_tasks, "stop_if_executor_failed", check_after_comparing_status)

    def kill_ml_executor_when_ready(status):
        if ready(status):
            executor = parsl.dfk().executors["alf_ML_executor"]
            executor.bad_state_is_set, executor.executor_exception = True, RuntimeError("all blocks failed")
        return False

    with pytest.raises(RuntimeError, match="alf_ML_executor.*all blocks failed"):
        run_alf_driver(tmp_path, monkeypatch, **coordinator_tasks(), stop_when=kill_ml_executor_when_ready)
    assert saved and all(saved), "status must be saved before stopping"
    final = json.loads((tmp_path / "status.json").read_text())
    assert (final["current_model_id"] >= 0) == trained, "the check must fire in the loop where the executor died"
