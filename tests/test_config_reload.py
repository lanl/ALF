"""Editing the configuration files while a run goes on.

The coordinator reads them on every pass of its loop. An edit it can work with applies to new tasks, one that would end
the run is refused, and a setting it reads only at startup keeps its starting value.
"""

import json

import pytest
from parsl import python_app

from alframework.tools.preflight import MasterStartupSettings, check_loop_settings
from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

REFUSED = "the run keeps its previous configuration"
LIMITS = {"parallel_samplers": 4, "target_queued_QM": 4, "minimum_QM": 0}


@pytest.mark.parametrize("name", ["parallel_samplers", "target_queued_QM", "minimum_QM", "maximum_completed_QM"])
@pytest.mark.parametrize("value", ["4", None, [4], True, float("nan")])
def test_a_limit_the_loop_compares_with_a_count_must_be_a_number(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a number of structures; received"):
        check_loop_settings({**LIMITS, name: value})


@pytest.mark.parametrize("name", LIMITS)
def test_a_missing_limit_is_named(name):
    with pytest.raises(ValueError, match=f"needs {name}"):
        check_loop_settings({key: value for key, value in LIMITS.items() if key != name})


@pytest.mark.parametrize("every", [0, -1, "10", None])
def test_update_plots_every_must_be_positive(every):
    with pytest.raises(ValueError, match="update_plots_every must be a finite positive number"):
        check_loop_settings({**LIMITS, "update_plots_every": every})


def test_limits_that_work_are_accepted():
    check_loop_settings(LIMITS)
    check_loop_settings({"parallel_samplers": 0, "target_queued_QM": 1e3, "minimum_QM": -1,
                         "maximum_completed_QM": float("inf"), "update_plots_every": 5})


@pytest.mark.parametrize("name", ["parallel_samplers", "target_queued_QM"])
def test_a_limit_that_would_leave_a_new_run_idle_is_refused_at_startup_only(name):
    check_loop_settings(LIMITS, starting=True)
    with pytest.raises(ValueError, match=f"{name} is 0, so the run would never build a structure.*To pause a run"):
        check_loop_settings({**LIMITS, name: 0}, starting=True)
    check_loop_settings({**LIMITS, name: 0})


def test_a_path_fixed_at_startup_keeps_the_directory_derived_from_it(capsys):
    """load_config_file derives h5_dir from h5_path, and trainers read h5_dir."""
    startup = MasterStartupSettings({"master_directory": "/run/", "h5_path": "/run/h5/data-{:04d}.h5",
                                     "h5_dir": "/run/h5/", "parallel_samplers": 4})
    edited = {"master_directory": "/run/", "h5_path": "/run/other/data-{:04d}.h5", "h5_dir": "/run/other/",
              "maximum_stored_labels": 10, "parallel_samplers": 8}
    for _ in range(2):
        assert startup.restore(edited) == {"master_directory": "/run/", "h5_path": "/run/h5/data-{:04d}.h5",
                                           "h5_dir": "/run/h5/", "parallel_samplers": 8}
    output = capsys.readouterr().out
    assert output.count("'h5_path': it is fixed at startup") == output.count("'maximum_stored_labels': it is") == 1
    with pytest.raises(ValueError, match="the run started with '/run/'"):
        startup.restore({**edited, "master_directory": None})


class Edits:
    """Applies one edit per loop pass and checks, a pass later, what the coordinator said about it."""

    def __init__(self, run_dir, capsys, edits):
        self.run_dir, self.capsys, self.edits, self.started = run_dir, capsys, list(edits), False
        self.expected = None

    def __call__(self, status):
        output = self.capsys.readouterr().out
        if status["current_model_id"] < 0:
            return False
        if not self.started:
            self.originals = {name: (self.run_dir / f"{name}.json").read_text() for name in ("master", "sampler")}
            self.started = True
        elif self.expected is None:  # The files are as they were at startup.
            assert REFUSED not in output and "Ignoring" not in output, output
        else:
            assert self.expected in output, f"{self.expected!r} not in:\n{output}"
        for name, text in self.originals.items():
            (self.run_dir / f"{name}.json").write_text(text)
        if self.expected is not None or not self.edits:
            self.expected = None
            return not self.edits
        name, changes, self.expected = self.edits.pop(0)
        config = {**json.loads(self.originals[name]), **changes}
        config = {key: value for key, value in config.items() if value is not ...}
        (self.run_dir / f"{name}.json").write_text(json.dumps(config))
        return False


@pytest.mark.integration
@pytest.mark.slow
def test_a_running_coordinator_survives_edits_that_it_cannot_use(tmp_path, monkeypatch, capsys):
    checked, temperatures = [], []

    def validate(config, master_config):
        checked.append(config)
        if config.get("temperature") == 0:
            raise ValueError("temperature must be positive.")

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object, temperature):
        temperatures.append(temperature)
        return molecule_object

    sampler.func.validate_config = validate
    edits = [
        ("master", {"parallel_samplers": "2"}, "parallel_samplers must be a number of structures; received '2'."),
        ("master", {"target_queued_QM": ...}, "needs target_queued_QM"),
        ("master", {"update_plots_every": 0}, "update_plots_every must be"),
        ("master", {"master_directory": None}, 'master_directory must be "pwd" or the path'),
        ("master", {"master_directory": ...}, "master_directory is None, but the run started with"),
        ("sampler", {"temperature": ...}, "Required input parameter temperature of sampler"),
        ("sampler", {"temperature": 0}, "temperature must be positive."),
        ("master", {"status_path": ...}, "Ignoring the reloaded master setting 'status_path'"),
        ("master", {"h5_path": "elsewhere/data-{:04d}.h5"}, "Ignoring the reloaded master setting 'h5_path'"),
        ("master", {"QM_task": "mock.other"}, "Ignoring the reloaded master setting 'QM_task'"),
        ("master", {"maximum_stored_labels": 5}, "Ignoring the reloaded master setting 'maximum_stored_labels'"),
        ("sampler", {"temperature": 400}, ""),
    ]
    run = run_alf_driver(tmp_path, monkeypatch, **dict(restart_tasks(tmp_path, []), sampler=sampler), **LOOP,
                         sampler_config={"temperature": 300}, scaling={"label_storage_batch_size": 2},
                         stop_when=Edits(tmp_path, capsys, edits))
    assert run.status["current_h5_id"] >= 1 and not (tmp_path / "elsewhere").exists()
    assert len(checked) < 2 * len(edits) + 3, "a task's own check runs after an edit, not on every pass"
    assert 0 not in temperatures and set(temperatures) <= {300, 400}


@pytest.mark.integration
@pytest.mark.slow
def test_an_edit_the_coordinator_can_use_reaches_new_tasks(tmp_path, monkeypatch, capsys):
    temperatures = []

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object, temperature):
        temperatures.append(temperature)
        return molecule_object

    def edit(status):
        (tmp_path / "sampler.json").write_text(json.dumps({"temperature": 400}))
        return 400 in temperatures

    run_alf_driver(tmp_path, monkeypatch, **dict(restart_tasks(tmp_path, []), sampler=sampler), **LOOP,
                   sampler_config={"temperature": 300}, stop_when=edit, timeout=30)
    assert REFUSED not in capsys.readouterr().out
