"""Shared ALF helpers for schedules, configuration, HDF5 storage, and Parsl tasks."""

import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
from ase import Atoms

from alframework.tools.annealing import annealing_schedule
from alframework.tools.config import load_config_file
from alframework.tools.data_shards import compute_empirical_formula, store_current_data
from alframework.tools.geometry import random_rotation_matrix
from alframework.tools.label_validation import system_checker
from alframework.tools.molecules import MoleculesObject
from alframework.tools.parsl_tasks import ParslTaskQueue, is_final_task
from tests.helpers.fakes import FakeTask


def test_the_task_queue_keeps_its_lowercase_name():
    from alframework.tools import parsl_tasks

    assert parsl_tasks.parsl_task_queue is ParslTaskQueue


@pytest.mark.parametrize(
    "t, amp, expected",
    [(0.0, 0.0, 100.0), (5.0, 0.0, 200.0), (10.0, 0.0, 300.0), (1.0, 50.0, 170.0)],
    ids=["start", "midpoint", "end", "with_oscillation"],
)
def test_annealing_ramps_with_optional_oscillation(t, amp, expected):
    assert annealing_schedule(t=t, tmax=10.0, amp=amp, per=2.0, srt=100.0, end=300.0) == pytest.approx(expected)


def test_empirical_formula_is_sorted_with_counts():
    assert compute_empirical_formula(["H", "O", "H", "C"]) == "C01_H02_O01"


@pytest.mark.science
def test_random_rotation_is_orthogonal():
    rotation = random_rotation_matrix(randnums=np.array([0.25, 0.5, 0.75]))

    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.isclose(abs(np.linalg.det(rotation)), 1.0)


def test_system_checker_spots_bad_data():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])
    results = {"energy": np.array([-1.0])}
    for identifier in ({"moleculeid": "h2"}, "h2"):
        for sequence_type in (list, tuple):
            assert system_checker(sequence_type((identifier, atoms, results)))
    molecule_object = MoleculesObject(atoms.copy(), "h2")
    molecule_object.store_results(results)
    assert system_checker(molecule_object)
    assert not system_checker([{"moleculeid": "bad"}, atoms, {"forces": np.array([np.nan])}], kill_on_fail=False)
    molecule_object.store_results({"forces": np.array([np.nan])})
    invalid_systems = [
        molecule_object,
        [{}, atoms, {}],
        [{"moleculeid": 1}, atoms, {}],
        ["h2", None, {}],
        ["h2", atoms, []],
    ]
    for system in invalid_systems:
        assert not system_checker(system, kill_on_fail=False, print_error=False)
        with pytest.raises(RuntimeError):
            system_checker(system, print_error=False)


def test_config_paths_become_absolute(tmp_path):
    config_path = tmp_path / "master.json"
    config_path.write_text(
        json.dumps(
            {
                "master_directory": "pwd",
                "scratch_dir": "scratch",
                "model_path": "models/model-{:04d}",
                "absolute_dir": "/already/absolute",
            }
        )
    )

    config = load_config_file(str(config_path))

    assert config["master_directory"].endswith("/")
    assert config["scratch_dir"].endswith("/scratch")
    assert config["model_path"].endswith("/models/model-{:04d}")
    assert config["model_dir"].endswith("/models/")
    assert config["absolute_dir"] == "/already/absolute"


def test_unset_directories_load_and_task_configs_share_the_masters_base(tmp_path, monkeypatch):
    from alframework.tools.config import load_workflow_configs

    (tmp_path / "master.json").write_text(json.dumps({"QM_config_path": "qm.json", "h5_dir": "data"}))
    (tmp_path / "qm.json").write_text(json.dumps({"QM_scratch_dir": "scratch", "h5_test_dir": None}))
    monkeypatch.chdir(tmp_path)
    configs = load_workflow_configs("master.json", required=False)
    assert configs.master["h5_dir"] == f"{tmp_path}/data"
    assert configs.QM["QM_scratch_dir"] == f"{tmp_path}/scratch" and configs.QM["h5_test_dir"] is None
    run = tmp_path / "run"
    run.mkdir()
    (run / "qm.json").write_text(json.dumps({"QM_scratch_dir": "scratch"}))
    (run / "master.json").write_text(json.dumps({"QM_config_path": "qm.json"}))
    assert load_workflow_configs(str(run / "master.json"), base=str(run), required=False).QM["QM_scratch_dir"] \
        == f"{run}/scratch"


@pytest.mark.science
def test_only_converged_frames_are_saved(tmp_path):
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.7, 0.7], [0.0, -0.7, 0.7]],
        cell=[[8.0, 0.0, 0.0], [2.0, 9.0, 0.0], [1.0, 3.0, 10.0]],
        pbc=True,
    )
    molecule = MoleculesObject(atoms, "water-0")
    molecule.store_results({"energy": -1.5, "forces": np.arange(9).reshape(3, 3)})
    molecule.set_converged_flag(True)

    # A second frame joins the first one's group, in a skewed cell of its own.
    other_cell = np.array([[8.5, 0.0, 0.0], [-1.0, 9.5, 0.0], [2.5, 0.5, 10.5]])
    second = MoleculesObject(atoms.copy(), "water-1")
    second.get_atoms().set_cell(other_cell)
    second.store_results({"energy": -2.5, "forces": np.arange(9, 18).reshape(3, 3)})
    second.set_converged_flag(True)

    unconverged = MoleculesObject(atoms.copy(), "skip-me")
    unconverged.store_results({"energy": 0.0, "forces": np.zeros((3, 3))})
    unconverged.set_converged_flag(False)

    h5_path = tmp_path / "data.h5"
    store_current_data(
        str(h5_path),
        [molecule, second, unconverged],
        {"energy": ["energy", "system", 2.0], "forces": ["forces", "atomic", 0.5]},
    )

    with h5py.File(h5_path, "r") as h5:
        assert list(h5.keys()) == ["H02_O01"]
        group = h5["H02_O01"]
        assert [item.decode("utf-8") for item in group["species"][()]] == ["H", "H", "O"]
        assert [item.decode("utf-8") for item in group["_id"][()]] == ["water-0", "water-1"]
        np.testing.assert_allclose(group["energy"][()], [-3.0, -5.0])
        # Atoms are stored sorted (H, H, O); positions and forces move with them, and forces take their multiplier.
        np.testing.assert_allclose(group["coordinates"][0], atoms.positions[[1, 2, 0]])
        np.testing.assert_allclose(group["forces"][0], 0.5 * np.arange(9).reshape(3, 3)[[1, 2, 0]])
        np.testing.assert_allclose(group["forces"][1], 0.5 * np.arange(9, 18).reshape(3, 3)[[1, 2, 0]])
        np.testing.assert_allclose(group["cell"][()], [atoms.cell.array, other_cell])  # Rows are lattice vectors.


def test_store_current_data_returns_only_converged_structures(tmp_path):
    converged, unconverged = (MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]), name) for name in "ab")
    for molecule in (converged, unconverged):
        molecule.store_results({"energy": -1.0, "forces": np.zeros((2, 3))})
    converged.set_converged_flag(True)
    unconverged.set_converged_flag(False)
    properties = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}
    assert store_current_data(str(tmp_path / "labels.h5"), [converged, unconverged], properties) == 1


def test_nonperiodic_frames_are_saved_without_a_cell(tmp_path):
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], cell=[20.0] * 3)
    molecule = MoleculesObject(atoms, "sample")
    molecule.store_results({"energy": -1.0, "forces": np.arange(9.0).reshape(3, 3)})
    molecule.set_converged_flag(True)

    h5_path = tmp_path / "data.h5"
    store_current_data(
        str(h5_path), [molecule], {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}
    )

    with h5py.File(h5_path, "r") as h5:
        group = h5["H02_O01"]
        assert "cell" not in group
        assert group["coordinates"].shape == (1, 3, 3)


def test_parsl_queue_counts_each_status():
    queue = ParslTaskQueue()
    queue.add_task(FakeTask("exec_done", done=True))
    queue.add_task(FakeTask("exec_done", done=False))
    queue.add_task(FakeTask("running", done=False, running=True))
    queue.add_task(FakeTask("failed", done=True))

    assert queue.get_number() == 4
    assert queue.get_completed_number() == 3
    assert queue.get_running_number() == 1
    assert queue.get_exec_done_number() == 1
    assert queue.get_failed_number() == 1
    assert queue.get_queued_number() == 0
    assert queue.get_task_status() == ["exec_done", "exec_done", "running", "failed"]

    for status in ("exec_done", "memo_done", "failed", "dep_fail"):
        assert is_final_task(FakeTask(status, done=False))
    for status in ("pending", "launched", "running", "joining", "running_ended", "fail_retryable", "unknown"):
        assert not is_final_task(FakeTask(status, done=False))


def test_parsl_queue_collects_finished_results():
    queue = ParslTaskQueue()
    queue.add_task(FakeTask("running", result="keep", done=False, running=True))
    queue.add_task(FakeTask("exec_done", result="done", done=True))
    queue.add_task(FakeTask("memo_done", result="memoized", done=True))
    queue.add_task(FakeTask("failed", exception=RuntimeError("task failed")))
    queue.add_task(FakeTask("dep_fail", result="drop", done=True))
    intermediate_statuses = ["pending", "launched", "joining", "running_ended", "fail_retryable"]
    for status in intermediate_statuses:
        queue.add_task(FakeTask(status, result="keep", done=False))

    assert queue.get_failed_number() == 2

    results, failed = queue.get_task_results()

    assert sorted(results) == ["done", "memoized"]
    assert failed == 2
    assert queue.get_number() == 1 + len(intermediate_statuses)
    assert queue.get_task_status() == ["running"] + intermediate_statuses


def test_alframework_modules_compile_without_syntax_warnings():
    """Invalid escape sequences warn today and become errors in a future Python."""
    for path in (Path(__file__).resolve().parents[1] / "alframework").rglob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(path.read_text(), str(path), "exec")


# ---- Total charge and spin multiplicity in shards ----

STATE_PROPERTIES = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}


def charged(name, atoms, **state):
    molecule = MoleculesObject(atoms.copy(), name)
    molecule.store_results({"energy": -1.0, "forces": np.zeros((len(atoms), 3))})
    molecule.set_converged_flag(True)
    if state:
        molecule.update_metadata(state)
    return molecule


HYDROXIDE = Atoms("OH", positions=[[0, 0, 0], [0.97, 0, 0]])
WATER_MOLECULE = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


def test_shards_store_charge_and_spin_when_any_structure_records_them(tmp_path):
    from alframework.tools.data_shards import store_current_data

    store_current_data(str(tmp_path / "data-0000.h5"), [
        charged("anion", HYDROXIDE, charge=-1), charged("radical", HYDROXIDE, mult=2),
        charged("plain", HYDROXIDE), charged("water", WATER_MOLECULE)], STATE_PROPERTIES)
    with h5py.File(tmp_path / "data-0000.h5") as handle:
        rows = {name.decode(): (int(charge), int(mult)) for group in handle.values()
                for name, charge, mult in zip(group["_id"][()], group["total_charge"][()],
                                              group["spin_multiplicity"][()], strict=True)}
    assert rows == {"anion": (-1, 1), "radical": (0, 2), "plain": (0, 1), "water": (0, 1)}


def test_shards_without_charge_or_spin_metadata_are_unchanged(tmp_path):
    from alframework.tools.data_shards import store_current_data

    store_current_data(str(tmp_path / "data-0000.h5"), [charged("water", WATER_MOLECULE)], STATE_PROPERTIES)
    with h5py.File(tmp_path / "data-0000.h5") as handle:
        assert sorted(handle["H02_O01"]) == ["_id", "coordinates", "energy", "forces", "species"]


def test_hippynn_reads_shards_that_differ_in_charge_spin_and_topology_columns(tmp_path):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB
    from alframework.tools.data_shards import store_current_data

    store_current_data(str(tmp_path / "data-0000.h5"), [charged(f"w{i}", WATER_MOLECULE) for i in range(3)],
                       STATE_PROPERTIES)
    described = [charged(f"c{i}", WATER_MOLECULE, charge=0, mult=1) for i in range(3)]
    for molecule in described:
        molecule.get_atoms().set_array("topology_atom_ids", np.arange(3))
    store_current_data(str(tmp_path / "data-0001.h5"), described, STATE_PROPERTIES)
    schema = dict(species_key="species", coordinates_key="coordinates", atom_keys=("coordinates", "forces"))
    database = ALFPyAniDirectoryDB(directory=str(tmp_path), allow_unfound=True, quiet=True, seed=0, inputs=None,
                                   targets=None, **schema)
    assert len(database.arr_dict["energy"]) == 6
    assert not {"total_charge", "topology_atom_ids"} & set(database.arr_dict), "they aren't training targets"


def git_checkout(path):
    import subprocess
    path.mkdir()
    (path / 'tracked.txt').write_text('first\n')
    for command in (['init', '-q'], ['add', 'tracked.txt'],
                    ['-c', 'user.name=ALF', '-c', 'user.email=alf@example.invalid', 'commit', '-q', '-m', 'first']):
        subprocess.run(['git', '-C', str(path), *command], check=True, capture_output=True)
    return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_provenance_reads_the_commit_of_a_git_checkout(tmp_path, monkeypatch):
    import alframework
    from alframework.tools import provenance

    commit = git_checkout(tmp_path / 'checkout')
    monkeypatch.setattr(provenance, 'CHECKOUT', tmp_path / 'checkout')
    assert provenance.alf_source() == {'alf_version': alframework.__version__, 'alf_commit': commit,
                                       'alf_uncommitted_changes': False}
    (tmp_path / 'checkout' / 'tracked.txt').write_text('changed\n')
    assert provenance.alf_source()['alf_uncommitted_changes'] is True
    assert provenance.describe(provenance.alf_source()) == (
        f'ALF {alframework.__version__} (commit {commit[:12]}, with uncommitted changes)')


def test_provenance_of_an_installed_copy_is_its_version(tmp_path, monkeypatch):
    import alframework
    from alframework.tools import provenance

    monkeypatch.setattr(provenance, 'CHECKOUT', tmp_path)
    assert provenance.alf_source() == {'alf_version': alframework.__version__}
    assert provenance.describe(provenance.alf_source()) == f'ALF {alframework.__version__}'


def test_the_package_version_is_the_one_setup_installs(monkeypatch):
    import runpy
    import sys
    import types

    import alframework

    # A stand-in setuptools records what setup.py would install; pip builds with its own, so it may not be installed.
    installed = {}
    setuptools = types.ModuleType('setuptools')
    setuptools.setup = installed.update
    setuptools.find_packages = lambda **kwargs: []
    monkeypatch.setitem(sys.modules, 'setuptools', setuptools)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    runpy.run_path('setup.py')
    assert installed['version'] == alframework.__version__
