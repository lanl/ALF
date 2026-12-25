"""What the dynamics engines preserve, and what they need in order to run.

Kept apart from test_dynamics_engines.py, which skips entirely without torch, so that the torch-free
checks here still run. The LAMMPS engine's tests here drive a stand-in for its LAMMPS child process
(tests/helpers/lammps_worker.py), so they need neither LAMMPS nor HIPPYNN.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.io import read

from alframework.samplers.engines import alchemi
from alframework.samplers.engines.lammps import (LammpsEngine, LammpsEnsemble, _child_environment,
                                                 lammps_settings, langevin_damping_ps, metal_timestep,
                                                 metal_velocities)
from tests.helpers.engines import Tether, engine_class


def test_starting_state_survives_the_engine(engine_name):
    atoms = Atoms(
        "OH2",
        positions=[[0.2, 0.1, 0.3], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]],
        cell=[[8.0, 0.0, 0.0], [0.4, 7.0, 0.0], [0.3, 0.2, 6.0]],
        pbc=True,
    )
    velocities = np.array([[0.01, -0.02, 0.03], [-0.04, 0.01, 0.02], [0.02, 0.03, -0.01]])
    masses = atoms.get_masses()[:, None]
    velocities -= (masses * velocities).sum(axis=0) / masses.sum()  # The engines hold the center of mass at rest.
    atoms.set_velocities(velocities)
    energy = atoms.get_kinetic_energy()
    engine = engine_class(engine_name)(
        [atoms.copy()], [Tether(0.0), Tether(0.0)], 0.25, [0.0], [np.random.RandomState(5)], friction=0.0
    )
    np.testing.assert_allclose(engine.atoms(0).get_velocities(), velocities, rtol=1e-14, atol=1e-14)
    assert engine.atoms(0).get_kinetic_energy() == pytest.approx(energy, rel=1e-14)
    engine.scale_cell(0, 1.1)
    np.testing.assert_allclose(engine.atoms(0).cell.array, atoms.cell.array * 1.1)
    np.testing.assert_allclose(engine.atoms(0).get_velocities(), velocities, rtol=1e-14, atol=1e-14)
    assert not engine.step([0], 3)
    engine.finish(0)
    frozen = engine.atoms(0).positions.copy()
    assert engine.step([], 2) == {}
    np.testing.assert_array_equal(engine.atoms(0).positions, frozen)


def test_packed_engines_refuse_constraints_other_than_fixed_atoms(engine_name):
    from ase.constraints import FixBondLength

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(NotImplementedError, match="only supports ASE FixAtoms"):
        engine_class(engine_name)([atoms], [Tether(1.0), Tether(2.0)], 0.1, [0.0], [np.random.RandomState(0)])


def test_packed_engines_refuse_a_trajectory_with_every_atom_fixed(engine_name):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    with pytest.raises(ValueError, match="at least one mobile atom"):
        engine_class(engine_name)([atoms], [Tether(1.0), Tether(2.0)], 0.1, [0.0], [np.random.RandomState(0)])


@pytest.mark.parametrize("unsupported", ["0.1.0", "0.4.0"])
def test_unsupported_alchemi_version_is_rejected(monkeypatch, unsupported):
    monkeypatch.setattr(alchemi, "version", lambda name: unsupported)
    with pytest.raises(ImportError, match="0.2.0"):
        alchemi.require_alchemi()


@pytest.mark.slow
def test_ase_engine_runs_without_torch():
    script = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','torch_sim','nvalchemi','nvalchemiops','warp'}:
   raise ImportError('Optional engine blocked: '+fullname)
sys.meta_path.insert(0,Block())
from alframework.samplers.engines.factory import make_engine
from alframework.samplers.engines.packed import PackedState
from tests.helpers.fakes import spring_ensemble
from ase import Atoms
import numpy as np
engine=make_engine('ase',[Atoms('H2',positions=[[0,0,0],[1,0,0]])],spring_ensemble(),.1,[0.],
                   [np.random.RandomState(0)])
assert not engine.step([0],1)
assert 'torch' not in sys.modules
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


ROOT = Path(__file__).resolve().parents[1]


class FreeFlightLammps(LammpsEngine):
    worker_module = "tests.helpers.lammps_worker"


@pytest.fixture
def free_flight(monkeypatch):
    """Build the LAMMPS engine around the stand-in child process, which moves atoms at constant velocity."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))

    def build(atoms, dt=0.5):
        return FreeFlightLammps([atoms], LammpsEnsemble(()), dt, [300.0], [np.random.RandomState(0)])

    return build


def moving_water():
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    atoms.set_velocities([[0.001, 0.0, 0.0], [0.0, -0.002, 0.0], [0.0, 0.0, 0.003]])
    return atoms


def test_lammps_child_sees_only_the_assigned_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,GPU-example")
    assert _child_environment("cuda:1")["CUDA_VISIBLE_DEVICES"] == "GPU-example"
    assert _child_environment("cuda")["CUDA_VISIBLE_DEVICES"] == "5"
    assert _child_environment("cpu")["CUDA_VISIBLE_DEVICES"] == ""
    with pytest.raises(ValueError, match="outside"):
        _child_environment("cuda:2")


@pytest.mark.science
def test_lammps_converts_timestep_velocity_damping_to_metal_units():
    assert metal_timestep(0.5) == pytest.approx(5e-4)  # fs to ps
    assert metal_velocities(1 / units.fs) == pytest.approx(1000.0)  # 1 Angstrom/fs is 1000 Angstrom/ps
    assert langevin_damping_ps(0.002 / units.fs) == pytest.approx(0.5)  # 0.002 per fs damps in 500 fs


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_writes_frames_at_the_trajectory_interval(free_flight, tmp_path):
    atoms = moving_water()
    engine = free_flight(atoms)
    try:
        engine.attach_trajectory(0, str(tmp_path / "trajectory.traj"), 3)
        assert engine.step([0], 7) == {}
        assert engine._call("recorded_chunks") == [3, 3, 1]
        # Velocities come back in ASE units, and positions after 7 steps of 0.5 fs.
        np.testing.assert_allclose(engine.atoms(0).get_velocities(), atoms.get_velocities(), rtol=1e-12)
        expected = atoms.positions + atoms.get_velocities() * 7 * 0.5 * units.fs
        np.testing.assert_allclose(engine.atoms(0).positions, expected, rtol=1e-12)
    finally:
        engine.close()
    frames = read(tmp_path / "trajectory.traj", index=":")
    assert len(frames) == 3  # steps 0, 3 and 6
    assert all(not frame.constraints for frame in frames)


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_reports_a_dead_worker_as_a_failed_trajectory(free_flight):
    engine = free_flight(moving_water())
    engine._call("recorded_chunks")  # The child process starts on first use.
    engine._process.kill()
    engine._process.wait(timeout=10)
    failures = engine.step([0], 1)
    assert "exited during advance" in str(failures[0])
    assert engine.steps == [0]
    engine.finish(0)
    engine.close()
    assert engine._process is None


def test_lammps_refuses_cells_periodic_along_only_some_axes():
    slab = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[4, 4, 4], pbc=[True, True, False])
    with pytest.raises(ValueError, match="periodic along all three axes"):
        LammpsEngine([slab], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)])


def test_lammps_takes_fix_atoms_only_and_keeps_it_on_frames():
    from ase.constraints import FixCartesian

    atoms = Atoms("H3", positions=[[0, 0, 0], [0.74, 0, 0], [0, 0.74, 0]], cell=[[4, 0, 0], [2, 4, 0], [0, 0, 4]],
                  pbc=True)
    atoms.set_constraint(FixAtoms(indices=[0]))
    engine = LammpsEngine([atoms], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)])
    assert engine._settings["fixed"] == [0]
    assert [type(constraint) for constraint in engine.snapshot(0).constraints] == [FixAtoms]
    atoms.set_constraint(FixCartesian(0, mask=[True, False, False]))
    with pytest.raises(NotImplementedError, match="only supports ASE FixAtoms"):
        LammpsEngine([atoms], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)])
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2]))
    with pytest.raises(ValueError, match="at least one atom"):
        LammpsEngine([atoms], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)])


def test_lammps_frame_rotates_a_triclinic_cell_and_back():
    from alframework.samplers.engines._lammps_worker import Frame

    cell = [[3.0, 0.4, 0.2], [-1.4, 2.9, 0.1], [0.3, -0.2, 4.1]]
    atoms = Atoms("H3", positions=[[0.1, 0.2, 0.3], [5.0, -2.0, 1.0], [-1.0, 7.0, 9.0]], cell=cell, pbc=True)
    frame = Frame(atoms, padding=1.0)
    lower = frame.cell
    assert np.allclose(np.triu(lower, 1), 0) and np.all(np.diag(lower) > 0)
    assert "prism" in frame.commands[1]
    # Inside the LAMMPS box, and back to ASE's positions with the image flags.
    fractions = np.linalg.solve(lower.T, frame.positions.T).T
    assert np.all((fractions >= -1e-12) & (fractions < 1))
    np.testing.assert_allclose(frame.to_ase(frame.positions + frame.images @ lower), atoms.positions, atol=1e-12)
    vectors = np.random.default_rng(0).normal(size=(4, 3))
    np.testing.assert_allclose(frame.to_ase(frame.to_lammps(vectors)), vectors, atol=1e-12)
    # The same lattice: LAMMPS's box vectors are lattice vectors of the rotated cell.
    rotated = frame.to_lammps(np.asarray(cell))
    np.testing.assert_allclose(np.round(np.linalg.solve(rotated.T, lower.T)), np.linalg.solve(rotated.T, lower.T),
                               atol=1e-9)
    orthorhombic = Frame(Atoms("H", positions=[[5.0, 1.0, 1.0]], cell=[4, 4, 4], pbc=True), padding=1.0)
    assert "block 0 4.0 0 4.0 0 4.0" in orthorhombic.commands[1]
    np.testing.assert_array_equal(orthorhombic.rotation, np.eye(3))


@pytest.mark.parametrize("command", ["run 100", "  Pair_style lj/cut 2.5", "delete_atoms group all"])
def test_lammps_refuses_commands_that_alf_owns(command):
    with pytest.raises(ValueError, match="ALF sets up the box, atoms and potential"):
        lammps_settings({"lammps": {"commands": ["fix field all efield 0.0 0.0 0.1", command]}})


@pytest.mark.parametrize("command, message", [
    ("fix baro all npt temp 300 300 0.1 iso 1 1 1", "changes the box"),
    ("fix baro all nph/kk iso 1 1 1", "changes the box"),
    ("fix grow all deform 1 x scale 1.1", "changes the box"),
    ("fix relax all box/relax iso 0.0", "changes the box"),
    ("fix p all press/berendsen iso 1 1 1", "changes the box"),
    ("fix thermo all nvt temp 300 300 0.1", "already integrates"),
    ("fix twice all nve", "already integrates"),
    ("fix body all rigid/small molecule", "already integrates"),
])
def test_lammps_refuses_fixes_that_change_the_box_or_integrate(command, message):
    with pytest.raises(ValueError, match=message):
        lammps_settings({"lammps": {"commands": [command]}})


def test_lammps_accepts_thermostats_that_dont_integrate():
    commands = ["fix t all temp/csvr ${alf_temperature} ${alf_temperature} 0.1 ${alf_seed}",
                "fix b all temp/berendsen 300 300 0.1", "fix l all langevin/kk 300 300 0.1 1",
                "fix field all efield 0 0 0.1"]
    assert lammps_settings({"lammps": {"commands": commands}})["commands"] == commands


def test_lammps_needs_an_observer_for_members_other_than_hippynn():
    mace = {"lammps": {"mliap_member": "alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member"}}
    with pytest.raises(ValueError, match="needs ase_calculator or batched_calculator"):
        LammpsEngine.validate_settings(mace, "single")
    LammpsEngine.validate_settings({**mace, "batched_calculator": "some.loader"}, "single")
    LammpsEngine.validate_settings({}, "single")


@pytest.mark.parametrize("sampler, ml, refused", [
    ({"lammps": {"kokkos": True}}, {}, True), ({"device": "cuda:1"}, {}, True), ({"device": "cpu"}, {}, False),
    ({}, {}, False), ({"device": "cuda"}, {"cell_key": None}, False),
    ({"device": "cuda"}, {"electrostatics_flag": False}, False),
])
def test_lammps_refuses_at_startup_to_train_periodic_charge_models_it_would_run_with_kokkos(sampler, ml, refused):
    from alframework.tools.sampler_coordinator import check_trained_models

    sampler = {"driver": {"strategy": "single", "engine": "lammps"}, **sampler}
    ml = {"electrostatics_flag": True, "cell_key": "cell", **ml}
    if not refused:
        check_trained_models(sampler, ml)
        return
    with pytest.raises(ValueError, match="electrostatics_flag.*periodic data.*without lammps.kokkos"):
        check_trained_models(sampler, ml)
    check_trained_models({**sampler, "driver": {"strategy": "single", "engine": "ase"}, "lammps": None}, ml)


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_passes_scoring_and_force_atoms_to_its_child(free_flight):
    engine = free_flight(moving_water())
    try:
        engine.set_force_atom_indices([np.array([1])])
        observed = engine.observe(0)["prediction"]
        physical = engine.observe_physical(0)["prediction"]
    finally:
        engine.close()
    assert (observed["scored"], observed["force_atom_indices"]) == (True, [1])
    assert physical["scored"] is False


def test_lammps_takes_only_atom_arrays_on_a_gpu():
    water = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    arrays = LammpsEnsemble((), atom_properties=(("d2_scores", "scores", "mean", 2),))
    scalars = LammpsEnsemble((), atom_properties=(("q", "charges", "mean", None),))
    FreeFlightLammps([water], arrays, 0.5, [300.0], [np.random.RandomState(0)], device="cuda:0").close()
    FreeFlightLammps([water], scalars, 0.5, [300.0], [np.random.RandomState(0)], device="cpu").close()
    with pytest.raises(ValueError, match="only d2_<name> arrays"):
        FreeFlightLammps([water], scalars, 0.5, [300.0], [np.random.RandomState(0)], device="cuda:0")


SCALAR = [("q", "charges", "mean", None)]
ARRAY = [("d2_scores", "scores", "mean", 2)]


@pytest.mark.parametrize("config, gpu, properties, message", [
    ({"api": ["cuda", "serial"], "precision": ["double"]}, False, [], "OpenMP or Serial"),
    ({"api": ["openmp"], "precision": ["mixed"]}, False, SCALAR, "double-precision"),
])
def test_lammps_refuses_kokkos_builds_that_cant_run_as_requested(config, gpu, properties, message):
    from alframework.samplers.engines._lammps_worker import check_kokkos_build

    with pytest.raises(RuntimeError, match=message):
        check_kokkos_build(config, gpu, properties)


@pytest.mark.parametrize("config, gpu, properties", [
    ({"api": ["serial"], "precision": ["double"]}, False, SCALAR),
    ({"api": ["openmp"], "precision": []}, False, SCALAR),  # Builds before KOKKOS precision options.
    ({"api": ["openmp"], "precision": ["mixed"]}, False, ARRAY),
    ({"api": ["cuda", "serial"], "precision": ["double"]}, True, ARRAY),
])
def test_lammps_accepts_kokkos_builds_that_can_run_as_requested(config, gpu, properties):
    from alframework.samplers.engines._lammps_worker import check_kokkos_build

    check_kokkos_build(config, gpu, properties)


@pytest.mark.parametrize("config, threads, requested, expected", [
    ({"api": ["openmp", "serial"]}, 8, None, 8),
    ({"api": ["openmp"]}, 4, 4, 4),
    ({"api": ["serial"]}, 8, None, 1),  # Inherited threads still go to the model.
    ({"api": ["serial"]}, 1, 1, 1),
])
def test_lammps_gives_kokkos_the_trajectory_threads_when_it_can_use_them(config, threads, requested, expected):
    from alframework.samplers.engines._lammps_worker import kokkos_threads

    assert kokkos_threads(config, threads, requested) == expected


def test_lammps_refuses_driver_threads_that_kokkos_cant_use():
    from alframework.samplers.engines._lammps_worker import kokkos_threads

    with pytest.raises(RuntimeError, match="driver.threads 4 under KOKKOS needs.*OpenMP"):
        kokkos_threads({"api": ["serial"]}, 4, 4)


def test_lammps_takes_driver_threads():
    sampler_config = {"driver": {"engine": "lammps", "threads": 3}}
    assert LammpsEnsemble.from_directory(_member_directory(), sampler_config).threads == 3


def _member_directory():
    import tempfile

    directory = Path(tempfile.mkdtemp())
    (directory / "model-0").mkdir()
    return directory


def test_lammps_child_keeps_the_launcher_gpu_mask_under_mpi(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert _child_environment("cuda:1", mpi=True)["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert _child_environment("cpu", mpi=True)["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_launches_its_child_under_parsl_mpi_prefix(free_flight, monkeypatch, tmp_path):
    import json

    record = tmp_path / "launched.json"
    monkeypatch.setenv("PARSL_MPI_PREFIX", f"{sys.executable} {ROOT / 'tests/helpers/fake_mpi_launcher.py'} {record}")
    engine = free_flight(moving_water())
    engine.attach_directory(0, tmp_path / "trajectory")
    try:
        assert not engine.step([0], 3)
        assert engine._call("recorded_chunks") == [3]
    finally:
        engine.close()
    command = json.loads(record.read_text())
    assert command[:3] == [sys.executable, "-m", "tests.helpers.lammps_worker"]
    assert command[-1] == "mpi"
    # The connection details are removed once the child connects.
    assert not Path(command[3]).exists()


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_workers_can_connect_concurrently_from_the_same_directory(free_flight, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("alframework.samplers.engines.lammps.WORKER_CONNECT_S", 10.0)
    start = Barrier(2)
    popen = subprocess.Popen

    def start_together(*args, **kwargs):
        start.wait(timeout=10)
        return popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", start_together)
    engines = [free_flight(moving_water()), free_flight(moving_water())]
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(engine.step, [0], 1) for engine in engines]
            assert [job.result(timeout=20) for job in jobs] == [{}, {}]
    finally:
        for engine in engines:
            engine.close()
    assert list(tmp_path.glob(".alf_lammps_connect*.json")) == []


class _Running:
    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


def _bare_engine(process):
    engine = LammpsEngine.__new__(LammpsEngine)
    engine._process = process
    return engine


def test_lammps_refuses_a_child_with_the_wrong_key():
    import socket
    import threading
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client

    server = socket.create_server(("127.0.0.1", 0))
    address = server.getsockname()[:2]

    def connect():
        try:
            Client(address, authkey=b"wrong key").close()
        except (AuthenticationError, EOFError, OSError):
            pass

    thread = threading.Thread(target=connect)
    thread.start()
    try:
        with pytest.raises(AuthenticationError):
            _bare_engine(_Running())._accept(server, os.urandom(32))
    finally:
        thread.join(timeout=10)
        server.close()


def test_lammps_stops_waiting_for_a_child_that_never_connects(monkeypatch):
    import socket

    from alframework.samplers.engines import lammps

    monkeypatch.setattr(lammps, "WORKER_POLL_S", 0.05)
    monkeypatch.setattr(lammps, "WORKER_CONNECT_S", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as server:
        with pytest.raises(RuntimeError, match="didn't connect within"):
            _bare_engine(_Running())._accept(server, b"key")
        with pytest.raises(RuntimeError, match="exited before connecting"):
            _bare_engine(_Running(1))._accept(server, b"key")


class _FakeChannel:
    def __init__(self, messages):
        self.messages, self.sent = list(messages), []

    def recv(self):
        if not self.messages:
            raise EOFError
        return self.messages.pop(0)

    def send(self, reply):
        self.sent.append(reply)


class _RankZero:
    """MPI.COMM_WORLD as rank 0 sees it, with another rank whose replies are ``others``."""
    rank = 0

    def __init__(self, others):
        self.others = list(others)

    def bcast(self, value, root=0):
        return value

    def gather(self, value, root=0):
        return [value, self.others.pop(0)]


class _Echo:
    def echo(self, value):
        return value


def test_lammps_rank_zero_answers_with_its_result_or_another_rank_failure():
    from alframework.samplers.engines._lammps_worker import _serve

    channel = _FakeChannel([("echo", (5,)), ("echo", (6,)), ("echo", (7,))])
    _serve(_Echo(), channel, _RankZero([(True, None), (False, "rank 1 traceback")]))
    # The second command failed on rank 1, so every rank stopped before the third.
    assert channel.sent == [(True, 5), (False, "rank 1 traceback")]


def test_sampler_resource_specification_needs_parsl_mpi_mode():
    from types import SimpleNamespace

    from alframework.tools.tasks import WithResourceSpecification, sampler_resource_specification

    master = {"sampler_resource_specification": {"num_nodes": 1, "num_ranks": 4}}
    assert sampler_resource_specification({}, {}) is None
    plain = {"alf_sampler_executor": SimpleNamespace(enable_mpi_mode=False)}
    with pytest.raises(ValueError, match="MPI mode"):
        sampler_resource_specification(master, plain)
    mpi = {"alf_sampler_executor": SimpleNamespace(enable_mpi_mode=True)}
    assert sampler_resource_specification(master, mpi) == {"num_nodes": 1, "num_ranks": 4}
    with pytest.raises(Exception, match="cores"):
        sampler_resource_specification({"sampler_resource_specification": {"cores": 4}}, mpi)

    from parsl import python_app

    class Kernel:
        def __init__(self):
            self.calls = []

        def submit(self, function, *, app_args, app_kwargs, **kwargs):
            self.calls.append(app_kwargs)
            return function(*app_args, **app_kwargs)

    kernel = Kernel()

    @python_app(executors=["alf_sampler_executor"])
    def app(molecule_objects):
        return molecule_objects

    @python_app(executors=["alf_sampler_executor"])
    def app_with_specification(parsl_resource_specification=None):
        return parsl_resource_specification

    app.data_flow_kernel = app_with_specification.data_flow_kernel = kernel
    specification = master["sampler_resource_specification"]
    task = WithResourceSpecification(app, specification)
    assert task(molecule_objects=[1]) == [1]
    assert task(molecule_objects=[2]) == [2]
    assert task.func is app.func
    assert kernel.calls[0] == {"parsl_resource_specification": specification, "molecule_objects": [1]}
    assert kernel.calls[0]["parsl_resource_specification"] is not kernel.calls[1]["parsl_resource_specification"]
    assert app(molecule_objects=[3]) == [3]
    assert WithResourceSpecification(app_with_specification, specification)() == specification


@pytest.mark.base_only
@pytest.mark.slow
def test_lammps_scales_the_cell_for_the_density_schedule(free_flight):
    from alframework.samplers.engines.lammps import LammpsEngine as Engine

    Engine.validate_settings({"end_dens": [0.9, 1.1], "driver": {"engine": "lammps"}}, "single")
    atoms = moving_water()
    atoms.set_cell([[6.0, 0, 0], [1.0, 6.0, 0], [0, 0, 6.0]])
    atoms.pbc = True
    engine = free_flight(atoms)
    try:
        engine.scale_cell(0, 1.1)  # Before the child starts, the starting structure scales.
        np.testing.assert_allclose(engine._initial.cell.array, 1.1 * atoms.cell.array)
        np.testing.assert_allclose(engine._initial.positions, 1.1 * atoms.positions)
        assert not engine.step([0], 1)
        engine.scale_cell(0, 0.5)
        np.testing.assert_allclose(engine.atoms(0).cell.array, 0.55 * atoms.cell.array)
        np.testing.assert_allclose(engine.snapshot(0).cell.array, 0.55 * atoms.cell.array)
    finally:
        engine.close()
    fixed = atoms.copy()
    fixed.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="FixAtoms requires a fixed cell"):
        free_flight(fixed).scale_cell(0, 1.1)


def test_lammps_start_check_allows_float32_sums_of_large_boxes_but_not_other_forces():
    from alframework.samplers.engines._lammps_worker import check_consistency

    # A 1920-atom box: float32 sums of the atom energies in different orders differ by about 1e-2 eV.
    forces = np.zeros((2, 1920, 3))
    prediction = {"energies": np.array([2339.999, 2339.999]), "forces": [forces]}
    check_consistency(2339.9886, forces[0], prediction)
    with pytest.raises(ValueError, match="disagree"):
        check_consistency(2339.9886, forces[0] + 0.01, prediction)
    with pytest.raises(ValueError, match="disagree"):
        check_consistency(2339.9, forces[0], prediction)


@pytest.mark.parametrize("apis, gpu_api, refused", [
    (["hip", "serial"], "hip", False),  # AMD: ROCm torch with KOKKOS's HIP back end.
    (["cuda", "serial"], "hip", True),
    (["hip", "serial"], "cuda", True),
])
def test_lammps_needs_the_kokkos_gpu_back_end_that_torch_uses(apis, gpu_api, refused):
    from alframework.samplers.engines._lammps_worker import check_kokkos_build

    config = {"api": apis, "precision": ["double"]}
    if refused:
        with pytest.raises(RuntimeError, match=f"KOKKOS's {gpu_api.upper()} back end"):
            check_kokkos_build(config, True, ARRAY, gpu_api=gpu_api)
    else:
        check_kokkos_build(config, True, ARRAY, gpu_api=gpu_api)


def test_lammps_child_sees_only_the_assigned_amd_gpu(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    env = _child_environment("cuda:1")
    assert (env["HIP_VISIBLE_DEVICES"], env["ROCR_VISIBLE_DEVICES"]) == ("3", "0,1,2,3")
    assert "CUDA_VISIBLE_DEVICES" not in env  # A second mask would index into the first.
    with pytest.raises(ValueError, match="HIP_VISIBLE_DEVICES"):
        _child_environment("cuda:2")
