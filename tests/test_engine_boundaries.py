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
    assert _child_environment("cpu")["CUDA_VISIBLE_DEVICES"] == ""
    with pytest.raises(ValueError, match="outside"):
        _child_environment("cuda:2")


def test_lammps_converts_timestep_velocity_damping_to_metal_units():
    assert metal_timestep(0.5) == pytest.approx(5e-4)  # fs to ps
    assert metal_velocities(1 / units.fs) == pytest.approx(1000.0)  # 1 Angstrom/fs is 1000 Angstrom/ps
    assert langevin_damping_ps(0.002 / units.fs) == pytest.approx(0.5)  # 0.002 per fs damps in 500 fs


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


@pytest.mark.parametrize(
    "atoms",
    [
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[[4, 0, 0], [1, 4, 0], [0, 0, 4]], pbc=True),
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[4, 4, 4], pbc=[True, True, False]),
    ],
    ids=["triclinic", "slab"],
)
def test_lammps_refuses_triclinic_or_mixed_periodic_cells(atoms):
    with pytest.raises(ValueError, match="orthorhombic"):
        LammpsEngine([atoms], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)])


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
