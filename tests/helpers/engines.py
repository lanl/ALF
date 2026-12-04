"""Shared pieces for tests that run on every packed dynamics engine.

Nothing here imports torch at module level, so test files using it still run in
the torch-free CI job. An engine's packages are only needed once a test asks for it.
"""

import os
from functools import partial
from importlib.metadata import PackageNotFoundError, version

import pytest
from ase.calculators.calculator import Calculator, all_changes

DEVICE = os.environ.get("ALF_TEST_ENGINE_DEVICE", "cpu")


def require_engine(name):
    """Skip the calling test unless this packed engine is installed at a supported version."""
    if name == "torchsim":
        pytest.importorskip("torch_sim")
    elif name == "alchemi":
        from alframework.samplers.engines.alchemi import SUPPORTED_VERSIONS

        try:
            installed = version("nvalchemi-toolkit")
        except PackageNotFoundError:
            pytest.skip("nvalchemi-toolkit is not installed")
        if installed not in SUPPORTED_VERSIONS:
            pytest.skip(f"nvalchemi-toolkit {installed} is not one of {SUPPORTED_VERSIONS}")



def require_lammps():
    """Skip the calling test unless LAMMPS with Python ML-IAP is installed."""
    pytest.importorskip("torch")
    try:
        import lammps
        import lammps.mliap  # noqa: F401  Also needs the Python shared library that LAMMPS was built against.
    except (ImportError, OSError) as exc:
        pytest.skip(f"LAMMPS with Python ML-IAP is not installed: {exc}")
    if not hasattr(lammps.mliap, "activate_mliappy"):
        pytest.skip("LAMMPS's Python ML-IAP can't run in this Python (no initialized shared libpython)")
    instance = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not instance.has_style("pair", "mliap"):
            pytest.skip("this LAMMPS library has no mliap pair style")
    finally:
        instance.close()


def require_lammps_kokkos_cpu():
    """Skip the calling test unless LAMMPS has ML-IAP under KOKKOS with a CPU back end (OpenMP or Serial)."""
    require_lammps()
    import lammps

    instance = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        apis = set(instance.accelerator_config["KOKKOS"]["api"])
        if not apis & {"openmp", "serial"} or apis & {"cuda", "hip"}:
            pytest.skip(f"this LAMMPS library has no CPU KOKKOS back end (KOKKOS back ends: {sorted(apis)})")
        if not instance.has_style("pair", "mliap/kk"):
            pytest.skip("this LAMMPS library has no mliap/kk pair style")
    finally:
        instance.close()


def require_lammps_mpi():
    """Skip the calling test unless LAMMPS was built with MPI, mpi4py is installed, and ``mpiexec`` (or
    ``ALF_TEST_MPIEXEC``) can start ranks. Returns the launcher."""
    import os
    import shutil

    require_lammps()
    pytest.importorskip("mpi4py")
    import lammps

    instance = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not instance.has_mpi_support:
            pytest.skip("this LAMMPS library was built without MPI")
    finally:
        instance.close()
    launcher = os.environ.get("ALF_TEST_MPIEXEC") or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no mpiexec on PATH (or ALF_TEST_MPIEXEC)")
    return launcher


def without_net_force(atoms, forces):
    """``forces`` less their mass-weighted center-of-mass part: the forces that move the atoms under ``FixCom``.

    The packed engines propagate with these. ASE's ``FixCom.adjust_forces`` projects differently, but
    its integrators also remove the center-of-mass momentum every step, so both give these momenta.
    """
    masses = atoms.get_masses()[:, None]
    return forces - masses * forces.sum(axis=0) / masses.sum()


def engine_class(name):
    if name == "torchsim":
        from alframework.samplers.engines.torchsim import TorchSimEngine

        return partial(TorchSimEngine, device=DEVICE)
    from alframework.samplers.engines.alchemi import AlchemiEngine

    return partial(AlchemiEngine, device=DEVICE)


class Tether(Calculator):
    """Harmonic tether to the origin, for thermostat checks."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, k):
        super().__init__()
        self.k = k

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.get_positions()
        self.results = {"energy": 0.5 * self.k * (x**2).sum(), "forces": -self.k * x}


class CountingASEEngine:
    """An engine of a user's own, named by import path in ``driver.engine``: ALF's ASE engine, counting the
    trajectories it was built with."""

    constructed = []

    def __new__(cls, atoms_list, models, dt, temperatures_K, rngs, calculator_options=None, device=None, friction=0.02):
        from alframework.samplers.engines.ase import ASEEngine
        cls.constructed.append(len(atoms_list))
        return ASEEngine(atoms_list, models, dt, temperatures_K, rngs, calculator_options, friction=friction)
