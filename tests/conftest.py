"""Fixtures shared across the test suite."""

import os
import random
import sys

import numpy as np
import pytest
from ase import Atoms

from tests.helpers.engines import require_engine
from tests.helpers.fakes import FixedCalculator


# Set these before collection imports HIPPYNN and let training subprocesses inherit them.
# Vector PDFs write every histogram bin separately. Explicit PDF export tests still request PDF.
os.environ.setdefault("HIPPYNN_DEFAULT_PLOT_FILETYPE", ".png")
os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_itemcollected(item):
    """Mark consumers of the shared trained fixtures before pytest applies the -m selection."""
    trained = {"trained_ensemble", "trained_periodic_ensemble", "trained_charge_ensemble", "neighbor_ensemble"}
    if isinstance(item, pytest.Function) and trained.intersection(item.fixturenames):
        item.add_marker(pytest.mark.real_model)


@pytest.fixture(autouse=True)
def restore_global_random_state():
    """Some tests seed Python's, NumPy's or torch's global generator to drive legacy code that reads it; put each
    generator back afterward, so no test's outcome depends on which tests ran before it."""
    states = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")  # Only when a test has already imported it: importing torch here is slow.
    torch_state = torch.random.get_rng_state() if torch is not None else None
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])
    if torch_state is not None:
        torch.random.set_rng_state(torch_state)


@pytest.fixture
def h2_atoms():
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])


@pytest.fixture
def water_atoms():
    return Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.7, 0.7], [0.0, -0.7, 0.7]])


@pytest.fixture
def fixed_calculator_factory():
    return FixedCalculator


@pytest.fixture(params=["torchsim", "alchemi"])
def engine_name(request):
    """Run the test once per packed engine, skipping any engine that isn't installed."""
    require_engine(request.param)
    return request.param


@pytest.fixture(scope="session")
def trained_ensemble(tmp_path_factory):
    """A real two-member HIPPYNN water ensemble, trained on CPU once per session.

    Parity tests compare code paths on the same trained model; they do not need
    an accurate potential, so no external checkpoint is required.
    """
    pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_cpu_ensemble

    directory = tmp_path_factory.mktemp("trained") / "ensemble"
    train_cpu_ensemble(directory)
    return directory


@pytest.fixture(scope="session")
def trained_periodic_ensemble(tmp_path_factory):
    """Periodic-trained vector HIPPYNN members, including a real cell input and periodic pair finder.

    They have two interaction layers, so in LAMMPS their ghost atoms need neighbors of their own (or exchanged
    features), and pairs centered on ghost atoms carry force.
    """
    pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_cpu_ensemble

    directory = tmp_path_factory.mktemp("trained-periodic") / "ensemble"
    train_cpu_ensemble(directory, periodic=True, interaction_layers=2)
    return directory


@pytest.fixture(scope="session")
def trained_charge_ensemble(tmp_path_factory):
    """One HIPPYNN water member from ALF's trainer that also predicts charges, with a network for the charges, another
    for the short-range energy, and the charges' Coulomb energy. It records its NTK training split."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    torch.manual_seed(17)
    np.random.seed(17)
    directory = tmp_path_factory.mktemp("trained-charges") / "ensemble"
    train_tiny_member(directory, electrostatics=True, epochs=1, record_ntk_training_split=True)
    return directory


# Both ensembles are trained, so every test that uses one is slow.
TRAINED = (pytest.param("trained_ensemble", marks=pytest.mark.slow),
           pytest.param("trained_periodic_ensemble", marks=pytest.mark.slow))


@pytest.fixture(params=TRAINED)
def neighbor_ensemble(request):
    return request.getfixturevalue(request.param)
