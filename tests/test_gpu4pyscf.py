"""GPU4PySCF excited-state labeling.

GPU4PySCF, PySCF, and CuPy are replaced with fakes, so this needs no GPU. It checks ALF's settings,
unit conversions, failure handling, and storage, not the quantum chemistry itself.

Passing these tests does not establish real GPU numerical agreement or memory capacity.
"""

import importlib
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from ase import Atoms

import alframework.qm_interfaces.pyscf.gpu4pyscf as gpu4pyscf_module
from alframework.qm_interfaces.pyscf.gpu4pyscf import (
    DEFAULT_GPU4PYSCF_CONFIG,
    NACR_PROPERTY_KEY,
    GPU4PySCFDependencyError,
    GPU4PySCFDeviceError,
    GPU4PySCFGradientError,
    GPU4PySCFNACError,
    GPU4PySCFOutputError,
    GPU4PySCFSCFError,
    GPU4PySCFTDAError,
    _require_scf_convergence,
    _require_tda_convergence,
    _to_numpy,
    convert_gpu4pyscf_atomic_units,
    excited_excited_nac_pairs,
    gpu4pyscf_excited_state_task,
    label_gpu4pyscf_excited_state_molecule,
    run_gpu4pyscf_states,
    select_gpu4pyscf_device,
    validate_gpu4pyscf_config,
    validate_gpu4pyscf_properties,
)
from alframework.tools.labeling_coordinator import LabelingCoordinator
from alframework.tools.molecules import MoleculesObject
from alframework.tools.config import build_input_dict
from alframework.tools.data_shards import store_current_data
from tests.helpers.driver import loaded_parsl


@pytest.mark.parametrize("solvent, message", [
    ({}, "nonempty PCM configuration dictionary"),
    ("dichloromethane", "nonempty PCM configuration dictionary"),
    ({"method": "IEF-PCM"}, "supports C-PCM"),
    ({"optical_dielectric": 0.0}, "solvent.optical_dielectric must be a finite positive number"),
    ({"optical_dielectric": 10.0}, "static_dielectric >= optical_dielectric"),
    ({"lebedev_order": 30}, "Unsupported solvent.lebedev_order"),
    ({"unknown": 1}, "Unknown PCM solvent settings"),
], ids=["empty", "not_a_dictionary", "unsupported_method", "zero_optical_dielectric", "optical_above_static",
        "unsupported_lebedev_order", "unknown_setting"])
def test_gpu4pyscf_rejects_invalid_solvent_settings(solvent, message):
    with pytest.raises(ValueError, match=message):
        validate_gpu4pyscf_config({"solvent": solvent})


def test_gpu4pyscf_disabled_solvent_keeps_gas_defaults():
    config = validate_gpu4pyscf_config({"solvent": {"enabled": False}})
    assert config["solvent"] is None
    assert config["xc"] == DEFAULT_GPU4PYSCF_CONFIG["xc"]


def _properties(nroots=1, *, include_gap=False, include_nacr=False):
    properties = {}
    for state in range(nroots + 1):
        properties[f"E{state}"] = [
            f"state_{state}_energy",
            "system",
            1.0,
        ]
        properties[f"F{state}"] = [
            f"state_{state}_forces",
            "atomic",
            1.0,
        ]
    if include_gap:
        properties["dE01"] = ["gap_01", "system", 1.0]
    if include_nacr:
        properties[NACR_PROPERTY_KEY] = ["nacr", "pair_atomic", 1.0]
    return properties


def _molecule(molecule_id="water"):
    return MoleculesObject(
        Atoms(
            "OH2",
            positions=[
                [0.0, 0.0, 0.0],
                [0.9572, 0.0, 0.0],
                [-0.2390, 0.9266, 0.0],
            ],
        ),
        molecule_id,
    )


def _device(index=0):
    """A worker bound to one GPU, which it sees as local device 0."""
    return {
        "index": index,
        "label": f"cuda:{index}",
        "visible_count": 1,
        "worker_rank": 2,
        "cuda_visible_devices": "2",
    }


def _predictions(nroots=1):
    states = nroots + 1
    energies = np.arange(states, dtype=np.float64) - 90.0
    forces = np.arange(states * 3 * 3, dtype=np.float64).reshape(states, 3, 3)
    return energies, forces


def _no_nac(atom_count=3):
    """Empty coupling array returned when compute_nacr is disabled."""

    return np.empty((0, atom_count, 3), dtype=np.float64)


def _no_pairs():
    return np.empty((0, 2), dtype=np.int64)


def _nac_predictions(nroots, atom_count=3):
    """Deterministic coupling vectors for every excited-excited pair."""

    pairs = np.asarray(excited_excited_nac_pairs(nroots), dtype=np.int64).reshape(-1, 2)
    nacr = np.arange(len(pairs) * atom_count * 3, dtype=np.float64).reshape(len(pairs), atom_count, 3)
    return nacr, pairs


@pytest.fixture
def fake_backend(monkeypatch):
    """Skip GPU selection, and let a test choose what the quantum chemistry run does."""
    monkeypatch.setattr(gpu4pyscf_module, "select_gpu4pyscf_device", lambda count: _device())

    def install(run):
        monkeypatch.setattr(gpu4pyscf_module, "run_gpu4pyscf_states", run)

    return install


def _returns(energies, forces, nacr=None, pairs=None, versions=None):
    """A backend run that returns these outputs, with no couplings unless given."""
    nacr = _no_nac() if nacr is None else nacr
    pairs = _no_pairs() if pairs is None else pairs
    return lambda *args, **kwargs: (energies, forces, nacr, pairs, versions or {})


def _raises(error):
    """A backend run that fails with this error."""

    def run(*args, **kwargs):
        raise error

    return run


def test_defaults_are_five_root_cam_b3lyp():
    options = validate_gpu4pyscf_config({})

    assert options == DEFAULT_GPU4PYSCF_CONFIG
    assert options["xc"] == "cam-b3lyp"
    assert options["basis"] == "6-31g*"
    assert options["nroots"] == 5
    assert options["multiplicity"] == 1
    assert options["density_fit"] is True


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"xc": ""}, "xc"),
        ({"basis": ""}, "basis"),
        ({"charge": 0.5}, "charge"),
        ({"multiplicity": 3}, "singlet"),
        ({"density_fit": "yes"}, "density_fit"),
        (
            {"density_fit": False, "auxbasis": "def2-universal-jkfit"},
            "requires density_fit",
        ),
        ({"grids_level": -1}, "grids_level"),
        ({"nroots": -1}, "nroots"),
        ({"scf_conv_tol": np.nan}, "scf_conv_tol"),
        ({"tda_conv_tol": 0.0}, "tda_conv_tol"),
        ({"scf_max_cycle": 0}, "scf_max_cycle"),
        ({"tda_max_cycle": 2.5}, "tda_max_cycle"),
        ({"num_threads": False}, "num_threads"),
        ({"max_memory_mb": -1}, "max_memory_mb"),
        ({"verbosity": -1}, "verbosity"),
        ({"energy_offset_eV": np.inf}, "energy_offset_eV"),
    ],
    ids=[
        "empty_xc",
        "empty_basis",
        "fractional_charge",
        "triplet",
        "non_boolean_density_fit",
        "auxbasis_without_density_fit",
        "negative_grids_level",
        "negative_roots",
        "nan_scf_tolerance",
        "zero_tda_tolerance",
        "zero_scf_cycles",
        "fractional_tda_cycles",
        "boolean_threads",
        "negative_memory",
        "negative_verbosity",
        "infinite_energy_offset",
    ],
)
def test_malformed_settings_are_rejected(updates, message):
    with pytest.raises(ValueError, match=message):
        validate_gpu4pyscf_config(updates)


def test_valid_settings_are_kept():
    options = validate_gpu4pyscf_config(
        {
            "xc": "pbe0",
            "basis": "def2-svp",
            "charge": 1,
            "density_fit": False,
            "grids_level": 4,
            "nroots": 2,
            "max_memory_mb": 16000,
        }
    )

    assert options["xc"] == "pbe0"
    assert options["basis"] == "def2-svp"
    assert options["charge"] == 1
    assert options["density_fit"] is False
    assert options["nroots"] == 2
    assert options["max_memory_mb"] == pytest.approx(16000)


def test_properties_must_cover_every_state():
    state_table, gap_table = validate_gpu4pyscf_properties(
        _properties(5, include_gap=True),
        nroots=5,
    )
    assert [row["state"] for row in state_table] == list(range(6))
    assert [row["gap_key"] for row in gap_table] == ["dE01"]

    with pytest.raises(ValueError, match=r"nroots \+ 1"):
        validate_gpu4pyscf_properties(_properties(1), nroots=5)

    missing_force = _properties(1)
    del missing_force["F1"]
    with pytest.raises(ValueError, match="Missing.*F1"):
        validate_gpu4pyscf_properties(missing_force, nroots=1)


def test_wrong_or_unknown_properties_are_rejected():
    wrong_energy = _properties(1)
    wrong_energy["E1"][1] = "atomic"
    with pytest.raises(ValueError, match="system property"):
        validate_gpu4pyscf_properties(wrong_energy, nroots=1)

    wrong_force = _properties(1)
    wrong_force["F1"][1] = "system"
    with pytest.raises(ValueError, match="atomic property"):
        validate_gpu4pyscf_properties(wrong_force, nroots=1)

    unsupported = _properties(1)
    unsupported["dipole"] = ["dipole", "system", 1.0]
    with pytest.raises(ValueError, match="unsupported keys"):
        validate_gpu4pyscf_properties(unsupported, nroots=1)


def test_scf_tda_convergence_flags_are_checked_strictly():
    _require_scf_convergence(SimpleNamespace(converged=np.bool_(True)))
    with pytest.raises(GPU4PySCFSCFError, match="one Boolean scalar"):
        _require_scf_convergence(SimpleNamespace(converged=1))
    with pytest.raises(GPU4PySCFSCFError, match="did not converge"):
        _require_scf_convergence(SimpleNamespace(converged=np.bool_(False)))

    _require_tda_convergence(
        SimpleNamespace(converged=np.asarray([True, True], dtype=bool)),
        2,
    )
    with pytest.raises(GPU4PySCFTDAError) as exc_info:
        _require_tda_convergence(
            SimpleNamespace(converged=np.asarray([True, False], dtype=bool)),
            2,
        )
    assert exc_info.value.failed_states == (2,)
    with pytest.raises(GPU4PySCFTDAError, match="shape"):
        _require_tda_convergence(SimpleNamespace(converged=np.asarray(True)), 2)
    with pytest.raises(GPU4PySCFTDAError, match="Boolean"):
        _require_tda_convergence(SimpleNamespace(converged=np.asarray([1, 1])), 2)


@pytest.mark.science
def test_unit_conversion_turns_gradients_into_forces():
    energies, forces = convert_gpu4pyscf_atomic_units(
        np.asarray([1.0, 2.0]),
        np.asarray(
            [
                [[1.0, -1.0, 0.5]],
                [[-2.0, 0.0, 1.0]],
            ]
        ),
        state_count=2,
        atom_count=1,
        hartree_to_ev=4.0,
        bohr_to_angstrom=0.5,
    )

    np.testing.assert_allclose(energies, [4.0, 8.0])
    np.testing.assert_allclose(
        forces,
        [
            [[-8.0, 8.0, -4.0]],
            [[16.0, 0.0, -8.0]],
        ],
    )


@pytest.mark.parametrize(
    ("energies", "gradients", "message"),
    [
        (np.zeros(1), np.zeros((2, 1, 3)), "malformed energies"),
        (np.zeros(2), np.zeros((1, 1, 3)), "malformed gradients"),
        (np.asarray([0.0, np.nan]), np.zeros((2, 1, 3)), "non-finite"),
        (np.zeros(2), np.full((2, 1, 3), np.inf), "non-finite"),
    ],
    ids=["too_few_energies", "too_few_gradients", "nan_energy", "infinite_gradient"],
)
def test_unit_conversion_rejects_malformed_outputs(energies, gradients, message):
    with pytest.raises(GPU4PySCFOutputError, match=message):
        convert_gpu4pyscf_atomic_units(
            energies,
            gradients,
            state_count=2,
            atom_count=1,
            hartree_to_ev=1.0,
            bohr_to_angstrom=1.0,
        )


def test_cupy_arrays_are_copied_to_numpy():
    calls = []

    class FakeGPUArray:
        pass

    value = FakeGPUArray()
    fake_cupy = SimpleNamespace(
        ndarray=FakeGPUArray,
        asnumpy=lambda item: calls.append(item) or np.asarray([1.0, 2.0]),
    )

    converted = _to_numpy(value, fake_cupy)

    assert calls == [value]
    np.testing.assert_allclose(converted, [1.0, 2.0])


def _fake_cupy_with_devices(monkeypatch, count):
    """A fake CuPy that reports `count` devices. Returns the list of devices it activated."""
    selected = []

    class FakeDevice:
        def __init__(self, index):
            self.index = index

        def use(self):
            selected.append(self.index)

    fake_cupy = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(getDeviceCount=lambda: count),
            Device=FakeDevice,
        )
    )
    monkeypatch.setattr(gpu4pyscf_module, "_import_cupy", lambda: fake_cupy)
    return selected


@pytest.mark.parametrize("rank", [0, 3], ids=["rank_0", "rank_3"])
def test_gpu4pyscf_uses_device_0_when_one_gpu_is_visible(monkeypatch, rank):
    selected = _fake_cupy_with_devices(monkeypatch, 1)
    monkeypatch.setenv("PARSL_WORKER_RANK", str(rank))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    device = select_gpu4pyscf_device(4)

    assert device["index"] == 0
    assert device["label"] == "cuda:0"
    assert device["worker_rank"] == rank
    assert device["visible_count"] == 1
    assert device["cuda_visible_devices"] == "3"
    assert selected == [0]


@pytest.mark.parametrize(
    "rank,gpus_per_node",
    [(0, None), (0, 1), (2, 4)],
    ids=["rank_0", "rank_0_one_gpu_per_node", "rank_2"],
)
def test_gpu4pyscf_rejects_a_worker_seeing_several_gpus(monkeypatch, rank, gpus_per_node):
    selected = _fake_cupy_with_devices(monkeypatch, 4)
    monkeypatch.setenv("PARSL_WORKER_RANK", str(rank))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,6,7")

    with pytest.raises(GPU4PySCFDeviceError) as error:
        select_gpu4pyscf_device(gpus_per_node)

    assert f"worker rank {rank} sees 4" in str(error.value)
    assert "CUDA_VISIBLE_DEVICES=3,4,6,7" in str(error.value)
    assert selected == []


def test_gpu4pyscf_rejects_a_worker_seeing_no_gpu(monkeypatch):
    _fake_cupy_with_devices(monkeypatch, 0)
    with pytest.raises(GPU4PySCFDeviceError, match="CPU fallback"):
        select_gpu4pyscf_device(4)


def test_missing_cupy_gives_a_clear_error(monkeypatch):
    real_import = importlib.import_module

    def block_cupy(name):
        if name == "cupy":
            raise ModuleNotFoundError("synthetic missing CuPy")
        return real_import(name)

    monkeypatch.setattr(gpu4pyscf_module.importlib, "import_module", block_cupy)

    with pytest.raises(GPU4PySCFDependencyError, match="working CuPy"):
        gpu4pyscf_module._import_cupy()


#: The stand-in's ground-state gradient in Hartree/Bohr, different on every atom and axis; excited state n adds n.
#: The stand-in units (HARTREE2EV 2, BOHR 0.5) make a force -4 times its gradient.
GRADIENT = np.array([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, 0.8, -0.9]])


@pytest.fixture
def fake_gpu_stack(monkeypatch):
    """Stand-ins for CuPy, PySCF and GPU4PySCF that record what the backend asks of them."""
    calls = {
        "gradient_states": [],
        "gradients": {0: GRADIENT.copy(), 1: GRADIENT + 1, 2: GRADIENT + 2, "nac": np.ones((3, 3))},
        "threads": [],
        "device": [],
    }

    class FakeDevice:
        def __init__(self, index):
            self.index = index

        def use(self):
            calls["device"].append(self.index)

    class FakeGradient:
        def __init__(self, ground=False):
            self.ground = ground

        def kernel(self, state=None):
            if self.ground:
                assert state is None
                calls.setdefault("ground_grid_response", []).append(self.grid_response)
                return calls["gradients"][0]
            calls["gradient_states"].append(state)
            return calls["gradients"][state]

    class FakeTD:
        def __init__(self, equilibrium=True):
            self.nstates = None
            self.conv_tol = None
            self.max_cycle = None
            self.converged = np.asarray([True, True])
            self.e = np.asarray([0.1, 0.2])
            self.equilibrium = equilibrium
            if not equilibrium:
                self.e += 0.05

        def nac_method(self):
            def kernel(states):
                calls.setdefault("nac_pairs", []).append(states)
                return [np.zeros((3, 3))] * 3 + [0.125 * GRADIENT]

            return SimpleNamespace(kernel=kernel)

        def nac_gradient_method(self):
            def kernel():
                return {(1, 2): {"de_etf_scaled": np.full((3, 3), 0.125)}}

            return SimpleNamespace(kernel=kernel, grad_result=calls["gradients"]["nac"])

        def kernel(self):
            calls["tda_kernel"] = True

        def nuc_grad_method(self):
            return FakeGradient()

    class FakeMF:
        def __init__(self):
            self.grids = SimpleNamespace(level=None)
            self.converged = np.bool_(True)
            self.e_tot = np.asarray(-2.0)
            self.with_solvent = SimpleNamespace()

        def PCM(self):
            calls["pcm"] = self.with_solvent
            return self

        def density_fit(self, **kwargs):
            calls["density_fit"] = kwargs
            return self

        def to_gpu(self):
            calls["to_gpu"] = True
            return self

        def kernel(self):
            calls["scf_kernel"] = True

        def TDA(self, equilibrium_solvation=True):
            calls.setdefault("response_modes", []).append(equilibrium_solvation)
            calls["tda"] = FakeTD(equilibrium_solvation)
            return calls["tda"]

        def nuc_grad_method(self):
            return FakeGradient(ground=True)

    fake_mf = FakeMF()
    fake_pyscf = SimpleNamespace(
        __version__="2.test",
        lib=SimpleNamespace(num_threads=lambda count: calls["threads"].append(count)),
        M=lambda **kwargs: calls.setdefault("molecule", kwargs) or SimpleNamespace(),
    )
    # setdefault returns the kwargs dictionary, which is sufficient as the
    # opaque molecule passed into FakeRKS.
    fake_gpu4pyscf = SimpleNamespace(__version__="1.test")
    fake_dft = SimpleNamespace(RKS=lambda mol, xc: calls.setdefault("rks", (mol, xc)) and fake_mf)
    fake_cupy = SimpleNamespace(
        __version__="13.test",
        ndarray=np.ndarray,
        asnumpy=np.asarray,
        cuda=SimpleNamespace(Device=FakeDevice),
    )
    fake_nist = SimpleNamespace(HARTREE2EV=2.0, BOHR=0.5)
    modules = {
        "pyscf": fake_pyscf,
        "pyscf.dft": fake_dft,
        "gpu4pyscf": fake_gpu4pyscf,
        "gpu4pyscf.dft": fake_dft,
        "cupy": fake_cupy,
        "pyscf.data.nist": fake_nist,
    }
    real_import = importlib.import_module
    monkeypatch.setattr(
        gpu4pyscf_module.importlib,
        "import_module",
        lambda name: modules[name] if name in modules else real_import(name),
    )
    calls["mf"] = fake_mf
    return calls


def _pcm_options(**settings):
    return validate_gpu4pyscf_config({"nroots": 2, "solvent": {"enabled": True}, **settings})


def _change_tda(monkeypatch, calls, change):
    """Let a test alter each TDA object the fake mean-field object creates."""
    original = calls["mf"].TDA

    def tda(equilibrium_solvation=True):
        td = original(equilibrium_solvation)
        change(td)
        return td

    monkeypatch.setattr(calls["mf"], "TDA", tda)


def _vertical_properties(energy_scale):
    """Properties with vertical arrays, with every energy on one stored scale."""
    properties = _properties(2, include_gap=True)
    for key in gpu4pyscf_module.VERTICAL_PROPERTIES:
        properties[key] = [key, "system", energy_scale]
    for key in ("E0", "E1", "E2", "dE01"):
        properties[key][2] = energy_scale
    return properties


def _vertical_outputs():
    """A new dictionary each time, because labeling removes these keys from it."""
    return {
        "_vertical_excitation_energies": np.array([0.3, 0.5]),
        "_vertical_transition_dipoles": np.ones((2, 3)),
        "_vertical_oscillator_strengths": np.array([0.1, 0.2]),
    }


def test_gpu4pyscf_failed_vertical_tda_reports_vertical_stage(fake_gpu_stack, monkeypatch):
    def fail_vertical_roots(td):
        if not td.equilibrium:
            td.converged = np.array([False, True])

    _change_tda(monkeypatch, fake_gpu_stack, fail_vertical_roots)
    options = _pcm_options()
    options["_compute_vertical"] = True
    with pytest.raises(GPU4PySCFTDAError) as error:
        run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert error.value.stage == "vertical_tda"


def test_gpu4pyscf_failed_vertical_optics_reports_vertical_stage(fake_gpu_stack, monkeypatch):
    def fail(td, cupy):
        raise RuntimeError("contraction failed")

    monkeypatch.setattr(gpu4pyscf_module, "transition_dipoles_staged", fail)
    options = _pcm_options()
    options.update(_compute_vertical=True, _compute_vertical_optical=True)
    with pytest.raises(GPU4PySCFOutputError) as error:
        run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert error.value.stage == "vertical_optical"


def test_gpu4pyscf_pcm_nac_with_missing_arrays_reports_nac_failure(fake_gpu_stack, monkeypatch):
    def return_too_few_arrays(td):
        td.nac_method = lambda: SimpleNamespace(kernel=lambda states: [np.zeros((3, 3))] * 3)

    _change_tda(monkeypatch, fake_gpu_stack, return_too_few_arrays)
    with pytest.raises(GPU4PySCFNACError, match="Expected four NAC arrays"):
        run_gpu4pyscf_states(_molecule().atoms, _pcm_options(compute_nacr=True), device_index=0)


@pytest.mark.integration
def test_gpu4pyscf_pcm_sequential_batch_keeps_successful_members(fake_backend, tmp_path):
    def run(atoms, options, **kwargs):
        if atoms.positions[0, 0] < 0:
            raise GPU4PySCFTDAError("synthetic vertical failure", stage="vertical_tda")
        return (*_predictions(2), _no_nac(), _no_pairs(), {})

    fake_backend(run)
    config = {
        "nroots": 2,
        "solvent": {"enabled": True},
        "batching": {"mode": "sequential", "batch_size": 4},
    }
    task_kwargs = [{"QM_config": config, "properties_list": _properties(2), "gpus_per_node": 1}]
    with loaded_parsl(tmp_path / "runinfo", "alf_QM_executor"):
        coordinator = LabelingCoordinator(
            gpu4pyscf_excited_state_task,
            "alframework.qm_interfaces.pyscf.gpu4pyscf.gpu4pyscf_excited_state_task",
            config,
        )
        for index in range(4):
            molecule = _molecule(str(index))
            if index == 1:
                molecule.atoms.positions[0, 0] = -1.0
            coordinator.submit(molecule, task_kwargs)
        coordinator.submit_ready(task_kwargs)
        result = coordinator.queue.task_list[-1].result(timeout=30)
    assert [m.get_moleculeid() for m in result] == ["0", "1", "2", "3"]
    assert [m.check_convergence() for m in result] == [True, False, True, True]


def _run_pcm_with_vertical_spectrum(monkeypatch):
    monkeypatch.setattr(
        gpu4pyscf_module,
        "transition_dipoles_staged",
        lambda td, cupy: np.full((2, 3), 1.0 if td.equilibrium else 2.0),
    )
    options = _pcm_options(compute_nacr=True)
    options.update(_compute_optical=True, _compute_vertical=True, _compute_vertical_optical=True)
    return run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)


def test_gpu4pyscf_pcm_labels_use_equilibrium_response(fake_gpu_stack, monkeypatch):
    calls = fake_gpu_stack
    energy, forces, nac, pairs, metadata = _run_pcm_with_vertical_spectrum(monkeypatch)
    assert calls["pcm"].eps == 9.02
    assert calls["pcm"].eps_optical == 2.03
    assert calls["response_modes"][0] is True
    assert calls["nac_pairs"] == [(1, 2)]
    assert calls["gradient_states"] == [1, 2]
    np.testing.assert_allclose(energy, [-4.0, -3.8, -3.6])
    np.testing.assert_allclose(metadata["_transition_dipoles"], 1.0)
    np.testing.assert_allclose(nac, [0.125 * GRADIENT / 0.5])
    assert metadata["qm_nac_solver"] == "solvent_pairwise"
    assert metadata["s1_gradient_source"] == "tda_gradient"


def test_gpu4pyscf_pcm_vertical_spectrum_uses_nonequilibrium_response(fake_gpu_stack, monkeypatch):
    calls = fake_gpu_stack
    *_, metadata = _run_pcm_with_vertical_spectrum(monkeypatch)
    assert calls["response_modes"] == [True, False]
    np.testing.assert_allclose(metadata["_vertical_excitation_energies"], [0.3, 0.5])
    np.testing.assert_allclose(metadata["_vertical_transition_dipoles"], 2.0)


def test_gpu4pyscf_custom_dielectrics_reach_the_pcm_solver(fake_gpu_stack):
    options = _pcm_options(
        solvent={
            "name": "water",
            "static_dielectric": 78.4,
            "optical_dielectric": 1.78,
            "lebedev_order": 17,
            "vdw_scale": 1.1,
            "pcm_conv_tol": 1e-6,
        }
    )
    *_, metadata = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    pcm = fake_gpu_stack["pcm"]
    assert (pcm.eps, pcm.eps_optical, pcm.lebedev_order) == (78.4, 1.78, 17)
    assert (pcm.vdw_scale, pcm.conv_tol) == (1.1, 1e-6)
    assert metadata["qm_solvent"]["name"] == "water"


def test_gpu4pyscf_gas_vertical_spectrum_reuses_the_tda_roots(fake_gpu_stack):
    options = validate_gpu4pyscf_config({"nroots": 2})
    options["_compute_vertical"] = True
    *_, metadata = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert fake_gpu_stack["response_modes"] == [True]
    np.testing.assert_allclose(metadata["_vertical_excitation_energies"], [0.2, 0.4])
    assert metadata["qm_vertical_response"] == "gas"


def test_gpu4pyscf_gas_nac_uses_the_multistate_solver(fake_gpu_stack):
    options = validate_gpu4pyscf_config({"nroots": 2, "compute_nacr": True})
    *_, metadata = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert "nac_pairs" not in fake_gpu_stack
    assert fake_gpu_stack["gradient_states"] == [2]
    assert metadata["qm_nac_solver"] == "gas_multistate"
    assert metadata["s1_gradient_source"] == "nac_solver"


def test_gpu4pyscf_energy_offset_skips_vertical_excitations(fake_backend):
    fake_backend(_returns(*_predictions(2), versions=_vertical_outputs()))
    molecule = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2, "solvent": {"enabled": True}, "energy_offset_eV": -100.0},
        properties_list=_vertical_properties(1.0),
    )
    assert molecule.check_convergence()
    assert molecule.get_results()["E0"] == 10.0
    np.testing.assert_allclose(molecule.get_results()["vertical_excitation_energies"], [0.3, 0.5])


def test_gpu4pyscf_vertical_properties_store_with_their_scale(fake_backend, tmp_path):
    fake_backend(_returns(*_predictions(2), versions=_vertical_outputs()))
    properties = _vertical_properties(2.0)
    molecule = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2, "solvent": {"enabled": True}},
        properties_list=properties,
    )
    path = tmp_path / "labels.h5"
    store_current_data(str(path), [molecule], properties)
    with h5py.File(path) as handle:
        group = next(iter(handle.values()))
        np.testing.assert_allclose(group["vertical_excitation_energies"][0], [0.6, 1.0])


def test_gpu4pyscf_vertical_energy_scale_must_match_state_energies():
    properties = _properties(2)
    properties["vertical_excitation_energies"] = ["vertical_excitation_energies", "system", 2.0]
    with pytest.raises(ValueError, match="consistent scales"):
        validate_gpu4pyscf_properties(properties, nroots=2)


@pytest.mark.parametrize(
    "property_name,value",
    [
        ("vertical_excitation_energies", [float("nan"), 1.0]),
        ("vertical_transition_dipoles", [[1, 2, 3]]),
        ("vertical_oscillator_strengths", [-1.0, 0.0]),
    ],
    ids=["nan_energy", "wrong_dipole_shape", "negative_oscillator_strength"],
)
def test_gpu4pyscf_invalid_vertical_output_is_unconverged(fake_backend, property_name, value):
    properties = _properties(2)
    properties[property_name] = [property_name, "system", 1.0]
    fake_backend(_returns(*_predictions(2), versions={"_" + property_name: value}))
    molecule = label_gpu4pyscf_excited_state_molecule(
        _molecule(), QM_config={"nroots": 2}, properties_list=properties
    )
    assert not molecule.check_convergence()
    assert property_name not in molecule.get_results()


@pytest.mark.parametrize(
    "stage,vertical_converged",
    [("optical", None), ("vertical_tda", False), ("vertical_optical", True)],
    ids=["optical", "vertical_tda", "vertical_optical"],
)
def test_gpu4pyscf_late_failure_keeps_earlier_stages_converged(fake_backend, stage, vertical_converged):
    fake_backend(_raises(GPU4PySCFOutputError("late failure", stage=stage)))
    failed = label_gpu4pyscf_excited_state_molecule(
        _molecule(), QM_config={"nroots": 1}, properties_list=_properties(1)
    )
    metadata = failed.get_metadata()
    assert metadata["qm_failed_stage"] == stage
    assert metadata["qm_scf_converged"] is True
    assert metadata["qm_tda_converged"] is True
    # NAC is off, so it neither converged nor failed; the vertical TDA's own result is recorded.
    assert metadata["qm_nac_converged"] is None
    assert metadata.get("qm_vertical_tda_converged") is vertical_converged


@pytest.mark.parametrize("stage,nac_converged", [("gradient", False), ("nac", False), ("output", True)])
def test_gpu4pyscf_failure_records_nac_only_when_it_ran(stage, nac_converged):
    from alframework.qm_interfaces.pyscf.gpu4pyscf import _convergence_metadata_for_failure

    flags = _convergence_metadata_for_failure(stage, {"nroots": 2, "compute_nacr": True})
    assert flags["qm_nac_converged"] is nac_converged
    assert _convergence_metadata_for_failure(stage, {"nroots": 0})["qm_tda_converged"] is None


def test_gpu4pyscf_worker_seeing_several_gpus_returns_failed_label(monkeypatch):
    """Real device selection, on a rank-0 worker that would otherwise appear to work."""
    _fake_cupy_with_devices(monkeypatch, 4)
    monkeypatch.setenv("PARSL_WORKER_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    failed = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 1},
        properties_list=_properties(1),
        gpus_per_node=4,
    )
    metadata = failed.get_metadata()
    assert failed.check_convergence() is False
    assert metadata["qm_failed_stage"] == "device"
    assert "worker rank 0 sees 4" in metadata["qm_error"]
    assert "qm_device" not in metadata


@pytest.mark.parametrize(
    "solvent,optical,vertical,expected",
    [
        (None, False, False, ("none", "none", "none")),
        (None, True, False, ("gas", "none", "none")),
        (None, False, True, ("none", "gas", "same as state TDA roots")),
        ({"enabled": True}, False, False, ("none", "none", "none")),
        ({"enabled": True}, True, False, ("equilibrium_lr_pcm", "none", "none")),
        (
            {"enabled": True},
            False,
            True,
            ("none", "nonequilibrium_lr_pcm", "independent ascending vertical TDA roots"),
        ),
    ],
    ids=["gas_nothing", "gas_optical", "gas_vertical", "pcm_nothing", "pcm_optical", "pcm_vertical"],
)
def test_gpu4pyscf_response_metadata_records_only_what_ran(
    fake_gpu_stack, monkeypatch, solvent, optical, vertical, expected
):
    monkeypatch.setattr(gpu4pyscf_module, "transition_dipoles_staged", lambda td, cupy: np.ones((2, 3)))
    options = validate_gpu4pyscf_config({"nroots": 2, "solvent": solvent})
    options.update(_compute_optical=optical, _compute_vertical=vertical)
    *_, metadata = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert metadata["qm_state_response"] == ("equilibrium_lr_pcm" if solvent else "gas")
    assert (
        metadata["qm_optical_response"],
        metadata["qm_vertical_response"],
        metadata["qm_vertical_root_order"],
    ) == expected


def test_backend_runs_rks_tda_for_every_state(fake_gpu_stack):
    calls = fake_gpu_stack
    options = validate_gpu4pyscf_config(
        {
            "nroots": 2,
            "num_threads": 3,
            "auxbasis": "fake-jkfit",
            "ecp": "fake-ecp",
        }
    )

    energies, forces, nacr, nac_pairs, versions = run_gpu4pyscf_states(
        _molecule().get_atoms(),
        options,
        device_index=0,
    )

    assert calls["device"] == [0]
    assert calls["threads"] == [3]
    assert calls["density_fit"] == {"auxbasis": "fake-jkfit"}
    assert calls["molecule"]["ecp"] == "fake-ecp"
    assert calls["gradient_states"] == [1, 2]
    assert calls["tda"].nstates == 2
    assert calls["tda"].conv_tol == pytest.approx(1.0e-8)
    assert calls["tda"].max_cycle == 200
    np.testing.assert_allclose(energies, [-4.0, -3.8, -3.6])
    np.testing.assert_allclose(forces, [-4 * GRADIENT, -4 * (GRADIENT + 1), -4 * (GRADIENT + 2)])
    assert {k: versions[k] for k in ("pyscf_version", "gpu4pyscf_version", "cupy_version", "s1_gradient_source")} == {
        "pyscf_version": "2.test",
        "gpu4pyscf_version": "1.test",
        "cupy_version": "13.test",
        # compute_nacr defaults off, so S1 still comes from the TDA gradient.
        "s1_gradient_source": "tda_gradient",
    }
    assert nacr.shape == (0, 3, 3)
    assert nac_pairs.shape == (0, 2)


@pytest.mark.parametrize("backend, source", [("cpu", 0), ("cpu", 2), ("gpu", 0), ("gpu", 2), ("gpu", "nac")])
def test_a_single_gradient_row_cannot_broadcast_to_every_atom(fake_gpu_stack, backend, source):
    fake_gpu_stack["gradients"][source] = GRADIENT[:1]
    nac = source == "nac"
    options = validate_gpu4pyscf_config({"nroots": 2, "compute_nacr": nac, "density_fit": False})
    with pytest.raises(GPU4PySCFNACError if nac else GPU4PySCFGradientError, match=r"\(1, 3\)") as error:
        run_gpu4pyscf_states(_molecule().atoms, options, device_index=0, backend=backend)
    assert error.value.failed_states == ((1,) if nac else (source,))


def test_labeling_stores_every_state(fake_backend):
    energies, forces = _predictions(2)
    seen_numbers = []

    def fake_run(atoms, options, *, device_index):
        seen_numbers.append(atoms.get_atomic_numbers().tolist())
        assert options["nroots"] == 2
        assert device_index == 0
        return (
            energies.copy(),
            forces.copy(),
            _no_nac(),
            _no_pairs(),
            {
                "pyscf_version": "fake",
                "gpu4pyscf_version": "fake",
                "cupy_version": "fake",
            },
        )

    fake_backend(fake_run)
    molecule = _molecule()
    properties = _properties(2, include_gap=True)
    labeled = label_gpu4pyscf_excited_state_molecule(
        molecule,
        QM_config={"nroots": 2, "energy_offset_eV": -100.0},
        properties_list=properties,
        sampler_config={"energy_offset_eV": -50.0},
        gpus_per_node=4,
    )

    assert seen_numbers == [[8, 1, 1]]
    assert labeled.check_convergence() is True
    assert labeled.get_results()["E0"] == pytest.approx(10.0)
    assert labeled.get_results()["E1"] == pytest.approx(11.0)
    assert labeled.get_results()["E2"] == pytest.approx(12.0)
    assert labeled.get_results()["dE01"] == pytest.approx(1.0)
    for state in range(3):
        np.testing.assert_allclose(labeled.get_results()[f"F{state}"], forces[state])
    metadata = labeled.get_metadata()
    assert metadata["qm_backend"] == "gpu4pyscf"
    assert metadata["qm_device"] == "cuda:0"
    assert metadata["qm_scf_converged"] is True
    assert metadata["qm_tda_converged"] is True
    assert metadata["nroots"] == 2
    assert metadata["n_states"] == 3
    assert metadata["energy_offset_source"] == "QM_config"
    assert metadata["gap_properties"] == ["dE01"]


def test_sampler_energy_offset_is_the_fallback(fake_backend):
    energies, forces = _predictions(1)
    fake_backend(_returns(energies, forces))

    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 1},
        properties_list=_properties(1),
        sampler_config={"energy_offset_eV": -100.0},
    )

    assert labeled.get_results()["E0"] == pytest.approx(10.0)
    assert labeled.get_metadata()["energy_offset_source"] == "sampler_config"


def test_failed_run_leaves_no_partial_labels(fake_backend):

    fake_backend(_raises(GPU4PySCFTDAError("synthetic root failure", failed_states=(2,))))
    molecule = _molecule("failed")
    properties = _properties(2, include_gap=True)
    molecule.store_results({key: np.asarray([123.0]) for key in properties})

    failed = label_gpu4pyscf_excited_state_molecule(
        molecule,
        QM_config={"nroots": 2},
        properties_list=properties,
    )

    assert failed.check_convergence() is False
    assert failed.get_results() == {}
    metadata = failed.get_metadata()
    assert metadata["qm_error_type"] == "GPU4PySCFTDAError"
    assert metadata["qm_failed_stage"] == "tda"
    assert metadata["qm_failed_states"] == [2]
    assert metadata["qm_scf_converged"] is True
    assert metadata["qm_tda_converged"] is False


@pytest.mark.parametrize(
    ("error", "stage", "scf_converged", "tda_converged"),
    [
        (
            GPU4PySCFDependencyError("missing stack"),
            "dependency",
            False,
            False,
        ),
        (
            GPU4PySCFSCFError("failed SCF", failed_states=(0,)),
            "scf",
            False,
            False,
        ),
        (
            GPU4PySCFGradientError("failed gradient", failed_states=(1,)),
            "gradient",
            True,
            True,
        ),
    ],
    ids=["dependency", "scf", "gradient"],
)
def test_failed_stage_is_reported(
    fake_backend,
    error,
    stage,
    scf_converged,
    tda_converged,
):

    fake_backend(_raises(error))
    failed = label_gpu4pyscf_excited_state_molecule(
        _molecule(f"{stage}-failure"),
        QM_config={"nroots": 1},
        properties_list=_properties(1),
    )

    metadata = failed.get_metadata()
    assert failed.check_convergence() is False
    assert metadata["qm_failed_stage"] == stage
    assert metadata["qm_scf_converged"] is scf_converged
    assert metadata["qm_tda_converged"] is tda_converged


def test_malformed_output_marks_frame_failed(fake_backend):
    _, forces = _predictions(1)
    fake_backend(_returns(np.zeros(1), forces))

    failed = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 1},
        properties_list=_properties(1),
    )

    assert failed.check_convergence() is False
    assert failed.get_metadata()["qm_failed_stage"] == "output"
    assert failed.get_metadata()["qm_scf_converged"] is True
    assert failed.get_metadata()["qm_tda_converged"] is True


@pytest.mark.parametrize("backend", ["pyscf", "gpu4pyscf"])
@pytest.mark.parametrize("metadata, info, expected_charge", [
    ({}, {}, 2),
    ({}, {"charge": 0}, 0),
    ({"mult": 1}, {"charge": -2, "mult": 3}, -2),
    ({"charge": 0}, {"charge": -2, "mult": 1}, 0),
], ids=["configured", "ase_neutral", "alf_spin_ase_charge", "alf_neutral"])
def test_pyscf_tasks_resolve_each_state_field_before_labeling(fake_gpu_stack, monkeypatch, metadata, info,
                                                             expected_charge, backend):
    from alframework.qm_interfaces.pyscf import label_pyscf_molecule

    monkeypatch.setattr(gpu4pyscf_module, "select_gpu4pyscf_device", lambda count: _device())
    molecule = _molecule()
    molecule.get_atoms().info.update(info)
    molecule.update_metadata(metadata)
    label = label_pyscf_molecule if backend == "pyscf" else label_gpu4pyscf_excited_state_molecule
    config = {"nroots": 2, "charge": 2, "density_fit": False}
    labeled = label(molecule, QM_config=config, properties_list=_properties(2))
    assert labeled.check_convergence(), labeled.get_metadata().get("qm_error")
    inputs = fake_gpu_stack["molecule"]
    assert (inputs["charge"], inputs["spin"]) == (expected_charge, 0)
    state = labeled.get_metadata()
    assert (state["charge"], state["mult"]) == (expected_charge, 1)
    if backend == "gpu4pyscf":
        assert state["multiplicity"] == 1  # Preserve the GPU task's original metadata key.
    assert molecule.get_atoms().info == info and config["charge"] == 2


@pytest.mark.parametrize("metadata, info, message", [
    ({"charge": 0}, {"mult": 3}, "even-electron singlet"),
    ({}, {"charge": 1}, "impossible"),
    ({"mult": 1}, {"charge": None}, "charge"),
], ids=["ase_triplet", "odd_electron_singlet", "invalid_ase_charge"])
def test_gpu4pyscf_checks_the_resolved_state_before_device_selection(monkeypatch, metadata, info, message):
    monkeypatch.setattr(gpu4pyscf_module, "select_gpu4pyscf_device", lambda count: pytest.fail("Selected a GPU"))
    molecule = _molecule()
    molecule.get_atoms().info.update(info)
    molecule.update_metadata(metadata)
    failed = label_gpu4pyscf_excited_state_molecule(molecule, QM_config={"nroots": 1}, properties_list=_properties())
    assert not failed.check_convergence() and not failed.get_results()
    assert message in failed.get_metadata()["qm_error"]


def test_invalid_molecules_never_reach_the_gpu(monkeypatch):
    selected = []
    monkeypatch.setattr(
        gpu4pyscf_module,
        "select_gpu4pyscf_device",
        lambda count: selected.append(count),
    )
    periodic = _molecule("periodic")
    periodic.get_atoms().set_cell(np.eye(3) * 10.0)
    periodic.get_atoms().set_pbc(True)

    failed = label_gpu4pyscf_excited_state_molecule(
        periodic,
        QM_config={"nroots": 1},
        properties_list=_properties(1),
    )
    assert failed.check_convergence() is False
    assert "nonperiodic" in failed.get_metadata()["qm_error"]

    nonfinite = _molecule("nonfinite")
    nonfinite.get_atoms().positions[0, 0] = np.nan
    failed = label_gpu4pyscf_excited_state_molecule(
        nonfinite,
        QM_config={"nroots": 1},
        properties_list=_properties(1),
    )
    assert failed.check_convergence() is False
    assert "finite" in failed.get_metadata()["qm_error"]
    assert selected == []


def test_labels_can_be_saved_to_hdf5(fake_backend, tmp_path):
    energies, forces = _predictions(1)
    fake_backend(_returns(energies, forces))
    properties = _properties(1, include_gap=True)
    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule("gpu4pyscf-water"),
        QM_config={"nroots": 1},
        properties_list=properties,
    )
    path = tmp_path / "gpu4pyscf-labels.h5"

    store_current_data(str(path), [labeled], properties)

    with h5py.File(path, "r") as handle:
        group = handle["H02_O01"]
        assert group["state_0_energy"][0] == pytest.approx(-90.0)
        assert group["state_1_energy"][0] == pytest.approx(-89.0)
        assert group["gap_01"][0] == pytest.approx(1.0)
        # Sorted to H, H, O, with each state's forces moving with their atoms.
        np.testing.assert_allclose(group["state_0_forces"][:], forces[[0]][:, [1, 2, 0]])
        np.testing.assert_allclose(group["state_1_forces"][:], forces[[1]][:, [1, 2, 0]])


def test_task_accepts_the_coordinator_inputs(fake_backend):
    energies, forces = _predictions(1)
    fake_backend(_returns(energies, forces))
    molecule = _molecule("task-contract")
    task_input = build_input_dict(
        gpu4pyscf_excited_state_task.func,
        [
            {
                "molecule_object": molecule,
                "QM_config": {"nroots": 1},
            },
            {"properties_list": _properties(1)},
            {"sampler_config": {}},
            {"gpus_per_node": 4},
        ],
        raise_on_fail=True,
    )

    labeled = gpu4pyscf_excited_state_task.func(**task_input)

    assert labeled.check_convergence() is True
    assert set(labeled.get_results()) == {"E0", "F0", "E1", "F1"}
    assert gpu4pyscf_excited_state_task.executors == ["alf_QM_executor"]


def test_nac_pairs_are_ordered_combinations():
    assert excited_excited_nac_pairs(1) == ()
    assert excited_excited_nac_pairs(2) == ((1, 2),)
    assert excited_excited_nac_pairs(3) == ((1, 2), (1, 3), (2, 3))
    # n excited states give n(n - 1)/2 distinct pairs.
    assert len(excited_excited_nac_pairs(5)) == 10
    assert len(excited_excited_nac_pairs(6)) == 15


def test_nacr_is_off_by_default():
    assert validate_gpu4pyscf_config({})["compute_nacr"] is False
    assert validate_gpu4pyscf_config({"compute_nacr": True, "nroots": 2})["compute_nacr"] is True

    with pytest.raises(ValueError, match="compute_nacr requires nroots >= 2"):
        validate_gpu4pyscf_config({"compute_nacr": True, "nroots": 1})
    with pytest.raises(ValueError, match="compute_nacr must be a Boolean"):
        validate_gpu4pyscf_config({"compute_nacr": "yes"})


def test_nacr_property_must_match_the_setting():
    with_nacr = _properties(2, include_nacr=True)
    without = _properties(2)

    validate_gpu4pyscf_properties(with_nacr, nroots=2, compute_nacr=True)
    validate_gpu4pyscf_properties(without, nroots=2, compute_nacr=False)

    with pytest.raises(ValueError, match="compute_nacr requires properties_list"):
        validate_gpu4pyscf_properties(without, nroots=2, compute_nacr=True)
    with pytest.raises(ValueError, match="compute_nacr is false"):
        validate_gpu4pyscf_properties(with_nacr, nroots=2, compute_nacr=False)

    wrong_scope = _properties(2)
    wrong_scope[NACR_PROPERTY_KEY] = ["nacr", "atomic", 1.0]
    with pytest.raises(ValueError, match="must use the 'pair_atomic' scope"):
        validate_gpu4pyscf_properties(wrong_scope, nroots=2, compute_nacr=True)


def test_malformed_nacr_is_rejected():
    nacr, pairs = _nac_predictions(3)
    validated_nacr, validated_pairs = gpu4pyscf_module._validated_nac_outputs(nacr, pairs, nroots=3, atom_count=3)
    np.testing.assert_allclose(validated_nacr, nacr)
    np.testing.assert_array_equal(validated_pairs, pairs)

    with pytest.raises(GPU4PySCFOutputError, match="pair ordering"):
        gpu4pyscf_module._validated_nac_outputs(nacr, pairs[::-1], nroots=3, atom_count=3)
    with pytest.raises(GPU4PySCFOutputError, match="malformed coupling vectors"):
        gpu4pyscf_module._validated_nac_outputs(nacr[:, :2], pairs, nroots=3, atom_count=3)
    with pytest.raises(GPU4PySCFOutputError, match="malformed NAC pair index"):
        gpu4pyscf_module._validated_nac_outputs(nacr, pairs[:1], nroots=3, atom_count=3)
    nonfinite = nacr.copy()
    nonfinite[0, 0, 0] = np.nan
    with pytest.raises(GPU4PySCFOutputError, match="non-finite coupling"):
        gpu4pyscf_module._validated_nac_outputs(nonfinite, pairs, nroots=3, atom_count=3)


def test_gpu4pyscf_labeling_stores_nonadiabatic_coupling_vectors(fake_backend):
    energies, forces = _predictions(2)
    nacr, pairs = _nac_predictions(2)
    fake_backend(_returns(energies, forces, nacr, pairs, {"s1_gradient_source": "nac_solver"}))

    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2, "compute_nacr": True},
        properties_list=_properties(2, include_nacr=True),
    )

    assert labeled.check_convergence() is True
    results = labeled.get_results()
    np.testing.assert_allclose(results[NACR_PROPERTY_KEY], nacr)
    assert results[NACR_PROPERTY_KEY].shape == (1, 3, 3)

    metadata = labeled.get_metadata()
    assert metadata["compute_nacr"] is True
    assert metadata["nac_pairs"] == [[1, 2]]
    assert metadata["nac_scope"] == "excited_excited"
    assert metadata["nacr_units"] == "angstrom^-1"
    assert metadata["qm_nac_converged"] is True
    assert metadata["s1_gradient_source"] == "nac_solver"


def test_labeling_without_nacr_stores_none(fake_backend):
    energies, forces = _predictions(2)
    fake_backend(_returns(energies, forces))

    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2},
        properties_list=_properties(2),
    )

    assert labeled.check_convergence() is True
    assert NACR_PROPERTY_KEY not in labeled.get_results()
    metadata = labeled.get_metadata()
    assert metadata["compute_nacr"] is False
    assert "nac_pairs" not in metadata


def test_nac_failure_marks_frame_failed(fake_backend):

    fake_backend(_raises(GPU4PySCFNACError("coupling solver exploded", failed_states=(1, 2))))

    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2, "compute_nacr": True},
        properties_list=_properties(2, include_nacr=True),
    )

    assert labeled.check_convergence() is False
    metadata = labeled.get_metadata()
    assert metadata["qm_failed_stage"] == "nac"
    # SCF and TDA completed before the coupling stage; NAC did not.
    assert metadata["qm_scf_converged"] is True
    assert metadata["qm_tda_converged"] is True
    assert metadata["qm_nac_converged"] is False
    assert metadata["qm_failed_states"] == [1, 2]
    assert NACR_PROPERTY_KEY not in labeled.get_results()


def test_nacr_survives_hdf5_storage(fake_backend, tmp_path):
    energies, forces = _predictions(2)
    nacr, pairs = _nac_predictions(2)
    fake_backend(_returns(energies, forces, nacr, pairs))
    properties = _properties(2, include_nacr=True)
    labeled = label_gpu4pyscf_excited_state_molecule(
        _molecule(),
        QM_config={"nroots": 2, "compute_nacr": True},
        properties_list=properties,
    )

    h5path = str(tmp_path / "nacr.h5")
    store_current_data(h5path, [labeled], properties)

    with h5py.File(h5path, "r") as handle:
        group = handle[list(handle.keys())[0]]
        # [frames, pairs, atoms, 3]
        assert group["nacr"].shape == (1, 1, 3, 3)
        atom_order = np.argsort(labeled.get_atoms().numbers, kind="stable")
        np.testing.assert_allclose(group["nacr"][0], nacr[:, atom_order])
        # The pair index is stored once per group, not per frame.
        assert group["nac_pairs"].shape == (1, 2)
        np.testing.assert_array_equal(group["nac_pairs"][...], pairs)
        assert group["state_0_forces"].shape == (1, 3, 3)


def test_optical_properties_are_stored(fake_backend, tmp_path):
    def runner(atoms, options, **kw):
        assert options["_compute_optical"]
        return (
            np.array([-10.0, -9.0]),
            np.zeros((2, len(atoms), 3)),
            None,
            None,
            {"_transition_dipoles": np.array([[0.1, -0.2, 0.3]]), "_oscillator_strengths": np.array([0.2])},
        )

    fake_backend(runner)
    props = _properties(1, include_gap=True)
    props.update(
        {k: [k, "system", 1.0] for k in ("transition_dipoles", "oscillator_strengths", "absolute_state_energies")}
    )
    m = label_gpu4pyscf_excited_state_molecule(
        _molecule(), QM_config={"nroots": 1, "energy_offset_eV": -8.0}, properties_list=props
    )
    assert m.check_convergence()
    assert m.get_results()["E0"] == -2.0
    assert m.get_results()["dE01"] == 1.0
    np.testing.assert_array_equal(m.get_results()["absolute_state_energies"], [-10, -9])
    store_current_data(str(tmp_path / "optics.h5"), [m], props)
    with h5py.File(tmp_path / "optics.h5") as h5:
        g = next(iter(h5.values()))
        np.testing.assert_allclose(g["transition_dipoles"][:], [[[0.1, -0.2, 0.3]]])
        assert g["oscillator_strengths"][0, 0] == pytest.approx(0.2)


@pytest.mark.parametrize("strength", [-0.1, np.nan])
def test_invalid_optics_mark_frame_failed(fake_backend, strength):
    fake_backend(
        lambda *a, **k: (
            np.array([-10.0, -9.0]),
            np.zeros((2, 3, 3)),
            None,
            None,
            {"_transition_dipoles": np.ones((1, 3)), "_oscillator_strengths": np.array([strength])},
        )
    )
    props = _properties(1)
    props["oscillator_strengths"] = ["oscillator_strengths", "system", 1.0]
    m = label_gpu4pyscf_excited_state_molecule(_molecule(), QM_config={"nroots": 1}, properties_list=props)
    assert not m.check_convergence()
    assert m.get_results() == {}


def test_single_gpu_setting_applies_only_during_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "gpu4pyscf.__config__", raising=False)
    config = SimpleNamespace(num_devices=4)
    fake = SimpleNamespace(__config__=config)
    seen = []

    def load(name):
        seen.append((name, config.num_devices))
        return name

    monkeypatch.setattr(gpu4pyscf_module.importlib, "import_module", load)
    gpu4pyscf_module._single_device_backend(fake)
    assert seen == [("gpu4pyscf", 1), ("gpu4pyscf.dft", 1)]
    assert config.num_devices == 4


def test_multi_gpu_backend_already_loaded_is_rejected(monkeypatch, fake_gpu_stack):
    monkeypatch.setitem(sys.modules, "gpu4pyscf.__config__", SimpleNamespace(num_devices=4))
    with pytest.raises(GPU4PySCFDeviceError, match="multi-GPU"):
        run_gpu4pyscf_states(_molecule().get_atoms(), validate_gpu4pyscf_config({}), device_index=0)


def test_tight_tda_tolerance_keeps_small_corrections():
    config = validate_gpu4pyscf_config({"tda_conv_tol": 1e-8})
    assert config["tda_lindep"] < config["tda_conv_tol"] ** 2


@pytest.mark.parametrize("device", [1, 2, 3])
def test_gpu4pyscf_rejects_nonzero_device_before_import(monkeypatch, device):
    def forbidden(name):
        pytest.fail("GPU backend must not import on a nonzero local device")
    monkeypatch.setattr(gpu4pyscf_module.importlib, "import_module", forbidden)
    with pytest.raises(GPU4PySCFDeviceError, match="local CUDA device 0"):
        run_gpu4pyscf_states(_molecule().get_atoms(), {}, device_index=device)


# Ground-state calculations: nroots 0.

GROUND_STATE_PROPERTIES = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}


def test_ground_state_run_skips_tda(fake_gpu_stack):
    calls = fake_gpu_stack
    energies, forces, nacr, nac_pairs, versions = run_gpu4pyscf_states(
        _molecule().get_atoms(), validate_gpu4pyscf_config({"nroots": 0}), device_index=0)

    assert "tda" not in calls and "tda_kernel" not in calls
    assert calls["gradient_states"] == []
    np.testing.assert_allclose(energies, [-4.0])
    np.testing.assert_allclose(forces, [-4 * GRADIENT])
    assert versions["s1_gradient_source"] == "none" and versions["qm_tda_seconds"] == 0.0
    assert nacr.shape == (0, 3, 3) and nac_pairs.shape == (0, 2)


def test_ground_state_run_matches_the_ground_state_of_an_excited_run(fake_gpu_stack):
    atoms = _molecule().get_atoms()
    ground = run_gpu4pyscf_states(atoms, validate_gpu4pyscf_config({"nroots": 0}), device_index=0)
    excited = run_gpu4pyscf_states(atoms, validate_gpu4pyscf_config({"nroots": 2}), device_index=0)
    np.testing.assert_array_equal(ground[0], excited[0][:1])
    np.testing.assert_array_equal(ground[1], excited[1][:1])


@pytest.mark.parametrize("response", [False, True])
@pytest.mark.parametrize("nroots", [0, 2])
def test_ground_grid_response_routes_to_s0_only(fake_gpu_stack, response, nroots):
    options = validate_gpu4pyscf_config({"nroots": nroots, "ground_state_grid_response": response})
    *_, versions = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert fake_gpu_stack["ground_grid_response"] == [response]
    assert versions["ground_state_grid_response"] is response
    assert fake_gpu_stack["gradient_states"] == list(range(1, nroots + 1))


def test_ground_grid_response_is_opt_in(fake_gpu_stack):
    options = validate_gpu4pyscf_config({"nroots": 2})
    *_, versions = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0)
    assert fake_gpu_stack["ground_grid_response"] == [False]
    assert versions["ground_state_grid_response"] is False


@pytest.mark.parametrize("response", [False, True])
@pytest.mark.parametrize("nroots", [0, 2])
def test_cpu_ground_grid_response_uses_the_same_option(fake_gpu_stack, response, nroots):
    options = validate_gpu4pyscf_config({"nroots": nroots, "ground_state_grid_response": response})
    *_, versions = run_gpu4pyscf_states(_molecule().atoms, options, device_index=0, backend="cpu")
    assert fake_gpu_stack["ground_grid_response"] == [response]
    assert versions["ground_state_grid_response"] is response
    assert fake_gpu_stack["device"] == []


@pytest.mark.parametrize("value", [None, 0, 1, "true", np.bool_(True)])
def test_ground_grid_response_requires_a_boolean(value):
    with pytest.raises(ValueError, match="ground_state_grid_response"):
        validate_gpu4pyscf_config({"ground_state_grid_response": value})


@pytest.mark.parametrize(
    "extra",
    [{"dE01": ["gap_01", "system", 1.0]}, {"transition_dipoles": ["tdm", "system", 1.0]},
     {"oscillator_strengths": ["f", "system", 1.0]}, {"vertical_excitation_energies": ["vee", "system", 1.0]},
     {NACR_PROPERTY_KEY: ["nacr", "pair_atomic", 1.0]}],
    ids=["gap", "dipoles", "strengths", "vertical", "nacr"],
)
def test_ground_state_run_refuses_excited_state_properties(extra):
    with pytest.raises(ValueError, match="ground-state calculation|state"):
        validate_gpu4pyscf_properties(dict(GROUND_STATE_PROPERTIES, **extra), nroots=0)


def test_ground_state_run_needs_exactly_one_state():
    validate_gpu4pyscf_properties(GROUND_STATE_PROPERTIES, nroots=0)
    with pytest.raises(ValueError, match="nroots \\+ 1"):
        validate_gpu4pyscf_properties(_properties(1), nroots=0)


@pytest.mark.parametrize("info, charge", [({}, 0), ({"charge": 2}, 2)], ids=["default", "ase_charge"])
def test_ground_state_labels_are_stored_as_energy_and_forces(fake_gpu_stack, monkeypatch, tmp_path, info, charge):
    """E0 and F0 can be stored under the names ground-state trainers and fine-tuning read."""
    from alframework.ml_interfaces.fine_tuning import shard_atoms

    monkeypatch.setattr(gpu4pyscf_module, "select_gpu4pyscf_device", lambda count: _device())
    molecule = _molecule("mol-0000-0000000000")
    molecule.get_atoms().info.update(info)
    labeled = label_gpu4pyscf_excited_state_molecule(
        molecule, QM_config={"nroots": 0}, properties_list=GROUND_STATE_PROPERTIES)
    assert labeled.check_convergence()
    assert fake_gpu_stack["molecule"]["charge"] == charge
    assert set(labeled.get_results()) == {"E0", "F0"}
    metadata = labeled.get_metadata()
    assert metadata["nroots"] == 0 and metadata["n_states"] == 1 and metadata["qm_tda_converged"] is None

    path = tmp_path / "data-0000.h5"
    store_current_data(str(path), [labeled], GROUND_STATE_PROPERTIES)
    with h5py.File(path, "r") as handle:
        group = handle["H02_O01"]
        # The shard records the state used for each structure.
        assert set(group) == {"_id", "coordinates", "energy", "forces", "species", "total_charge",
                              "spin_multiplicity"}
        assert group["energy"][0] == pytest.approx(-4.0)
        assert (group["total_charge"][0], group["spin_multiplicity"][0]) == (charge, 1)
    (frame,) = shard_atoms([path])
    assert frame.info["REF_energy"] == pytest.approx(-4.0)
    # The shard sorts atoms by atomic number (H, H, O), and the forces move with them.
    np.testing.assert_allclose(frame.numbers, [1, 1, 8])
    np.testing.assert_allclose(frame.arrays["REF_forces"], -4 * GRADIENT[[1, 2, 0]])
    assert (frame.info["charge"], frame.info["spin"]) == (charge, 1)


def test_hippynn_ground_state_reader_reads_a_ground_state_shard(fake_backend, tmp_path):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    energies, forces = _predictions(0)
    fake_backend(_returns(energies, forces))
    labeled = [label_gpu4pyscf_excited_state_molecule(_molecule(f"mol-0000-000000000{i}"), QM_config={"nroots": 0},
                                                      properties_list=GROUND_STATE_PROPERTIES) for i in range(3)]
    store_current_data(str(tmp_path / "data-0000.h5"), labeled, GROUND_STATE_PROPERTIES)
    database = ALFPyAniDirectoryDB(directory=str(tmp_path), inputs=["species", "coordinates"],
                                   targets=["energy", "forces"], quiet=True, seed=0)
    assert len(database.arr_dict["energy"]) == 3
    assert "total_charge" not in database.arr_dict  # The ground-state reader drops what the model doesn't name.


def test_the_dipole_origin_is_the_nuclear_charge_center():
    """The origin TDDFT transition dipoles are taken about (as PySCF's TDDFT uses): sum Z r / sum Z, in Bohr."""
    gto = pytest.importorskip("pyscf.gto")
    from alframework.qm_interfaces.pyscf.gpu4pyscf import nuclear_charge_center
    mol = gto.M(atom="O 0 0 0.2; H 0 1.4 -1.0; H 0.2 -1.4 -0.9", basis="sto-3g", unit="Bohr")
    expected = (8 * np.array([0, 0, 0.2]) + np.array([0, 1.4, -1.0]) + np.array([0.2, -1.4, -0.9])) / 10
    np.testing.assert_allclose(nuclear_charge_center(mol), expected, rtol=0, atol=1e-12)


def test_gpu4pyscf_refuses_unknown_settings_at_startup():
    from alframework.qm_interfaces.pyscf.gpu4pyscf import gpu4pyscf_excited_state_task
    from alframework.tools.capabilities import validate_task_config

    with pytest.raises(ValueError, match=r"Unknown GPU4PySCF settings: \['n_roots'\]"):
        validate_gpu4pyscf_config({"n_roots": 3})
    assert validate_gpu4pyscf_config({"nroots": 1, "batching": {"mode": "sequential"}})["nroots"] == 1
    with pytest.raises(ValueError, match="n_roots"):
        validate_task_config(gpu4pyscf_excited_state_task, {"n_roots": 3}, {"properties_list": _properties(1)})
    validate_task_config(gpu4pyscf_excited_state_task, {"nroots": 1}, {"properties_list": _properties(1)})
