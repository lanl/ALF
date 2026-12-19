"""Choosing a GPU for a worker, without changing process-wide visibility settings.

Needs no GPU: torch and the visible devices are faked, so this runs anywhere, including Actions.
"""

import importlib
import os
import sys
from types import SimpleNamespace

import pytest
from ase import Atoms

from alframework.samplers import batched_mlmd
from alframework.tools import gpu
from alframework.tools.gpu import VISIBILITY_VARIABLES, neurochem_device, sampling_device, use_device
from alframework.tools.molecules import MoleculesObject


@pytest.fixture(autouse=True)
def clean_worker(monkeypatch):
    for key in (*VISIBILITY_VARIABLES, "PARSL_WORKER_RANK"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def amd_driver(monkeypatch, tmp_path):
    """Keep the host's driver out of simulated runtimes. AMD host tests create the device file."""
    driver = tmp_path / "kfd"
    monkeypatch.setattr(gpu, "AMD_GPU_DRIVER", str(driver))
    return driver


def runtime(monkeypatch, count, hip=None):
    """Fake torch with ``count`` visible GPUs; returns the devices made current with ``set_device``."""
    current = []
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: count > 0, device_count=lambda: count,
                                 set_device=current.append),
            version=SimpleNamespace(hip=hip, cuda=None if hip else "12.4"),
            device=str,
        ),
    )
    return current


@pytest.mark.parametrize(
    "masks,count,rank,cap,expected",
    [
        ({}, 4, "5", 4, "cuda:1"),
        ({}, 8, "5", 2, "cuda:1"),
        ({}, 2, "5", 8, "cuda:1"),
        ({}, 2, None, 0, "cuda:0"),
        ({}, 3, "5", None, "cuda:2"),
        ({"CUDA_VISIBLE_DEVICES": "2,5"}, 2, "3", 1, "cuda:1"),
        ({"CUDA_VISIBLE_DEVICES": "5,2"}, 2, "2", 4, "cuda:0"),
        ({"CUDA_VISIBLE_DEVICES": "GPU-one,GPU-two"}, 2, "5", 4, "cuda:1"),
        ({"CUDA_VISIBLE_DEVICES": "MIG-one"}, 1, "5", 4, "cuda:0"),
        ({"ROCR_VISIBLE_DEVICES": "2,5"}, 2, "5", 4, "cuda:1"),
        ({"HIP_VISIBLE_DEVICES": "1"}, 1, "5", 4, "cuda:0"),
        ({"ROCR_VISIBLE_DEVICES": "2,5", "HIP_VISIBLE_DEVICES": "1"}, 1, "5", 4, "cuda:0"),
        ({"ROCR_VISIBLE_DEVICES": "GPU-one,GPU-two", "CUDA_VISIBLE_DEVICES": "1"}, 1, "5", 4, "cuda:0"),
    ],
    ids=[
        "no_mask",
        "cap_below_visible",
        "cap_above_visible",
        "no_rank",
        "no_cap",
        "cuda_mask",
        "cuda_mask_unsorted",
        "cuda_uuid_mask",
        "cuda_mig_mask",
        "rocr_mask",
        "hip_mask",
        "rocr_plus_hip",
        "rocr_uuid_plus_cuda",
    ],
)
def test_worker_rank_picks_a_visible_gpu(monkeypatch, masks, count, rank, cap, expected):
    runtime(monkeypatch, count)
    for key, value in masks.items():
        monkeypatch.setenv(key, value)
    if rank is not None:
        monkeypatch.setenv("PARSL_WORKER_RANK", rank)
    before = dict(os.environ)
    for _ in range(3):  # A reused worker must not progressively narrow/reindex its mask.
        assert sampling_device({}, cap) == expected
        assert sampling_device({"device": "cuda"}, cap) == expected
    assert dict(os.environ) == before


def test_amd_runtime_picks_the_same_gpu(monkeypatch):
    runtime(monkeypatch, 2, hip="6.4")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,5")
    monkeypatch.setenv("PARSL_WORKER_RANK", "5")
    assert sampling_device({}, 4) == "cuda:1"
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "2,5"


@pytest.mark.parametrize("mask", ["", "-1", "NoDevFiles"])
def test_hidden_gpus_stay_hidden(monkeypatch, mask):
    runtime(monkeypatch, 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("PARSL_WORKER_RANK", "5")
    assert sampling_device({}, 4) == "cpu"
    with pytest.raises(RuntimeError, match="No GPU"):
        sampling_device({"device": "cuda"}, 4)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == mask


@pytest.mark.parametrize("mask", ["", "-1", "NoDevFiles"])
@pytest.mark.parametrize(
    "hip,hidden,inherited",
    [
        (None, "CUDA_VISIBLE_DEVICES", {"ROCR_VISIBLE_DEVICES": "3"}),
        ("7.1", "CUDA_VISIBLE_DEVICES", {"ROCR_VISIBLE_DEVICES": "3"}),
        ("7.1", "HIP_VISIBLE_DEVICES", {"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}),
        ("7.1", "ROCR_VISIBLE_DEVICES", {"HIP_VISIBLE_DEVICES": "0"}),
    ],
    ids=["cuda_with_rocr_assignment", "amd_cuda_hide", "amd_hip_hide", "amd_rocr_hide"],
)
def test_intentional_cpu_masks_override_inherited_gpu_assignments(monkeypatch, mask, hip, hidden, inherited):
    runtime(monkeypatch, 0, hip=hip)
    for key, value in {**inherited, hidden: mask}.items():
        monkeypatch.setenv(key, value)
    before = dict(os.environ)
    assert sampling_device({}) == "cpu"
    with pytest.raises(RuntimeError, match="No GPU"):
        sampling_device({"device": "cuda"})
    assert dict(os.environ) == before


@pytest.mark.parametrize(
    "hip,masks",
    [
        (None, {"CUDA_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}),
        ("7.1", {"ROCR_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": ""}),
    ],
    ids=["cuda_ignores_amd_masks", "hip_overrides_cuda_mask"],
)
def test_irrelevant_hidden_masks_do_not_hide_a_broken_gpu_assignment(monkeypatch, hip, masks):
    runtime(monkeypatch, 0, hip=hip)
    for key, value in masks.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="none is visible"):
        sampling_device({})


def test_cuda_runtime_ignores_an_amd_assignment(monkeypatch):
    runtime(monkeypatch, 0)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    assert sampling_device({}) == "cpu"


def test_cpu_works_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("PARSL_WORKER_RANK", "not-an-integer")
    before = dict(os.environ)
    assert sampling_device({"device": "cpu"}, 0) == "cpu"
    assert sampling_device({}) == "cpu"
    with pytest.raises(RuntimeError, match="No GPU"):
        sampling_device({"device": "cuda"}, 4)
    assert dict(os.environ) == before


def test_requested_device_overrides_worker_rank(monkeypatch):
    runtime(monkeypatch, 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    monkeypatch.setenv("PARSL_WORKER_RANK", "0")
    assert sampling_device({"device": "cuda:1"}, 1) == "cuda:1"
    for value in ["cuda:2", "cuda:-1", "cuda:bad"]:
        with pytest.raises(ValueError, match="CUDA device"):
            sampling_device({"device": value}, 4)


@pytest.mark.parametrize(
    "rank,cap",
    [("bad", 4), ("-1", 4), ("0", -1), ("0", 1.5)],
    ids=["bad_rank", "negative_rank", "negative_cap", "fractional_cap"],
)
def test_invalid_rank_or_cap_is_rejected(monkeypatch, rank, cap):
    runtime(monkeypatch, 2)
    monkeypatch.setenv("PARSL_WORKER_RANK", rank)
    with pytest.raises(ValueError):
        sampling_device({}, cap)


@pytest.mark.parametrize(
    "mask,expected",
    [(None, "cuda:1"), ("2,5", "cuda:1"), ("GPU-a,GPU-b", "cuda:1"), ("MIG-a", "cuda:0"), ("2,-1,5", "cuda:0")],
    ids=["no_mask", "numeric_mask", "uuid_mask", "mig_mask", "mask_with_hidden_device"],
)
def test_neurochem_selects_gpu_without_torch(monkeypatch, mask, expected):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("PARSL_WORKER_RANK", "5")
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    before = dict(os.environ)
    assert neurochem_device({}, 4) == expected
    assert dict(os.environ) == before


@pytest.mark.parametrize("mask", ["", "-1", "NoDevFiles"])
def test_neurochem_fails_when_gpus_are_hidden(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(RuntimeError, match="No GPU"):
        neurochem_device({}, 4)


def test_neurochem_honors_requested_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    assert neurochem_device({"device": "cuda:1"}, 1) == "cuda:1"
    with pytest.raises(ValueError, match="requires a CUDA"):
        neurochem_device({"device": "cpu"}, 4)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(ValueError, match="positive gpus_per_node"):
        neurochem_device({}, 0)


@pytest.mark.parametrize("neurochem", [False, True], ids=["ase", "neurochem"])
def test_legacy_sampler_uses_the_selected_gpu(monkeypatch, neurochem):
    module = importlib.import_module("alframework.samplers.mlmd_sampling")
    current = runtime(monkeypatch, 2)
    monkeypatch.setenv("PARSL_WORKER_RANK", "5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    captured = {}

    def loader(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return []

    monkeypatch.setattr(module, "load_module_from_config", lambda *args: loader)
    monkeypatch.setattr(module, "MLMD_calculator", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "mlmd_sampling", lambda molecule_object: molecule_object)
    config = dict(
        amp_temp=[0, 0],
        per_temp=[1, 1],
        srt_temp=[0, 0],
        end_temp=[0, 0],
        amp_dens=None,
        per_dens=None,
        end_dens=None,
        MLMD_calculator_options={},
    )
    if neurochem:
        config["use_potential_specific_code"] = "neurochem"
    molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]), "device")
    before = {key: os.environ.get(key) for key in VISIBILITY_VARIABLES}
    result = module.simple_mlmd_sampling_task.func(molecule, config, "/models/{:04d}", 3, 4)
    if hasattr(result, "reraise"):
        result.reraise()
    assert result is molecule
    if neurochem:
        assert captured["args"][0]["gpu"] == "1"
    else:
        assert captured["kwargs"]["device"] == "cuda:1"
    assert {key: os.environ.get(key) for key in VISIBILITY_VARIABLES} == before
    # The ASE path computes on cuda:1 and makes it current; NeuroChem selects by gpu index.
    assert current == ([] if neurochem else ["cuda:1"])


def test_batched_sampler_uses_the_selected_gpu(monkeypatch):
    current = runtime(monkeypatch, 2)
    monkeypatch.setenv("PARSL_WORKER_RANK", "5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    captured = {}

    def loader(path, device):
        captured["loader"] = device
        return object()

    def sample(molecules, models, config, device):
        captured["engine"] = device
        return molecules

    monkeypatch.setattr(batched_mlmd, "load_module_from_config", lambda *args: loader)
    monkeypatch.setattr(batched_mlmd, "sample_trajectories", sample)
    result = batched_mlmd.mlmd_trajectories_task.func([], {"batched_calculator": "test"}, "/models/{}", 3, 4)
    if hasattr(result, "reraise"):
        result.reraise()
    assert result == []
    assert captured == {"loader": "cuda:1", "engine": "cuda:1"}
    # Device-less CUDA calls in the workers then land on cuda:1, not GPU 0.
    assert current == ["cuda:1"]


# Parsl's available_accelerators gives worker N both CUDA_VISIBLE_DEVICES=N and ROCR_VISIBLE_DEVICES=N.
@pytest.mark.parametrize(
    "masks,amd,changed",
    [
        ({"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}, True, True),
        ({"ROCR_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "2, 3"}, True, True),
        ({"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}, True, True),
        ({"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}, False, False),
        ({"ROCR_VISIBLE_DEVICES": "2,5", "CUDA_VISIBLE_DEVICES": "1"}, True, False),
        ({"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "0"}, True, False),
        ({"ROCR_VISIBLE_DEVICES": "3"}, True, False),
        ({"CUDA_VISIBLE_DEVICES": "3"}, True, False),
        ({"ROCR_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}, True, False),
    ],
    ids=["parsl_one_gpu", "parsl_gpu_group", "parsl_gpu_0", "nvidia_node", "nested_mask", "hip_mask_too",
         "rocr_only", "cuda_only", "empty_masks"],
)
def test_amd_nodes_drop_a_cuda_mask_that_repeats_rocr(masks, amd, changed):
    from alframework.tools.gpu import normalize_amd_visibility

    environ = dict(masks)
    assert normalize_amd_visibility(environ, amd=amd) is changed
    expected = {k: v for k, v in masks.items() if not (changed and k == "CUDA_VISIBLE_DEVICES")}
    assert environ == expected
    assert normalize_amd_visibility(environ, amd=amd) is False, "a second call changes nothing"


@pytest.mark.slow
def test_importing_alframework_fixes_parsl_masks_on_an_amd_node():
    import subprocess

    if not os.path.exists("/dev/kfd"):
        pytest.skip("not an AMD GPU node")
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="3", CUDA_VISIBLE_DEVICES="3")
    out = subprocess.run([sys.executable, "-c", "import os, alframework; print(os.environ.get('CUDA_VISIBLE_DEVICES'))"],
                         env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert out == "None"


@pytest.mark.parametrize("hip,masks", [("6.4", {"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}),
                                       (None, {"CUDA_VISIBLE_DEVICES": "2,5"})], ids=["amd_parsl", "cuda"])
def test_an_assigned_gpu_that_is_not_visible_is_an_error_not_the_cpu(monkeypatch, hip, masks):
    runtime(monkeypatch, 0, hip=hip)
    for key, value in masks.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="none is visible") as error:
        sampling_device({}, 4)
    assignment = str(error.value).partition("none is visible")[0]
    assert all(key in assignment for key in masks)
    assert sampling_device({"device": "cpu"}, 4) == "cpu", "the CPU stays available on purpose"


def test_an_assigned_gpu_with_a_cpu_only_torch_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None, cuda=None)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="none is visible. This PyTorch build has no GPU support"):
        sampling_device({}, 4)


def test_an_assigned_gpu_with_a_gpu_torch_explains_the_amd_masks(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip="6.4", cuda=None)))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match="repeats ROCR_VISIBLE_DEVICES"):
        sampling_device({}, 4)


def test_use_device_makes_only_indexed_cuda_devices_current(monkeypatch):
    current = runtime(monkeypatch, 4)
    for device in ("cpu", "cuda", "mps"):
        assert use_device(device) == device
    assert current == []
    assert use_device("cuda:3") == "cuda:3" and current == ["cuda:3"]


@pytest.mark.parametrize("cuda", ["12.4", None], ids=["cuda_build", "cpu_build"])
def test_an_amd_node_without_a_rocm_torch_is_an_error_not_the_cpu(monkeypatch, cuda, amd_driver):
    amd_driver.touch()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None, cuda=cuda)))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match="no AMD GPU support"):
        sampling_device({}, 4)
