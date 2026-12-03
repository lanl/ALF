"""Resolve worker GPU devices and handle scheduler visibility masks.

The CUDA/HIP runtime owns mask interpretation and local device numbering.
In particular, ROCr and HIP masks must not be independently reindexed here.
The one exception is ``normalize_amd_visibility``, which removes a CUDA mask
that only repeats the ROCr mask on AMD nodes, where it would hide the GPU.
"""
import os


VISIBILITY_VARIABLES = ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES')
HIDDEN_MASKS = ('', '-1', 'NoDevFiles')
AMD_GPU_DRIVER = '/dev/kfd'


def mask_entries(mask):
    """The device entries of a visibility mask such as ``"2, 5"``."""
    return [entry.strip() for entry in mask.split(',') if entry.strip()]


def normalize_amd_visibility(environ=None, amd=None):
    """On an AMD GPU node, drop a ``CUDA_VISIBLE_DEVICES`` that only repeats ``ROCR_VISIBLE_DEVICES``.

    Parsl's HighThroughputExecutor gives a worker accelerator ``N`` by setting both masks to ``N``. On AMD,
    ROCr first narrows the node to that GPU, numbered 0, and HIP then applies ``CUDA_VISIBLE_DEVICES=N`` to
    what is left, so every worker but the one on GPU 0 sees no GPU (7 of 8 on an 8-GPU node). The repeat
    adds nothing there, so it is removed. NVIDIA nodes, where ``CUDA_VISIBLE_DEVICES`` is the mask that
    counts, and every other combination are left alone. ``amd`` defaults to whether the AMD GPU driver
    (``/dev/kfd``) is present. This must run before the process first uses the GPU runtime, which reads the
    masks once; importing ``alframework`` runs it. ``environ`` defaults to the current process
    environment. Returns whether the environment changed.
    """
    environ = os.environ if environ is None else environ
    rocr, cuda = environ.get('ROCR_VISIBLE_DEVICES'), environ.get('CUDA_VISIBLE_DEVICES')
    if not rocr or cuda is None or environ.get('HIP_VISIBLE_DEVICES') is not None:
        return False
    if mask_entries(cuda) != mask_entries(rocr) or not mask_entries(rocr):
        return False
    if not (os.path.exists(AMD_GPU_DRIVER) if amd is None else amd):
        return False
    del environ['CUDA_VISIBLE_DEVICES']
    return True


def _assigned_masks(environ=None, *, amd=False):
    """Runtime-relevant GPU assignments, or none when an effective mask hides every GPU.

    NVIDIA uses only the CUDA mask. On AMD, ROCr narrows the devices first, then HIP uses its own mask
    if set, otherwise the CUDA mask. An intentional hiding mask at either active layer takes precedence
    over an inherited assignment at the other layer.
    """
    environ = os.environ if environ is None else environ
    variables = ('CUDA_VISIBLE_DEVICES',)
    if amd:
        inner = 'HIP_VISIBLE_DEVICES' if 'HIP_VISIBLE_DEVICES' in environ else 'CUDA_VISIBLE_DEVICES'
        variables = ('ROCR_VISIBLE_DEVICES', inner)
    masks = {key: environ[key] for key in variables if key in environ}
    if any(mask.strip() in HIDDEN_MASKS for mask in masks.values()):
        return {}
    return masks


def _cuda_device(requested, count, gpus_per_node, masked):
    if count < 1:
        raise RuntimeError('No GPU is available within the worker visibility; check the executor allocation.')
    if requested not in (None, 'cuda'):
        try:
            index = int(requested.removeprefix('cuda:'))
        except ValueError as exc:
            raise ValueError(f'Invalid CUDA device: {requested!r}.') from exc
        if index < 0 or index >= count:
            raise ValueError(f'CUDA device {requested!r} is outside the {count} visible local devices.')
    else:
        width = count
        if not masked and gpus_per_node not in (None, 0):
            if not isinstance(gpus_per_node, int) or gpus_per_node < 1:
                raise ValueError('gpus_per_node must be a nonnegative integer or None.')
            width = min(width, gpus_per_node)
        rank = int(os.environ.get('PARSL_WORKER_RANK', '0'))
        if rank < 0:
            raise ValueError('PARSL_WORKER_RANK must be nonnegative.')
        index = rank % width
    return f'cuda:{index}'


def use_device(device):
    """Make a resolved ``cuda:N`` the process's current CUDA device, and return ``device``.

    A worker that computes on ``cuda:N`` but leaves the current device at 0 still opens a CUDA context (about
    200 MB) on GPU 0 whenever a library makes a CUDA call without naming a device, as HIPPYNN's checkpoint
    loading does. With several sampler workers per node, each then holds memory on GPU 0. Other devices,
    including CPU and an unindexed ``cuda``, are returned unchanged.
    """
    text = str(device)
    if text.startswith('cuda:'):
        import torch

        torch.cuda.set_device(torch.device(text))
    return device


def sampling_device(sampler_config, gpus_per_node=None):
    """Resolve a local Torch device; default to automatic GPU/CPU selection.

    An explicit non-CUDA device (including CPU) requires no Torch import.
    ``cuda:N`` pins a visible ordinal; ``cuda`` and automatic GPU selection
    distribute workers by rank. Existing masks take precedence over the
    unmasked ``gpus_per_node`` compatibility cap.
    """
    requested = sampler_config.get('device')
    if requested is not None:
        requested = str(requested)
        if requested != 'cuda' and not requested.startswith('cuda:'):
            return requested
    try:
        import torch
    except ImportError:
        count = 0
        amd = os.path.exists(AMD_GPU_DRIVER)
        gpu_build = True
    else:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        version = getattr(torch, 'version', None)
        hip = bool(getattr(version, 'hip', None))
        # An AMD node is AMD whatever PyTorch build is installed: a CUDA or CPU-only build there sees no GPU, and
        # the GPUs Parsl assigned are in ROCR_VISIBLE_DEVICES.
        amd = hip or os.path.exists(AMD_GPU_DRIVER)
        gpu_build = hip if amd else bool(getattr(version, 'cuda', None))
    if requested is None and count == 0:
        assigned = _assigned_masks(amd=amd)
        if assigned:
            # Falling back to the CPU here would quietly run GPU work orders of magnitude slower.
            reason = (('This PyTorch build has no AMD GPU support (it is a CUDA or CPU-only build).' if amd else
                       'This PyTorch build has no GPU support.') if not gpu_build else
                      'On AMD GPUs this happens when CUDA_VISIBLE_DEVICES repeats ROCR_VISIBLE_DEVICES (as '
                      'Parsl\'s available_accelerators sets them) and the GPU runtime started before '
                      'alframework was imported.')
            raise RuntimeError(f'This worker was given GPUs by {assigned}, but none is visible. {reason} '
                               'Set "device": "cpu" to run on the CPU on purpose.')
        return 'cpu'
    return _cuda_device(requested, count, gpus_per_node,
                        any(key in os.environ for key in VISIBILITY_VARIABLES))


def neurochem_device(sampler_config, gpus_per_node):
    """Resolve a CUDA ordinal for the Torch-free NeuroChem inference adapter.

    NeuroChem only targets CUDA. With no Torch runtime, CUDA mask entries
    determine the visible width; an unmasked legacy task supplies its width
    through ``gpus_per_node``. No physical identifiers are passed to the model.
    """
    requested = sampler_config.get('device') or 'cuda'
    if requested != 'cuda' and not requested.startswith('cuda:'):
        raise ValueError('NeuroChem sampling requires a CUDA device.')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        if not isinstance(gpus_per_node, int) or gpus_per_node < 1:
            raise ValueError('Unmasked NeuroChem sampling requires positive gpus_per_node.')
        count = gpus_per_node
    else:
        count = 0
        for token in mask.split(','):
            token = token.strip()
            if not token or token in ('-1', 'NoDevFiles'):
                break
            if not token.isdecimal() and not token.startswith(('GPU-', 'MIG-')):
                raise ValueError('Unrecognized CUDA_VISIBLE_DEVICES entry for NeuroChem.')
            count += 1
    return _cuda_device(requested, count, gpus_per_node, mask is not None)
