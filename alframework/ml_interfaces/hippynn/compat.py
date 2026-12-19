"""Read historical HIPPYNN checkpoints and select kernels for differentiable scoring."""

from contextlib import contextmanager
from functools import lru_cache
import threading

#: The available kernel families depend on the HIPPYNN revision.
KERNEL_GLOBALS = ('CUSTOM_KERNELS_ACTIVE', 'envsum', 'sensesum', 'featsum', 'tensor_envsum', 'mixmsg', 'angsum',
                  'indexmul', 'hop_invariants', 'interaction_sum')
# HIPPYNN selects kernels for the whole process. NTK scoring can nest kernel contexts.
kernel_lock = threading.RLock()
PLAIN_PYTORCH_SETTINGS = {'USE_ENV_KERNELS': '_pytorch_raw', 'USE_TENSOR_ENV_KERNELS': 'pytorch',
                          'USE_PREMIX_KERNELS': 'pytorch', 'USE_INDEXMUL_KERNELS': 'pytorch',
                          'USE_POLYNOMIAL_KERNELS': 'pytorch'}


def checkpoints():
    """HIPPYNN's checkpoint module, with the names needed to unpickle older electrostatic members.

    HIPPYNN 0.1.3 saved these classes under ``hippynn.layers.physics``. Development moved them to
    ``physics.coulomb``. Keep the aliases available for concurrent loads without replacing upstream exports.
    New checkpoints retain the classes' current module paths.
    """
    from hippynn.experiment import checkpoints
    from hippynn.layers import physics
    from hippynn.layers.physics import coulomb

    for name in ('LocalDampingCosine', 'CombineScreenings'):
        vars(physics).setdefault(name, getattr(coulomb, name))
    return checkpoints


def select_kernels(request):
    """Select the HIPPYNN kernels and return the effective ALF setting.

    HIPPYNN now selects sparse message passing within the PyTorch backend.
    Restore the family preference so later requests, including auto, stay independent.
    """
    from hippynn import custom_kernels, settings

    if request != 'sparse':
        return custom_kernels.set_custom_kernels(request)
    previous = settings.USE_ENV_KERNELS
    try:
        settings.USE_ENV_KERNELS = 'sparse'
        custom_kernels.set_custom_kernels('pytorch')
    finally:
        settings.USE_ENV_KERNELS = previous
    return 'sparse'


def _sensitivity_inputs(layer, args):
    """Supply the second argument of forward(distflat, warn_low_distances=None)."""
    return (*args, layer._alf_warn_low_distances)


def set_distance_warning(member, enabled):
    """Pass an explicit warning preference to the standard layers of one privately loaded model."""
    from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule, InverseSensitivityModule

    for layer in member.modules():
        if type(layer) in (GaussianSensitivityModule, InverseSensitivityModule):
            # A different partial on each layer makes torch.compile retrace for every member.
            # Use the same positional hook everywhere and keep the preference on the layer.
            layer._alf_warn_low_distances = enabled
            layer.register_forward_pre_hook(_sensitivity_inputs)


@contextmanager
def _saved_kernels(names):
    from hippynn import custom_kernels
    with kernel_lock:
        saved = {name: getattr(custom_kernels, name) for name in names if hasattr(custom_kernels, name)}
        try:
            yield saved
        finally:
            for name, value in saved.items():
                setattr(custom_kernels, name, value)


@lru_cache(maxsize=32)
def _uncompiled(kernel):
    # Reuse the same callable across MD steps so that compiler guards on its identity still hold.
    import torch
    return torch.compiler.disable(kernel)


@contextmanager
def keep_kernels_uncompiled():
    """Leave hippynn functions that don't suit ``torch.compile`` out of it, so that it compiles the code around them.

    Before hippynn #217, the message-passing kernels' cache of sorted pairs compares tensors, which can't be compiled.
    In #217, automatic scheduling of ``interaction_sum`` can recompile as the number of pairs changes. Versions with
    a ``_pair_costs`` function choose the order from the layer shape while tracing, so the sum can stay compiled.
    The fused ``tensor_envsum`` of #217 supports compilation too. Restore every original function on exit.
    """
    from hippynn import custom_kernels
    names = ('envsum', 'sensesum', 'featsum')
    sums = getattr(custom_kernels, 'interaction_sums', None)
    if not callable(getattr(sums, '_pair_costs', None)):
        names += ('interaction_sum',)
    with _saved_kernels(names) as saved:
        for name, kernel in saved.items():
            setattr(custom_kernels, name, _uncompiled(kernel))
        yield


@contextmanager
def plain_pytorch_kernels():
    """Select plain PyTorch for NTK derivatives and restore the previous kernels on exit.

    The raw message-passing implementation supports torch.func and derivatives of any order.
    HIPPYNN reads the per-family settings when selecting the kernel package.
    """
    from hippynn import custom_kernels, settings

    with _saved_kernels(KERNEL_GLOBALS):
        family_settings = {name: getattr(settings, name) for name in PLAIN_PYTORCH_SETTINGS if hasattr(settings, name)}
        try:
            for name in family_settings:
                setattr(settings, name, PLAIN_PYTORCH_SETTINGS[name])
            custom_kernels.set_custom_kernels('pytorch')
        finally:
            for name, value in family_settings.items():
                setattr(settings, name, value)
        yield
