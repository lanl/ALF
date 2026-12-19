"""Read historical HIPPYNN checkpoints and select kernels for differentiable scoring."""

from contextlib import contextmanager

#: The available kernel families depend on the HIPPYNN revision.
KERNEL_GLOBALS = ('CUSTOM_KERNELS_ACTIVE', 'envsum', 'sensesum', 'featsum', 'tensor_envsum', 'indexmul',
                  'hop_invariants')
PLAIN_PYTORCH_SETTINGS = {'USE_ENV_KERNELS': '_pytorch_raw', 'USE_TENSOR_ENV_KERNELS': 'pytorch',
                          'USE_INDEXMUL_KERNELS': 'pytorch', 'USE_POLYNOMIAL_KERNELS': 'pytorch'}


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


@contextmanager
def plain_pytorch_kernels():
    """Select plain PyTorch for NTK derivatives and restore the previous kernels on exit.

    The raw message-passing implementation supports torch.func and derivatives of any order.
    HIPPYNN reads the per-family settings when selecting the kernel package.
    """
    from hippynn import custom_kernels, settings

    saved = {name: getattr(custom_kernels, name) for name in KERNEL_GLOBALS if hasattr(custom_kernels, name)}
    family_settings = {name: getattr(settings, name) for name in PLAIN_PYTORCH_SETTINGS if hasattr(settings, name)}
    try:
        try:
            for name in family_settings:
                setattr(settings, name, PLAIN_PYTORCH_SETTINGS[name])
            custom_kernels.set_custom_kernels('pytorch')
        finally:
            for name, value in family_settings.items():
                setattr(settings, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(custom_kernels, name, value)
