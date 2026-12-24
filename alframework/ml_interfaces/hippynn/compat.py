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


def load_checkpoint(*args, **kwargs):
    """HIPPYNN's ``load_checkpoint``, for checkpoints of any supported version."""
    structure = checkpoints().load_checkpoint(*args, **kwargs)
    update_charge_nodes(structure["training_modules"].model)
    return structure


def load_saved_tensors(*args, **kwargs):
    """HIPPYNN's ``load_saved_tensors``, for checkpoints of any supported version."""
    structure, state = checkpoints().load_saved_tensors(*args, **kwargs)
    update_charge_nodes(structure["training_modules"].model)
    return structure, state


def update_charge_nodes(model):
    """Connect charge nodes saved with only the features as input to the system indices, where HIPPYNN needs them.

    HIPPYNN's charge layer once computed hierarchicality per atom only. The layer that also computes it per system and
    per batch takes each atom's system and the number of systems. Its weights and first three outputs are the same.
    Nodes already in ``model`` keep their module names, so state dictionaries saved with it still load.
    """
    from hippynn.graphs import compute_evaluation_order, find_unique_relative, get_subgraph
    from hippynn.graphs.nodes.base import IndexNode
    from hippynn.graphs.nodes.tags import AtomIndexer
    from hippynn.graphs.nodes.targets import HChargeNode
    from hippynn.layers.indexers import MolSummer

    outdated = [node for node in model.forward_output_list
                if isinstance(node, HChargeNode) and len(node.parents) < len(node.input_names)]
    if not outdated:
        return
    for node in outdated:
        indexer = find_unique_relative(node, AtomIndexer)
        node.parents += (indexer.system_index, indexer.n_systems)
        for parent in node.parents[1:]:
            parent.children += (node,)
        node.torch_module.summer = MolSummer()
        # HIPPYNN finds an output by its position among the children, ahead of the nodes that use this one.
        node.children, users = node.children[:3], node.children[3:]
        for index in range(3, len(node.output_names)):
            IndexNode(f"{node.name}.{node.output_names[index]}", (node,), index=index,
                      index_state=node.output_index_states[index])
        node.children += users

    # The system indices may come later than the charges in the saved order.
    model.forward_output_list = compute_evaluation_order(get_subgraph(model.nodes_to_compute))
    for node in model.forward_output_list:
        if node not in model.names_dict:
            name = f"node{len(model.names_dict)}"
            model.names_dict[node] = name
            model.moddict[name] = node.torch_module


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


def species_mask(*members):
    """Atomic numbers recognized by every one-hot encoder in the supplied graphs."""
    import torch
    from hippynn.layers.indexers import OneHotSpecies

    maps = [m.species_map for member in members for m in member.modules() if isinstance(m, OneHotSpecies)]
    if not maps:
        return None  # Custom graphs can encode species themselves.
    # Unlisted elements map to padding. False entries at both ends also let us check
    # negative and out-of-range numbers safely before HIPPYNN indexes its maps.
    limit = min(map(len, maps))
    mask = torch.zeros(limit + 1, dtype=torch.bool, device=maps[0].device)
    mask[1:limit] = torch.stack([table[1:limit] > 0 for table in maps]).all(0)
    return mask


def validate_species(numbers, mask, pbc=None, *, required_periodic=None):
    """Check real atoms before padding and return the batch periodicity when supplied.

    A prepared energy graph fixes the periodicity. Ordinary packed inference can
    build either kind of graph but cannot mix periodic and open axes.
    """
    import torch

    valid = numbers > 0 if mask is None else mask[numbers.clamp(0, len(mask) - 1)]
    if pbc is None and required_periodic is None:
        supported, periodic = bool(valid.all()), None
    else:
        # Transfer just the validation result and boundary flags, with one synchronization.
        flags = torch.as_tensor(pbc, dtype=torch.bool).reshape(-1)
        if flags.numel() == 0:
            raise ValueError("Supply the periodic boundary flags for the HIPPYNN batch.")
        supported, *axes = torch.cat((valid.all().reshape(1), flags.to(numbers.device, non_blocking=True))).tolist()
        periodic = all(axes)
        if required_periodic is not None and any(axis != required_periodic for axis in axes):
            expected = "fully periodic" if required_periodic else "nonperiodic"
            raise ValueError(f"This HIPPYNN graph needs {expected} structures.")
        if any(axes) != periodic:
            raise ValueError("Batched HIPPYNN inference supports fully periodic or nonperiodic systems only.")
    if not supported:
        missing = sorted(set(numbers[~valid].tolist()))
        raise ValueError(f"A HIPPYNN member does not support atomic numbers {missing}. "
                         "Supply only real atoms recognized by every member.")
    return periodic


def __getattr__(name):
    # Defer optional imports and keep the class importable when a calculator is unpickled.
    if name != "HippynnCalculator":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import torch
    from hippynn.interfaces.ase_interface import HippynnCalculator as BaseCalculator

    class HippynnCalculator(BaseCalculator):
        """Check ASE atoms on the host before HIPPYNN caches them or builds neighbors."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            mask = species_mask(self.module)
            self._species_mask = None if mask is None else mask.cpu()

        def calculate(self, atoms=None, properties=None, system_changes=True):
            current = self.atoms if atoms is None else atoms
            validate_species(torch.as_tensor(current.numbers), self._species_mask)
            return super().calculate(atoms, properties, system_changes)

    HippynnCalculator.__qualname__ = name
    return globals().setdefault(name, HippynnCalculator)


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
def _uncompiled(kernel, copy=False):
    # Reuse the same callable across MD steps so that compiler guards on its identity still hold.
    import torch
    return torch.compiler.disable((lambda *args: kernel(*args).clone()) if copy else kernel)


@contextmanager
def keep_kernels_uncompiled():
    """Keep selected HIPPYNN kernels outside the compiled graph and restore them on exit.

    The message-passing kernels can compare tensors when caching sorted pairs. HIPPYNN chooses the
    order of ``interaction_sum`` from the layer shape while tracing, so the sum stays in the graph.
    Versions with ``_select_schedule`` time both orders for each new batch size, so there the sum
    stays outside. Only some orders return a view of a larger tensor, which the graph would recompile
    for, so it gets a copy. The fused ``tensor_envsum`` also stays in the graph.
    """
    from hippynn import custom_kernels
    names = ('envsum', 'sensesum', 'featsum')
    if hasattr(getattr(custom_kernels, 'interaction_sums', None), '_select_schedule'):
        names += ('interaction_sum',)
    with _saved_kernels(names) as saved:
        for name, kernel in saved.items():
            setattr(custom_kernels, name, _uncompiled(kernel, copy=name == 'interaction_sum'))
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
