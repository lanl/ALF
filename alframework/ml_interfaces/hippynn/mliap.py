"""HIPPYNN members for LAMMPS's ML-IAP Unified pair style (``lammps.mliap_member`` of ``driver.engine: lammps``).

:func:`hippynn_mliap_member` builds HIPPYNN's ``MLIAPInterface`` for one ``model-*`` member that ALF trained, with the
energy ALF trained it on. Per-atom outputs (``outputs``) need a HIPPYNN whose
``MLIAPInterface`` takes ``atom_properties``.
"""

import inspect

from ase.data import chemical_symbols


def lammps_energy_target(node):
    """The per-atom energy to build the LAMMPS graph from.

    ML-IAP needs atom energies. The energy ALF trained (``energy_key``) is the system energy of an energy target,
    such as ``HEnergyNode``: use that target, which has them. With electrostatics, it names the sum of two such system
    energies (short-range and Coulomb): use the sum of their atom energies.
    """
    parent = node.parents[0] if len(node.parents) == 1 else None
    if hasattr(parent, 'atom_energies'):
        return parent
    if type(node).__name__ == 'AddNode':
        terms = [lammps_energy_target(term) for term in node.parents]
        if all(hasattr(term, 'atom_energies') for term in terms):
            return terms[0].atom_energies + terms[1].atom_energies
    return node


def model_species(node):
    """Atomic numbers in the order of the model's ``possible_species``, without the padding species 0."""
    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes.tags import Encoder

    return [int(number) for number in find_unique_relative(node, Encoder).species_set if int(number) != 0]


def ghost_ranges(target):
    """How far from an atom ``target``, a per-atom energy node, reads other atoms, in angstroms, as two distances.

    The first is the reach of the interaction networks: the cutoff times the number of layers. The second is the
    largest cutoff of the pairs used outside the networks, 0 without any. A Coulomb energy uses such pairs, between
    charges a network predicts, so an atom's energy depends on atoms up to the sum of the two away.
    """
    from hippynn.graphs import get_subgraph
    from hippynn.graphs.nodes.tags import PairIndexer

    nodes = get_subgraph([target])
    networks = {id(node): node.torch_module for node in nodes
                if hasattr(getattr(node, 'torch_module', None), 'interaction_layers')}
    pairs = {id(output): float(finder.dist_hard_max) for finder in nodes if isinstance(finder, PairIndexer)
             for output in finder.children}
    layers = [float(module.dist_hard_max) * len(module.interaction_layers) for module in networks.values()]
    outside = [pairs[id(parent)] for node in nodes if id(node) not in networks and not isinstance(node, PairIndexer)
               for parent in node.parents if id(parent) in pairs]
    return max(layers, default=0.0), max(outside, default=0.0)


def hippynn_mliap_member(member_directory, device='cpu', outputs=()):
    """HIPPYNN's ``MLIAPInterface`` for one ``model-*`` member, on ``device``.

    Args:
        member_directory: The member's directory, with ``experiment_structure.pt`` and ``best_checkpoint.pt``.
        device (str): ``"cpu"`` or a CUDA device.
        outputs: Model outputs (by name or ``db_name``) to report per atom, such as ``"charges"``.
    """
    import torch
    from hippynn.interfaces.lammps_interface import MLIAPInterface

    from alframework.ml_interfaces.hippynn.interface import (load_hippynn_checkpoint_model, trained_energy_key,
                                                             warn_without_reference_energy)

    model = load_hippynn_checkpoint_model(member_directory)
    warn_without_reference_energy(model, member_directory)
    target = lammps_energy_target(model.unique_node_from_name(trained_energy_key(model)))
    options = {}
    accepted = inspect.signature(MLIAPInterface.__init__).parameters
    if outputs:
        if 'atom_properties' not in accepted:
            raise ImportError('Per-atom outputs need a HIPPYNN whose MLIAPInterface takes atom_properties.')
        options['atom_properties'] = {output: model.unique_node_from_name(output) for output in outputs}
    species = model_species(target)
    network_range, outside_range = ghost_ranges(target)
    unified = MLIAPInterface(target, [chemical_symbols[number] for number in species],
                             model_device=torch.device(device), **options)
    # LAMMPS gets this object directly rather than unpickling it, so move it where unpickling would.
    unified.species_set = unified.species_set.to(device)
    unified.graph.to(device)
    unified.rcutfac = float(unified.rcutfac)
    if not hasattr(unified, 'ghost_neighbor_cutoff'):
        # Without KOKKOS, ghost atoms need neighbors through every interaction layer, and a charge model's Coulomb
        # pairs reach ghosts whose charges need them too.
        unified.ghost_neighbor_cutoff = max(network_range + outside_range, 2 * unified.rcutfac)
    # With KOKKOS, HIPPYNN exchanges the features between interaction layers, but not what the last layer predicts.
    unified.needs_ghost_neighbors = outside_range > 0
    return unified
