"""HIPPYNN members for LAMMPS's ML-IAP Unified pair style (``lammps.mliap_member`` of ``driver.engine: lammps``).

:func:`hippynn_mliap_member` builds HIPPYNN's ``MLIAPInterface`` for one ``model-*`` member that ALF trained, with the
energy ALF trained it on. It works with HIPPYNN 0.1.3 and later; per-atom outputs (``outputs``) need a HIPPYNN whose
``MLIAPInterface`` takes ``atom_properties``.
"""

import inspect

from ase.data import chemical_symbols

from alframework.ml_interfaces.hippynn.compat import node_from_name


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


def hippynn_mliap_member(member_directory, device='cpu', outputs=()):
    """HIPPYNN's ``MLIAPInterface`` for one ``model-*`` member, on ``device``.

    Args:
        member_directory: The member's directory, with ``experiment_structure.pt`` and ``best_checkpoint.pt``.
        device (str): ``"cpu"`` or a CUDA device.
        outputs: Model outputs (by name or ``db_name``) to report per atom, such as ``"charges"``.
    """
    import torch
    from hippynn.interfaces.lammps_interface import MLIAPInterface

    from alframework.ml_interfaces.hippynn.interface import load_hippynn_checkpoint_model, trained_energy_key

    model = load_hippynn_checkpoint_model(member_directory)
    target = lammps_energy_target(node_from_name(model, trained_energy_key(model)))
    options = {}
    accepted = inspect.signature(MLIAPInterface.__init__).parameters
    if outputs:
        if 'atom_properties' not in accepted:
            raise ImportError('Per-atom outputs need a HIPPYNN whose MLIAPInterface takes atom_properties.')
        options['atom_properties'] = {output: node_from_name(model, output) for output in outputs}
    if 'communicate_features' in accepted:
        # Interaction features of ghost atoms can only be exchanged through LAMMPS's KOKKOS coupling.
        options['communicate_features'] = str(device) != 'cpu'
    species = model_species(target)
    unified = MLIAPInterface(target, [chemical_symbols[number] for number in species],
                             model_device=torch.device(device), **options)
    # LAMMPS gets this object directly rather than unpickling it, so move it where unpickling would.
    unified.species_set = unified.species_set.to(device)
    unified.graph.to(device)
    unified.rcutfac = float(unified.rcutfac)
    if not hasattr(unified, 'ghost_neighbor_cutoff'):
        # HIPPYNN 0.1.3: without KOKKOS, ghost atoms need neighbors through every interaction layer.
        layers = [len(module.interaction_layers) for module in unified.graph.modules()
                  if hasattr(module, 'interaction_layers')]
        unified.ghost_neighbor_cutoff = 2 * unified.rcutfac * max(layers, default=1)
    return unified
