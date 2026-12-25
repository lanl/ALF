"""A tiny random MACE model, for tests that need a real MACE network but not a trained one."""

import numpy as np


#: MACE's settings for a model that takes each structure's total charge and spin multiplicity.
CHARGE_AND_SPIN = {name: {"type": "categorical", "per": "graph", "num_classes": 9, "offset": 4, "emb_dim": 4}
                   for name in ("total_charge", "total_spin")}


def tiny_mace(atomic_numbers, seed=0, r_max=4.0, max_ell=2, num_interactions=2, avg_num_neighbors=6.0,
              heads=("Default",), **options):
    """A float64 ``ScaleShiftMACE`` for ``atomic_numbers`` with random weights from ``seed``, in eval mode. Each of its
    ``heads`` puts every element's atomic energy 100 eV above the head before, starting from 0.

    ``options`` go to the model, such as ``embedding_specs=CHARGE_AND_SPIN``.
    Callers skip first when MACE isn't installed."""
    import torch
    # MACE allowlists e3nn's constants for torch.load, so import it before e3nn.
    from mace import modules
    from e3nn import o3

    energies = np.repeat(100.0 * np.arange(len(heads))[:, None], len(atomic_numbers), axis=1)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
        return modules.ScaleShiftMACE(
            r_max=r_max, num_bessel=6, num_polynomial_cutoff=5, max_ell=max_ell, interaction_cls=block,
            interaction_cls_first=block, num_interactions=num_interactions, num_elements=len(atomic_numbers),
            hidden_irreps=o3.Irreps("4x0e + 4x1o"), MLP_irreps=o3.Irreps("4x0e"), gate=torch.nn.functional.silu,
            # MACE's E0s="foundation" can't read a model of one head and one element from a (1, 1) array.
            atomic_energies=energies if len(heads) > 1 else energies[0],
            avg_num_neighbors=avg_num_neighbors, atomic_numbers=list(atomic_numbers), correlation=2,
            radial_type="bessel", atomic_inter_scale=[1.0] * len(heads), atomic_inter_shift=[0.0] * len(heads),
            heads=list(heads), **options,
        ).double().eval()
