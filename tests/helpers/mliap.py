"""Stand-ins for what LAMMPS's ML-IAP couplings give a rank that owns no atoms, and untrained HIPPYNN members.

Only numpy at module level; torch and HIPPYNN are imported when used.
"""

import numpy as np
import pytest

WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])


class RankWithoutLocalAtoms:
    """What LAMMPS's CPU ML-IAP coupling gives a rank that owns no atoms: none at all, or a water of ghost atoms with
    the pairs between them, as with ghost neighbors (``EXISTS 1``). The energy is the rank's last, since LAMMPS
    doesn't reset it between steps."""

    def __init__(self, ghosts):
        self.nlistatoms = self.nlocal = 0
        self.ntotal = 3 if ghosts else 0
        pairs = [(i, j) for i in range(self.ntotal) for j in range(self.ntotal) if i != j]
        self.npairs = len(pairs)
        self.pair_i = np.array([i for i, _ in pairs], dtype=np.int32)
        self.pair_j = np.array([j for _, j in pairs], dtype=np.int32)
        self.rij = WATER[self.pair_j] - WATER[self.pair_i] if pairs else np.zeros((0, 3))
        self.elems = np.array([1, 0, 0][:self.ntotal], dtype=np.int32) if ghosts else None  # LAMMPS's element indices.
        self.f = np.zeros((self.ntotal, 3))
        self.energy = 5.0
        self.pair_forces = []
        self.exchanges = []

    def update_pair_forces(self, fij):
        self.pair_forces.append(np.asarray(fij))


class KokkosRankWithoutLocalAtoms(RankWithoutLocalAtoms):
    """The same under KOKKOS: tensors, the KOKKOS pair-force writers, and the feature exchanges between ranks."""

    def __init__(self, ghosts):
        import torch

        super().__init__(ghosts)
        self.elems = None if self.elems is None else torch.as_tensor(self.elems)
        self.pair_i, self.pair_j = torch.as_tensor(self.pair_i), torch.as_tensor(self.pair_j)
        self.rij, self.f = torch.as_tensor(self.rij), torch.as_tensor(self.f)

    def update_pair_forces_cpu(self, fij):
        self.pair_forces.append(fij.detach().cpu().numpy())

    def update_pair_forces_gpu(self, fij):
        self.pair_forces.append(fij.detach().cpu().numpy())

    def forward_exchange(self, local_features, ghost_features, n_features):
        self.exchanges.append("forward")

    def reverse_exchange(self, local_gradients, ghost_gradients, n_features):
        self.exchanges.append("reverse")


KokkosRankWithoutLocalAtoms.__module__ = "mliap_unified_couple_kokkos"


def hippynn_member(seed):
    """An untrained HIPPYNN ML-IAP member with two interaction layers, so that it exchanges features under KOKKOS."""
    import torch

    try:
        from hippynn.interfaces.lammps_interface import MLIAPInterface  # Imports LAMMPS's ML-IAP.
    except (ImportError, OSError) as exc:
        pytest.skip(f"HIPPYNN's ML-IAP interface is unavailable: {exc}")
    from hippynn.graphs import inputs, networks, targets

    from tests.helpers.hippynn import TINY_NETWORK

    torch.manual_seed(seed)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("hipnn", (species, positions), module_kwargs=dict(TINY_NETWORK, n_interaction_layers=2))
    return MLIAPInterface(targets.HEnergyNode("henergy", network), ["H", "O"])


def hippynn_exchanges_without_local_atoms():
    """Whether the installed HIPPYNN exchanges features under KOKKOS on a rank without local atoms, as the other ranks
    wait for it to. HIPPYNN 0.1.3 doesn't, so its KOKKOS runs over several ranks, one of them without atoms, never
    finish with members of more than one interaction layer."""
    rank = KokkosRankWithoutLocalAtoms(ghosts=False)
    hippynn_member(0).compute_forces(rank)
    return bool(rank.exchanges)
