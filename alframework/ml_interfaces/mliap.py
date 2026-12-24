"""Ensembles of LAMMPS ML-IAP Unified models.

LAMMPS's ``pair_style mliap unified`` runs one Python model, an ``MLIAPUnified`` object, which reads the neighbor
pairs from LAMMPS's ``MLIAPData`` and writes back atom energies, the total energy and pair forces. Model packages
provide such objects, for example HIPPYNN's ``MLIAPInterface`` and MACE's ``LAMMPS_MLIAP_MACE``.

:class:`MLIAPEnsemble` is an ``MLIAPUnified`` object over several of them. Each member computes on a stand-in for the
LAMMPS data that forwards inputs and KOKKOS ghost exchanges and isolates writes. Members report all pair forces
through the ML-IAP pair-force methods. Some also add ghost forces directly to ``data.f`` for standalone use.
Only the combined pair forces reach LAMMPS, so each contribution is applied once. The ensemble also keeps
per-atom outputs: ``atom_energy_std``, the spread of the members' atom energies, for any members, and the mean and
spread (``<name>_std``) of any per-atom values the members report in their ``atom_property_values``. Each spread is
the population standard deviation over the members, as in ALF's other ensembles. A step without local atoms, or one
whose member evaluation fails, leaves ``atom_property_values`` empty.

Every rank calls every member, including ranks without local atoms, because the members' ghost exchanges and the UDD
sum are collective. Such a rank writes zero energy: LAMMPS adds each rank's energy to its total without resetting it,
so a rank whose atoms have all moved away would otherwise keep reporting its last value. Members may write nothing
there, only a zero energy, or also pair forces centered on ghost atoms; a member that writes no energy
or pair forces contributes zero, as it would to LAMMPS.

With ``udd_bias_weight``, LAMMPS propagates uncertainty-driven dynamics instead of the plain mean, with the same
bias as the other engines (:mod:`alframework.samplers.engines.biases`): each member's energy, summed over MPI ranks,
weights its atom energies and pair forces.
"""

import numpy as np

from alframework.samplers.engines.biases import udd_coefficients, udd_settings

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except (ImportError, OSError):  # Without LAMMPS's Python ML-IAP the class still imports, e.g. for documentation.
    MLIAPUnified = object

PAIR_FORCE_WRITERS = ('update_pair_forces', 'update_pair_forces_cpu', 'update_pair_forces_gpu')


def uses_kokkos(data):
    """Whether ``data`` comes from LAMMPS's KOKKOS ML-IAP coupling, as the model packages tell."""
    return 'kokkos' in type(data).__module__.lower()


class _MemberWrites:
    """Collect one member's outputs without modifying the live LAMMPS force array."""

    def __init__(self, data):
        object.__setattr__(self, '_data', data)
        object.__setattr__(self, 'written', {})

    def __getattr__(self, name):
        if name == 'f':
            # A member may add ghost forces in place before reporting the same pairs. Give it a private
            # buffer on first access. Only the pair-force writer supplies forces to the ensemble.
            if uses_kokkos(self._data):
                import torch
                self.f = torch.zeros_like(torch.as_tensor(self._data.f))
            else:
                self.f = np.zeros_like(self._data.f)
            return self.f
        if name == 'eatoms':
            # The KOKKOS couplings write atom energies through a tensor view of eatoms.
            import torch
            buffer = torch.zeros_like(torch.as_tensor(self._data.eatoms))
            self.written['eatoms'] = buffer
            return buffer
        return getattr(self._data, name)

    def __setattr__(self, name, value):
        if name == 'f':
            object.__setattr__(self, name, value)
        elif name in ('eatoms', 'energy'):
            self.written[name] = value
        else:
            setattr(self._data, name, value)

    def _pair_forces(self, method, fij):
        self.written['pair_forces'] = (method, fij)


_STAND_IN_CLASSES = {}


def _stand_in(data):
    """A stand-in for ``data`` whose class has the same module and pair-force methods, so that the members detect
    the KOKKOS coupling and choose their write path as they would with ``data`` itself."""
    kind = type(data)
    if kind not in _STAND_IN_CLASSES:
        methods = {name: (lambda self, fij, _name=name: self._pair_forces(_name, fij))
                   for name in PAIR_FORCE_WRITERS if hasattr(data, name)}
        stand_in = type('MLIAPDataStandIn', (_MemberWrites,), methods)
        stand_in.__module__ = kind.__module__
        _STAND_IN_CLASSES[kind] = stand_in
    return _STAND_IN_CLASSES[kind](data)


def _pair_force_sum(shape, pair_i, pair_j, fij):
    """The per-atom forces from pair forces, as LAMMPS applies them: ``+fij`` on i, ``-fij`` on j."""
    forces = np.zeros(shape)
    np.add.at(forces, pair_i, fij)
    np.add.at(forces, pair_j, -fij)
    return forces


def _apply_pair_forces(data, fij, applies_ghost_pairs):
    """Write pair forces through LAMMPS's CPU ``update_pair_forces``, including pairs centered on ghost atoms.

    With ghost neighbors (``EXISTS 1``), the pairs include ghost atoms' own neighbors, so that models with several
    message-passing layers can compute the features of ghost atoms; the local energy then depends on those pairs too.
    Whether LAMMPS applies them depends on its version: releases from November 2023 do, and since July 2026
    (22Jul2025 update 5 and 30Sep2026) LAMMPS skips them again. So the first call that has such pairs compares LAMMPS's
    change to the forces against both, and ALF adds them only if LAMMPS skipped them. With ``newton on``, LAMMPS sums
    forces on ghost atoms into their owners, and its global virial (F dot r) includes them.

    Args:
        applies_ghost_pairs: What an earlier call found (True or False), or None if it hasn't been seen yet.

    Returns:
        The updated ``applies_ghost_pairs``.
    """
    pair_i = getattr(data, 'pair_i', None)
    ghost = None if pair_i is None or len(pair_i) == 0 else np.asarray(pair_i) >= data.nlocal
    if ghost is None or not ghost.any():
        data.update_pair_forces(fij)
        return applies_ghost_pairs
    pair_i, pair_j = np.asarray(pair_i), np.asarray(data.pair_j)
    shape = np.shape(data.f)
    ghost_forces = _pair_force_sum(shape, pair_i[ghost], pair_j[ghost], fij[ghost])
    if applies_ghost_pairs is None:
        before = np.array(data.f, copy=True)
        data.update_pair_forces(fij)
        change = np.asarray(data.f) - before
        local_forces = _pair_force_sum(shape, pair_i[~ghost], pair_j[~ghost], fij[~ghost])
        tolerance = 1e-9 * max(1.0, float(np.abs(fij).max()))
        if np.abs(ghost_forces).max() > 100 * tolerance:  # Otherwise both agree; decide on a later call.
            if np.allclose(change, local_forces, rtol=0, atol=tolerance):
                applies_ghost_pairs = False
            elif np.allclose(change, local_forces + ghost_forces, rtol=0, atol=tolerance):
                applies_ghost_pairs = True
            else:
                raise RuntimeError("LAMMPS's update_pair_forces changed the forces in an unexpected way.")
    else:
        data.update_pair_forces(fij)
    if applies_ghost_pairs is False:
        forces = data.f
        forces += ghost_forces
    return applies_ghost_pairs


def _combine(stacked, coefficients):
    """The members' mean of ``stacked`` (members first), plus the UDD bias for ``coefficients`` when given. The bias
    is linear in each member's values, so it applies to energies, atom energies and pair forces alike."""
    mean = stacked.mean(0)
    if coefficients is None:
        return mean
    import torch

    weights = torch.as_tensor(coefficients, dtype=stacked.dtype, device=stacked.device)
    return mean + (weights.reshape(-1, *([1] * (stacked.dim() - 1))) * (stacked - mean)).sum(0)


def _tensor(value):
    import torch
    return torch.as_tensor(np.asarray(value) if not isinstance(value, torch.Tensor) else value).detach().double()


class MLIAPEnsemble(MLIAPUnified):
    """An ``MLIAPUnified`` object that gives LAMMPS the mean of several members.

    Members must have the same ``element_types`` and ``rcutfac``. ``atom_property_values`` and
    ``atom_property_callback(values, data)`` work as in HIPPYNN's ``MLIAPInterface``.
    """

    def __init__(self, members, udd_bias_weight=None, udd_bias_eps=1e-12, comm=None):
        super().__init__()
        members = list(members)
        if not members:
            raise ValueError('An ML-IAP ensemble needs at least one member.')
        elements = [list(member.element_types) for member in members]
        cutoffs = [float(member.rcutfac) for member in members]
        if any(types != elements[0] for types in elements):
            raise ValueError(f'ML-IAP members have different element_types: {elements}.')
        if any(cutoff != cutoffs[0] for cutoff in cutoffs):
            raise ValueError(f'ML-IAP members have different cutoffs (rcutfac): {cutoffs}.')
        self.members = members
        self.element_types = elements[0]
        self.rcutfac = cutoffs[0]
        self.ndescriptors = 1
        self.nparams = sum(int(getattr(member, 'nparams', 0)) for member in members)
        self.atom_property_values = {}
        self.atom_property_callback = None
        self._applies_ghost_pairs = None  # Whether LAMMPS's CPU update_pair_forces applies ghost-centered pairs.
        self.udd_bias_weight, self.udd_bias_eps = udd_settings(udd_bias_weight, udd_bias_eps, n_models=len(members))
        self.comm = comm  # MPI.COMM_WORLD when LAMMPS runs on several ranks.

    @property
    def ghost_neighbor_cutoff(self):
        """The halo that ghost atoms need when LAMMPS finds their neighbors, or None if a member doesn't say."""
        cutoffs = [getattr(member, 'ghost_neighbor_cutoff', None) for member in self.members]
        return None if None in cutoffs else max(float(cutoff) for cutoff in cutoffs)

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass

    def compute_forces(self, data):
        import torch

        self.atom_property_values = {}  # No values from an earlier step survive an empty or failed evaluation.
        writes = []
        for member in self.members:  # On every rank, so that the members' ghost exchanges stay collective.
            stand_in = _stand_in(data)
            member.compute_forces(stand_in)
            writes.append(stand_in.written)
        energies = torch.tensor([float(written.get('energy', 0.0)) for written in writes], dtype=torch.float64)
        # Collective under MPI, so before any rank returns. Empty ranks contribute zero energy.
        energy_weights, force_weights = self._udd_coefficients(energies)
        data.energy = float(_combine(energies, energy_weights))
        self._write_pair_forces(data, writes, force_weights)
        if data.nlistatoms <= 0:  # No atom energies or per-atom values to report.
            return
        atom_energies = torch.stack([_tensor(written['eatoms']).reshape(-1) for written in writes])
        propagated = _combine(atom_energies, energy_weights)
        if uses_kokkos(data):
            torch.as_tensor(data.eatoms).copy_(propagated)
        else:
            data.eatoms = np.ascontiguousarray(propagated.cpu().numpy())
        self._keep_atom_properties(atom_energies, data)

    def _write_pair_forces(self, data, writes, coefficients):
        """Write the members' combined pair forces through the method they used, if any member wrote some."""
        import torch

        pair_forces = [written['pair_forces'] for written in writes if 'pair_forces' in written]
        if not pair_forces:
            return
        method, first = pair_forces[0]
        tensors = [_tensor(written['pair_forces'][1]) if 'pair_forces' in written else None for written in writes]
        reference = next(tensor for tensor in tensors if tensor is not None)
        mean = _combine(torch.stack([torch.zeros_like(reference) if tensor is None else tensor for tensor in tensors]),
                        coefficients)
        if method == 'update_pair_forces':
            fij = np.ascontiguousarray(mean.cpu().numpy())
            self._applies_ghost_pairs = _apply_pair_forces(data, fij, self._applies_ghost_pairs)
        else:
            getattr(data, method)(mean.to(torch.as_tensor(first).device))

    def _udd_coefficients(self, energies):
        """Energy and force coefficients from the members' global energies, shared by all ranks."""
        if self.udd_bias_weight is None:
            return None, None

        energies = energies.numpy()
        if self.comm is not None:
            energies = self.comm.allreduce(energies)
        coefficients, energy_bias = udd_coefficients(energies, self.udd_bias_weight, self.udd_bias_eps)
        if energy_bias and not coefficients.any():
            # The threshold suppresses only the force. Use the unthresholded coefficients to distribute
            # weight * sigma across the ranks and their atoms exactly as at larger spreads.
            energy_weights, _ = udd_coefficients(energies, self.udd_bias_weight, 0.0)
            return energy_weights, None
        return coefficients, coefficients

    def _keep_atom_properties(self, atom_energies, data):
        import torch

        values = {'atom_energy_std': atom_energies.std(0, unbiased=False)}
        reported = [getattr(member, 'atom_property_values', None) or {} for member in self.members]
        for name in reported[0]:
            columns = []
            for member in reported:
                value = _tensor(member[name])
                # Flatten only the channel dimensions, including when there are zero local atoms.
                columns.append(value[:, None] if value.ndim == 1 else value.flatten(start_dim=1))
            stacked = torch.stack(columns)
            values[name] = stacked.mean(0)
            values[f'{name}_std'] = stacked.std(0, unbiased=False)
        self.atom_property_values = values
        if self.atom_property_callback is not None:
            self.atom_property_callback(values, data)
