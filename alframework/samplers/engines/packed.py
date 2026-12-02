"""Shared packed state, physical evaluation, force controls, and trajectory noise.

Optional engine libraries are imported by their adapters only. This module
keeps the existing MLMD formulas and NumPy streams common to both engines.
Cells are stored with lattice vectors as columns internally; the evaluator
and ASE boundary always receive row-vector cells.
"""
from copy import deepcopy
from dataclasses import dataclass
import logging


@dataclass
class PackedState:
    """Tensor-only state for adapters not using TorchSim's MDState."""
    positions: object
    masses: object
    cell: object
    pbc: object
    atomic_numbers: object
    system_idx: object
    momenta: object
    energy: object
    forces: object

    def __getitem__(self, keep):
        import torch
        selection = torch.as_tensor(keep, dtype=torch.long, device=self.system_idx.device)
        mask = torch.isin(self.system_idx, selection)
        mapping = torch.full_like(self.energy, -1, dtype=torch.long)
        mapping[selection] = torch.arange(len(keep), device=selection.device)
        return PackedState(self.positions[mask], self.masses[mask], self.cell[selection], self.pbc,
                           self.atomic_numbers[mask], mapping[self.system_idx[mask]], self.momenta[mask],
                           self.energy[selection], self.forces[mask])


import numpy as np
from ase import units
from ase.constraints import FixAtoms, FixCom
from ase.io.trajectory import Trajectory

from alframework.ml_interfaces.ensemble_inference import (ASEEnsembleEvaluator, add_observed_uncertainty,
                                                          atomic_uncertainty_batch, batched_uncertainty_observations,
                                                          merge_uncertainty_observations)
from alframework.tools.geometry import batched_minimum_distances, minimum_distance
from alframework.tools.gap_seeking import gap_seeking_energy_forces
from alframework.tools.velocities import has_fixed_atoms

KB_EV_PER_K = 8.617333262145e-5
logger = logging.getLogger(__name__)
CALCULATOR_OPTIONS = ("well_params", "udd_bias_weight", "udd_bias_eps", "debug_print")
WELL_PARAMS = ("r_start", "force", "origin", "zero_properties", "mass_weighted")


class ASECalculatorBatch:
    """Batched-evaluator adapter for a list of ASE calculators (sequential)."""

    def __init__(self, calculators):
        self.evaluator = ASEEnsembleEvaluator(calculators)
        self.n_models = self.evaluator.n_models

    def evaluate(self, numbers, positions, cells, pbc, counts):
        import torch
        from ase import Atoms
        numbers, positions, cells = numbers.cpu().numpy(), positions.detach().cpu().numpy(), cells.cpu().numpy()
        offsets = np.cumsum([0, *counts])
        atoms_list = [Atoms(numbers=numbers[start:end], positions=positions[start:end], cell=cell,
                            pbc=np.asarray(pbc.cpu() if hasattr(pbc, "cpu") else pbc))
                      for start, end, cell in zip(offsets[:-1], offsets[1:], cells)]
        prediction = self.evaluator.predict(atoms_list)
        # The members' own uncertainty, one dict per system, which the engine passes on (see PackedMLMDEngine).
        self.last_uncertainty = prediction.get("uncertainty")
        self.last_atomic_uncertainty = prediction.get("atomic_uncertainty")
        return (torch.as_tensor(prediction["energies"]),
                torch.as_tensor(np.concatenate(prediction["forces"], axis=1)))


class PackedMLMDEngine:
    """Packed Langevin dynamics for several trajectories on one device."""

    engine_name = "packed"
    state_class = PackedState
    # Evaluates the ensemble a sampler's batched_calculator loads (see engines.factory).
    accepts_batched_calculator = True

    def __init__(self, atoms_list, models, dt, temperatures_K, rngs, calculator_options=None, friction=0.02,
                 device="cpu"):
        import torch
        self._torch = torch
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.evaluator = models if hasattr(models, "evaluate") else ASECalculatorBatch(list(models))
        self.n_models = self.evaluator.n_models
        self._atoms = list(atoms_list)
        if len({tuple(bool(v) for v in atoms.pbc) for atoms in self._atoms}) > 1:
            raise ValueError(f"{self.engine_name} batches must share one periodic boundary condition.")
        self._constraints = [list(atoms.constraints) for atoms in self._atoms]
        fixed_masks = []
        for atoms, constraints in zip(self._atoms, self._constraints):
            fixed = np.zeros(len(atoms), dtype=bool)
            for constraint in constraints:
                if not isinstance(constraint, FixAtoms):
                    raise NotImplementedError(f"The {self.engine_name} engine only supports ASE FixAtoms constraints.")
                fixed[constraint.get_indices()] = True
            if fixed.all():
                raise ValueError("Packed dynamics requires at least one mobile atom per trajectory.")
            fixed_masks.append(fixed)
        # An anchored system keeps its mobile atoms' full degrees of freedom. Other systems use FixCom.
        remove_com = [not fixed.any() for fixed in fixed_masks]
        for atoms, enabled in zip(self._atoms, remove_com):
            if enabled:
                atoms.set_constraint(FixCom())
        self._options = _calculator_options(calculator_options)
        self._rngs = list(rngs)
        self._temperatures = [float(value) for value in temperatures_K]
        self._dt = float(dt) * units.fs
        self._friction = float(friction)
        self._writers = {}
        self._gap_seeking = {}
        self.steps = [0] * len(self._atoms)

        def tensor(values, dtype=self.dtype):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        counts = [len(atoms) for atoms in self._atoms]
        self.state = self.state_class(
            positions=tensor(np.concatenate([atoms.get_positions() for atoms in self._atoms])),
            masses=tensor(np.concatenate([atoms.get_masses() for atoms in self._atoms])),
            # TorchSim stores lattice vectors as columns; ASE as rows.
            cell=tensor(np.stack([atoms.cell.array.T for atoms in self._atoms])),
            pbc=torch.as_tensor(self._atoms[0].pbc, device=self.device),
            atomic_numbers=tensor(np.concatenate([atoms.numbers for atoms in self._atoms]), torch.long),
            system_idx=torch.repeat_interleave(torch.arange(len(counts), device=self.device),
                                               torch.as_tensor(counts, device=self.device)),
            momenta=tensor(np.concatenate([atoms.get_momenta() for atoms in self._atoms])),
            energy=torch.zeros(len(counts), dtype=self.dtype, device=self.device),
            forces=torch.zeros((sum(counts), 3), dtype=self.dtype, device=self.device))
        self._rows = list(range(len(self._atoms)))
        self._fixed_mask = self._com_mask = None
        if not all(remove_com):
            self._fixed_mask = tensor(np.concatenate(fixed_masks), torch.bool)[:, None]
            self._com_mask = tensor(np.repeat(remove_com, counts), torch.bool)[:, None]
        self._layout()
        self.state.momenta = self._project_motion(self.state.momenta)
        # Find every fully periodic system's minimum distance in one batched search on the device
        # (see geometry.batched_minimum_distances); on the CPU, ASE's per-system search is as fast.
        self.batched_distance_screen = self.device.type != "cpu"
        self._host = self._distances = None
        self._observed_scores = None
        self._force_atom_indices = None
        # Systems whose cell was scaled since the last evaluation, and systems the last one found non-finite.
        self._scaled, self._nonfinite = set(), set()
        self._evaluate()

    # -- packed layout ---------------------------------------------------------------------------

    def _layout(self):
        counts = [len(self._atoms[index]) for index in self._rows]
        offsets = np.cumsum([0, *counts])
        self._counts = counts
        self._slices = {index: slice(int(start), int(end))
                        for index, start, end in zip(self._rows, offsets[:-1], offsets[1:])}
        self._position = {index: row for row, index in enumerate(self._rows)}

    def _drop(self, indices):
        """Copy members back to their Atoms, then remove them from the packed state."""
        for index in indices:
            self._sync(index)
            self._atoms[index].set_constraint(self._constraints[index])
            self._scaled.discard(index)
            self._nonfinite.discard(index)
            if self._observed_scores is not None:
                self._observed_scores.pop(index, None)
        keep = [row for row, index in enumerate(self._rows) if index not in set(indices)]
        self._rows = [self._rows[row] for row in keep]
        if self._rows:
            selection = self._torch.as_tensor(keep, device=self.device)
            atom_mask = self._torch.isin(self.state.system_idx, selection)
            energies, forces = self._members
            self.state = self.state[keep]
            if self._fixed_mask is not None:
                self._fixed_mask, self._com_mask = self._fixed_mask[atom_mask], self._com_mask[atom_mask]
            self._members = (energies[:, selection], forces[:, atom_mask])
            if getattr(self, '_state_members', None) is not None:
                se, sf = self._state_members
                self._state_members = (se[:, :, selection], sf[:, :, atom_mask])
            if getattr(self, '_uncertainty', None) is not None:
                self._uncertainty = [self._uncertainty[row] for row in keep]
            if self._atomic_uncertainty is not None:
                self._atomic_uncertainty = [self._atomic_uncertainty[row] for row in keep]
        else:
            self.state, self._members = None, None
            self._fixed_mask = self._com_mask = None
            self._state_members = self._uncertainty = None
            self._atomic_uncertainty = None
        self._host = self._distances = None
        self._layout()

    def _host_arrays(self):
        if self._host is None:
            energies, forces = self._members
            self._host = {"energies": energies.cpu().numpy(), "forces": forces.cpu().numpy(),
                          "positions": self.state.positions.cpu().numpy(),
                          "momenta": self.state.momenta.cpu().numpy(),
                          "cell": self.state.cell.transpose(-1, -2).cpu().numpy()}
        return self._host

    def _sync(self, index):
        if index not in self._position:
            return
        host, atoms = self._host_arrays(), self._atoms[index]
        selection = self._slices[index]
        atoms.set_cell(host["cell"][self._position[index]], scale_atoms=False)
        # The packed integration has already applied the trajectory's motion constraints.
        atoms.set_positions(host["positions"][selection], apply_constraint=False)
        atoms.set_momenta(host["momenta"][selection], apply_constraint=False)

    # -- forces ----------------------------------------------------------------------------------

    def _evaluate(self):
        torch, state = self._torch, self.state
        energies, forces = self.evaluator.evaluate(state.atomic_numbers, state.positions,
                                                   state.cell.transpose(-1, -2), state.pbc, self._counts)
        energies = energies.to(self.device, self.dtype)
        forces = forces.to(self.device, self.dtype)
        self._members = (energies, forces)
        self._state_members = getattr(self.evaluator, 'last_states', None)
        # An evaluator's own uncertainty: after evaluate, its last_uncertainty holds one dict per system, in order.
        self._uncertainty = getattr(self.evaluator, 'last_uncertainty', None)
        if self._uncertainty is not None and len(self._uncertainty) != len(self._rows):
            raise ValueError(f'The evaluator reported uncertainty for {len(self._uncertainty)} systems, not '
                             f'{len(self._rows)}.')
        self._atomic_uncertainty = atomic_uncertainty_batch(
            getattr(self.evaluator, 'last_atomic_uncertainty', None), self._counts)
        self._host = self._distances = None
        self._stale = False
        self._scaled = set()
        energy, force = energies.mean(0), forces.mean(0)
        if self._gap_seeking:
            self._apply_gap_seeking(energy, force)
        well = self._options["well_params"]
        if well is not None:
            well_energy, well_force = self._well(well)
            energy, force = energy + well_energy, force + well_force
        weight = self._options["udd_bias_weight"]
        if weight is not None:
            spread = energies.std(0, unbiased=False)
            deviations = energies - energies.mean(0)
            bias = (deviations[:, state.system_idx, None] * (forces - forces.mean(0))).sum(0)
            scale = torch.where(spread > self._options["udd_bias_eps"], weight / (self.n_models * spread),
                                torch.zeros_like(spread))
            energy = energy + weight * spread
            force = force + bias * scale[state.system_idx, None]
        state.energy, state.forces = energy, self._project_motion(force)
        bad_atoms = (~torch.isfinite(force)).any(1).to(self.dtype)
        bad = ~torch.isfinite(energy) | (torch.zeros_like(energy).index_add_(0, state.system_idx, bad_atoms) > 0)
        return [self._rows[row] for row in torch.nonzero(bad).flatten().tolist()]

    def _apply_gap_seeking(self, energy, force):
        """Replace switched systems' propagation mean; ``_members`` stay unbiased for observations."""
        state_energies, state_forces = self._state_members
        mean_energies = state_energies.mean(0).to(self.device, self.dtype)
        mean_forces = state_forces.mean(0).to(self.device, self.dtype)
        for index, control in self._gap_seeking.items():
            if index not in self._position:
                continue
            row, selection = self._position[index], self._slices[index]
            lower, upper = control["pair"]
            energy[row], force[selection] = gap_seeking_energy_forces(
                mean_energies[lower, row], mean_energies[upper, row],
                mean_forces[lower, selection], mean_forces[upper, selection],
                control["sigma"], control["alpha_eV"])

    def set_gap_seeking(self, index, pair, sigma, alpha_eV):
        """Permanently move one trajectory to the gap-seeking surface for ``pair``."""
        self._gap_seeking[index] = {"pair": tuple(pair), "sigma": float(sigma), "alpha_eV": float(alpha_eV)}
        self._stale = True

    def _well(self, params):
        torch, state = self._torch, self.state
        relative = state.positions - torch.as_tensor(params.get("origin", [0, 0, 0]), dtype=self.dtype,
                                                     device=self.device)
        weights = state.masses if params.get("mass_weighted", True) else torch.ones_like(state.masses)
        distance = relative.norm(dim=1)
        depth = (distance - params["r_start"]).clamp(min=0)
        outside = depth > 0
        energy = torch.zeros_like(state.energy).index_add_(0, state.system_idx, weights * depth * params["force"])
        unit = relative / (distance + 1e-4 * (~outside & (distance - params["r_start"] < 0)))[:, None]
        force = -(unit * (outside * weights * params["force"])[:, None])
        return energy, force

    # -- integration -----------------------------------------------------------------------------

    def _noise(self):
        """Standard normals for every active atom, each trajectory from its own stream."""
        draws = [self._rngs[index].standard_normal(size=(len(self._atoms[index]), 3)) for index in self._rows]
        return self._torch.as_tensor(np.concatenate(draws), dtype=self.dtype, device=self.device)

    def _without_center_of_mass(self, values):
        """Per-atom momenta or forces less each system's center-of-mass part,
        ``values_i - m_i * sum(values) / sum(m)``, so they sum to zero over each system.

        This is ASE FixCom's momentum projection. FixCom projects forces with another multiplier, but ASE's
        integrators then remove the center-of-mass momentum, so each step changes the momenta as here."""
        torch, state = self._torch, self.state
        rows = len(self._rows)
        total = torch.zeros((rows, 3), dtype=values.dtype, device=values.device).index_add_(0, state.system_idx, values)
        mass = torch.zeros(rows, dtype=values.dtype, device=values.device).index_add_(0, state.system_idx, state.masses)
        return values - state.masses[:, None] * (total / mass[:, None])[state.system_idx]

    def _project_motion(self, values):
        """Apply FixCom to free systems and zero the update on explicitly fixed atoms."""
        projected = self._without_center_of_mass(values)
        if self._fixed_mask is None:
            return projected
        return self._torch.where(self._com_mask, projected, values).masked_fill(self._fixed_mask, 0.)

    def _ou(self):
        """Ornstein-Uhlenbeck momentum update in the mobile degrees of freedom."""
        torch, state = self._torch, self.state
        kT = torch.as_tensor([self._temperatures[index] * KB_EV_PER_K for index in self._rows],
                             dtype=self.dtype, device=self.device)
        c1 = float(np.exp(-self._friction * self._dt))
        kick = torch.sqrt(kT * (1 - c1 * c1))[state.system_idx, None] * torch.sqrt(state.masses)[:, None] \
            * self._noise()
        state.momenta = c1 * state.momenta + self._project_motion(kick)

    def _baoab(self):
        raise NotImplementedError("The numerical engine must supply its BAOAB step.")

    # -- engine contract -------------------------------------------------------------------------

    def synchronize(self):
        """Wait for queued CUDA/HIP work before recording elapsed batch wall time."""
        if self.device.type == 'cuda':
            self._torch.cuda.synchronize(self.device)

    def step(self, indices, n):
        failures = {}
        self._observed_scores = None
        retired = [index for index in self._rows if index not in set(indices)]
        if retired:
            self._drop(retired)
        if not self._rows:
            return failures
        try:
            # Systems an observation found non-finite fail here, as they do in a step.
            bad = [index for index in self._nonfinite if index in self._position]
            self._nonfinite = set()
            if bad:
                failures.update({index: FloatingPointError("non-finite ensemble prediction") for index in bad})
                self._drop(bad)
            if not self._rows:
                return failures
            if self._stale or self._scaled:
                bad = self._evaluate()
                if bad:
                    failures.update({index: FloatingPointError("non-finite ensemble prediction") for index in bad})
                    self._drop(bad)
            for _ in range(n):
                if not self._rows:
                    break
                bad = self._baoab()
                for index in self._rows:
                    self.steps[index] += 1
                if bad:
                    failures.update({index: FloatingPointError("non-finite ensemble prediction") for index in bad})
                    self._drop(bad)
                self._write_trajectories()
        except Exception as exc:
            failures.update({index: exc for index in self._rows})
            self._drop(list(self._rows))
        return failures

    def observe(self, index):
        return self._observe(index, score_uncertainty=True)

    def observe_physical(self, index):
        """Read the current physical predictions for screening before dynamics."""
        return self._observe(index, score_uncertainty=False)

    def set_force_atom_indices(self, selections):
        """Pass trajectory-local selections only to evaluators that request them."""
        if getattr(self.evaluator, "requires_force_atom_indices", False):
            if selections is None:
                raise ValueError("The packed evaluator requires acquisition.force_atoms.")
            self._force_atom_indices = selections
            self._observed_scores = None

    def _batched_scores(self, index):
        """Score the current packed state once, keyed by stable trajectory index."""
        state = self.state
        energies, forces = self._members
        cells = state.cell.transpose(-1, -2)
        if self._observed_scores is None:
            try:
                options = {} if self._force_atom_indices is None else {
                    "force_atom_indices": [self._force_atom_indices[i] for i in self._rows]}
                rows = batched_uncertainty_observations(
                    self.evaluator, state.atomic_numbers, state.positions, cells, state.pbc,
                    self._counts, energies, forces, **options)
            except Exception:
                if len(self._rows) == 1:
                    raise
                # A bad geometry or a batch that exhausts memory must not retire healthy trajectories.
                logger.debug("Batched uncertainty scoring failed, retrying per trajectory", exc_info=True)
                self._observed_scores = {}
            else:
                self._observed_scores = dict(zip(self._rows, rows))
        if index not in self._observed_scores:
            row, selection = self._position[index], self._slices[index]
            options = {} if self._force_atom_indices is None else {
                "force_atom_indices": [self._force_atom_indices[index]]}
            [result] = batched_uncertainty_observations(
                self.evaluator, state.atomic_numbers[selection], state.positions[selection], cells[row:row + 1],
                state.pbc, [selection.stop - selection.start], energies[:, row:row + 1], forces[:, selection],
                **options)
            self._observed_scores[index] = result
        return self._observed_scores[index]

    def _observe(self, index, *, score_uncertainty):
        # A scaled cell changes only its own system's prediction, so the others keep theirs until the next step.
        if self._stale or index in self._scaled:
            self._nonfinite.update(self._evaluate())
        if index in self._nonfinite:
            raise FloatingPointError("non-finite ensemble prediction")
        batched = score_uncertainty and callable(getattr(self.evaluator, 'observe_uncertainty_batch', None))
        observation = self._batched_scores(index) if batched else None
        host = self._host_arrays()
        selection = self._slices[index]
        row = self._position[index]
        prediction = {"energies": host["energies"][:, [row]].astype(float),
                      "forces": [host["forces"][:, selection].astype(float)]}
        if self._state_members is not None:
            energies, forces = self._state_members
            prediction.update(state_energies=energies[:, :, [self._position[index]]].cpu().numpy(),
                              state_forces=[forces[:, :, selection].cpu().numpy()],
                              selected_state=self.evaluator.selected_state, gap_pair=self.evaluator.gap_pair)
        if getattr(self, '_uncertainty', None) is not None:
            prediction["uncertainty"] = [self._uncertainty[self._position[index]]]
        if self._atomic_uncertainty is not None:
            prediction["atomic_uncertainty"] = [self._atomic_uncertainty[self._position[index]]]
        if batched:
            merge_uncertainty_observations(prediction, [observation], [selection.stop - selection.start])
        elif score_uncertainty:
            state = self.state
            add_observed_uncertainty(prediction, self.evaluator, [
                (state.atomic_numbers[selection], state.positions[selection], state.cell[row].T, state.pbc)
            ])
        return {"prediction": prediction, "min_distance": self._minimum_distance(index)}

    def _minimum_distance(self, index):
        """This system's minimum interatomic distance. With the batched screen, every active fully periodic
        system's is found together at its first observation after a step; a system with no pair within
        geometry.SEARCH_RADIUS, or any other system, uses ``minimum_distance`` on its Atoms."""
        if self.batched_distance_screen and bool(self.state.pbc.all()):
            if self._distances is None:
                found = batched_minimum_distances(self.state.positions, self.state.cell.transpose(-1, -2),
                                                  self.state.system_idx, len(self._rows))
                self._distances = False if found is None else found.cpu().numpy()
            if self._distances is not False:
                value = float(self._distances[self._position[index]])
                if np.isfinite(value):
                    return value
        return minimum_distance(self.atoms(index))

    def atoms(self, index):
        self._sync(index)
        return self._atoms[index]

    def snapshot(self, index):
        """A detached copy of the current frame, without the FixCom MD adds, to label later."""
        atoms = self.atoms(index).copy()
        atoms.set_constraint(deepcopy(self._constraints[index]))
        return atoms

    def set_temperature(self, index, temperature_K):
        self._temperatures[index] = float(temperature_K)

    def scale_cell(self, index, scalar):
        """Scale one system's cell and positions; forces are refreshed before the next step."""
        if has_fixed_atoms(self._atoms[index]):
            raise ValueError('Sampling with FixAtoms requires a fixed cell.')
        selection, row = self._slices[index], self._position[index]
        self.state.positions[selection] *= scalar
        self.state.cell[row] *= scalar
        self._host = self._distances = None
        if self._observed_scores is not None:
            self._observed_scores.pop(index, None)
        self._scaled.add(index)

    def finish(self, index):
        if index in self._position:
            self._drop([index])
        writer = self._writers.pop(index, None)
        if writer is not None:
            writer[0].close()

    def attach_trajectory(self, index, path, interval):
        """Write the initial frame, then every ``interval`` steps (positions and momenta only)."""
        writer = Trajectory(path, mode="w")
        writer.write(self.atoms(index))
        self._writers[index] = (writer, int(interval))

    def _write_trajectories(self):
        for index, (writer, interval) in self._writers.items():
            if index in self._position and self.steps[index] % interval == 0:
                writer.write(self.atoms(index))


def _calculator_options(options):
    options = dict(options or {})
    unknown = set(options) - set(CALCULATOR_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown MLMD_calculator_options for the packed engine: {sorted(unknown)}.")
    well = options.get("well_params")
    if well is not None:
        unknown = set(well) - set(WELL_PARAMS)
        if unknown:
            raise ValueError(f"Unknown well_params: {sorted(unknown)}.")
    return {"well_params": None if well is None else dict(well),
            "udd_bias_weight": options.get("udd_bias_weight"),
            "udd_bias_eps": float(options.get("udd_bias_eps", 1e-12))}
