"""Fit an NTK posterior for one frozen potential and report its uncertainty to ALF."""

from copy import deepcopy
from io import BytesIO
import json
import math

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from alframework.ml_interfaces.ntk.adapter import gaussian_probes
from alframework.ml_interfaces.ntk.posterior import Posterior
from alframework.ml_interfaces.ntk.rows import RowRequest, compute_rows, packed_force_rows
from alframework.ml_interfaces.ntk.sketch import Sketch
from alframework.tools.config import finite_float, integer
from alframework.tools.excited_state_schema import gap_key_for_pair

BASIS_VERSION = 2
# Offsets that keep the probe streams of different quantities independent.
_FORCE_PROBES, _HVP_PROBES, _BILINEAR_U, _BILINEAR_V, _FIT_PROBES, _PICK_PROBES = range(6)


def read_basis_metadata(path):
    """The provenance recorded in a saved NTK basis, for example its precision."""
    with np.load(path, allow_pickle=False) as saved:
        return json.loads(saved["metadata"].item())


def _force_probe_count(forces, force_probes, *, default_exact):
    """Return None to skip force scores, zero for exact rows or a positive count for projected RMS."""
    count = integer(force_probes, "force_probes", minimum=0)
    if forces or (forces is None and default_exact and not count):
        return 0
    return count or None


def _gap_pairs(pairs, n_states):
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError("gap_pairs must be a nonempty list of lower and upper state pairs.")
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
           any(isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer)) for state in pair)
           or not 0 <= pair[0] < pair[1] < n_states for pair in pairs):
        raise ValueError(f"Each gap_pairs entry must give two ordered states below {n_states}.")
    if len(set(map(tuple, pairs))) != len(pairs):
        raise ValueError("gap_pairs must be distinct.")
    return pairs


class NTKEstimator:
    """A sketched NTK posterior fit on the training geometries of one frozen potential.

    Each training geometry adds the rows its training loss supervised, divided by that quantity's
    observation scale. Use the trained model's validation RMSE of each quantity as its scale.

    - Energy rows of every state, divided by ``energy_scale`` (eV). An energy-only fit is the AdaptNTK basis.
    - Force-component rows, when ``force_scale`` (eV/Å) is given.
    - Hessian-vector-product rows, when ``hessian_scale`` (eV/Å²) is given and the geometry has Hessian
      supervision. ``atoms.info["hessian_probes"]`` ``[k, N, 3]`` gives the fixed probes of
      Projected Hessian Learning's fixed scheme. ``atoms.info["hessian"]`` marks a stored full Hessian,
      for the randomized scheme or full-Hessian training. Its information is estimated from
      ``hessian_fit_probes`` fresh Gaussian probes, using E[v vᵀ] = I. ``atoms.info["hessian_states"]``
      names the states whose Hessians were supervised, by default the first state.

    ``fit_provenance`` optionally records JSON-serializable details about the training data and fit
    in the saved basis and its checksum. Refit when the model changes. Scores are raw posterior
    standard deviations; calibrate them against errors before using them as error estimates.
    """

    @torch.inference_mode(False)
    def __init__(self, adapter, training_geometries=(), *, energy_scale=1.0, force_scale=None,
                 hessian_scale=None, hessian_fit_probes=4, sketch_dim=64, seed=0, ridge=None,
                 ridge_factor=1e-3, engine="auto", probe_seed=0, sketch_store=None, fit_provenance=None,
                 direction_batch=None):
        self.adapter = adapter
        # Forward-mode rows push this many sketch directions at once; fewer lowers peak memory, not the result.
        self.direction_batch = (None if direction_batch is None
                                else integer(direction_batch, "direction_batch", minimum=1))
        self._fit_provenance = deepcopy(fit_provenance)
        if energy_scale is None:
            raise ValueError("Give energy_scale: every NTK fit has energy rows.")
        self.energy_scale = finite_float(energy_scale, "energy_scale", positive=True)
        self.force_scale = None if force_scale is None else finite_float(force_scale, "force_scale", positive=True)
        self.hessian_scale = (None if hessian_scale is None
                              else finite_float(hessian_scale, "hessian_scale", positive=True))
        self.hessian_fit_probes = integer(hessian_fit_probes, "hessian_fit_probes", minimum=0)
        self.engine, self.probe_seed, self.seed = engine, int(probe_seed), int(seed)
        self.sketch = Sketch(adapter.parameter_shapes(), sketch_dim, seed, device=adapter.device,
                             dtype=adapter.dtype, store=sketch_store)
        self.posterior = Posterior(sketch_dim, device=adapter.device, dtype=adapter.dtype)
        self.training_structure_count = 0
        if training_geometries is None:  # restored from a saved basis
            return
        for index, atoms in enumerate(training_geometries):
            self._fit_one(index, atoms)
        self.posterior.finalize(ridge=ridge, ridge_factor=ridge_factor)
        self.basis_id = self.posterior.basis_id(self.metadata)

    # -- properties ------------------------------------------------------------------------------------
    @property
    def device(self):
        return self.adapter.device

    @property
    def dtype(self):
        return self.adapter.dtype

    @property
    def ridge(self):
        return self.posterior.ridge

    @property
    def state_names(self):
        return tuple(self.adapter.state_names)

    @property
    def energy_only(self):
        return set(self.posterior.counts) == {"energy"}

    @property
    def pick_kinds(self):
        """The row kinds an adaptive pick adds: those of the basis. Adaptive selection takes bases of energy rows,
        or energy and force rows; a basis with Hessian rows has none."""
        kinds = set(self.posterior.counts)
        if "hessian" in kinds:
            return ()
        return ("energy", "forces") if "force" in kinds else ("energy",)

    @property
    def metadata(self):
        scales = {"energy": self.energy_scale, "force": self.force_scale, "hessian": self.hessian_scale}
        metadata = {
            "version": BASIS_VERSION, "adapter": type(self.adapter).__name__, "model": self.adapter.digest(),
            "sketch": self.sketch.digest, "seed": self.seed, "sketch_dim": self.sketch.width,
            "dtype": str(self.dtype).split(".")[-1], "ridge": self.ridge, "states": list(self.state_names),
            "scales": scales,
            "rows": dict(self.posterior.counts), "training_structure_count": self.training_structure_count,
        }
        if self._fit_provenance is not None:
            metadata["fit_provenance"] = deepcopy(self._fit_provenance)
        return metadata

    # -- fitting ---------------------------------------------------------------------------------------
    def structure_from_atoms(self, atoms):
        periodic = bool(np.any(atoms.pbc))
        return self.adapter.structure(atoms.numbers, atoms.positions,
                                      np.asarray(atoms.cell) if periodic else None, atoms.pbc)

    def _fit_one(self, index, atoms):
        structure = self.structure_from_atoms(atoms)
        hvp_probes, hessian_scale = None, None
        if self.hessian_scale is not None:
            if "hessian_probes" in atoms.info:
                hvp_probes = torch.as_tensor(np.asarray(atoms.info["hessian_probes"], dtype=float))
                if hvp_probes.ndim != 3 or hvp_probes.shape[1:] != (len(atoms), 3):
                    raise ValueError(f"hessian_probes must have shape [k, {len(atoms)}, 3].")
                hvp_probes = hvp_probes.to(dtype=self.dtype).to(self.device)
                hessian_scale = self.hessian_scale
            elif "hessian" in atoms.info and self.hessian_fit_probes:
                k = self.hessian_fit_probes
                hvp_probes = gaussian_probes(k, len(atoms), seed=self._probe_seed(_FIT_PROBES, index),
                                             device=self.device, dtype=self.dtype)
                # The mean of k probes' J_{Hv}ᵀ J_{Hv} estimates J_Hᵀ J_H.
                hessian_scale = self.hessian_scale * math.sqrt(k)
        hessian_states = None
        if hvp_probes is not None:
            names = atoms.info.get("hessian_states", self.state_names[:1])
            unknown = set(names) - set(self.state_names)
            if unknown:
                raise ValueError(f"hessian_states {sorted(unknown)} are not model states {list(self.state_names)}.")
            hessian_states = [self.state_names.index(name) for name in names]
        request = RowRequest(energy=True, forces=self.force_scale is not None, hvp_probes=hvp_probes)
        _, rows = compute_rows(self.adapter, structure, request, self.sketch, engine=self.engine,
                               direction_batch=self.direction_batch)
        self.posterior.add(rows["energy"], self.energy_scale, "energy")
        if self.force_scale is not None:
            self.posterior.add(rows["forces"], self.force_scale, "force")
        if hvp_probes is not None:
            self.posterior.add(rows["hvp"][hessian_states], hessian_scale, "hessian")
        self.training_structure_count += 1

    def _probe_seed(self, kind, salt):
        return np.random.SeedSequence([self.probe_seed, kind, int(salt)]).generate_state(1, np.uint64)[0]

    # -- saving ----------------------------------------------------------------------------------------
    def save_basis(self, path):
        """Atomically save the information matrix, ridge, and provenance, without model weights."""
        from alframework.tools.files import write_bytes_atomic

        buffer = BytesIO()
        np.savez(buffer, metadata=json.dumps(self.metadata), basis_id=self.basis_id,
                 information=self.posterior.information.cpu().numpy())
        write_bytes_atomic(path, buffer.getvalue())

    @classmethod
    @torch.inference_mode(False)
    def from_basis(cls, adapter, path, *, engine="auto", probe_seed=0, direction_batch=None):
        """Restore a saved fit for ``adapter``, which must hold the same model snapshot."""
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(saved["metadata"].item())
            basis = saved["basis_id"].item()
            information = saved["information"]
        if metadata.get("version") != BASIS_VERSION:
            raise ValueError("Unsupported NTK basis format. Refit the basis with this version of ALF.")
        width = metadata["sketch_dim"]
        if information.shape != (width, width) or not np.isfinite(information).all():
            raise ValueError("Invalid NTK information matrix.")
        if metadata["adapter"] != type(adapter).__name__ or metadata["model"] != adapter.digest():
            raise ValueError("The NTK basis does not match this model snapshot. Refit it with the current model.")
        if tuple(metadata["states"]) != tuple(adapter.state_names):
            raise ValueError("The NTK basis was fit for different model states.")
        scales = metadata["scales"]
        if "outputs" in scales:
            raise ValueError("This NTK basis was fit on model outputs, which ALF no longer scores. Refit it on energies.")
        estimator = cls(adapter, None, energy_scale=scales["energy"], force_scale=scales["force"],
                        hessian_scale=scales["hessian"], sketch_dim=width, seed=metadata["seed"],
                        engine=engine, probe_seed=probe_seed, fit_provenance=metadata.get("fit_provenance"),
                        direction_batch=direction_batch)
        if metadata["sketch"] != estimator.sketch.digest:
            raise ValueError("The NTK basis does not match this model's parameter sketch.")
        estimator.posterior.information = torch.from_numpy(information).to(
            dtype=estimator.dtype).to(estimator.device)
        estimator.posterior.counts.update(metadata["rows"])
        estimator.posterior.finalize(ridge=metadata["ridge"])
        estimator.training_structure_count = metadata["training_structure_count"]
        recorded = estimator.metadata
        if recorded["dtype"] != metadata["dtype"]:
            raise ValueError("Restore the NTK basis with the precision it was fit in.")
        estimator.basis_id = estimator.posterior.basis_id(recorded)
        if estimator.basis_id != basis:
            raise ValueError("Invalid NTK basis checksum.")
        return estimator

    # -- scoring ---------------------------------------------------------------------------------------
    def _probes(self, kind, count, n_atoms):
        return (gaussian_probes(count, n_atoms, seed=self._probe_seed(kind, n_atoms), device=self.device,
                                dtype=self.dtype) if count else None)

    def _force_uncertainty(self, rows, n_atoms):
        if "force_projection" in rows and "forces" not in rows:
            return {"force_rms_uncertainty": (self.posterior.variance(rows["force_projection"]).mean(-1)
                                              / (3 * n_atoms)).sqrt()}
        component = self.posterior.variance(rows["forces"])
        atomic = component.sum(-1).sqrt()
        return {"force_component_uncertainty_score": component.sqrt(), "force_uncertainty_score": atomic,
                "max_force_uncertainty_score": atomic.amax(-1),
                "force_rms_uncertainty": (component.sum((-1, -2)) / (3 * n_atoms)).sqrt()}

    @torch.inference_mode(False)
    def score_forces(self, structure, *, force_probes=0, atom_indices=None, include_energy=False,
                     pick_force_probes=None, state=0):
        """Score exact forces (optionally on selected atoms) or estimate the frame RMS with probes.

        With ``include_energy``, also score each state's total energy using the same basis and row request.
        With ``pick_force_probes``, the same derivative pass also returns ``ntk_rows`` for adaptive selection of
        ``state`` (see :meth:`candidate_rows`).
        """
        count = integer(force_probes, "force_probes", minimum=0)
        picks = self._pick_force_count(pick_force_probes) if pick_force_probes is not None else None
        request = self._force_request(structure.n_atoms, count, atom_indices, include_energy, picks)
        _, rows = compute_rows(self.adapter, structure, request, self.sketch, engine=self.engine,
                               direction_batch=self.direction_batch)
        return self._force_scores(rows, structure.n_atoms, request, count, include_energy, picks, state)

    def _force_request(self, n_atoms, count, atom_indices, include_energy, pick_count):
        if atom_indices is not None:
            atom_indices = tuple(atom_indices)
            if count:
                raise ValueError("Atom selection requires exact force scoring.")
            if (not atom_indices
                    or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                           or not 0 <= i < n_atoms for i in atom_indices)
                    or len(set(atom_indices)) != len(atom_indices)):
                raise ValueError("atom_indices must contain distinct, in-range atom indices.")
        probes = [p for p in (self._probes(_FORCE_PROBES, count, n_atoms),
                              self._probes(_PICK_PROBES, pick_count, n_atoms)) if p is not None]
        return RowRequest(energy=include_energy or pick_count is not None, forces=count == 0,
                          force_atom_indices=atom_indices, force_probes=torch.cat(probes) if probes else None)

    def _force_scores(self, rows, n_atoms, request, count, include_energy, pick_count, state=0):
        n_selected = n_atoms if request.force_atom_indices is None else len(request.force_atom_indices)
        pick_rows = None
        if pick_count:
            projection = rows.pop("force_projection")
            pick_rows = projection[:, count:]
            if count:
                rows["force_projection"] = projection[:, :count]
        scores = self._force_uncertainty(rows, n_selected)
        if include_energy:
            scores["energy_uncertainty_score"] = self.posterior.variance(rows["energy"]).sqrt()
        if pick_count is not None:
            scores["ntk_rows"] = self._pick_payload(rows["energy"][state],
                                                    None if pick_rows is None else pick_rows[state],
                                                    n_atoms, pick_count)
        return scores

    @torch.inference_mode(False)
    def score(self, structure, *, forces=None, force_probes=0, hessian_probes=0, hvp_probes=0, gap_pairs=None):
        """Predictions and raw posterior standard deviations for one :class:`Structure`.

        - ``forces=True`` scores every force component and takes precedence over ``force_probes``.
          By default, use exact rows unless a positive probe count requests projected RMS.
          ``forces=False`` without probes skips force uncertainty. Physical forces are always returned.
        - ``force_probes``, ``hessian_probes``: k Gaussian projections that estimate the RMS force and
          Hessian-element uncertainty, with about k rows each.
        - ``hvp_probes``: rows for H v, giving per-atom Hessian scores. That's 3N rows per probe.
        - ``gap_pairs``: ordered state pairs for ``gap`` and ``gap_uncertainty_score``. The
          default reports adjacent pairs. Explicit pairs are returned in ``gap_pairs``.

        Outputs have a leading state axis.
        """
        n = structure.n_atoms
        if gap_pairs is not None:
            gap_pairs = _gap_pairs(gap_pairs, len(self.state_names))
        k_f = _force_probe_count(forces, force_probes, default_exact=True)
        k_h = integer(hessian_probes, "hessian_probes", minimum=0)
        k_v = integer(hvp_probes, "hvp_probes", minimum=0)

        def probes(kind, count):
            return self._probes(kind, count, n)

        variance = self.posterior.variance
        bilinear = (probes(_BILINEAR_U, k_h), probes(_BILINEAR_V, k_h)) if k_h else None
        request = RowRequest(energy=True, forces=k_f == 0, force_probes=probes(_FORCE_PROBES, k_f),
                             hvp_probes=probes(_HVP_PROBES, k_v), bilinear_probes=bilinear, force_values=True)
        values, rows = compute_rows(self.adapter, structure, request, self.sketch, engine=self.engine,
                               direction_batch=self.direction_batch)
        result = {"energy": values["energy"], "forces": values["forces"],
                  "energy_uncertainty_score": variance(rows["energy"]).sqrt()}
        if len(self.state_names) > 1:
            if gap_pairs is None:
                result["gap"] = values["energy"].diff()
                gap_rows = rows["energy"][1:] - rows["energy"][:-1]
            else:
                pairs = torch.as_tensor(gap_pairs, dtype=torch.long, device=self.device)
                lower, upper = pairs.T
                result.update(gap_pairs=pairs, gap=values["energy"][upper] - values["energy"][lower])
                gap_rows = rows["energy"][upper] - rows["energy"][lower]
            result["gap_uncertainty_score"] = variance(gap_rows).sqrt()
        if k_f is not None:
            result.update(self._force_uncertainty(rows, n))
        if k_h:
            # E_{u,v}[(uᵀ δH v)²] = ‖δH‖_F², so this is the RMS uncertainty of one Hessian element.
            result["hessian_rms_uncertainty"] = variance(rows["bilinear"]).mean(-1).sqrt() / (3 * n)
        if k_v:
            result["hvp_uncertainty_score"] = variance(rows["hvp"]).sum(-1).mean(1).sqrt()
        return result

    @torch.inference_mode(False)
    def predict(self, atoms, **options):
        return self.score(self.structure_from_atoms(atoms), **options)

    def predict_energy_forces(self, atoms):
        """Predictions and force-component scores, without the state axis for a one-state model."""
        result = self.predict(atoms, forces=True)
        if len(self.state_names) == 1:
            result = {key: value[0] for key, value in result.items()}
        return result

    @torch.inference_mode(False)
    def candidate_rows(self, numbers, positions, pbc, cell=None, *, state=0, force_probes=8):
        """The rows an adaptive pick of ``state`` would add, whitened, with their scales: the energy row, and
        for a basis with force rows, ``force_probes`` Gaussian force projections."""
        count = self._pick_force_count(force_probes)
        structure = self.adapter.structure(numbers, positions, cell, pbc)
        probes = self._probes(_PICK_PROBES, count, structure.n_atoms)
        request = RowRequest(energy=True, force_probes=probes)
        _, rows = compute_rows(self.adapter, structure, request, self.sketch, engine=self.engine,
                               direction_batch=self.direction_batch)
        return self._pick_payload(rows["energy"][state], rows["force_projection"][state] if count else None,
                                  structure.n_atoms, count)

    def _pick_force_count(self, force_probes):
        kinds = self.pick_kinds
        if not kinds:
            raise ValueError("Adaptive selection takes bases of energy rows, or energy and force rows; this basis "
                             "has Hessian rows.")
        if "forces" not in kinds:
            return 0
        count = integer(force_probes, "pick_force_probes", minimum=0)
        if not count:
            raise ValueError("A basis fitted on forces needs pick_force_probes of at least 1.")
        return count

    def _pick_payload(self, energy_row, force_rows, n_atoms, count):
        """Whiten one candidate's rows; the force projections' scale includes √k, so the mean of their outer
        products estimates the force rows' information, as for probed Hessians in the fit."""
        payload = {"basis_id": self.basis_id, "ridge": self.ridge, "n_atoms": int(n_atoms),
                   "energy": {"rows": self.posterior.whiten(energy_row[None]), "scale": self.energy_scale}}
        if force_rows is not None:
            payload["forces"] = {"rows": self.posterior.whiten(force_rows),
                                 "scale": self.force_scale * math.sqrt(count)}
        for kind in ("energy", "forces"):
            if kind in payload:
                rows = payload[kind]["rows"]
                if not torch.isfinite(rows).all():
                    raise FloatingPointError(f"Nonfinite whitened {kind} NTK rows.")
                payload[kind]["rows"] = rows.cpu().numpy().astype(np.float64, copy=False)
        return payload


def reported_uncertainty(result, state_names, n_atoms, periodic=False, *, crossing_gap_eV=0.1):
    """ALF score names: scalars for acquisition, and atom arrays for selected frames.

    A model with several states also reports ``ntk_near_crossing_<state>``. That's 1.0 when a predicted gap
    next to the state is below ``crossing_gap_eV``, where adiabatic Hessian scores grow like 1/gap. The
    gap scores (``ntk_dE01``, …) stay meaningful there.
    """
    scalar, atomic = {}, {}
    multi = len(state_names) > 1
    for index, state in enumerate(state_names):
        suffix = f"_{state}" if multi else ""
        energy = float(result["energy_uncertainty_score"][index])
        scalar[f"ntk_energy{suffix}"] = energy
        if periodic:
            scalar[f"ntk_energy_per_atom{suffix}"] = energy / n_atoms
        for key, name in (("max_force_uncertainty_score", "ntk_force_max"), ("force_rms_uncertainty", "ntk_force_rms"),
                          ("hessian_rms_uncertainty", "ntk_hessian")):
            if key in result:
                scalar[f"{name}{suffix}"] = float(result[key][index])
        for key, name in (("force_uncertainty_score", "ntk_force"), ("hvp_uncertainty_score", "ntk_hvp")):
            if key in result:
                atomic[f"{name}{suffix}"] = result[key][index].detach().cpu().numpy()
    if "gap_uncertainty_score" in result:
        pairs = (result["gap_pairs"].tolist() if "gap_pairs" in result
                 else zip(range(len(state_names) - 1), range(1, len(state_names))))
        for (lower, upper), value in zip(pairs, result["gap_uncertainty_score"]):
            scalar[f"ntk_{gap_key_for_pair(lower, upper)}"] = float(value)
    if multi and "gap" in result and crossing_gap_eV is not None:
        adjacent = result["energy"].diff() if "gap_pairs" in result else result["gap"]
        gaps = adjacent.abs().detach().cpu().numpy()
        for index, state in enumerate(state_names):
            neighbours = [gaps[i] for i in (index - 1, index) if 0 <= i < len(gaps)]
            scalar[f"ntk_near_crossing_{state}"] = float(min(neighbours) < crossing_gap_eV)
    if not all(math.isfinite(value) for value in scalar.values()):
        raise FloatingPointError("Nonfinite NTK uncertainty score.")
    return scalar, atomic


class NTKASECalculator(Calculator):
    """Report one fitted estimator through ALF's ASE uncertainty contract.

    Energy and forces are those of ``selected_state``. ``scores`` are passed to :meth:`NTKEstimator.score`.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, estimator, *, selected_state=0, crossing_gap_eV=0.1, **scores):
        super().__init__()
        self.estimator, self.selected_state, self.scores = estimator, selected_state, scores
        self.crossing_gap_eV = crossing_gap_eV

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        result = self.estimator.predict(self.atoms, **self.scores)
        scalar, atomic = reported_uncertainty(result, self.estimator.state_names, len(self.atoms),
                                              bool(np.any(self.atoms.pbc)), crossing_gap_eV=self.crossing_gap_eV)
        self.results = {
            "energy": float(result["energy"][self.selected_state]),
            "forces": result["forces"][self.selected_state].cpu().numpy(),
            "alf_uncertainty": scalar,
            "alf_atomic_uncertainty": atomic,
        }


class NTKPackedEvaluator:
    """One fitted snapshot for packed MD forces, with NTK scores only at acquisition checks.

    A one-state energy-only estimator reports energy uncertainty and ``ntk_rows`` for adaptive selection.
    Request force scores with ``forces=True`` or ``force_probes``. With ``force_diagnostics``, a second
    force-fitted estimator supplies those scores (exact by default) on the same model, device and precision.
    Other estimators report the scores selected by ``scores``.
    """

    n_models = 1

    def __init__(self, estimator, *, force_diagnostics=None, selected_state=0, crossing_gap_eV=0.1, **scores):
        self.estimator, self.force_diagnostics = estimator, force_diagnostics
        self.n_states = len(estimator.state_names)
        if not 0 <= selected_state < self.n_states:
            raise ValueError("Selected state is absent from the NTK model.")
        self.selected_state, self.scores = selected_state, scores
        self.crossing_gap_eV = crossing_gap_eV
        self._diagnostic_probes = _force_probe_count(scores.get("forces"), scores.get("force_probes", 0),
                                                     default_exact=force_diagnostics is not None)
        if force_diagnostics is not None:
            if (not estimator.energy_only or force_diagnostics.force_scale is None
                    or estimator.device != force_diagnostics.device or estimator.dtype != force_diagnostics.dtype
                    or estimator.metadata["model"] != force_diagnostics.metadata["model"]):
                raise ValueError("Force diagnostics require a force-fitted estimator on the same model, "
                                 "device, and dtype as an energy-only estimator.")

    @property
    def reports_ntk_rows(self):
        """Whether :meth:`observe_uncertainty` reports the ``ntk_rows`` adaptive selection needs: only an
        energy-only (AdaptNTK) estimator of one state does."""
        return self.estimator.energy_only and self.n_states == 1

    @property
    def ntk_pick_kinds(self):
        """The row kinds each adaptive pick adds."""
        return self.estimator.pick_kinds

    @property
    def ntk_payload_kinds(self):
        """The row kinds each ``ntk_rows`` payload carries."""
        return self.estimator.pick_kinds

    @torch.inference_mode(False)
    def evaluate(self, numbers, positions, cells, pbc, counts):
        """Return ``[1, systems]`` energies and ``[1, atoms, 3]`` forces of the selected state, unscored."""
        energies, forces = self.evaluate_states(numbers, positions, cells, pbc, counts)
        return energies[:, self.selected_state], forces[:, self.selected_state]

    @staticmethod
    def _check_packed_atoms(numbers, positions, counts):
        if not counts or min(counts) <= 0 or sum(counts) != len(numbers) or positions.shape != (len(numbers), 3):
            raise ValueError("Packed atom counts must match the nonempty input structures.")

    def evaluate_states(self, numbers, positions, cells, pbc, counts):
        """Return unscored physical predictions with axes ``[member, state, system or atom, ...]``."""
        self._check_packed_atoms(numbers, positions, counts)
        energies, forces = self.estimator.adapter.predict_batch(numbers, positions, cells, pbc, counts)
        return energies[None], forces[None]

    def predict_states(self, atoms_list):
        """Return unscored molecular predictions for ASE's state-aware sampler."""
        if not atoms_list or any(atoms.pbc.any() for atoms in atoms_list):
            raise ValueError("ASE state prediction requires nonperiodic molecules.")
        counts = [len(atoms) for atoms in atoms_list]
        energies, forces = self.evaluate_states(torch.as_tensor(np.concatenate([a.numbers for a in atoms_list])),
                                                torch.as_tensor(np.concatenate([a.positions for a in atoms_list])),
                                                None, (False, False, False), counts)
        return dict(state_energies=energies.cpu().numpy(),
                    state_forces=[part.cpu().numpy() for part in forces.split(counts, dim=2)])

    @torch.inference_mode(False)
    def observe_uncertainty(self, numbers, positions, cell, pbc):
        """Return scores, and any energy row or atom diagnostics, for one structure."""
        estimator = self.estimator
        periodic = bool(torch.as_tensor(pbc).any())
        if self.reports_ntk_rows:
            # Force scores never change which rows an energy-only pick adds. Reuse the
            # derivative pass when the same estimator supplies both the scores and the row.
            scores = {}
            if self._diagnostic_probes is not None:
                model = self.force_diagnostics if self.force_diagnostics is not None else estimator
                structure = model.adapter.structure(numbers, positions, cell if periodic else None, pbc)
                scores = model.score_forces(structure, force_probes=self._diagnostic_probes,
                                            pick_force_probes=0 if model is estimator else None)
            payload = scores.get("ntk_rows")
            if payload is None:
                payload = estimator.candidate_rows(numbers, positions, pbc, cell if periodic else None,
                                                   state=self.selected_state)
            row = payload["energy"]["rows"][0]
            scores["energy_uncertainty_score"] = [math.sqrt(payload["ridge"] * float(row @ row))]
            # The adaptive report uses total energy, including for periodic structures.
            scalar, atomic = reported_uncertainty(scores, estimator.state_names, len(numbers))
            report = {"ntk_rows": payload, "uncertainty": scalar}
            if atomic:
                report["atomic_uncertainty"] = atomic
            return report
        structure = estimator.adapter.structure(numbers, positions, cell if periodic else None, pbc)
        result = estimator.score(structure, **self.scores)
        scalar, atomic = reported_uncertainty(result, estimator.state_names, len(numbers), periodic,
                                              crossing_gap_eV=self.crossing_gap_eV)
        return {"uncertainty": scalar, "atomic_uncertainty": atomic}

    @staticmethod
    def _force_selections(counts, force_atom_indices):
        if force_atom_indices is None:
            return [None] * len(counts)
        if len(force_atom_indices) != len(counts):
            raise ValueError("Supply one force atom selection per packed structure. "
                             f"Received {len(force_atom_indices)} for {len(counts)} structures.")
        return force_atom_indices

    def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces,
                                  *, force_atom_indices=None):
        """Score every active structure at an acquisition check, in batch order.

        This is one call per check, so the packed engine can retry structures one at a time if a batch
        fails. Each structure's rows are still computed separately.
        """
        selections = self._force_selections(counts, force_atom_indices)
        observations, start = [], 0
        for index, count in enumerate(counts):
            stop = start + count
            cell = None if cells is None else cells[index]
            options = {} if selections[index] is None else {"force_atom_indices": selections[index]}
            observations.append(self.observe_uncertainty(numbers[start:stop], positions[start:stop], cell, pbc,
                                                         **options))
            start = stop
        return observations


class GroundStateNTKPackedEvaluator(NTKPackedEvaluator):
    """Ordinary one-member dynamics with NTK acquisition checks.

    ``ntk_batch_size`` bounds the number of independent structures per derivative calculation.
    Values above one require an adapter with ``packed_energies``. Physical predictions are unchanged.

    For adaptive selection, :meth:`enable_ntk_rows` makes each check also report ``ntk_rows``: the energy row,
    and for a basis fitted on forces, ``pick_force_probes`` force projections, from the same derivative pass
    as the force scores.
    """

    def __init__(self, estimator, inference=None, *, force_score="projected", force_probes=8, energy_score=False,
                 pick_force_probes=8, ntk_batch_size=1):
        super().__init__(estimator)
        self.ntk_batch_size = integer(ntk_batch_size, "ntk_batch_size", minimum=1)
        if self.ntk_batch_size > 1:
            adapter = getattr(estimator, "adapter", None)
            if self.n_states != 1 or not callable(getattr(adapter, "packed_energies", None)):
                model = type(estimator if adapter is None else adapter).__name__
                raise ValueError(f"ntk_batch_size={ntk_batch_size!r} is unsupported for {model}. "
                                 "Use a single-state adapter with differentiable packed energies "
                                 "or set ntk_batch_size to 1.")
        if "forces" in estimator.pick_kinds:
            integer(pick_force_probes, "pick_force_probes", minimum=0)
            if not pick_force_probes:
                raise ValueError("pick_force_probes must be a positive integer.")
        self.pick_force_probes = pick_force_probes
        self.ntk_rows_enabled = False
        if force_score not in {"projected", "exact", "selected"}:
            raise ValueError("force_score must be 'projected', 'exact', or 'selected'.")
        if type(force_probes) is not int or force_probes < 1:
            raise ValueError("force_probes must be a positive integer.")
        if type(energy_score) is not bool:
            raise ValueError("energy_score must be true or false.")
        self.inference = inference
        if callable(getattr(inference, "minimum_distances", None)):
            self.minimum_distances = inference.minimum_distances
        self.force_probes = force_probes if force_score == "projected" else 0
        self.requires_force_atom_indices = force_score == "selected"
        self.energy_score = energy_score

    @property
    def reports_ntk_rows(self):
        """A basis of one state, of energy rows or energy and force rows, reports pick rows of its own kinds."""
        return self.n_states == 1 and bool(self.estimator.pick_kinds)

    def enable_ntk_rows(self):
        """Report ``ntk_rows`` at every acquisition check, for adaptive selection."""
        if not self.reports_ntk_rows:
            raise ValueError("Adaptive NTK needs a one-state basis of energy rows, or energy and force rows.")
        self.ntk_rows_enabled = True

    @torch.inference_mode(False)
    def evaluate(self, numbers, positions, cells, pbc, counts):
        if self.inference is None:
            return super().evaluate(numbers, positions, cells, pbc, counts)
        self.estimator.adapter.validate_inputs(numbers, pbc)
        return self.inference.evaluate(numbers, positions, cells, pbc, counts)

    @torch.inference_mode(False)
    def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces,
                                  *, force_atom_indices=None):
        """Score groups of active structures in order, keeping each trajectory's probes and atom selection."""
        if self.ntk_batch_size == 1:
            return super().observe_uncertainty_batch(numbers, positions, cells, pbc, counts, energies, forces,
                                                     force_atom_indices=force_atom_indices)
        self._check_packed_atoms(numbers, positions, counts)
        if cells is not None and len(cells) != len(counts):
            raise ValueError("Supply one cell per packed structure. "
                             f"Received {len(cells)} for {len(counts)} structures.")
        selections = self._force_selections(counts, force_atom_indices)
        if self.requires_force_atom_indices and any(indices is None for indices in selections):
            raise ValueError("force_score='selected' requires acquisition.force_atoms.")

        est = self.estimator
        picks = est._pick_force_count(self.pick_force_probes) if self.ntk_rows_enabled else None
        periodic = self.energy_score and bool(torch.as_tensor(pbc).any())
        reports, start = [], 0
        for first in range(0, len(counts), self.ntk_batch_size):
            group = slice(first, first + self.ntk_batch_size)
            sizes = counts[group]
            stop = start + sum(sizes)
            requests = [est._force_request(n, self.force_probes, indices, self.energy_score, picks)
                        for n, indices in zip(sizes, selections[group], strict=True)]
            x, evaluate = est.adapter.packed_energies(numbers[start:stop], positions[start:stop],
                                                      None if cells is None else cells[group], pbc, sizes)
            batch = packed_force_rows(est.adapter, x, evaluate, sizes, requests, est.sketch,
                                      engine=est.engine, direction_batch=est.direction_batch)
            for n, request, rows in zip(sizes, requests, batch, strict=True):
                scores = est._force_scores(rows, n, request, self.force_probes, self.energy_score, picks)
                reports.append(self._report(scores, n, periodic))
            start = stop
        return reports

    @torch.inference_mode(False)
    def observe_uncertainty(self, numbers, positions, cell, pbc, *, force_atom_indices=None):
        if self.requires_force_atom_indices and force_atom_indices is None:
            raise ValueError("force_score='selected' requires acquisition.force_atoms.")
        estimator = self.estimator
        structure = estimator.adapter.structure(numbers, positions, cell, pbc)
        scores = estimator.score_forces(structure, force_probes=self.force_probes,
                                         atom_indices=force_atom_indices, include_energy=self.energy_score,
                                         pick_force_probes=self.pick_force_probes if self.ntk_rows_enabled else None)
        return self._report(scores, len(numbers), self.energy_score and bool(torch.as_tensor(pbc).any()))

    def _report(self, scores, n_atoms, periodic):
        scalar, report = {}, {}
        if self.ntk_rows_enabled:
            report["ntk_rows"] = scores["ntk_rows"]
        if self.energy_score:
            scalar["ntk_energy"] = float(scores["energy_uncertainty_score"][0])
            if periodic:
                scalar["ntk_energy_per_atom"] = scalar["ntk_energy"] / n_atoms
        if self.requires_force_atom_indices:
            report["selected_force_uncertainty"] = {
                "ntk_force_selected_max": scores["force_uncertainty_score"][0].cpu().numpy()}
        else:
            scalar["ntk_force_rms"] = float(scores["force_rms_uncertainty"][0])
            if not self.force_probes:
                scalar["ntk_force_max"] = float(scores["max_force_uncertainty_score"][0])
                report["atomic_uncertainty"] = {"ntk_force": scores["force_uncertainty_score"][0].cpu().numpy()}
        if not all(math.isfinite(value) for value in scalar.values()):
            raise FloatingPointError("Nonfinite NTK uncertainty score.")
        return {"uncertainty": scalar, "atomic_uncertainty": {}, **report}
