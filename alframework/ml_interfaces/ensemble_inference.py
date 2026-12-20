"""Physical ensemble predictions for sampling, independent of propagation.

An evaluator maps a list of ``ase.Atoms`` to unbiased per-member predictions.
It does not apply UDD, well/confinement potentials, thresholds, or any other
sampling policy; those belong to samplers and acquisition. Sampling screens
and ranks frames using these physical predictions only.

Prediction layout, for ``n_models`` members and ``n_systems`` structures:

- ``energies``: ``[n_models, n_systems]`` in eV.
- ``forces``: a list of ``n_systems`` arrays shaped ``[n_models, n_atoms_i, 3]``
  in eV/Angstrom. Structures may have different sizes.
- ``force_std`` (optional): one array shaped ``[n_atoms_i, 3]`` per system, the population standard deviation of
  ``forces`` over the members. Equal-sized systems can use a stacked NumPy array. The packed engines compute
  the spread for the whole batch at once. ``ensemble_statistics`` computes it when absent.
- ``uncertainty`` (optional): a list of ``n_systems`` dicts of named numbers, the evaluator's own uncertainty (from
  dropout, an uncertainty head, a latent-space distance, a neural tangent kernel, ...). The evaluator reduces per-atom
  values to one number per structure. Acquisition reads them through ``acquisition.terms``. An ASE calculator reports
  the same in ``results["alf_uncertainty"]``, and ASE ensembles average what their members report.
- ``atomic_uncertainty`` (optional): one mapping per structure from score name to a nonnegative array
  of shape ``[n_atoms_i]`` in input atom order. ASE calculators report their mapping as
  ``results["alf_atomic_uncertainty"]``. These arrays are diagnostics for the sampled frame.

An evaluator may have one member: the spread is then 0, and only its own uncertainty chooses frames.

Packed evaluators may provide ``observe_uncertainty(numbers, positions, cell, pbc)``, called with the
current tensors of one structure at acquisition checks. It returns a mapping with optional
``uncertainty`` and ``atomic_uncertainty`` mappings for that structure. Names can be added to the
ones reported by ``evaluate``. An optional ``ntk_rows`` payload carries the whitened rows, basis ID,
and ridge an adaptive cohort selection adds for the structure.

Alternatively, ``observe_uncertainty_batch(numbers, positions, cells, pbc, counts,
energies, forces)`` receives the packed geometry and unbiased member predictions
at a check and returns one observation mapping per structure in batch order.
The batched hook takes precedence over the single-structure hook.
"""

from collections.abc import Mapping

import numpy as np

# A gap_pair value meaning every adjacent pair: gap_std is the largest of their spreads.
ADJACENT_GAPS = 'adjacent'


class SelectedStateEvaluator:
    """Physical selected-state view of a multi-state evaluator, retaining all heads."""

    def __init__(self, evaluator, state, gap_pair=None):
        self.evaluator, self.selected_state, self.gap_pair = evaluator, state, gap_pair
        self.n_models = evaluator.n_models
        if not 0 <= state < evaluator.n_states:
            raise ValueError('Selected state is absent from the ensemble')
        if gap_pair == ADJACENT_GAPS:
            if evaluator.n_states < 2:
                raise ValueError('Adjacent gaps require at least two states')
        elif gap_pair is not None and not 0 <= gap_pair[0] < gap_pair[1] < evaluator.n_states:
            raise ValueError('Gap pair is absent from the ensemble')
        for name in ('observe_uncertainty', 'observe_uncertainty_batch', 'minimum_distances'):
            hook = getattr(evaluator, name, None)
            if callable(hook):
                setattr(self, name, hook)

    def predict(self, atoms_list):
        states = self.evaluator.predict_states(atoms_list)
        return dict(energies=states['state_energies'][:, self.selected_state],
                    forces=[f[:, self.selected_state] for f in states['state_forces']],
                    selected_state=self.selected_state, gap_pair=self.gap_pair, **states)

    def evaluate(self, *args):
        self.last_states = self.evaluator.evaluate_states(*args)
        energies, forces = self.last_states
        return energies[:, self.selected_state], forces[:, self.selected_state]


class ASEEnsembleEvaluator:
    """Evaluate a list of ASE calculators one structure at a time.

    This adapter serves any ensemble loader that returns ASE calculators, such
    as ``hippynn_interface.HIPNN_ASE_load_ensemble``. It runs sequentially;
    native batched evaluators may implement the same ``predict`` method.
    """

    def __init__(self, calculators):
        if not calculators:
            raise ValueError("An ensemble needs at least one calculator.")
        self.calculators = list(calculators)

    @property
    def n_models(self):
        return len(self.calculators)

    def predict(self, atoms_list):
        energies = np.empty((self.n_models, len(atoms_list)))
        forces, uncertainty, atomic = [], [], []
        for system, atoms in enumerate(atoms_list):
            member_forces = np.empty((self.n_models, len(atoms), 3))
            for member, calculator in enumerate(self.calculators):
                calculator.calculate(atoms, properties=["energy", "forces"])
                energies[member, system] = calculator.results["energy"]
                member_forces[member] = calculator.results["forces"]
            forces.append(member_forces)
            member_results = [calculator.results for calculator in self.calculators]
            uncertainty.append(member_uncertainty(member_results))
            atomic.append(member_atomic_uncertainty(member_results, len(atoms)))
        prediction = {"energies": energies, "forces": forces}
        if any(uncertainty):
            prediction["uncertainty"] = uncertainty
        if any(atomic):
            prediction["atomic_uncertainty"] = atomic
        return prediction


def member_uncertainty(results):
    """The ``alf_uncertainty`` that ASE calculators report in their ``results``, each value averaged over the members
    reporting it."""
    reported = {}
    for result in results:
        for name, value in (result.get("alf_uncertainty") or {}).items():
            reported.setdefault(name, []).append(float(value))
    return {name: float(np.mean(values)) for name, values in reported.items()}


def atomic_uncertainty_arrays(values, n_atoms):
    """Validate one structure's named atom scores in input order."""
    if not isinstance(values, Mapping):
        raise ValueError("Atomic uncertainty must map score names to arrays.")
    arrays = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Atomic uncertainty names must be nonempty strings.")
        array = np.asarray(value)
        if array.shape != (n_atoms,) or array.dtype.kind not in 'iuf':
            raise ValueError(f"Atomic uncertainty {name!r} must be a real array of shape ({n_atoms},).")
        array = array.astype(float, copy=False)
        if not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"Atomic uncertainty {name!r} must be finite and nonnegative.")
        arrays[name] = array
    return arrays


def atomic_uncertainty_batch(values, counts):
    """Validate optional per-structure mappings against the evaluator's batch."""
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or len(values) != len(counts):
        raise ValueError("Atomic uncertainty must supply one mapping per structure.")
    return [atomic_uncertainty_arrays(row, count) for row, count in zip(values, counts)]


def member_atomic_uncertainty(results, n_atoms):
    """Average each named array over the ASE members reporting that name."""
    reported = {}
    for result in results:
        arrays = atomic_uncertainty_arrays(result.get("alf_atomic_uncertainty", {}), n_atoms)
        for name, array in arrays.items():
            reported.setdefault(name, []).append(array)
    return {name: np.add.reduce([array / len(arrays) for array in arrays])
            for name, arrays in reported.items()}


def add_observed_uncertainty(prediction, evaluator, frames):
    """Add the optional packed observation scores to the per-structure prediction."""
    observe = getattr(evaluator, "observe_uncertainty", None)
    if observe is None:
        return
    frames = list(frames)
    merge_uncertainty_observations(prediction, (observe(*frame) for frame in frames),
                                   [len(frame[0]) for frame in frames])


def batched_uncertainty_observations(evaluator, numbers, positions, cells, pbc, counts, energies, forces, **options):
    """Call a packed hook and check that its observation rows can be aligned with the structures."""
    rows = list(evaluator.observe_uncertainty_batch(numbers, positions, cells, pbc, counts, energies, forces, **options))
    if len(rows) != len(counts):
        raise ValueError(f"observe_uncertainty_batch returned {len(rows)} rows for {len(counts)} structures.")
    return rows


def minimum_distance_array(distances, n_systems):
    """Check a packed evaluator's distance tensor and transfer it once for per-structure screening."""
    import torch
    if not isinstance(distances, torch.Tensor) or not distances.is_floating_point() or distances.ndim != 1:
        received = (f"{distances.dtype} with shape {tuple(distances.shape)}"
                    if isinstance(distances, torch.Tensor) else type(distances).__name__)
        raise ValueError(f"minimum_distances() returned {received}. Supply a floating-point tensor of shape "
                         f"({n_systems},) or None.")
    if len(distances) != n_systems:
        raise ValueError(f"minimum_distances() returned minimum distances for {len(distances)} systems, "
                         f"not {n_systems}.")
    values = distances.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.all(values >= 0):
        raise ValueError("minimum_distances() returned an invalid distance. Each distance must be nonnegative "
                         "or positive infinity for an unknown distance.")
    return values


def merge_uncertainty_observations(prediction, observations, counts):
    """Merge observations from either packed hook with scores from ordinary inference."""
    reported = {"uncertainty": [], "atomic_uncertainty": [], "selected_force_uncertainty": []}
    ntk_rows = []
    for index, (observation, count) in enumerate(zip(observations, counts)):
        if not isinstance(observation, Mapping):
            raise ValueError("Each uncertainty observation must be a mapping of score fields.")
        ntk_rows.append(observation.get("ntk_rows"))
        for field, rows in reported.items():
            values = observation.get(field, {})
            if not isinstance(values, Mapping):
                raise ValueError(f"Uncertainty observation {field!r} must be a mapping.")
            if field == "atomic_uncertainty":
                values = {name: array.copy() for name, array in atomic_uncertainty_arrays(values, count).items()}
            previous = prediction.get(field)
            base = {} if previous is None else (previous[index] or {})
            duplicates = base.keys() & values.keys()
            if duplicates:
                raise ValueError(f"Score names reported by both evaluate and observe_uncertainty: {sorted(duplicates)}.")
            rows.append({**base, **values})
    for field, rows in reported.items():
        if any(rows):
            prediction[field] = rows
    if any(row is not None for row in ntk_rows):
        prediction["ntk_rows"] = ntk_rows


#: The committee signals ALF computes itself, which a model's own uncertainty can't be named.
BUILT_IN_SIGNALS = ("Es", "Fs", "Fsmax", "Fsrms", "energy")


def merge_own_uncertainty(signals, own):
    """Add a model's own uncertainty values to ``signals``, as finite floats, and return ``signals``.

    Both samplers use this, so an own value can't silently replace a committee signal the acquisition criteria
    read: a name of a built-in signal, or one already in ``signals``, raises ``ValueError``, as does a value that
    isn't a finite number."""
    for name, value in (own or {}).items():
        if name in BUILT_IN_SIGNALS or name in signals:
            raise ValueError(f"An evaluator's uncertainty {name!r} has the name of a built-in signal.")
        if isinstance(value, bool) or not np.isfinite(float(value)):
            raise ValueError(f"An evaluator's uncertainty {name!r} is {value!r}, not a finite number.")
        signals[name] = float(value)
    return signals


def force_spreads(force_std):
    """Mean, maximum and RMS over atoms and Cartesian components of the ensemble force spread."""
    return float(np.mean(force_std)), float(np.max(force_std)), float(np.sqrt(np.mean(force_std ** 2)))


def ensemble_statistics(prediction):
    """Return per-structure uncertainty signals from member predictions.

    Population standard deviations across members, matching
    ``MLMD_calculator``: ``Es`` = std of energies; ``Fs`` and ``Fsmax`` = mean
    and max over atoms and components of the per-component force std; ``Fsrms``
    = root mean square of the same per-component force std.
    """
    energies = np.asarray(prediction["energies"], dtype=float)
    own = prediction.get("uncertainty")
    if own is not None and len(own) != energies.shape[1]:
        raise ValueError(f"An evaluator returned uncertainty for {len(own)} structures, not {energies.shape[1]}.")
    force_stds = prediction.get("force_std")
    if force_stds is not None:
        if (not isinstance(force_stds, (list, tuple, np.ndarray)) or getattr(force_stds, "ndim", None) == 0
                or len(force_stds) != len(prediction["forces"])):
            raise ValueError("An evaluator's force_std must hold one [atoms, 3] array per structure.")
    rows = []
    for system, forces in enumerate(prediction["forces"]):
        if force_stds is None:
            force_std = np.std(np.asarray(forces, dtype=float), axis=0)
        else:
            force_std = np.asarray(force_stds[system])
            if force_std.shape != np.shape(forces)[1:] or force_std.dtype.kind not in "iuf":
                raise ValueError("An evaluator's force_std must hold one [atoms, 3] real array per structure.")
            force_std = force_std.astype(float, copy=False)
            if not np.all(np.isfinite(force_std) & (force_std >= 0)):
                raise ValueError("An evaluator's force_std must be finite and nonnegative.")
        mean, maximum, rms = force_spreads(force_std)
        rows.append({
            "Es": float(np.std(energies[:, system])),
            "Fs": mean,
            "Fsmax": maximum,
            "Fsrms": rms,
            "energy": float(np.mean(energies[:, system])),
        })
    for row, values in zip(rows, own or ()):
        merge_own_uncertainty(row, values)
    if 'state_energies' in prediction:
        from alframework.tools.excited_state_schema import gap_key_for_pair
        state_energies = np.asarray(prediction['state_energies'], dtype=float)
        state_forces = prediction['state_forces']
        if state_energies.ndim != 3 or state_energies.shape[::2] != energies.shape:
            raise ValueError('Invalid member/state/system prediction axes')
        if not np.isfinite(state_energies).all():
            raise ValueError('Nonfinite state energies')
        for state in range(state_energies.shape[1]):
            stats = ensemble_statistics(dict(energies=state_energies[:, state],
                                            forces=[np.asarray(f)[:, state] for f in state_forces]))
            for row, values in zip(rows, stats):
                row.update({f'E{state}_mean': values['energy'], f'E{state}_stdev': values['Es'],
                            f'F{state}_stdev_mean': values['Fs'], f'F{state}_stdev_max': values['Fsmax'],
                            f'F{state}_stdev_rms': values['Fsrms']})
        for lower in range(state_energies.shape[1]):
            for upper in range(lower+1, state_energies.shape[1]):
                gaps = state_energies[:, upper] - state_energies[:, lower]
                key = gap_key_for_pair(lower, upper)
                for index, row in enumerate(rows):
                    row[key+'_mean'] = float(gaps[:, index].mean())
                    row[key+'_stdev'] = float(gaps[:, index].std())
        if isinstance(prediction.get('gap_pair'), str) and prediction['gap_pair'] == ADJACENT_GAPS:
            keys = [gap_key_for_pair(lower, lower + 1) + '_stdev' for lower in range(state_energies.shape[1] - 1)]
            for row in rows:
                spreads = [row[key] for key in keys]
                lower = int(np.argmax(spreads))  # The lowest pair wins a tie.
                row['gap_std'], row['gap_std_lower_state'] = spreads[lower], lower
        elif prediction.get('gap_pair') is not None:
            key = gap_key_for_pair(*prediction['gap_pair'])
            for row in rows:
                if key+'_stdev' not in row:
                    raise ValueError('Gap pair is absent from state predictions')
                row['gap_std'] = row[key+'_stdev']
    return rows
