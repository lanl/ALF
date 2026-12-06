"""Greedy batch selection in the whitened tangent space of one frozen model.

A fitted NTK basis is the regularized information matrix A + λI = L Lᵀ of the training rows, each divided by
its observation scale. Each candidate carries the rows its QM label would add, of the same kinds as the basis:
its energy row, and for a basis with force rows, k Gaussian force projections. Each row arrives whitened,
z = L⁻¹ r, with its scale s. A selected candidate adds Σ (z/s)(z/s)ᵀ to the whitened information matrix M,
which starts at I, exactly as its frame would add to a refit of the basis. Its label isn't needed.

Scores, each recomputed against M after every pick:

- ``energy``: the energy posterior variance, λ z_Eᵀ M⁻¹ z_E, in eV².
- ``forces``: the mean force-component posterior variance, λ mean_k(z_kᵀ M⁻¹ z_k) / 3N, in (eV/Å)².
  Gaussian projections v satisfy E[v vᵀ] = I, so the mean over k estimates the trace over 3N components.
- ``information_gain``: the log-determinant log det(I + Ẑ M⁻¹ Ẑᵀ) over the rows the candidate's pick would add,
  Ẑ = z/s. That is twice the Gaussian mutual information between those rows' labels and the parameters
  (½ log det, in nats); the factor of two doesn't change the ranking.

With energy rows at scale 1 and the energy score, this is AdaptNTK (Ananth and Yue, arXiv 2609.00488).
"""

from collections.abc import Mapping
import math

import numpy as np

PAYLOAD = "ntk_rows"
SCORES = ("energy", "forces", "information_gain")
KINDS = ("energy", "forces")


def ntk_rows(payload):
    """Validate one candidate's payload; return ``(signature, blocks, n_atoms)``.

    ``blocks`` maps each row kind to ``(rows [r, d], scale)``. The signature holds what every candidate of one selection must share: the basis ID, ridge, row kinds, counts, and
    scales.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Adaptive NTK candidates must carry an {PAYLOAD} payload.")
    basis, ridge = payload.get("basis_id"), payload.get("ridge")
    if not isinstance(basis, str) or not basis:
        raise ValueError(f"An {PAYLOAD} payload requires a basis ID.")
    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError(f"An {PAYLOAD} ridge must be finite and positive.")
    n_atoms = payload.get("n_atoms")
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, (int, np.integer)) or n_atoms < 1:
        raise ValueError(f"An {PAYLOAD} payload requires a positive atom count.")
    unknown = set(payload) - {"basis_id", "ridge", "n_atoms", *KINDS}
    if unknown or "energy" not in payload:
        raise ValueError(f"An {PAYLOAD} payload has energy rows, optional force rows, and no {sorted(unknown)}.")
    blocks, width = {}, None
    for kind in KINDS:
        if kind not in payload:
            continue
        block = payload[kind]
        if not isinstance(block, Mapping) or set(block) != {"rows", "scale"}:
            raise ValueError(f"{PAYLOAD} {kind} must give rows and a scale.")
        rows, scale = np.asarray(block["rows"], dtype=np.float64), block["scale"]
        if rows.ndim == 1:
            rows = rows[None]
        if (rows.ndim != 2 or not rows.size or not np.isfinite(rows).all()
                or (width is not None and rows.shape[1] != width) or (kind == "energy" and len(rows) != 1)):
            raise ValueError(f"{PAYLOAD} {kind} rows must be finite, nonempty, and share the sketch width.")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"The {PAYLOAD} {kind} scale must be finite and positive.")
        width = rows.shape[1]
        blocks[kind] = (rows, float(scale))
    signature = (basis, float(ridge), width, tuple((kind, len(rows), scale) for kind, (rows, scale) in blocks.items()))
    return signature, blocks, int(n_atoms)


def initial_score(candidate, score="energy"):
    """The candidate's score against the fitted basis alone, before any selection."""
    (_, ridge, width, _), blocks, n_atoms = ntk_rows(candidate.get(PAYLOAD))
    _check_score(score, blocks)
    value = float(_Scorer([blocks], [n_atoms], ridge, score).scores(np.eye(width))[0])
    if not np.isfinite(value):
        raise ValueError("Nonfinite initial NTK score.")
    return value


def select_ntk_candidates(candidates, k, *, adaptive=True, score="energy"):
    """Rank a fixed pool with rows from one frozen basis. Return copies with audit metadata.

    With ``adaptive``, each selection adds the selected candidate's scaled rows to the information matrix,
    and every remaining score is recomputed. Without it, candidates are ranked by their initial scores.
    Ties go to the earlier trajectory ID and step.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("The NTK selection budget must be a positive integer.")
    if score not in SCORES:
        raise ValueError(f"The adaptive NTK score must be one of {SCORES}; received {score!r}.")
    ordered = sorted(candidates, key=_identity)
    if not ordered:
        return []
    if len({_identity(candidate) for candidate in ordered}) != len(ordered):
        raise ValueError("Adaptive NTK candidate IDs must be unique within a pool.")
    payloads = [ntk_rows(candidate.get(PAYLOAD)) for candidate in ordered]
    signature = payloads[0][0]
    if any(other != signature for other, _, _ in payloads):
        raise ValueError("Adaptive NTK candidates must share one fitted basis, ridge, row kinds, and sketch width.")
    basis, ridge, width, kinds = signature
    blocks = [entry[1] for entry in payloads]
    _check_score(score, blocks[0])
    scorer = _Scorer(blocks, [entry[2] for entry in payloads], ridge, score)
    information = np.eye(width)
    scores = scorer.scores(information)
    initial = scores.copy()
    if not np.isfinite(initial).all():
        raise ValueError("Nonfinite initial NTK scores.")
    selected = np.zeros(len(ordered), dtype=bool)
    output = []
    budget = min(k, len(ordered))
    for rank in range(budget):
        index = int(np.argmax(np.where(selected, -np.inf, scores)))
        output.append({**ordered[index], "adaptive_ntk": {
            "basis_id": basis, "score": score,
            "pick_rows": {kind: count for kind, count, _ in kinds},
            "initial_score": float(initial[index]), "selection_score": float(scores[index]),
            "selection_order": rank,
        }})
        selected[index] = True
        if adaptive and rank + 1 < budget:
            scaled = scorer.scaled[index]
            information += scaled.T @ scaled
            scores = scorer.scores(information)
            if not np.isfinite(scores[~selected]).all():
                raise FloatingPointError("Could not compute finite adaptive NTK scores.")
    return output


def _check_score(score, blocks):
    if score not in SCORES:
        raise ValueError(f"The adaptive NTK score must be one of {SCORES}; received {score!r}.")
    if score == "forces" and "forces" not in blocks:
        raise ValueError('The adaptive NTK score "forces" needs a basis fitted on forces, whose candidates carry '
                         "force rows.")


class _Scorer:
    """Every candidate's score against a whitened information matrix M."""

    def __init__(self, blocks, n_atoms, ridge, score):
        self.ridge, self.score = ridge, score
        self.energy = np.stack([block["energy"][0][0] for block in blocks])
        self.forces = (np.stack([block["forces"][0] for block in blocks]) if "forces" in blocks[0] else None)
        self.n_atoms = np.asarray(n_atoms, dtype=np.float64)
        self.scaled = np.stack([np.concatenate([rows / scale for rows, scale in block.values()]) for block in blocks])

    def scores(self, information):
        factor = np.linalg.cholesky(information)
        whitener = np.linalg.solve(factor, np.eye(len(factor))).T  # z M⁻¹ zᵀ = |z whitener|²

        if self.score == "energy":
            return self.ridge * np.square(self.energy @ whitener).sum(-1)
        if self.score == "forces":
            return self.ridge * np.square(self.forces @ whitener).sum(-1).mean(-1) / (3 * self.n_atoms)
        projected = self.scaled @ whitener
        gram = projected @ projected.transpose(0, 2, 1)
        gram += np.eye(gram.shape[-1])
        sign, logdet = np.linalg.slogdet(gram)
        if np.any(sign <= 0):
            raise FloatingPointError("Nonpositive information gain determinant.")
        return logdet


def _identity(candidate):
    return str(candidate["trajectory_id"]), int(candidate["step"])
