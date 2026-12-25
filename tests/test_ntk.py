"""NTK uncertainty: the core against closed forms, and its adapters for HIPPYNN, MACE and UMA.

The core runs on pair potentials that are linear in their weights, so the posterior is Bayesian linear regression.
Each adapter section builds small random models of its package and skips when the package is missing: HIPPYNN or
mace-torch. Rows are checked against finite differences in the model's parameters, which tests ALF's Jacobians,
not the model's physics.
"""

import copy
import hashlib
import json
import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

torch = pytest.importorskip("torch")

from alframework.ml_interfaces.ntk import (NTKASECalculator, NTKEstimator, NTKPackedEvaluator, RowRequest, Sketch,
                                           compute_rows)
from alframework.ml_interfaces.ntk import estimator as estimator_module
from alframework.ml_interfaces.ntk.adapter import NTKAdapter, gaussian_probes
from alframework.samplers.adaptive_ntk import initial_score, select_ntk_candidates
from alframework.samplers.engines.packed import PackedMLMDEngine
from alframework.testing import _packed, check_evaluator
from tests.helpers.engines import require_engine

DEVICES = list(dict.fromkeys(("cpu", os.environ.get("ALF_TEST_NTK_DEVICE", "cpu"))))


def water(stretch=1.0):
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.03, 0.07], [-0.24, 0.93, -0.06]])
    atoms.positions[1] *= stretch
    return atoms


def silicon(seed=1, cubic=True):
    cell = bulk("Si", "diamond", a=5.43, cubic=cubic)
    cell.rattle(0.05, seed=seed)
    return cell


def parameter_step(adapter, sketch, step):
    """A copy of ``adapter`` moved by ``step`` along the sketch's first direction."""
    moved = copy.deepcopy(adapter)
    direction = sketch.tangents(0)
    with torch.no_grad():
        for name, parameter in moved.live_parameters().items():
            parameter.add_(step * direction[name][0])
    return moved


# --- Core -------------------------------------------------------------------------------------------
# A pair potential linear in its weights, whose NTK posterior has a closed form.

WIDTHS = torch.tensor([0.4, 0.8, 1.3, 2.0, 3.1], dtype=torch.float64)


class LinearPairAdapter(NTKAdapter):
    """E = Σ_k θ_k Σ_{i<j} exp(-r_ij² / w_k²): linear in θ, so its NTK posterior is Bayesian linear regression."""

    supports_forward = True

    def __init__(self, theta=None):
        self.module = torch.nn.Module()
        self.module.theta = torch.nn.Parameter(
            torch.tensor([0.3, -1.1, 0.7, 0.2, -0.4], dtype=torch.float64) if theta is None else theta)

    def live_parameters(self):
        return {"theta": self.module.theta}

    def digest(self):
        return "linear-pair"

    @staticmethod
    def basis(x):
        i, j = torch.triu_indices(len(x), len(x), 1)
        r2 = (x[i] - x[j]).square().sum(-1)
        return torch.exp(-r2[:, None] / WIDTHS.square()).sum(0)

    def energies(self, structure, positions, params=None):
        theta = self.module.theta if params is None else params["theta"]
        return (theta * self.basis(positions)).sum()[None]


def molecule(seed, n=3):
    rng = np.random.default_rng(seed)
    return Atoms(numbers=[1] * n, positions=rng.normal(scale=0.9, size=(n, 3)))


def features(atoms):
    """Exact energy features, force features ``[N, 3, K]`` and Hessian features ``[3N, 3N, K]``."""
    x = torch.tensor(atoms.positions, dtype=torch.float64)
    f = LinearPairAdapter.basis(x)
    forces = -torch.autograd.functional.jacobian(LinearPairAdapter.basis, x).permute(1, 2, 0)
    hessian = torch.stack([torch.autograd.functional.hessian(lambda y: LinearPairAdapter.basis(y)[k], x)
                           .reshape(3 * len(atoms), 3 * len(atoms)) for k in range(len(WIDTHS))], -1)
    return f, forces, hessian


def sketch_matrix(sketch):
    return torch.cat([sketch.flat_chunk(c) for c in range(sketch.n_chunks)])


def linear_pair_estimator(**options):
    return NTKEstimator(LinearPairAdapter(), [molecule(1)], **{**dict(energy_scale=0.3, force_scale=0.7), **options})


@pytest.mark.parametrize("engine", ["forward", "reverse"])
def test_ntk_scores_equal_bayesian_linear_regression(engine):
    training, query = [molecule(1), molecule(2)], molecule(3)
    scales = dict(energy_scale=0.3, force_scale=0.7)
    estimator = NTKEstimator(LinearPairAdapter(), training, **scales, sketch_dim=8, seed=4, ridge=0.05, engine=engine)
    S = sketch_matrix(estimator.sketch)
    information = torch.zeros(8, 8, dtype=torch.float64)
    for atoms in training:
        f, g, _ = features(atoms)
        rows = torch.cat([(S @ f)[None] / scales["energy_scale"], (g.reshape(-1, 5) @ S.T) / scales["force_scale"]])
        information += rows.T @ rows
    precision = information + 0.05 * torch.eye(8, dtype=torch.float64)
    f, g, _ = features(query)

    def expected(rows):
        return 0.05 * (rows * torch.linalg.solve(precision, rows.T).T).sum(-1)

    result = estimator.predict(query, forces=True)
    torch.testing.assert_close(result["energy_uncertainty_score"][0], expected((S @ f)[None])[0].sqrt())
    torch.testing.assert_close(result["force_component_uncertainty_score"][0],
                               expected(g.reshape(-1, 5) @ S.T).reshape(3, 3).sqrt())


@pytest.mark.science
def test_ntk_force_probes_replay_the_projected_sampler_score():
    estimator = linear_pair_estimator(sketch_dim=8)
    atoms = molecule(4)
    sampler = estimator_module.GroundStateNTKPackedEvaluator(estimator)
    observed = sampler.observe_uncertainty(atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc)
    projected = estimator.predict(atoms, force_probes=8)
    rms = projected["force_rms_uncertainty"].item()
    assert rms == pytest.approx(observed["uncertainty"]["ntk_force_rms"])
    assert "force_uncertainty_score" not in projected and "max_force_uncertainty_score" not in projected

    exact = estimator.predict(atoms)
    assert rms != pytest.approx(exact["force_rms_uncertainty"].item())
    for key in ("energy", "forces"):
        torch.testing.assert_close(projected[key], exact[key])
    explicit = estimator.predict(atoms, forces=True, force_probes=8)
    torch.testing.assert_close(explicit, exact)
    torch.testing.assert_close(estimator.predict(atoms, forces=False, force_probes=8), projected)
    assert "force_rms_uncertainty" not in estimator.predict(atoms, forces=False)
    for options, reference in [({"force_probes": 8}, projected), ({"forces": True, "force_probes": 8}, exact)]:
        calculator = NTKASECalculator(estimator, **options)
        calculator.calculate(atoms)
        packed = NTKPackedEvaluator(estimator, **options)
        report = packed.observe_uncertainty(atoms.numbers, atoms.positions, None, atoms.pbc)
        for scores in (calculator.results["alf_uncertainty"], report["uncertainty"]):
            assert scores["ntk_force_rms"] == pytest.approx(reference["force_rms_uncertainty"].item())
            assert ("ntk_force_max" in scores) == ("max_force_uncertainty_score" in reference)


@pytest.mark.science
@pytest.mark.parametrize("options", [
    {}, {"forces": False}, {"forces": True}, {"force_probes": 8},
    {"forces": False, "force_probes": 8}, {"forces": True, "force_probes": 8},
], ids=["default", "off", "exact", "projected", "probes_only", "exact_with_probes"])
def test_packed_energy_only_ntk_keeps_the_pick_row_when_requesting_force_scores(options, monkeypatch):
    basis = linear_pair_estimator(force_scale=None, sketch_dim=8)
    atoms = molecule(4)
    inputs = (atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc)
    reference = basis.candidate_rows(atoms.numbers, atoms.positions, atoms.pbc)
    calls, compute = [], estimator_module.compute_rows
    monkeypatch.setattr(estimator_module, "compute_rows", lambda *a, **k: calls.append(a[2]) or compute(*a, **k))
    observed = NTKPackedEvaluator(basis, **options).observe_uncertainty(*inputs)
    assert len(calls) == 1
    payload, scores = observed["ntk_rows"], observed["uncertainty"]
    assert payload["basis_id"] == basis.basis_id and "forces" not in payload
    np.testing.assert_allclose(payload["energy"]["rows"], reference["energy"]["rows"], rtol=1e-10, atol=1e-14)
    assert scores["ntk_energy"] ** 2 == pytest.approx(initial_score(observed))
    if not options.get("force_probes") and not options.get("forces"):
        assert set(observed) == {"ntk_rows", "uncertainty"} and set(scores) == {"ntk_energy"}
        assert not calls[0].forces and calls[0].force_probes is None
        return
    replay = basis.predict(atoms, **options)
    assert scores["ntk_force_rms"] == pytest.approx(replay["force_rms_uncertainty"].item())
    if options.get("forces"):
        assert scores["ntk_force_max"] == pytest.approx(replay["max_force_uncertainty_score"].item())
        np.testing.assert_allclose(observed["atomic_uncertainty"]["ntk_force"], replay["force_uncertainty_score"][0])
    else:
        assert "ntk_force_max" not in scores and not observed.get("atomic_uncertainty")


@pytest.mark.science
def test_packed_ntk_force_probes_use_the_diagnostic_basis_without_changing_energy_selection():
    energy = linear_pair_estimator(force_scale=None, sketch_dim=8)
    diagnostics = linear_pair_estimator(sketch_dim=8)
    atoms = molecule(4)
    packed = NTKPackedEvaluator(energy, force_diagnostics=diagnostics, force_probes=8)
    observed = packed.observe_uncertainty(atoms.numbers, atoms.positions, None, atoms.pbc)
    reference = diagnostics.predict(atoms, force_probes=8)
    assert observed["ntk_rows"]["basis_id"] == energy.basis_id
    assert observed["uncertainty"]["ntk_energy"] ** 2 == pytest.approx(initial_score(observed))
    assert observed["uncertainty"]["ntk_force_rms"] == pytest.approx(reference["force_rms_uncertainty"].item())
    assert "ntk_force_max" not in observed["uncertainty"] and not observed.get("atomic_uncertainty")


@pytest.mark.parametrize("invalid", [-1, True, 0.5])
def test_packed_energy_only_ntk_rejects_an_invalid_force_probe_count_at_setup(invalid):
    basis = linear_pair_estimator(force_scale=None, sketch_dim=8)
    with pytest.raises(ValueError, match="force_probes"):
        NTKPackedEvaluator(basis, force_probes=invalid)


@pytest.mark.parametrize("engine", ["forward", "reverse"])
def test_ntk_hvp_rows_are_hessian_columns(engine):
    estimator = linear_pair_estimator(sketch_dim=8, seed=4, engine=engine)
    query = molecule(3)
    _, _, h = features(query)
    _, rows = compute_rows(estimator.adapter, estimator.structure_from_atoms(query),
                           RowRequest(hvp_probes=torch.eye(9, dtype=torch.float64).reshape(9, 3, 3)),
                           estimator.sketch, engine=engine)
    # Row k of the identity probes is Hessian column k.
    torch.testing.assert_close(rows["hvp"][0].reshape(9, 9, 8), (h @ sketch_matrix(estimator.sketch).T).transpose(0, 1))


@pytest.mark.science
@pytest.mark.parametrize("engine", ["forward", "reverse"])
def test_ntk_selected_force_rows_match_full_scores(engine, monkeypatch):
    estimator = linear_pair_estimator(sketch_dim=8, engine=engine)
    structure = estimator.structure_from_atoms(molecule(5))
    full = estimator.score(structure)
    requests = []

    def record_rows(adapter, structure, request, *args, **kwargs):
        values, rows = compute_rows(adapter, structure, request, *args, **kwargs)
        requests.append((request.output_count(1, structure.n_atoms), rows["forces"].shape))
        return values, rows

    monkeypatch.setattr("alframework.ml_interfaces.ntk.estimator.compute_rows", record_rows)
    selected = estimator.score_forces(structure, atom_indices=[2, 0], include_energy=True)
    # One energy row and the two selected atoms' six force rows, not all nine.
    assert requests == [(7, (1, 2, 3, 8))]
    torch.testing.assert_close(selected["energy_uncertainty_score"], full["energy_uncertainty_score"])
    torch.testing.assert_close(selected["force_uncertainty_score"], full["force_uncertainty_score"][:, [2, 0]])
    assert selected["force_rms_uncertainty"] == pytest.approx(
        full["force_component_uncertainty_score"][:, [2, 0]].square().mean().sqrt().item())


def test_ntk_selected_forces_refuse_probes():
    estimator = linear_pair_estimator(sketch_dim=8)
    with pytest.raises(ValueError, match="requires exact"):
        estimator.score_forces(estimator.structure_from_atoms(molecule(5)), atom_indices=[0], force_probes=8)


def test_batched_ntk_scoring_requires_adapter_support_only_when_requested():
    estimator = linear_pair_estimator(sketch_dim=4)
    assert estimator_module.GroundStateNTKPackedEvaluator(estimator).ntk_batch_size == 1
    with pytest.raises(ValueError, match="ntk_batch_size=2.*LinearPairAdapter.*packed energies"):
        estimator_module.GroundStateNTKPackedEvaluator(estimator, ntk_batch_size=2)


@pytest.mark.science
def test_batched_ntk_rows_respect_reverse_only_adapters_and_check_predictions():
    """Two independent quadratic energies have force derivatives -2x, even with a bad constant offset."""
    from alframework.ml_interfaces.ntk.rows import packed_force_rows

    adapter = LinearPairAdapter()
    adapter.supports_forward = False
    sketch = Sketch(adapter.parameter_shapes(), 4, seed=1)
    x = torch.tensor([[1., -2., 0.], [0., 3., 4.]], dtype=torch.float64)
    offset = x.new_zeros(2)

    def evaluate(positions):
        return (adapter.module.theta[0] * positions.square().sum(-1) + offset)[None]

    args = (adapter, x, evaluate, [1, 1], [RowRequest(energy=False, forces=True)] * 2, sketch)
    # Six force components would normally select forward mode with a sketch of width four.
    first, second = packed_force_rows(*args, engine="auto")
    observed = torch.cat([first["forces"][0], second["forces"][0]])
    torch.testing.assert_close(observed, -2 * x[..., None] * sketch_matrix(sketch)[:, 0])
    with pytest.raises(ValueError, match="forward"):
        packed_force_rows(*args, engine="forward")
    offset[1] = float("nan")
    with pytest.raises(FloatingPointError, match="nonfinite"):
        packed_force_rows(*args, engine="reverse")


@pytest.mark.parametrize("engine", ["forward", "reverse"])
def test_batched_ntk_checks_the_energy_shape_even_when_scoring_only_forces(engine):
    from alframework.ml_interfaces.ntk.rows import packed_force_rows

    adapter = LinearPairAdapter()
    sketch = Sketch(adapter.parameter_shapes(), 4, seed=1)
    x = torch.tensor([[1., -2., 0.], [0., 3., 4.]], dtype=torch.float64)

    def evaluate(positions, params=None):
        theta = adapter.module.theta if params is None else params["theta"]
        # Without a state axis, indexing state zero would silently discard the second energy.
        return theta[0] * positions.square().sum(-1)

    requests = [RowRequest(energy=False, forces=True)] * 2
    with pytest.raises(ValueError, match=r"LinearPairAdapter.*\(1, 2\).*\(2,\)"):
        packed_force_rows(adapter, x, evaluate, [1, 1], requests, sketch, engine=engine)


def test_ntk_reverse_rows_fall_back_to_one_gradient_per_output_when_batching_fails(monkeypatch):
    """Some models' backward formulas cannot be batched. The rows must not change when ALF falls back."""
    estimator = linear_pair_estimator(sketch_dim=8)
    structure = estimator.structure_from_atoms(molecule(5))
    request = RowRequest(forces=True, hvp_probes=gaussian_probes(2, 3, seed=6, device="cpu", dtype=torch.float64))
    _, batched = compute_rows(estimator.adapter, structure, request, estimator.sketch, engine="reverse")
    grad = torch.autograd.grad
    unbatched_calls = []

    def unbatchable(*args, is_grads_batched=False, **kwargs):
        if is_grads_batched:
            raise RuntimeError("this backward formula cannot be batched")
        unbatched_calls.append(1)
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", unbatchable)
    _, looped = compute_rows(LinearPairAdapter(), structure, request, estimator.sketch, engine="reverse")
    assert unbatched_calls
    for key in batched:
        torch.testing.assert_close(looped[key], batched[key], rtol=1e-12, atol=1e-14)


@pytest.mark.science
@pytest.mark.slow
def test_ntk_probe_estimates_match_exact_uncertainty():
    estimator = linear_pair_estimator(sketch_dim=5, seed=4, ridge=0.05)
    query = molecule(5)
    exact = estimator.predict(query, forces=True)
    structure = estimator.structure_from_atoms(query)
    identity = torch.eye(9, dtype=torch.float64).reshape(9, 3, 3)
    _, rows = compute_rows(estimator.adapter, structure, RowRequest(hvp_probes=identity), estimator.sketch)
    exact_hessian = (estimator.posterior.variance(rows["hvp"][0]).sum() ** 0.5) / 9
    # The probes are seeded, so this is not a convergence check: 200 probes land within about 6%, and the 30%
    # tolerance still catches a wrong normalization (a missing square root, or N in place of 3N).
    sampled = estimator.predict(query, forces=False, force_probes=200, hessian_probes=200)
    assert sampled["force_rms_uncertainty"][0] == pytest.approx(float(exact["force_rms_uncertainty"][0]), rel=0.3)
    assert sampled["hessian_rms_uncertainty"][0] == pytest.approx(float(exact_hessian), rel=0.3)


def test_ntk_training_geometries_have_small_variance():
    training = [molecule(seed) for seed in range(4)]
    estimator = NTKEstimator(LinearPairAdapter(), training, energy_scale=1.0, sketch_dim=5, seed=1, ridge=1e-9)
    # Five features, four energies: the span misses one direction, but training energies lie in it.
    for atoms in training:
        assert estimator.predict(atoms, forces=False)["energy_uncertainty_score"][0] < 1e-3


def test_ntk_posterior_with_ridge_shares_its_information():
    estimator = NTKEstimator(LinearPairAdapter(), [molecule(0)], energy_scale=1.0, sketch_dim=5, ridge=1e-9)
    loose = estimator.posterior.with_ridge(1.0)
    assert loose.ridge == 1.0 and loose.information is estimator.posterior.information


def test_ntk_sketch_regenerates_its_stored_chunks():
    shapes = {"a": (7, 3), "b": (5,)}
    stored = Sketch(shapes, 10, 3, chunk_size=4, store=True)
    regenerated = Sketch(shapes, 10, 3, chunk_size=4, store=False)
    assert stored.n_chunks == 3 and stored.digest == regenerated.digest
    full = sketch_matrix(stored)
    assert full.shape == (10, 26)
    torch.testing.assert_close(sketch_matrix(regenerated), full)
    torch.testing.assert_close(torch.cat([stored.tangents(c)["a"].reshape(-1, 21) for c in range(3)]), full[:, :21])
    assert Sketch(shapes, 10, 4, chunk_size=4).digest != stored.digest
    gradients = torch.randn(3, 26, dtype=torch.float64)
    torch.testing.assert_close(stored.project(gradients), gradients @ full.T)


def test_ntk_sketch_entries_have_variance_one_over_p():
    large = sketch_matrix(Sketch({"w": (20000,)}, 16, 0))
    assert float(large.var() * 16) == pytest.approx(1.0, rel=0.02)


def test_ntk_probes_are_seeded_unit_gaussians():
    probes = gaussian_probes(5000, 4, seed=3, device="cpu", dtype=torch.float64)
    torch.testing.assert_close(probes, gaussian_probes(5000, 4, seed=3, device="cpu", dtype=torch.float64))
    second_moment = torch.einsum("ki,kj->ij", probes.reshape(5000, 12), probes.reshape(5000, 12)) / 5000
    torch.testing.assert_close(second_moment, torch.eye(12, dtype=torch.float64), atol=0.08, rtol=0)


def test_ntk_calculator_reports_probe_scores():
    calculator = NTKASECalculator(linear_pair_estimator(sketch_dim=5), forces=False, force_probes=3,
                                  hessian_probes=3, hvp_probes=1)
    calculator.calculate(molecule(2))
    assert set(calculator.results["alf_uncertainty"]) == {"ntk_energy", "ntk_force_rms", "ntk_hessian"}
    assert set(calculator.results["alf_atomic_uncertainty"]) == {"ntk_hvp"}


def test_ntk_basis_restores_its_id(tmp_path):
    estimator = linear_pair_estimator(sketch_dim=5)
    estimator.save_basis(tmp_path / "basis.npz")
    assert NTKEstimator.from_basis(LinearPairAdapter(), tmp_path / "basis.npz").basis_id == estimator.basis_id


def test_ntk_basis_refuses_a_changed_model(tmp_path):
    linear_pair_estimator(sketch_dim=5).save_basis(tmp_path / "basis.npz")
    changed = LinearPairAdapter()
    changed.digest = lambda: "other"
    with pytest.raises(ValueError, match="model snapshot"):
        NTKEstimator.from_basis(changed, tmp_path / "basis.npz")


def test_ntk_version_two_basis_loads_unchanged(tmp_path):
    fitted = linear_pair_estimator(sketch_dim=5)
    metadata = fitted.metadata
    basis_id = fitted.posterior.basis_id(metadata)
    path = tmp_path / "basis.npz"
    np.savez(path, metadata=json.dumps(metadata), basis_id=basis_id, information=fitted.posterior.information.numpy())

    restored = NTKEstimator.from_basis(LinearPairAdapter(), path)
    assert restored.metadata == metadata and restored.basis_id == basis_id
    torch.testing.assert_close(restored.predict(molecule(2))["force_uncertainty_score"],
                               fitted.predict(molecule(2))["force_uncertainty_score"])


class TwoStateAdapter(NTKAdapter):
    """Two diabatic surfaces a = θ₀ exp(-r²), b = θ₁ exp(-r²/4) of one bond, coupled by a constant c.

    The adiabatic energies (a + b)/2 ∓ √(((a − b)/2)² + c²) cross where a = b once c → 0. Their curvature
    there grows like 1/c.
    """

    supports_forward = True
    state_names = ("E0", "E1")

    def __init__(self, coupling, crossing=1.2):
        self.module = torch.nn.Module()
        theta = torch.tensor([1.0, np.exp(-crossing ** 2) / np.exp(-crossing ** 2 / 4)], dtype=torch.float64)
        self.module.theta = torch.nn.Parameter(theta)
        self.coupling = coupling

    def live_parameters(self):
        return {"theta": self.module.theta}

    def digest(self):
        return f"two-state-{self.coupling}"

    def _diabatic(self, positions, params):
        theta = self.module.theta if params is None else params["theta"]
        r2 = (positions[1] - positions[0]).square().sum()
        return theta[0] * torch.exp(-r2), theta[1] * torch.exp(-r2 / 4)

    def energies(self, structure, positions, params=None):
        a, b = self._diabatic(positions, params)
        root = torch.sqrt(((a - b) / 2).square() + self.coupling ** 2)
        return torch.stack([(a + b) / 2 - root, (a + b) / 2 + root])


def bond(length):
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [length, 0.0, 0.0]])


COUPLINGS = (1e-2, 1e-3, 1e-4)


@pytest.fixture(scope="module")
def at_the_crossing():
    """Scores at the crossing geometry for each coupling. They are small next to the training geometries' gaps,
    so the fit is the same for all of them."""
    results = []
    for coupling in COUPLINGS:
        estimator = NTKEstimator(TwoStateAdapter(coupling), [bond(0.7), bond(1.8)], energy_scale=0.1, sketch_dim=2,
                                 ridge=1e-3)
        results.append(estimator.predict(bond(1.2), forces=False, hessian_probes=64))
    return results


@pytest.mark.slow
def test_ntk_hessian_scores_diverge_at_a_crossing(at_the_crossing):
    for coupling, result in zip(COUPLINGS, at_the_crossing, strict=True):
        assert result["gap"][0] == pytest.approx(2 * coupling, rel=1e-6)
    hessian = [float(result["hessian_rms_uncertainty"].max()) for result in at_the_crossing]
    assert hessian[1] > 5 * hessian[0] and hessian[2] > 5 * hessian[1]


def test_ntk_gap_scores_stay_finite_at_a_crossing(at_the_crossing):
    assert all(np.isfinite(float(result["gap_uncertainty_score"][0])) for result in at_the_crossing)


def test_ntk_crossing_flags_mark_states_next_to_a_small_gap():
    from alframework.ml_interfaces.ntk import reported_uncertainty

    result = {"energy_uncertainty_score": torch.tensor([0.1, 0.2, 0.3]), "gap": torch.tensor([0.05, 0.5]),
              "gap_uncertainty_score": torch.tensor([0.01, 0.02])}
    scalar, _ = reported_uncertainty(result, ("E0", "E1", "E2"), 3, crossing_gap_eV=0.1)
    assert [scalar[f"ntk_near_crossing_E{i}"] for i in range(3)] == [1.0, 1.0, 0.0]
    scalar, _ = reported_uncertainty(result, ("E0", "E1", "E2"), 3, crossing_gap_eV=None)
    assert not any(key.startswith("ntk_near_crossing") for key in scalar)
    nonadjacent = dict(result, energy=torch.tensor([0.0, 0.05, 0.55]), gap=torch.tensor([0.55]),
                       gap_pairs=torch.tensor([[0, 2]]), gap_uncertainty_score=torch.tensor([0.03]))
    scalar, _ = reported_uncertainty(nonadjacent, ("E0", "E1", "E2"), 3, crossing_gap_eV=0.1)
    assert [scalar[f"ntk_near_crossing_E{i}"] for i in range(3)] == [1.0, 1.0, 0.0]
    assert scalar["ntk_dE02"] == pytest.approx(0.03) and "ntk_dE01" not in scalar


# --- HIPPYNN ----------------------------------------------------------------------------------------
# Small random graphs, molecular, periodic and multi-state, scored with HIPPYNN's plain-PyTorch kernels.

NETWORK = {"n_features": 8, "n_sensitivities": 4, "n_interaction_layers": 1, "n_atom_layers": 1}


@pytest.fixture(scope="module")
def hippynn_ntk():
    """``alframework.ml_interfaces.hippynn.ntk``, with HIPPYNN's native kernels for this module's graphs."""
    pytest.importorskip("hippynn")
    from hippynn import custom_kernels
    from alframework.ml_interfaces.hippynn import ntk

    previous = custom_kernels.CUSTOM_KERNELS_ACTIVE
    custom_kernels.set_custom_kernels(False)
    try:
        yield ntk
    finally:
        custom_kernels.set_custom_kernels(previous)


def molecular_graph(kind, n_states=1, *, cutoff=3.0):
    from hippynn.graphs import GraphModule, inputs, networks, targets

    with torch.random.fork_rng():
        torch.manual_seed(7)
        species = inputs.SpeciesNode("species")
        positions = inputs.PositionsNode("positions")
        network = getattr(networks, kind)("hipnn", (species, positions), module_kwargs={
            "possible_species": [0, 1, 8], "dist_soft_min": 0.5, "dist_soft_max": 2.5, "dist_hard_max": cutoff,
            **NETWORK})
        energies = [targets.HEnergyNode(f"energy{i}", network).system_energy for i in range(n_states)]
        return GraphModule((species, positions), tuple(energies)).double().eval()


def periodic_graph():
    from hippynn.graphs import GraphModule, inputs, networks, targets

    with torch.random.fork_rng():
        torch.manual_seed(3)
        species, positions, cell = inputs.SpeciesNode("species"), inputs.PositionsNode("positions"), inputs.CellNode("cell")
        network = networks.Hipnn("hipnn", (species, positions, cell), periodic=True, module_kwargs={
            "possible_species": [0, 14], "dist_soft_min": 1.0, "dist_soft_max": 3.5, "dist_hard_max": 4.0,
            **NETWORK})
        energy = targets.HEnergyNode("energy", network).system_energy
        return GraphModule((species, positions, cell), (energy,)).double().eval()


# HipnnVec and HipnnQuad keep extra state (cusp_reg) in their state_dict, beside the tensors.
MOLECULAR_GRAPHS = ("Hipnn", "HipnnVec", "HipnnQuad", "HipHopnn")


@pytest.fixture(params=MOLECULAR_GRAPHS)
def graph(request, hippynn_ntk):
    return molecular_graph(request.param)


@pytest.mark.real_model
def test_hippynn_ntk_digest_includes_extra_state(hippynn_ntk, graph):
    before = hippynn_ntk._graph_digest(graph)
    assert hippynn_ntk._graph_digest(copy.deepcopy(graph)) == before
    layers = [module for module in graph.modules() if hasattr(module, "get_extra_state")
              and type(module).get_extra_state is not torch.nn.Module.get_extra_state]
    for layer in layers:
        layer.set_extra_state({key: float(value) + 0.5 for key, value in layer.get_extra_state().items()})
    if layers:
        assert hippynn_ntk._graph_digest(graph) != before


def test_ntk_state_digest_keeps_tensor_hashes_and_refuses_unhashable_entries():
    from alframework.ml_interfaces.ntk.adapter import update_state_digest

    state = {"weight": torch.arange(6.0).reshape(2, 3), "count": torch.tensor([3])}
    # Tensors hash as before, so saved NTK bases of models without extra state still match.
    expected = hashlib.sha256()
    for name, value in state.items():
        array = value.numpy()
        expected.update(repr((name, array.shape, array.dtype.str)).encode())
        expected.update(array.tobytes())
    digest = hashlib.sha256()
    update_state_digest(digest, state)
    assert digest.hexdigest() == expected.hexdigest()

    def hashed(extra):
        digest = hashlib.sha256()
        update_state_digest(digest, {**state, "layer._extra_state": extra})
        return digest.hexdigest()

    assert hashed({"cusp_reg": 0.5, "b": 1}) == hashed({"b": 1, "cusp_reg": 0.5})
    assert hashed({"cusp_reg": 0.5}) != hashed({"cusp_reg": 0.25}) != expected.hexdigest()
    with pytest.raises(TypeError, match="layer._extra_state"):
        hashed({"cusp_reg": object()})


@pytest.fixture
def atoms():
    return water()


def all_rows(estimator, atoms, engine, n_probes=2):
    structure = estimator.structure_from_atoms(atoms)
    u = gaussian_probes(n_probes, len(atoms), seed=1, device=estimator.device, dtype=estimator.dtype)
    v = gaussian_probes(n_probes, len(atoms), seed=2, device=estimator.device, dtype=estimator.dtype)
    request = RowRequest(energy=True, forces=True, force_probes=u, hvp_probes=v, bilinear_probes=(u, v))
    return (u, v), *compute_rows(estimator.adapter, structure, request, estimator.sketch, engine=engine)


def perturbed_predictions(estimator, graph, atoms, step, probe):
    """Energy, forces and H·probe of ``graph`` moved by ``step`` along the first sketch direction."""
    perturbed = copy.deepcopy(graph)
    direction = estimator.sketch.tangents(0)
    with torch.no_grad():
        for name, parameter in perturbed.named_parameters():
            if parameter.requires_grad:
                parameter.add_(step * direction[name][0])
    cell = [torch.tensor(np.asarray(atoms.cell))[None]] if np.any(atoms.pbc) else []
    positions = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=True)
    energy = perturbed(torch.tensor(atoms.numbers)[None], positions[None], *cell)[0].sum()
    gradient, = torch.autograd.grad(energy, positions, create_graph=True)
    hvp, = torch.autograd.grad((gradient * probe).sum(), positions)
    return energy.detach(), -gradient.detach(), hvp


@pytest.fixture(params=(*MOLECULAR_GRAPHS, "periodic"))
def row_case(request, hippynn_ntk):
    """Each molecular architecture on water and one periodic Hipnn on silicon."""
    if request.param == "periodic":
        graph, atoms = periodic_graph(), silicon()
    else:
        graph, atoms = molecular_graph(request.param), water()
    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=16, seed=13)
    return graph, atoms, estimator


@pytest.mark.real_model
@pytest.mark.science
def test_hippynn_ntk_rows_match_parameter_finite_differences(row_case):
    graph, atoms, estimator = row_case
    (_, v), _, rows = all_rows(estimator, atoms, "forward")
    plus = perturbed_predictions(estimator, graph, atoms, 1e-5, v[0])
    minus = perturbed_predictions(estimator, graph, atoms, -1e-5, v[0])
    difference = [(a - b) / 2e-5 for a, b in zip(plus, minus, strict=True)]
    torch.testing.assert_close(rows["energy"][0, 0], difference[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(rows["forces"][0, ..., 0], difference[1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(rows["hvp"][0, 0, ..., 0], difference[2], atol=1e-5, rtol=1e-4)


@pytest.mark.real_model
def test_hippynn_ntk_engines_give_the_same_rows(row_case):
    _, atoms, estimator = row_case
    _, values, rows = all_rows(estimator, atoms, "forward")
    _, reverse_values, reverse = all_rows(estimator, atoms, "reverse")
    for key in rows:
        torch.testing.assert_close(reverse[key], rows[key], rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(reverse_values[key], values[key])


@pytest.mark.real_model
@pytest.mark.slow
def test_ntk_direction_batches_change_memory_not_rows(hippynn_ntk, row_case):
    graph, atoms, estimator = row_case
    structure = estimator.structure_from_atoms(atoms)
    u = gaussian_probes(2, len(atoms), seed=1, device=estimator.device, dtype=estimator.dtype)
    request = RowRequest(energy=True, forces=True, hvp_probes=u)
    values, rows = compute_rows(estimator.adapter, structure, request, estimator.sketch, engine="forward")
    # 16 directions in batches of 3: five full batches and one of one.
    batched_values, batched = compute_rows(estimator.adapter, structure, request, estimator.sketch,
                                           engine="forward", direction_batch=3)
    for key in rows:
        torch.testing.assert_close(batched[key], rows[key], rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(batched_values[key], values[key])
    fitted = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=16, seed=13,
                                        engine="forward", direction_batch=5)
    reference = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=16, seed=13,
                                           engine="forward")
    torch.testing.assert_close(fitted.posterior.information, reference.posterior.information, rtol=1e-12, atol=1e-14)
    assert fitted.direction_batch == 5 and reference.direction_batch is None
    for bad in (0, True):  # The full set of bad values is tested on integer() itself.
        with pytest.raises(ValueError, match="direction_batch"):
            compute_rows(estimator.adapter, structure, request, estimator.sketch, direction_batch=bad)


@pytest.mark.real_model
def test_hippynn_ntk_projection_rows_are_linear_in_the_probes(row_case):
    _, atoms, estimator = row_case
    (u, _), _, rows = all_rows(estimator, atoms, "forward")
    torch.testing.assert_close(rows["force_projection"][0], torch.einsum("knc,ncp->kp", u, rows["forces"][0]))
    torch.testing.assert_close(rows["bilinear"][0], torch.einsum("knc,kncp->kp", u, rows["hvp"][0]))


@pytest.mark.real_model
def test_hippynn_ntk_bilinear_rows_are_symmetric(hippynn_ntk, graph, atoms):
    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=16)
    structure = estimator.structure_from_atoms(atoms)
    u = gaussian_probes(3, 3, seed=4, device="cpu", dtype=torch.float64)
    v = gaussian_probes(3, 3, seed=5, device="cpu", dtype=torch.float64)
    _, uv = compute_rows(estimator.adapter, structure, RowRequest(bilinear_probes=(u, v)), estimator.sketch)
    _, vu = compute_rows(estimator.adapter, structure, RowRequest(bilinear_probes=(v, u)), estimator.sketch)
    torch.testing.assert_close(uv["bilinear"], vu["bilinear"], rtol=1e-9, atol=1e-11)


@pytest.mark.real_model
@pytest.mark.science
def test_hippynn_ntk_streamed_scores_match_a_direct_solve(hippynn_ntk, graph, atoms):
    stretched = water(1.15)
    training = [atoms, stretched]
    energy_scale, force_scale = 0.2, 0.8
    estimator = hippynn_ntk.EnergyForceNTK(graph, iter(training), energy_scale=energy_scale, force_scale=force_scale,
                                           sketch_dim=16, seed=13)
    observations = []
    for frame in training:
        _, rows = compute_rows(estimator.adapter, estimator.structure_from_atoms(frame),
                               RowRequest(forces=True), estimator.sketch)
        observations.extend([rows["energy"][0][None] / energy_scale, rows["forces"][0].reshape(-1, 16) / force_scale])
    observations = torch.cat(observations)
    precision = observations.T @ observations + estimator.ridge * torch.eye(16, dtype=torch.float64)
    _, rows = compute_rows(estimator.adapter, estimator.structure_from_atoms(stretched),
                           RowRequest(forces=True), estimator.sketch)
    targets_ = torch.cat([rows["energy"][0][None], rows["forces"][0].reshape(-1, 16)])
    variance = estimator.ridge * (targets_ * torch.linalg.solve(precision, targets_.T).T).sum(1)
    result = estimator.predict_energy_forces(stretched)
    torch.testing.assert_close(result["energy_uncertainty_score"], variance[0].sqrt())
    torch.testing.assert_close(result["force_component_uncertainty_score"], variance[1:].sqrt().reshape(3, 3))
    torch.testing.assert_close(result["force_uncertainty_score"], variance[1:].reshape(3, 3).sum(1).sqrt())
    torch.testing.assert_close(result["max_force_uncertainty_score"], result["force_uncertainty_score"].max())
    torch.testing.assert_close(result["force_rms_uncertainty"], (variance[1:].sum() / 9).sqrt())
    assert estimator.training_structure_count == len(training)
    assert dict(estimator.posterior.counts) == {"energy": 2, "force": 18}


@pytest.mark.real_model
def test_hippynn_ntk_scores_follow_atom_order(hippynn_ntk, graph, atoms):
    stretched = water(1.15)
    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms, stretched], energy_scale=0.2, force_scale=0.8,
                                           sketch_dim=16, seed=13)
    result = estimator.predict_energy_forces(stretched)
    permutation = [2, 0, 1]
    reordered = estimator.predict_energy_forces(stretched[permutation])
    for key in ("forces", "force_component_uncertainty_score", "force_uncertainty_score"):
        torch.testing.assert_close(reordered[key], result[key][permutation])


@pytest.mark.real_model
def test_hippynn_ntk_fits_the_same_under_inference_mode(hippynn_ntk, graph, atoms):
    result = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8).predict_energy_forces(atoms)
    assert result["max_force_uncertainty_score"] > 0
    for context in (torch.no_grad, torch.inference_mode):
        with context():
            fitted = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8)
            observed = fitted.predict_energy_forces(atoms)
        for key, expected in result.items():
            torch.testing.assert_close(observed[key], expected)


@pytest.mark.real_model
def test_hippynn_ntk_calculator_reports_atom_scores(hippynn_ntk, graph, atoms):
    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8)
    calculator = NTKASECalculator(estimator)
    calculator.calculate(atoms)
    np.testing.assert_allclose(calculator.results["alf_atomic_uncertainty"]["ntk_force"],
                               estimator.predict_energy_forces(atoms)["force_uncertainty_score"])


@pytest.mark.real_model
def test_hippynn_ntk_refuses_species_the_model_lacks(hippynn_ntk):
    """An H/O graph can otherwise silently treat carbon as padding and give it zero force uncertainty."""
    graph = molecular_graph("Hipnn")
    estimator = hippynn_ntk.EnergyNTK(graph, [water()], sketch_dim=4)
    query = water(1.1)
    for number in (6, 9):
        query.numbers[-1] = number
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            estimator.predict(query)
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            hippynn_ntk.EnergyNTK(graph, [query], sketch_dim=4)


@pytest.mark.real_model
def test_hippynn_ntk_validates_real_atoms_before_padding_a_batch(hippynn_ntk):
    estimator = hippynn_ntk.EnergyNTK(molecular_graph("Hipnn"), [water()], sketch_dim=4)
    evaluator = NTKPackedEvaluator(estimator)
    frames = [water()[:2], water(1.1)]
    numbers = torch.as_tensor(np.concatenate([a.numbers for a in frames]))
    positions = torch.as_tensor(np.concatenate([a.positions for a in frames]))
    batch = (numbers, positions, None, (False, False, False), [2, 3])
    # Internal padding for the shorter molecule is valid. A zero in the input is not.
    energies, forces = evaluator.evaluate(*batch)
    assert energies.shape == (1, 2) and forces.shape == (1, 5, 3)
    for number in (6, 9, 0, -1):
        numbers[-1] = number
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            evaluator.evaluate(*batch)


@pytest.mark.real_model
def test_hippynn_ntk_molecular_graph_refuses_a_periodic_structure(hippynn_ntk, graph, atoms):
    calculator = NTKASECalculator(hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8))
    periodic = atoms.copy()
    periodic.set_cell([6.0] * 3)
    periodic.set_pbc(True)
    with pytest.raises(ValueError, match="nonperiodic"):
        calculator.calculate(periodic)
    assert not calculator.results


@pytest.mark.real_model
def test_hippynn_ntk_periodic_graph_requires_full_periodicity(hippynn_ntk, atoms):
    with pytest.raises(ValueError, match="fully periodic"):
        hippynn_ntk.EnergyForceNTK(periodic_graph(), [atoms], energy_scale=0.2, force_scale=0.8)


def silicon_estimator(hippynn_ntk):
    return hippynn_ntk.EnergyForceNTK(periodic_graph(), [silicon(), silicon(2)], energy_scale=0.05, force_scale=0.3,
                                      sketch_dim=16)


@pytest.mark.real_model
@pytest.mark.science
def test_hippynn_ntk_periodic_scores_are_translation_invariant(hippynn_ntk):
    """A wrapped translation or a permutation of the atoms leaves a periodic cell's scores unchanged."""
    estimator = silicon_estimator(hippynn_ntk)
    query = silicon(3)
    result = estimator.predict(query, forces=True)
    shifted = query.copy()
    shifted.translate([0.37, -0.21, 0.55])
    shifted.wrap()
    permutation = np.random.default_rng(0).permutation(len(query))
    for other, order in ((shifted, slice(None)), (query[permutation], permutation)):
        observed = estimator.predict(other, forces=True)
        torch.testing.assert_close(observed["energy_uncertainty_score"], result["energy_uncertainty_score"])
        torch.testing.assert_close(observed["force_uncertainty_score"][0], result["force_uncertainty_score"][0][order])


@pytest.mark.real_model
def test_hippynn_ntk_energy_rows_scale_with_supercell_size(hippynn_ntk):
    estimator = silicon_estimator(hippynn_ntk)
    query = silicon(3)
    # A 2×2×2 supercell has 8 times the energy row, so 64 times the energy variance.
    _, rows = compute_rows(estimator.adapter, estimator.structure_from_atoms(query), RowRequest(), estimator.sketch)
    _, big = compute_rows(estimator.adapter, estimator.structure_from_atoms(query.repeat(2)), RowRequest(),
                          estimator.sketch)
    torch.testing.assert_close(big["energy"], 8 * rows["energy"])
    calculator = NTKASECalculator(estimator)
    calculator.calculate(query)
    small = calculator.results["alf_uncertainty"]["ntk_energy_per_atom"]
    calculator.calculate(query.repeat(2))
    assert calculator.results["alf_uncertainty"]["ntk_energy_per_atom"] == pytest.approx(small)


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_hippynn_ntk_float32_matches_float64(hippynn_ntk, graph, atoms, device):
    training = [atoms, water(1.15)]
    query = atoms.copy()
    query.positions[2] *= 1.1
    scales = dict(energy_scale=0.2, force_scale=0.8, sketch_dim=16, seed=13)
    options = dict(forces=True, force_probes=4, hessian_probes=4, hvp_probes=1)
    ref = hippynn_ntk.EnergyForceNTK(graph, training, **scales).predict(query, **options)
    # The GPU case exercises the default precision. An explicitly requested GPU
    # must be usable so the qualification command cannot pass by skipping it.
    dtype = torch.float32 if device == "cpu" else None
    estimator = hippynn_ntk.EnergyForceNTK(graph, training, **scales, device=device, dtype=dtype)
    assert estimator.dtype == torch.float32
    for value in (*estimator.adapter.live_parameters().values(), estimator.sketch.flat_chunk(0),
                  estimator.posterior.factor):
        assert value.device.type == torch.device(device).type
    with torch.inference_mode():
        observed = estimator.predict(query, **options)
    for key, expected in ref.items():
        assert observed[key].device.type == torch.device(device).type
        torch.testing.assert_close(observed[key].cpu().double(), expected, rtol=3e-3, atol=5e-5)


def hessian_fits(hippynn_ntk, graph, atoms):
    """Fits without Hessians, with two fixed probes per frame, and with full Hessians probed three times."""
    frames = (atoms, water(1.1))
    scales = dict(energy_scale=0.2, force_scale=0.8, sketch_dim=32, seed=5)
    plain = hippynn_ntk.EnergyForceNTK(graph, frames, **scales)
    probes = gaussian_probes(2, 3, seed=9, device="cpu", dtype=torch.float64).numpy()
    fixed = [frame.copy() for frame in frames]
    for frame in fixed:
        frame.info["hessian_probes"] = probes
    full = [frame.copy() for frame in frames]
    for frame in full:
        frame.info["hessian"] = np.zeros((9, 9))
    return (plain, hippynn_ntk.EnergyForceNTK(graph, fixed, **scales, hessian_scale=0.5),
            hippynn_ntk.EnergyForceNTK(graph, full, **scales, hessian_scale=0.5, hessian_fit_probes=3), probes)


@pytest.mark.real_model
@pytest.mark.slow
def test_hippynn_ntk_hessian_labels_add_rows(hippynn_ntk, graph, atoms):
    plain, with_fixed, with_full, _ = hessian_fits(hippynn_ntk, graph, atoms)
    assert with_fixed.posterior.counts["hessian"] == 2 * 2 * 9
    assert with_full.posterior.counts["hessian"] == 2 * 3 * 9
    assert "hessian" not in plain.posterior.counts


@pytest.mark.real_model
@pytest.mark.slow
def test_hippynn_ntk_hessian_labels_lower_hessian_variance(hippynn_ntk, graph, atoms):
    plain, with_fixed, with_full, probes = hessian_fits(hippynn_ntk, graph, atoms)
    _, rows = compute_rows(plain.adapter, plain.structure_from_atoms(atoms),
                           RowRequest(hvp_probes=torch.as_tensor(probes)), plain.sketch)
    before = plain.posterior.variance(rows["hvp"]).sum()
    for estimator in (with_fixed, with_full):
        assert estimator.posterior.variance(rows["hvp"]).sum() < 0.5 * before
    hessian = with_fixed.predict(atoms, hessian_probes=8)["hessian_rms_uncertainty"]
    assert hessian < plain.predict(atoms, hessian_probes=8)["hessian_rms_uncertainty"]


TWO_STATE_HESSIAN_SCALES = dict(energy_scale=0.2, force_scale=0.8, hessian_scale=0.1, sketch_dim=32, seed=5)


@pytest.mark.real_model
def test_hippynn_ntk_hessian_rows_come_only_from_supervised_states(hippynn_ntk, atoms):
    graph = molecular_graph("Hipnn", n_states=2)
    probes = gaussian_probes(2, 3, seed=9, device="cpu", dtype=torch.float64)
    fits = {}
    for states in (None, ["E1"], ["E0", "E1"]):
        frame = atoms.copy()
        frame.info["hessian_probes"] = probes.numpy()
        if states is not None:
            frame.info["hessian_states"] = states
        fits[None if states is None else tuple(states)] = hippynn_ntk.EnergyForceNTK(graph, [frame],
                                                                                     **TWO_STATE_HESSIAN_SCALES)
    assert fits[None].posterior.counts["hessian"] == fits[("E1",)].posterior.counts["hessian"] == 2 * 9
    assert fits[("E0", "E1")].posterior.counts["hessian"] == 2 * 2 * 9
    _, rows = compute_rows(fits[None].adapter, fits[None].structure_from_atoms(atoms), RowRequest(hvp_probes=probes),
                           fits[None].sketch)
    for state, other in ((0, ("E1",)), (1, None)):
        # Supervising a state's Hessian lowers that state's HVP variance more than the other state's.
        own = fits[None if state == 0 else ("E1",)].posterior.variance(rows["hvp"][state]).sum()
        assert own < fits[other].posterior.variance(rows["hvp"][state]).sum()


@pytest.mark.real_model
def test_hippynn_ntk_refuses_hessian_states_the_model_lacks(hippynn_ntk, atoms):
    frame = atoms.copy()
    frame.info.update(hessian_probes=gaussian_probes(2, 3, seed=9, device="cpu", dtype=torch.float64).numpy(),
                      hessian_states=["E7"])
    with pytest.raises(ValueError, match="not model states"):
        hippynn_ntk.EnergyForceNTK(molecular_graph("Hipnn", n_states=2), [frame], **TWO_STATE_HESSIAN_SCALES)


@pytest.mark.real_model
def test_hippynn_ntk_gap_score_is_the_difference_row(hippynn_ntk, atoms):
    estimator = hippynn_ntk.EnergyForceNTK(molecular_graph("Hipnn", n_states=2), [atoms], energy_scale=0.2,
                                           force_scale=0.8, sketch_dim=16)
    assert estimator.state_names == ("E0", "E1")
    result = estimator.predict(atoms, forces=True, hessian_probes=2)
    _, rows = compute_rows(estimator.adapter, estimator.structure_from_atoms(atoms), RowRequest(), estimator.sketch)
    torch.testing.assert_close(result["gap_uncertainty_score"],
                               estimator.posterior.variance(rows["energy"][1] - rows["energy"][0]).sqrt()[None])


@pytest.mark.real_model
def test_hippynn_ntk_calculator_reports_every_state(hippynn_ntk, atoms):
    estimator = hippynn_ntk.EnergyForceNTK(molecular_graph("Hipnn", n_states=2), [atoms], energy_scale=0.2,
                                           force_scale=0.8, sketch_dim=16)
    calculator = NTKASECalculator(estimator, selected_state=1, hessian_probes=2)
    calculator.calculate(atoms)
    scores = calculator.results["alf_uncertainty"]
    assert {"ntk_energy_E0", "ntk_energy_E1", "ntk_force_max_E1", "ntk_hessian_E0", "ntk_dE01"} <= set(scores)
    assert set(calculator.results["alf_atomic_uncertainty"]) == {"ntk_force_E0", "ntk_force_E1"}
    assert calculator.results["energy"] == pytest.approx(float(estimator.predict(atoms, forces=False)["energy"][1]))


@pytest.mark.real_model
@pytest.mark.parametrize("engine", ["ase", "torchsim", "alchemi"])
def test_hippynn_ntk_gap_selects_frames_on_the_configured_state(hippynn_ntk, atoms, engine):
    from alframework.samplers.batched_mlmd import sample_trajectories
    from alframework.tools.molecules import MoleculesObject

    require_engine(engine)
    estimator = hippynn_ntk.EnergyNTK(molecular_graph("Hipnn", n_states=3), [atoms], sketch_dim=16)
    evaluator = NTKPackedEvaluator(estimator, selected_state=0, forces=False, gap_pairs=[[0, 2], [1, 2]])
    config = {
        "driver": {"engine": engine}, "model_mode": "excited_state",
        "state_selection": {"mode": "fixed", "state": 2}, "random_seed": 7,
        "dt": 0.25, "maxt": 0.002, "Ncheck": 2, "min_time": 0.0005, "distcut": 0.3,
        "metadata_files": "none", "srt_temp": [300., 300.], "end_temp": [300., 300.],
        "amp_temp": [0., 0.], "per_temp": [1., 1.], "amp_dens": None, "per_dens": None, "end_dens": None,
        "acquisition": {"terms": {"ntk_dE02": {"uncertainty": "ntk_dE02", "cutoff": 1e-12}},
                        "eligibility": ["ntk_dE02"], "strategy": "largest"},
    }
    molecules = [MoleculesObject(atoms.copy(), f"mol-0000-{i:010d}") for i in range(2)]
    for molecule in sample_trajectories(molecules, evaluator, config, device="cpu"):
        metadata = molecule.get_metadata()
        assert metadata["trajectory_outcome"] == "eligible", metadata
        assert metadata["selected_state"] == 2
        structure = estimator.structure_from_atoms(molecule.get_atoms())
        values, rows = compute_rows(estimator.adapter, structure, RowRequest(), estimator.sketch)
        score = estimator.posterior.variance(rows["energy"][2] - rows["energy"][0]).sqrt()
        assert metadata["E2_mean"] == pytest.approx(float(values["energy"][2]))
        assert metadata["ntk_dE02"] == pytest.approx(float(score))
        assert "ntk_dE01" not in metadata


@pytest.mark.real_model
@pytest.mark.parametrize("engine", ["ase", "torchsim", "alchemi"])
def test_hippynn_ntk_drives_gap_seeking_without_an_ensemble(hippynn_ntk, atoms, engine):
    """Gap-seeking moves on the mean state energies, which one multi-state model supplies; no spread is needed."""
    from alframework.samplers.batched_mlmd import sample_trajectories
    from alframework.tools.molecules import MoleculesObject

    require_engine(engine)
    evaluator = NTKPackedEvaluator(hippynn_ntk.EnergyNTK(molecular_graph("Hipnn", n_states=3), [atoms], sketch_dim=16),
                                   selected_state=1, forces=False)
    config = {
        "driver": {"engine": engine}, "model_mode": "excited_state",
        "state_selection": {"mode": "fixed", "state": 1}, "random_seed": 7,
        "dt": 0.25, "maxt": 0.004, "Ncheck": 2, "min_time": 0.0005, "distcut": 0.3,
        "metadata_files": "none", "srt_temp": [300., 300.], "end_temp": [300., 300.],
        "amp_temp": [0., 0.], "per_temp": [1., 1.], "amp_dens": None, "per_dens": None, "end_dens": None,
        # A threshold above any gap of this model, so the trajectory switches at its first check.
        "gap_seeking": {"enabled": True, "trigger_gap_threshold_eV": 1e6, "sigma": 0.5, "alpha_eV": 0.1},
        "acquisition": {"terms": {"ntk": {"uncertainty": "ntk_energy_E1", "cutoff": 1e9}},
                        "eligibility": ["ntk"], "strategy": "largest"},
    }
    [molecule] = sample_trajectories([MoleculesObject(atoms.copy(), "mol-0000-0000000000")], evaluator, config,
                                     device="cpu")
    metadata = molecule.get_metadata()
    assert metadata["trajectory_outcome"] == "completed", metadata.get("sampling_error")
    assert metadata["gap_seeking_switched"] and metadata["gap_seeking_pair"] in ([0, 1], [1, 2])


@pytest.mark.real_model
def test_hippynn_ntk_refuses_unordered_gap_pairs(hippynn_ntk, atoms):
    estimator = hippynn_ntk.EnergyNTK(molecular_graph("Hipnn", n_states=3), [atoms], sketch_dim=16)
    with pytest.raises(ValueError, match="ordered states"):
        estimator.predict(atoms, forces=False, gap_pairs=[[2, 0]])


class StepPackedEngine(PackedMLMDEngine):
    def _baoab(self):
        # Change the current geometry without a dependency on an integrator.
        self.state.positions *= 1.001
        return self._evaluate()


def packed_engine(hippynn_ntk, graph, atoms, monkeypatch):
    """A packed engine on water and H2, recording the atoms of each NTK scoring call."""
    second = Atoms("H2", positions=[[0., 0., 0.], [1.3, 0., 0.]])
    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms, second], energy_scale=0.2, force_scale=0.8,
                                           dtype=torch.float32)
    evaluator = NTKPackedEvaluator(estimator)
    score_calls = []
    observe = evaluator.observe_uncertainty

    def record_observe(numbers, positions, cell, pbc):
        score_calls.append(numbers.clone())
        return observe(numbers, positions, cell, pbc)

    monkeypatch.setattr(evaluator, "observe_uncertainty", record_observe)
    engine = StepPackedEngine([atoms.copy(), second.copy()], evaluator, 0.5, [300., 300.],
                              [np.random.RandomState(2), np.random.RandomState(3)])
    return engine, estimator, evaluator, score_calls


@pytest.mark.real_model
def test_hippynn_ntk_packed_engine_scores_only_observed_frames(hippynn_ntk, graph, atoms, monkeypatch):
    engine, estimator, _, score_calls = packed_engine(hippynn_ntk, graph, atoms, monkeypatch)
    # Refresh ordinary forces and screen a frame without invoking NTK scoring.
    engine.scale_cell(0, 1.02)
    assert not engine.step([0, 1], 2)
    assert "uncertainty" not in engine.observe_physical(0)["prediction"]
    assert not score_calls
    for index in (0, 1):
        reference = estimator.predict_energy_forces(engine.atoms(index).copy())
        prediction = engine.observe(index)["prediction"]
        np.testing.assert_allclose(prediction["energies"][0, 0], reference["energy"], rtol=3e-5, atol=1e-6)
        np.testing.assert_allclose(prediction["forces"][0][0], reference["forces"], rtol=3e-5, atol=1e-6)
        np.testing.assert_allclose(prediction["atomic_uncertainty"][0]["ntk_force"],
                                   reference["force_uncertainty_score"], rtol=3e-5, atol=1e-6)
    assert [len(numbers) for numbers in score_calls] == [3, 2]
    engine.finish(0)
    engine.finish(1)


@pytest.mark.real_model
def test_hippynn_ntk_packed_scores_follow_the_remaining_atoms(hippynn_ntk, graph, atoms, monkeypatch):
    engine, estimator, evaluator, score_calls = packed_engine(hippynn_ntk, graph, atoms, monkeypatch)
    assert not engine.step([0, 1], 2)
    engine.finish(0)
    engine.scale_cell(1, 1.05)
    assert not engine.step([1], 1)
    observed = engine.observe(1)["prediction"]["atomic_uncertainty"][0]["ntk_force"]
    remaining = engine.atoms(1)
    assert len(score_calls) == 1
    np.testing.assert_array_equal(score_calls[0], remaining.numbers)
    expected = estimator.predict_energy_forces(remaining)["force_uncertainty_score"]
    np.testing.assert_allclose(observed, expected, rtol=3e-5, atol=1e-6)
    assert check_evaluator(evaluator, [remaining])[0]["ntk_force_max"] == pytest.approx(float(expected.max()))
    engine.finish(1)


@pytest.mark.real_model
def test_hippynn_ntk_scoring_restores_the_kernel_selection(hippynn_ntk, graph, atoms):
    """Scoring leaves HIPPYNN's kernel selection and kernel settings as it found them, so packed MD keeps its own
    kernels."""
    from hippynn import custom_kernels, settings
    from alframework.ml_interfaces.hippynn.compat import KERNEL_GLOBALS, PLAIN_PYTORCH_SETTINGS

    estimator = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=8)
    previous = custom_kernels.CUSTOM_KERNELS_ACTIVE
    custom_kernels.set_custom_kernels("pytorch")
    try:
        selected = {name: getattr(custom_kernels, name) for name in KERNEL_GLOBALS if hasattr(custom_kernels, name)}
        family_settings = {name: getattr(settings, name) for name in PLAIN_PYTORCH_SETTINGS if hasattr(settings, name)}
        assert {"CUSTOM_KERNELS_ACTIVE", "envsum", "sensesum", "featsum"} <= selected.keys()
        estimator.predict(atoms, hessian_probes=1)
        assert all(getattr(custom_kernels, name) is kernel for name, kernel in selected.items())
        assert {name: getattr(settings, name) for name in family_settings} == family_settings
    finally:
        custom_kernels.set_custom_kernels(previous)


ENERGY_OPTIONS = dict(sketch_dim=16, seed=13, ridge=0.2)


@pytest.mark.real_model
@pytest.mark.parametrize("device", DEVICES)
def test_hippynn_energy_ntk_basis_round_trips(hippynn_ntk, graph, atoms, device, tmp_path):
    stretched = water(1.13)
    cpu = hippynn_ntk.EnergyNTK(graph, [atoms, stretched], **ENERGY_OPTIONS)
    with torch.inference_mode():
        fitted = hippynn_ntk.EnergyNTK(graph, [atoms, stretched], **ENERGY_OPTIONS, device=device)
        original = fitted.candidate_rows(stretched.numbers, stretched.positions, stretched.pbc)
    path = tmp_path / "energy_ntk.npz"
    fitted.save_basis(path)
    restored = hippynn_ntk.EnergyNTK.from_basis(graph, path, device=device)
    observed = restored.candidate_rows(stretched.numbers, stretched.positions, stretched.pbc)
    reference = cpu.candidate_rows(stretched.numbers, stretched.positions, stretched.pbc)
    assert restored.basis_id == observed["basis_id"] == fitted.basis_id
    assert set(observed) == {"basis_id", "ridge", "n_atoms", "energy"}
    np.testing.assert_allclose(observed["energy"]["rows"], original["energy"]["rows"], rtol=3e-5, atol=1e-6)
    assert initial_score({"ntk_rows": observed}) == pytest.approx(
        initial_score({"ntk_rows": reference}), rel=3e-3, abs=5e-5)


@pytest.mark.real_model
def test_hippynn_energy_ntk_never_differentiates_coordinates(hippynn_ntk, graph, atoms, monkeypatch):
    requests = []
    compute = estimator_module.compute_rows

    def record(adapter, structure, request, *args, **kwargs):
        requests.append(request)
        return compute(adapter, structure, request, *args, **kwargs)

    monkeypatch.setattr(estimator_module, "compute_rows", record)
    stretched = water(1.13)
    with torch.inference_mode():
        fitted = hippynn_ntk.EnergyNTK(graph, [atoms, stretched], **ENERGY_OPTIONS)
        fitted.candidate_rows(stretched.numbers, stretched.positions, stretched.pbc)
    assert requests and not any(request.needs_derivatives for request in requests)


@pytest.mark.real_model
def test_hippynn_ntk_basis_refuses_a_different_cutoff_with_identical_weights(hippynn_ntk, tmp_path):
    graph = molecular_graph("Hipnn")
    changed = molecular_graph("Hipnn", cutoff=2.7)
    torch.testing.assert_close(graph.state_dict(), changed.state_dict(), rtol=0, atol=0)
    path = tmp_path / "energy_ntk.npz"
    hippynn_ntk.EnergyNTK(graph, [water()], **ENERGY_OPTIONS).save_basis(path)
    with pytest.raises(ValueError, match="model snapshot"):
        hippynn_ntk.EnergyNTK.from_basis(changed, path)


@pytest.mark.real_model
def test_hippynn_energy_ntk_basis_refuses_a_changed_model(hippynn_ntk, graph, atoms, tmp_path):
    hippynn_ntk.EnergyNTK(graph, [atoms, water(1.13)], **ENERGY_OPTIONS).save_basis(tmp_path / "energy_ntk.npz")
    changed = copy.deepcopy(graph)
    with torch.no_grad():
        next(p for p in changed.parameters() if p.requires_grad).add_(1.0)
    with pytest.raises(ValueError, match="model snapshot"):
        hippynn_ntk.EnergyNTK.from_basis(changed, tmp_path / "energy_ntk.npz")


@pytest.mark.real_model
@pytest.mark.slow
def test_hippynn_ntk_force_basis_with_hessian_rows_round_trips(hippynn_ntk, graph, atoms, tmp_path):
    frame = atoms.copy()
    frame.info["hessian"] = np.zeros((9, 9))
    fitted = hippynn_ntk.EnergyForceNTK(graph, [frame], energy_scale=0.2, force_scale=0.8, hessian_scale=0.5,
                                        sketch_dim=16)
    path = tmp_path / "ntk.npz"
    fitted.save_basis(path)
    restored = estimator_module.NTKEstimator.from_basis(fitted.adapter, path)
    assert restored.basis_id == fitted.basis_id and restored.posterior.counts == fitted.posterior.counts
    for key, value in fitted.predict(atoms, hessian_probes=2).items():
        torch.testing.assert_close(restored.predict(atoms, hessian_probes=2)[key], value)


@pytest.mark.real_model
def test_hippynn_ntk_packed_energy_selection_reports_force_diagnostics(hippynn_ntk, graph, atoms):
    energy = hippynn_ntk.EnergyNTK(graph, [atoms], sketch_dim=16)
    forces = hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=16)
    evaluator = NTKPackedEvaluator(energy, force_diagnostics=forces)
    with torch.inference_mode():
        observation = evaluator.observe_uncertainty(
            torch.tensor(atoms.numbers), torch.tensor(atoms.positions), None, torch.tensor(atoms.pbc))
    reference = forces.predict_energy_forces(atoms)
    assert observation["ntk_rows"]["basis_id"] == energy.basis_id
    assert observation["uncertainty"]["ntk_energy"] ** 2 == pytest.approx(initial_score(observation))
    assert observation["uncertainty"]["ntk_force_max"] == pytest.approx(float(reference["max_force_uncertainty_score"]))
    np.testing.assert_allclose(observation["atomic_uncertainty"]["ntk_force"], reference["force_uncertainty_score"])


def _assert_same_observation(observed, reference):
    assert observed.keys() == reference.keys()
    for field, values in reference.items():
        assert observed[field].keys() == values.keys()
        for name, value in values.items():
            np.testing.assert_allclose(observed[field][name], value, rtol=1e-10, atol=1e-14)


def _packed_inputs(frames):
    numbers, positions, cells, counts = _packed(frames)
    return numbers, positions, cells, torch.as_tensor(frames[0].pbc), counts


@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.science
@pytest.mark.parametrize("mode,engine", [("projected", "reverse"), ("projected", "forward"),
                                        ("selected", "auto"), ("exact", "auto")])
def test_batched_ntk_acquisition_reproduces_single_frame_scores_and_pick_rows(hippynn_ntk, mode, engine):
    basis = hippynn_ntk.EnergyForceNTK(molecular_graph("Hipnn"), [water()], energy_scale=0.2, force_scale=0.8,
                                       sketch_dim=8, engine=engine)
    inputs = _packed_inputs([water(1.02), water(1.13)[:2], water(0.94)])
    options = dict(force_score=mode, force_probes=2, pick_force_probes=3, energy_score=True)
    selections = [(2, 0), (1,), (0, 1, 2)] if mode == "selected" else None
    serial = estimator_module.GroundStateNTKPackedEvaluator(basis, **options)
    batched = estimator_module.GroundStateNTKPackedEvaluator(basis, ntk_batch_size=2, **options)
    serial.enable_ntk_rows()
    batched.enable_ntk_rows()
    with torch.inference_mode():
        physical = serial.evaluate(*inputs)
        expected = serial.observe_uncertainty_batch(*inputs, *physical, force_atom_indices=selections)
        # Count structures seen by the energy graph, excluding the physical evaluation above.
        sizes = []
        with basis.adapter._functional.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0]))):
            observed = batched.observe_uncertainty_batch(*inputs, *physical, force_atom_indices=selections)
    assert set(sizes) == {1, 2} and sizes[0] == 2 and sizes[-1] == 1
    assert len(expected) == len(observed) == 3
    for reference, actual in zip(expected, observed, strict=True):
        left, right = reference.pop("ntk_rows"), actual.pop("ntk_rows")
        _assert_same_observation(actual, reference)
        assert left["basis_id"] == right["basis_id"] == basis.basis_id
        assert left["n_atoms"] == right["n_atoms"]
        for key in ("energy", "forces"):
            assert left[key]["scale"] == right[key]["scale"]
            np.testing.assert_allclose(left[key]["rows"], right[key]["rows"], atol=1e-12, rtol=1e-9)


@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.science
def test_batched_ntk_scores_follow_the_remaining_periodic_systems(hippynn_ntk):
    basis = hippynn_ntk.EnergyNTK(periodic_graph(), [silicon()], sketch_dim=8)
    options = dict(energy_score=True, force_probes=2)
    serial = estimator_module.GroundStateNTKPackedEvaluator(basis, **options)
    evaluator = estimator_module.GroundStateNTKPackedEvaluator(basis, ntk_batch_size=2, **options)
    frames = [silicon(4), silicon(3, cubic=False), silicon(7)]
    inputs = _packed_inputs(frames)
    expected = serial.observe_uncertainty_batch(*inputs, *serial.evaluate(*inputs))
    assert len(expected) == len(frames)
    signals = check_evaluator(evaluator, frames)
    assert len(signals) == len(frames)
    for signal, reference in zip(signals, expected, strict=True):
        assert signal["ntk_force_rms"] == pytest.approx(reference["uncertainty"]["ntk_force_rms"])
    # The first batch has different sizes and cells. Drop the middle system and reverse the survivors.
    for order in ((0, 1, 2), (2, 0)):
        inputs = _packed_inputs([frames[i] for i in order])
        observed = evaluator.observe_uncertainty_batch(*inputs, *evaluator.evaluate(*inputs))
        assert len(observed) == len(order)
        for i, result in zip(order, observed, strict=True):
            _assert_same_observation(result, expected[i])
            scores = result["uncertainty"]
            assert scores["ntk_energy_per_atom"] == pytest.approx(scores["ntk_energy"] / len(frames[i]))


@pytest.mark.real_model
@pytest.mark.hippynn_only
def test_batched_ntk_scoring_rejects_invalid_atoms_and_cells(hippynn_ntk):
    basis = hippynn_ntk.EnergyNTK(periodic_graph(), [silicon()], sketch_dim=8)
    evaluator = estimator_module.GroundStateNTKPackedEvaluator(basis, ntk_batch_size=2)
    inputs = _packed_inputs([silicon(4), silicon(3, cubic=False)])
    physical = evaluator.evaluate(*inputs)
    # Carbon falls inside the silicon encoder's numeric range but maps to padding.
    for field, bad in ((0, 0), (0, 6), (0, 15), (1, float("nan")), (2, float("inf"))):
        invalid = list(inputs)
        invalid[field] = inputs[field].clone()
        invalid[field][-1] = bad
        message = rf"atomic numbers.*\[{bad}\]" if field == 0 else "finite positions and cells"
        with pytest.raises(ValueError, match=message):
            evaluator.observe_uncertainty_batch(*invalid, *physical)
    with pytest.raises(ValueError, match="fully periodic"):
        evaluator.observe_uncertainty_batch(*inputs[:3], [True, False, True], inputs[-1], *physical)


@pytest.mark.real_model
@pytest.mark.parametrize("force_score", ["projected", "exact", "selected"])
def test_ground_state_ntk_pick_rows_come_from_the_force_scores_derivative_pass(hippynn_ntk, graph, atoms,
                                                                               force_score, monkeypatch):
    from alframework.ml_interfaces.ntk.estimator import GroundStateNTKPackedEvaluator

    basis = hippynn_ntk.EnergyForceNTK(graph, [atoms, water(1.13)], energy_scale=0.2, force_scale=0.8, sketch_dim=16)
    options = {"force_atom_indices": (0, 2)} if force_score == "selected" else {}
    inputs = (torch.tensor(atoms.numbers), torch.tensor(atoms.positions), None, torch.tensor(atoms.pbc))
    plain = GroundStateNTKPackedEvaluator(basis, force_score=force_score, energy_score=True)
    picking = GroundStateNTKPackedEvaluator(basis, force_score=force_score, energy_score=True, pick_force_probes=5)
    picking.enable_ntk_rows()
    calls, compute = [], estimator_module.compute_rows
    monkeypatch.setattr(estimator_module, "compute_rows", lambda *a, **k: calls.append(a[2]) or compute(*a, **k))
    with torch.inference_mode():
        reference = plain.observe_uncertainty(*inputs, **options)
        calls.clear()
        observed = picking.observe_uncertainty(*inputs, **options)
    assert len(calls) == 1 and "ntk_rows" not in reference
    payload = observed.pop("ntk_rows")
    _assert_same_observation(observed, reference)
    expected = basis.candidate_rows(atoms.numbers, atoms.positions, atoms.pbc, force_probes=5)
    assert payload["basis_id"] == basis.basis_id and payload["n_atoms"] == len(atoms)
    assert payload["energy"]["scale"] == 0.2 and payload["forces"]["scale"] == pytest.approx(0.8 * np.sqrt(5))
    for kind in ("energy", "forces"):
        np.testing.assert_allclose(payload[kind]["rows"], expected[kind]["rows"], rtol=1e-10, atol=1e-14)


def _pool(basis, frames, **options):
    return [{"trajectory_id": "replay", "step": index,
             "ntk_rows": basis.candidate_rows(frame.numbers, frame.positions, frame.pbc, **options)}
            for index, frame in enumerate(frames)]


@pytest.mark.real_model
def test_an_adaptive_energy_pick_adds_what_refitting_with_its_frame_adds(hippynn_ntk, graph, atoms):
    """With a fixed ridge, the second pick's score equals its score in a basis refit with the first frame."""
    adapter = hippynn_ntk.HippynnNTKAdapter(graph)
    options = dict(energy_scale=0.3, ridge=0.2, sketch_dim=16, seed=3)
    basis = NTKEstimator(adapter, [atoms], **options)
    frames = [water(1.13), water(0.9), water(1.3)]
    first, second = select_ntk_candidates(_pool(basis, frames), 2)
    refit = NTKEstimator(adapter, [atoms, frames[first["step"]]], **options)
    other = frames[second["step"]]
    expected = initial_score({"ntk_rows": refit.candidate_rows(other.numbers, other.positions, other.pbc)})
    assert second["adaptive_ntk"]["selection_score"] == pytest.approx(expected, rel=1e-8)


@pytest.mark.real_model
def test_force_pick_rows_estimate_what_refitting_with_the_frame_adds(hippynn_ntk, graph, atoms):
    """Many force projections, each scaled by force_scale·√k, recover the exact force rows' information."""
    adapter = hippynn_ntk.HippynnNTKAdapter(graph)
    options = dict(energy_scale=0.3, force_scale=0.5, ridge=0.2, sketch_dim=16, seed=3)
    basis = NTKEstimator(adapter, [atoms], **options)
    picked, other = water(1.13), water(0.9)
    with torch.inference_mode():
        rows = basis.candidate_rows(picked.numbers, picked.positions, picked.pbc, force_probes=4000)
        query = basis.candidate_rows(other.numbers, other.positions, other.pbc, force_probes=1)
    scaled = np.concatenate([rows[kind]["rows"] / rows[kind]["scale"] for kind in ("energy", "forces")])
    energy = query["energy"]["rows"][0]
    estimated = basis.ridge * energy @ np.linalg.solve(np.eye(len(energy)) + scaled.T @ scaled, energy)
    refit = NTKEstimator(adapter, [atoms, picked], **options)
    expected = initial_score({"ntk_rows": refit.candidate_rows(other.numbers, other.positions, other.pbc,
                                                               force_probes=1)})
    before = initial_score({"ntk_rows": query})
    assert abs(estimated - expected) < 0.05 * (before - expected)


@pytest.mark.real_model
def test_energy_only_selection_does_not_depend_on_the_energy_scale(hippynn_ntk, graph, atoms):
    """The ridge is relative to the training rows, and picks are scaled like them, so the scale cancels."""
    adapter = hippynn_ntk.HippynnNTKAdapter(graph)
    frames = [water(stretch) for stretch in (0.85, 0.95, 1.1, 1.2, 1.35)]
    picks = []
    for scale in (1.0, 0.05):
        basis = NTKEstimator(adapter, [atoms, water(1.05)], energy_scale=scale, sketch_dim=16, seed=3)
        picks.append(select_ntk_candidates(_pool(basis, frames), 4))
    assert [row["step"] for row in picks[0]] == [row["step"] for row in picks[1]]
    np.testing.assert_allclose([row["adaptive_ntk"]["selection_score"] for row in picks[0]],
                               [row["adaptive_ntk"]["selection_score"] for row in picks[1]], rtol=1e-6)


@pytest.mark.real_model
@pytest.mark.parametrize("score", ["energy", "information_gain"])
def test_adaptive_cohort_with_a_force_basis_matches_offline_selection(hippynn_ntk, score):
    """Two TorchSim workers with a force-fitted basis retain energy and force pick rows; the coordinator selects
    from them exactly as offline selection does on the same candidates."""
    require_engine("torchsim")
    from alframework.ml_interfaces.ntk.estimator import GroundStateNTKPackedEvaluator
    from alframework.samplers.batched_mlmd import mlmd_trajectories_task, sample_trajectories
    from alframework.tools.molecules import MoleculesObject
    from alframework.tools.sampler_coordinator import SamplerCoordinator

    basis = hippynn_ntk.EnergyForceNTK(molecular_graph("Hipnn"), [water(), water(1.1)], energy_scale=0.05,
                                       force_scale=0.1, sketch_dim=32)
    config = {
        "driver": {"engine": "torchsim"}, "dt": 0.25, "maxt": 0.003, "Ncheck": 2, "distcut": 0.3,
        "random_seed": 7, "metadata_files": "none",
        "srt_temp": [300.0, 300.0], "end_temp": [300.0, 300.0], "amp_temp": [0.0, 0.0],
        "per_temp": [1.0, 1.0], "amp_dens": None, "per_dens": None, "end_dens": None,
        "acquisition": {
            "terms": {"check": {"uncertainty": "ntk_force_rms", "cutoff": 1e-12}},
            "eligibility": ["check"], "strategy": "largest", "trajectory_policy": "continue",
            "selection": {"mode": "cohort_top_k", "selector": "adaptive_ntk", "ntk_score": score,
                          "cohort_size": 2, "k": 3, "max_candidates_per_trajectory": 3},
        },
    }
    molecules = [MoleculesObject(water(stretch), f"mol-0000-{index:010d}")
                 for index, stretch in enumerate((0.98, 1.04))]
    coordinator = SamplerCoordinator(mlmd_trajectories_task, "batched", config)
    for item in molecules:
        coordinator.pool.admit(item, 0)
    results = [sample_trajectories([item], GroundStateNTKPackedEvaluator(basis, pick_force_probes=4), config,
                                   device="cpu")[0] for item in molecules]
    pool = []
    for result in results:
        metadata = result.get_metadata()
        assert metadata["trajectory_outcome"] == "eligible", metadata.get("sampling_error", metadata)
        pool.extend(metadata["acquisition_candidates"])
    assert pool and all(candidate["ntk_rows"]["forces"]["rows"].shape == (4, 32) for candidate in pool)
    chosen = coordinator.harvest(results)
    expected = select_ntk_candidates(pool, 3, score=score)
    assert [frame.get_metadata()["frame_id"] for frame in chosen] == [row["frame_id"] for row in expected]
    record = chosen[0].get_metadata()["adaptive_ntk"]
    assert record["pick_rows"] == {"energy": 1, "forces": 4} and record["score"] == score


@pytest.mark.real_model
def test_hippynn_ntk_engines_agree_through_lora(hippynn_ntk, graph):
    from alframework.ml_interfaces.hippynn.lora import apply_lora

    apply_lora(graph, rank=2)
    with torch.no_grad():
        for name, parameter in graph.named_parameters():
            if name.endswith("_lora_B"):
                parameter.normal_(0.0, 0.1)
    estimator = hippynn_ntk.EnergyForceNTK(graph, [water()], energy_scale=0.05, force_scale=0.1, sketch_dim=6)
    assert all(not n.endswith("_lora_base") for n in estimator.adapter.live_parameters())
    structure = estimator.structure_from_atoms(water())
    request = RowRequest(forces=True)
    _, forward = compute_rows(estimator.adapter, structure, request, estimator.sketch, engine="forward")
    _, reverse = compute_rows(estimator.adapter, structure, request, estimator.sketch, engine="reverse")
    for key in forward:
        torch.testing.assert_close(forward[key], reverse[key], rtol=1e-9, atol=1e-11)


# --- MACE -------------------------------------------------------------------------------------------
# A small random ScaleShiftMACE, molecular and periodic.

MACE_SPECIES = [1, 6, 8, 14]


@pytest.fixture(scope="module")
def mace_model():
    pytest.importorskip("mace")
    from tests.helpers.mace import tiny_mace

    return tiny_mace(MACE_SPECIES)


def mace_case(model, periodic):
    from alframework.ml_interfaces.ntk.mace import MACENTKAdapter

    atoms, training = (silicon(1, cubic=False), [silicon(2, cubic=False)]) if periodic else (water(), [water()])
    adapter = MACENTKAdapter(model, dtype=torch.float64)
    estimator = NTKEstimator(adapter, training, energy_scale=0.1, force_scale=0.5, sketch_dim=8, seed=2)
    return atoms, adapter, estimator


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.parametrize("periodic", [False, True])
def test_mace_ntk_rows_match_parameter_finite_differences(mace_model, periodic):
    atoms, adapter, estimator = mace_case(mace_model, periodic)
    structure = estimator.structure_from_atoms(atoms)
    probes = gaussian_probes(1, len(atoms), seed=3, device="cpu", dtype=torch.float64)
    _, rows = compute_rows(adapter, structure, RowRequest(forces=True, hvp_probes=probes), estimator.sketch)

    def predict(step):
        shifted = parameter_step(adapter, estimator.sketch, step)
        x = structure.positions.clone().requires_grad_(True)
        energy = shifted.energies(structure, x)[0]
        gradient, = torch.autograd.grad(energy, x, create_graph=True)
        hvp, = torch.autograd.grad((gradient * probes[0]).sum(), x)
        return energy.detach(), -gradient.detach(), hvp

    plus, minus = predict(1e-5), predict(-1e-5)
    for key, (a, b) in zip(("energy", "forces", "hvp"), zip(plus, minus), strict=True):
        row = rows[key][0, 0, ..., 0] if key == "hvp" else rows[key][0, ..., 0]
        torch.testing.assert_close(row, (a - b) / 2e-5, atol=1e-6, rtol=1e-4)


@pytest.mark.real_model
@pytest.mark.parametrize("periodic", [False, True])
def test_mace_ntk_packed_evaluator_predicts_like_the_rows(mace_model, periodic):
    atoms, adapter, estimator = mace_case(mace_model, periodic)
    values, _ = compute_rows(adapter, estimator.structure_from_atoms(atoms), RowRequest(forces=True), estimator.sketch)
    energies, forces = NTKPackedEvaluator(estimator).evaluate(
        torch.tensor(atoms.numbers), torch.tensor(atoms.positions), torch.tensor(np.asarray(atoms.cell))[None],
        torch.tensor(atoms.pbc), [len(atoms)])
    torch.testing.assert_close(energies[0], values["energy"])
    torch.testing.assert_close(forces[0], values["forces"][0])


@pytest.mark.real_model
def test_mace_ntk_checkpoint_basis_round_trips(mace_model, tmp_path):
    from alframework.ml_interfaces.ntk.mace import MACENTKAdapter

    checkpoint = tmp_path / "mace.model"
    torch.save(mace_model, checkpoint)
    estimator = NTKEstimator(MACENTKAdapter.from_checkpoint(checkpoint, dtype=torch.float64), [water()],
                             energy_scale=0.1, sketch_dim=8)
    estimator.save_basis(tmp_path / "basis.npz")
    restored = NTKEstimator.from_basis(MACENTKAdapter(mace_model, dtype=torch.float64), tmp_path / "basis.npz")
    query = water(1.1)
    torch.testing.assert_close(restored.predict(query, forces=False)["energy_uncertainty_score"],
                               estimator.predict(query, forces=False)["energy_uncertainty_score"])


@pytest.mark.real_model
def test_mace_ntk_refuses_species_the_model_lacks(mace_model):
    from alframework.ml_interfaces.ntk.mace import MACENTKAdapter

    estimator = NTKEstimator(MACENTKAdapter(mace_model, dtype=torch.float64), [water()], energy_scale=0.1,
                             sketch_dim=8)
    with pytest.raises(ValueError, match="no species"):
        estimator.predict(Atoms("Na", positions=[[0, 0, 0]]))


# A copy laid out as the MACE fine-tuner writes one with fine_tune.ntk, scored against MACE's calculator.

def mace_copy(directory, model, frames, *, parameters="readouts", freeze=None, rows=None):
    from ase.io import write

    from alframework.ml_interfaces.fine_tuning.mace import NTK_DEFAULTS

    directory.mkdir(parents=True)
    torch.save(model, directory / "mace.model")
    write(str(directory / "ntk_train.xyz"), frames, format="extxyz")
    ntk = {**NTK_DEFAULTS, "sketch_dim": 8, "parameters": parameters}
    if rows is not None:
        ntk.update(rows=rows, force_scale=NTK_DEFAULTS["force_scale"] if "forces" in rows else None)
    split = {"version": 1, "seed": 0, "ntk": ntk,
             "freeze": freeze, "lora": False, "replay": False,
             "train": {"file": "ntk_train.xyz",
                       "sha256": hashlib.sha256((directory / "ntk_train.xyz").read_bytes()).hexdigest(),
                       "frames": [{"row": index} for index in range(len(frames))]}}
    (directory / "training_split.json").write_text(json.dumps(split))
    return directory


@pytest.mark.real_model
@pytest.mark.parametrize("periodic", [False, True])
def test_mace_ntk_copy_predicts_like_maces_calculator(mace_model, tmp_path, periodic):
    from mace.calculators import MACECalculator

    from alframework.ml_interfaces.ntk.mace import load_mace_ntk, prepare_mace_ntk

    frames = [silicon(seed, cubic=False) for seed in (2, 3)] if periodic else [water(0.95), water(1.05)]
    prepare_mace_ntk(mace_copy(tmp_path / "model-00", mace_model, frames))
    evaluator = load_mace_ntk(tmp_path, device="cpu", force_score="exact")
    atoms = silicon(4, cubic=False) if periodic else water(1.1)
    inputs = (torch.tensor(atoms.numbers), torch.tensor(atoms.positions), torch.tensor(np.asarray(atoms.cell))[None],
              torch.tensor(atoms.pbc), [len(atoms)])
    energies, forces = evaluator.evaluate(*inputs)
    atoms.calc = MACECalculator(model_paths=str(tmp_path / "model-00" / "mace.model"), device="cpu",
                                default_dtype="float64")
    # MACE's calculator builds its own neighbor list, so periodic results agree to rounding, not bitwise.
    assert float(energies[0, 0]) == pytest.approx(atoms.get_potential_energy(), abs=1e-6)
    np.testing.assert_allclose(forces[0].numpy(), atoms.get_forces(), atol=1e-6)
    observed = evaluator.observe_uncertainty(*inputs[:4])
    assert np.isfinite(observed["uncertainty"]["ntk_force_max"]) and observed["uncertainty"]["ntk_force_max"] > 0


@pytest.mark.real_model
@pytest.mark.parametrize("rows", [["energy"], ["energy", "forces"]])
def test_mace_ntk_loader_reports_pick_rows_of_its_basis_kinds(mace_model, tmp_path, rows):
    from alframework.ml_interfaces.ntk.mace import load_mace_ntk, prepare_mace_ntk

    fitted = prepare_mace_ntk(mace_copy(tmp_path / "model-00", mace_model, [water(0.95), water(1.05)], rows=rows))
    assert fitted.energy_only == (rows == ["energy"])
    evaluator = load_mace_ntk(tmp_path, device="cpu", pick_force_probes=3)
    assert evaluator.ntk_pick_kinds == tuple(rows)
    atoms = water(1.1)
    inputs = (torch.tensor(atoms.numbers), torch.tensor(atoms.positions), None, torch.tensor(atoms.pbc))
    assert "ntk_rows" not in evaluator.observe_uncertainty(*inputs)
    evaluator.enable_ntk_rows()
    observed = evaluator.observe_uncertainty(*inputs)
    payload = observed["ntk_rows"]
    assert payload["basis_id"] == fitted.basis_id
    assert set(payload) - {"basis_id", "ridge", "n_atoms"} == set(rows)
    assert np.isfinite(observed["uncertainty"]["ntk_force_rms"])
    if "forces" in rows:
        assert payload["forces"]["rows"].shape == (3, 8)


@pytest.mark.real_model
def test_mace_ntk_covers_the_readouts_or_what_freeze_left_trainable(mace_model, tmp_path):
    from alframework.ml_interfaces.ntk.mace import load_mace_ntk_estimator, prepare_mace_ntk

    readouts = prepare_mace_ntk(mace_copy(tmp_path / "readouts", mace_model, [water()]))
    assert set(readouts.adapter.live_parameters()) == {name for name, _ in mace_model.named_parameters()
                                                       if name.startswith("readouts.")}
    frozen = copy.deepcopy(mace_model)
    for name, parameter in frozen.named_parameters():
        parameter.requires_grad_(name.startswith("interactions.1."))
    trainable = prepare_mace_ntk(mace_copy(tmp_path / "trainable", frozen, [water()], parameters="trainable",
                                           freeze=4))
    assert set(trainable.adapter.live_parameters()) == {name for name, _ in frozen.named_parameters()
                                                        if name.startswith("interactions.1.")}
    assert load_mace_ntk_estimator(tmp_path / "trainable").basis_id == trainable.basis_id


@pytest.mark.real_model
def test_mace_ntk_refuses_trainable_when_the_copy_lost_its_frozen_layers(mace_model, tmp_path):
    from alframework.ml_interfaces.ntk.mace import prepare_mace_ntk

    member = mace_copy(tmp_path / "model-00", mace_model, [water()], parameters="trainable", freeze=4)
    with pytest.raises(ValueError, match="doesn't record which layers"):
        prepare_mace_ntk(member)


@pytest.mark.real_model
def test_mace_ntk_refuses_a_basis_for_a_changed_copy(mace_model, tmp_path):
    from alframework.ml_interfaces.ntk.mace import load_mace_ntk_estimator, prepare_mace_ntk

    member = mace_copy(tmp_path / "model-00", mace_model, [water()])
    prepare_mace_ntk(member)
    changed = copy.deepcopy(mace_model)
    with torch.no_grad():
        next(changed.parameters()).add_(0.01)
    torch.save(changed, member / "mace.model")
    with pytest.raises(ValueError, match="does not match"):
        load_mace_ntk_estimator(member)


@pytest.mark.real_model
def test_mace_ntk_of_a_model_that_reads_charge_and_spin_covers_neutral_singlets_only(tmp_path):
    pytest.importorskip("mace")
    from types import SimpleNamespace

    from alframework.ml_interfaces.ntk.mace import load_mace_ntk, prepare_mace_ntk
    from alframework.samplers.batched_mlmd import check_evaluator_state
    from tests.helpers.mace import CHARGE_AND_SPIN, tiny_mace

    aware = tiny_mace(MACE_SPECIES, embedding_specs=CHARGE_AND_SPIN)
    neutral, cation = water(0.95), water(1.05)
    cation.info.update(total_charge=1, total_spin=2)
    with pytest.raises(ValueError, match=r"only neutral singlets .* \[\(0, 1\), \(1, 2\)\]"):
        prepare_mace_ntk(mace_copy(tmp_path / "ions", aware, [neutral, cation]))
    prepare_mace_ntk(mace_copy(tmp_path / "neutral" / "model-00", aware, [neutral]))
    evaluator = load_mace_ntk(tmp_path / "neutral", device="cpu")
    ion = SimpleNamespace(get_moleculeid=lambda: "ion", get_metadata=lambda: {"charge": 1, "mult": 2})
    with pytest.raises(ValueError, match="evaluator applies charge 0 and spin multiplicity 1"):
        check_evaluator_state(ion, evaluator)


def test_mace_ntk_picks_the_head_fine_tuned_beside_the_replay_head():
    from types import SimpleNamespace

    from alframework.ml_interfaces.ntk.mace import fine_tuned_head

    assert fine_tuned_head(SimpleNamespace(heads=["pt_head", "Default"])) == "Default"
    assert fine_tuned_head(SimpleNamespace(heads=["Default"])) == "Default"
    assert fine_tuned_head(SimpleNamespace(heads=None)) is None
    assert fine_tuned_head(SimpleNamespace(heads=["pt_head", "Default"]), "pt_head") == "pt_head"
    with pytest.raises(ValueError, match="Choose the fine-tuned MACE head"):
        fine_tuned_head(SimpleNamespace(heads=["pt_head", "water", "salt"]))
    with pytest.raises(ValueError, match="is not one of"):
        fine_tuned_head(SimpleNamespace(heads=["Default"]), "salt")


# --- UMA --------------------------------------------------------------------------------------------
# Provenance refusals, without UMA weights: they run before FairChem is needed.

def uma_member(directory, task='omol'):
    manifest = {'version': 1, 'task': task, 'ntk': {}, 'lora': True, 'train': {'frames': [{'id': 'frame-1'}]}}
    if task == 'omol':
        manifest.update(charge=0, spin=1)
    (directory / 'training_split.json').write_text(json.dumps(manifest))
    (directory / 'uma.pt').write_bytes(b'model')
    (directory / 'uma_lora.pt').write_bytes(b'factors')
    return directory


def test_uma_ntk_refuses_a_different_charge_or_spin(tmp_path):
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk_estimator

    with pytest.raises(ValueError, match='charge and spin'):
        load_uma_ntk_estimator(uma_member(tmp_path), charge=1)


def test_uma_ntk_refuses_a_basis_for_changed_lora_factors(tmp_path):
    from alframework.ml_interfaces.ntk.uma import _member_artifacts, load_uma_ntk_estimator

    member = uma_member(tmp_path)
    # The provenance prepare_uma_ntk records, which needs UMA weights to produce for real.
    _, _, provenance = _member_artifacts(member)
    np.savez(member / 'ntk_basis.npz', metadata=json.dumps({'fit_provenance': provenance,
                                                          'training_structure_count': 1}))
    (member / 'uma_lora.pt').write_bytes(b'other factors')
    with pytest.raises(ValueError, match='does not match'):
        load_uma_ntk_estimator(member)


def test_uma_ntk_refuses_charge_or_spin_for_tasks_that_ignore_them(tmp_path):
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk_estimator

    with pytest.raises(ValueError, match="doesn't use charge or spin"):
        load_uma_ntk_estimator(uma_member(tmp_path, task='oc25'), spin=1)


# A tiny random UMA, fine-tuned head-only for one task, scored against FairChem's own model.

def copper_slab(seed=0):
    from ase.build import add_adsorbate, fcc111

    atoms = fcc111('Cu', size=(2, 2, 2), vacuum=5.0)
    add_adsorbate(atoms, 'O', 1.8, 'fcc')
    atoms.rattle(0.05, seed=seed)
    return atoms


UMA_STRUCTURES = {'omol': water, 'oc25': copper_slab, 'omat': lambda seed=0: silicon(seed + 1, cubic=False)}


@pytest.fixture(scope='module')
def uma_models(tmp_path_factory):
    """One fitted member per task, in a model directory that ``load_uma_ntk`` reads."""
    pytest.importorskip('fairchem.core')
    from alframework.ml_interfaces.ntk.uma import prepare_uma_ntk
    from tests.helpers.uma import tiny_uma_member

    roots = {}
    for task, build in UMA_STRUCTURES.items():
        root = tmp_path_factory.mktemp(f'uma-{task}')
        frames = [water(stretch) for stretch in (0.95, 1.0, 1.05)] if task == 'omol' else [build(i) for i in range(3)]
        prepare_uma_ntk(tiny_uma_member(root / 'model-00', task, frames), device='cpu')
        roots[task] = root
    return roots


def uma_inputs(atoms):
    return (torch.tensor(atoms.numbers), torch.tensor(atoms.positions, dtype=torch.float32),
            torch.tensor(np.asarray(atoms.cell), dtype=torch.float32)[None], torch.tensor(atoms.pbc), [len(atoms)])


@pytest.mark.real_model
@pytest.mark.parametrize('task', list(UMA_STRUCTURES))
def test_uma_ntk_predicts_like_fairchem(uma_models, task):
    from fairchem.core.calculate.torchsim_interface import FairChemModel

    from alframework.ml_interfaces.ntk.uma import load_uma_ntk
    from alframework.ml_interfaces.torchsim_ensemble import packed_state

    inputs = uma_inputs(UMA_STRUCTURES[task](7))
    energies, forces = load_uma_ntk(uma_models[task], device='cpu').evaluate(*inputs)
    extras = dict(charge=0, spin=1) if task == 'omol' else {}
    reference = FairChemModel(str(uma_models[task] / 'model-00' / 'uma.pt'), task_name=task,
                              device=torch.device('cpu'))(packed_state(*inputs, device='cpu', dtype=torch.float32,
                                                                       **extras))
    torch.testing.assert_close(energies[0].double(), reference['energy'].double(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(forces[0].double(), reference['forces'].double(), atol=1e-5, rtol=1e-4)


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.parametrize('task', ['omol', 'oc25'])
def test_uma_ntk_rows_match_parameter_finite_differences(uma_models, task):
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk_estimator

    estimator = load_uma_ntk_estimator(uma_models[task] / 'model-00')
    adapter, structure = estimator.adapter, estimator.structure_from_atoms(UMA_STRUCTURES[task](7))
    _, rows = compute_rows(adapter, structure, RowRequest(forces=True), estimator.sketch)

    def predict(step):
        moved = parameter_step(adapter, estimator.sketch, step)
        moved.prepare(structure)
        x = structure.positions.clone().requires_grad_(True)
        energy = moved.energies(structure, x)[0]
        gradient, = torch.autograd.grad(energy, x)
        return energy.detach(), -gradient

    # The adapter runs in float32, so the step is large and the tolerance loose.
    plus, minus = predict(1e-2), predict(-1e-2)
    for key, a, b in zip(('energy', 'forces'), plus, minus, strict=True):
        torch.testing.assert_close(rows[key][0, ..., 0].double(), ((a - b) / 2e-2).double(), atol=5e-5, rtol=1e-2)


@pytest.mark.real_model
@pytest.mark.parametrize('task', ['omol', 'oc25'])
def test_uma_ntk_energy_only_basis_reports_energy_pick_rows(tmp_path, task):
    """fine_tune.ntk.rows ["energy"] fits the AdaptNTK basis; the loader's picks then carry energy rows only."""
    pytest.importorskip('fairchem.core')
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk, prepare_uma_ntk
    from tests.helpers.uma import tiny_uma_member

    build = UMA_STRUCTURES[task]
    frames = [water(stretch) for stretch in (0.95, 1.05)] if task == 'omol' else [build(i) for i in range(2)]
    fitted = prepare_uma_ntk(tiny_uma_member(tmp_path / 'model-00', task, frames,
                                             ntk={'rows': ['energy'], 'force_scale': None}), device='cpu')
    assert fitted.energy_only
    evaluator = load_uma_ntk(tmp_path, device='cpu')
    evaluator.enable_ntk_rows()
    observed = evaluator.observe_uncertainty(*uma_inputs(build(7))[:4])
    assert set(observed['ntk_rows']) == {'basis_id', 'ridge', 'n_atoms', 'energy'}
    assert np.isfinite(observed['uncertainty']['ntk_force_rms'])


@pytest.mark.real_model
def test_uma_ntk_scores_selected_atoms_on_periodic_slabs(uma_models):
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk

    evaluator = load_uma_ntk(uma_models['oc25'], device='cpu', force_score='selected')
    slabs = [copper_slab(11), copper_slab(12)]
    numbers = torch.tensor(np.concatenate([atoms.numbers for atoms in slabs]))
    positions = torch.tensor(np.concatenate([atoms.positions for atoms in slabs]), dtype=torch.float32)
    cells = torch.tensor(np.stack([np.asarray(atoms.cell) for atoms in slabs]), dtype=torch.float32)
    counts = [len(atoms) for atoms in slabs]
    energies, forces = evaluator.evaluate(numbers, positions, cells, torch.tensor(slabs[0].pbc), counts)
    selections = [(len(slabs[0]) - 1, 4), (len(slabs[1]) - 1,)]  # The O adsorbate, then a surface Cu.
    observed = evaluator.observe_uncertainty_batch(numbers, positions, cells, torch.tensor(slabs[0].pbc), counts,
                                                   energies[0], forces[0], force_atom_indices=selections)
    for observation, selection in zip(observed, selections, strict=True):
        scores = observation['selected_force_uncertainty']['ntk_force_selected_max']
        assert scores.shape == (len(selection),) and np.all(np.isfinite(scores)) and np.all(scores > 0)


@pytest.mark.real_model
def test_uma_ntk_refuses_periodic_structures_for_omol(uma_models):
    from alframework.ml_interfaces.ntk.uma import load_uma_ntk

    with pytest.raises(ValueError, match='omol supports nonperiodic molecules'):
        load_uma_ntk(uma_models['omol'], device='cpu').evaluate(*uma_inputs(copper_slab()))


@pytest.mark.parametrize("copy_of", ["with_ridge", "to"])
def test_a_posterior_copy_has_its_own_information_matrix(copy_of):
    import torch
    from alframework.ml_interfaces.ntk.posterior import Posterior

    original = Posterior(3)
    original.add(torch.eye(3, dtype=torch.float64), 1.0, "energy")
    original.finalize(ridge=1e-3)
    before = original.information.clone()
    other = original.with_ridge(1e-2) if copy_of == "with_ridge" else original.to()
    other.add(torch.ones(1, 3, dtype=torch.float64), 1.0, "energy")
    torch.testing.assert_close(original.information, before)


@pytest.mark.real_model
def test_ground_state_ntk_reports_pick_rows_of_each_basis_kind(hippynn_ntk, graph, atoms):
    """A basis's picks add its own row kinds. A basis with Hessian rows has none: adaptive selection takes bases of
    energy rows, or energy and force rows."""
    from alframework.ml_interfaces.ntk.estimator import GroundStateNTKPackedEvaluator

    hessian = atoms.copy()
    hessian.info["hessian"] = np.zeros((9, 9))
    bases = {"energy": NTKEstimator(hippynn_ntk.HippynnNTKAdapter(graph), [atoms], sketch_dim=8),
             "forces": hippynn_ntk.EnergyForceNTK(graph, [atoms], energy_scale=0.2, force_scale=0.8, sketch_dim=8),
             "hessian": hippynn_ntk.EnergyForceNTK(graph, [hessian], energy_scale=0.2, force_scale=0.8,
                                                   hessian_scale=0.5, sketch_dim=8)}
    kinds = {name: GroundStateNTKPackedEvaluator(basis).ntk_pick_kinds for name, basis in bases.items()}
    assert kinds == {"energy": ("energy",), "forces": ("energy", "forces"), "hessian": ()}
    with pytest.raises(ValueError, match="energy rows, or energy and force rows"):
        GroundStateNTKPackedEvaluator(bases["hessian"]).enable_ntk_rows()
