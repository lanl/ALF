"""Acquisition: deciding which sampled frames are worth labeling.

Covers ensemble uncertainty, the rules that make a frame eligible, ranking scores, top-k selection,
gap uncertainty, and adaptive NTK selection. One test uses a trained HIPPYNN model and skips without HIPPYNN.
"""

import numpy as np
import pytest
from ase import Atoms

from alframework.ml_interfaces.ensemble_inference import ASEEnsembleEvaluator, ensemble_statistics
from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble
from alframework.samplers import acquisition
from alframework.samplers.acquisition import (
    acquisition_settings,
    assess_frame,
    frame_id,
    ranking_score,
    select_candidates,
    top_k,
)
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator
from tests.helpers.fakes import FixedCalculator
from tests.helpers.molecules import WATER

METHANE = Atoms(
    "CH4", positions=[[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]]
)
CONFIG = {"Escut": 0.5, "Fscut": 0.2, "distcut": 0.7, "min_time": 0.01}


class PositionDependentCalculator(FixedCalculator):
    """Distinct, geometry-dependent members so statistics are nontrivial."""

    def __init__(self, seed):
        super().__init__(0.0, np.zeros((1, 3)))
        self.seed = seed

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        super(FixedCalculator, self).calculate(atoms, properties, system_changes)
        positions = atoms.get_positions()
        self.results["energy"] = float(self.seed * np.sum(positions**2) - len(atoms))
        self.results["forces"] = -2 * self.seed * positions + 0.1 * self.seed


def fake_ensemble(n=4):
    return [PositionDependentCalculator(0.5 + 0.25 * index) for index in range(n)]


def mlmd_reference(calculators, atoms, well_params=None):
    calculator = MLMD_calculator(list(calculators), well_params=well_params)
    calculator.calculate(
        atoms, properties=["energy", "forces", "energy_stdev", "forces_stdev_mean", "forces_stdev_max"]
    )
    return calculator.results


@pytest.mark.science
@pytest.mark.parametrize("well_params", [None, {"r_start": 0.5, "force": 0.1}], ids=["no_well", "with_well"])
def test_uncertainty_matches_mlmd_calculator(well_params):
    calculators = fake_ensemble()
    rows = ensemble_statistics(ASEEnsembleEvaluator(calculators).predict([WATER, METHANE]))
    seeds = np.array([0.5 + 0.25 * index for index in range(4)])
    for atoms, row in zip((WATER, METHANE), rows, strict=True):
        # From the members' own formulas: energies seed * sum(r^2) - N and forces seed * (0.1 - 2 r), so each
        # spread is the population std of the seeds times the seed-free part.
        positions = atoms.get_positions()
        assert row["Es"] == pytest.approx(np.sum(positions**2) * seeds.std())
        assert row["Fs"] == pytest.approx(np.mean(np.abs(0.1 - 2 * positions)) * seeds.std())
        assert row["Fsmax"] == pytest.approx(np.max(np.abs(0.1 - 2 * positions)) * seeds.std())
        assert row["Fsrms"] == pytest.approx(np.sqrt(np.mean((0.1 - 2 * positions) ** 2)) * seeds.std())
        reference = mlmd_reference(fake_ensemble(), atoms, dict(well_params) if well_params else None)
        assert row["Es"] == pytest.approx(reference["energy_stdev"])
        assert row["Fs"] == pytest.approx(reference["forces_stdev_mean"])
        assert row["Fsmax"] == pytest.approx(reference["forces_stdev_max"])
        # The physical mean energy excludes the well potential's contribution.
        members = np.array(reference["energy_contributions"][:4])
        assert row["energy"] == pytest.approx(members.mean())


def test_mixed_molecule_sizes_evaluate_together():
    prediction = ASEEnsembleEvaluator(fake_ensemble(3)).predict([WATER, METHANE])
    assert prediction["energies"].shape == (3, 2)
    assert [forces.shape for forces in prediction["forces"]] == [(3, 3, 3), (3, 5, 3)]


def test_an_evaluator_takes_one_member_or_more():
    # One member is allowed: whether a run can use it depends on its acquisition (see uses_spread).
    assert ASEEnsembleEvaluator(fake_ensemble(1)).predict([WATER])["energies"].shape == (1, 1)
    with pytest.raises(ValueError, match="at least one calculator"):
        ASEEnsembleEvaluator([])


@pytest.mark.parametrize(
    "Es,Fs,Fsmax,min_distance,time_ps,expected",
    [
        (0.1, 0.1, 0.1, 1.0, 0.02, "continue"),
        (0.6, 0.1, 0.1, 1.0, 0.02, "eligible"),
        (0.1, 0.3, 0.1, 1.0, 0.02, "eligible"),
        (0.1, 0.1, 0.61, 1.0, 0.02, "eligible"),  # The max force cutoff is 3 * Fscut = 0.6.
        (0.1, 0.1, 0.59, 1.0, 0.02, "continue"),
        (0.6, 0.3, 0.7, 1.0, 0.0, "continue"),
        (0.1, 0.1, 0.1, 0.5, 0.02, "rejected"),
        (0.6, 0.1, 0.1, 0.5, 0.02, "rejected"),
        (0.1, 0.1, 0.1, 0.5, 0.0, "continue"),
        (0.5, 0.2, 0.6, 1.0, 0.01, "continue"),
    ],
    ids=[
        "below_every_cutoff",
        "energy_too_uncertain",
        "mean_force_too_uncertain",
        "max_force_too_uncertain",
        "max_force_just_under_cutoff",
        "uncertain_before_min_time",
        "close_contact",
        "close_contact_beats_uncertainty",
        "close_contact_before_min_time",
        "exactly_at_every_cutoff",
    ],
)
def test_frame_eligibility_follows_the_stopping_rules(Es, Fs, Fsmax, min_distance, time_ps, expected):
    signals = {"Es": Es, "Fs": Fs, "Fsmax": Fsmax, "Fsrms": Fs}
    decision = assess_frame(signals, min_distance, time_ps, CONFIG, acquisition_settings(CONFIG))
    assert decision["outcome"] == expected
    assert ("ranking_score" in decision) is (expected == "eligible")


def test_negative_cutoffs_trigger_every_frame():
    config = {"Escut": -1.0, "Fscut": -1.0}
    signals = {"Es": 0.0, "Fs": 0.0, "Fsmax": 0.0, "Fsrms": 0.0}
    decision = assess_frame(signals, 1.5, 0.0, config, acquisition_settings(config))
    assert decision["outcome"] == "eligible" and decision["ranking_score"] == np.inf
    with pytest.raises(ValueError, match="requires a positive Escut"):
        acquisition_settings({**config, "acquisition": {"strategy": "summed", "w_energy": 1, "w_force": 1}})


def test_acquisition_ranking_follows_each_strategys_formula():
    signals = {"Es": 1.0, "Fs": 0.3, "Fsmax": 1.2, "Fsrms": 0.4}
    uncertainty = acquisition_settings(CONFIG)
    assert ranking_score(signals, uncertainty, CONFIG) == pytest.approx(2.0)
    summed = acquisition_settings({**CONFIG, "acquisition": {"strategy": "summed", "w_energy": 0.5, "w_force": 2.0}})
    assert ranking_score(signals, summed, CONFIG) == pytest.approx(0.5 * 2.0 + 2.0 * 2.0)
    # The same score through the explicit term table.
    explicit = acquisition_settings(
        {**CONFIG, "acquisition": {"strategy": "summed", "weights": {"energy": 0.5, "force_rms": 2.0}}}
    )
    assert ranking_score(signals, explicit, CONFIG) == ranking_score(signals, summed, CONFIG)


def test_new_score_terms_join_summed_ranking(monkeypatch):
    monkeypatch.setitem(acquisition.SCORE_TERMS, "custom_gap", ("gap_std", "gap_std_cut", 1.0))
    config = {
        **CONFIG,
        "gap_std_cut": 0.1,
        "acquisition": {"strategy": "summed", "weights": {"energy": 1.0, "custom_gap": 2.0}},
    }
    settings = acquisition_settings(config)
    signals = {"Es": 1.0, "Fs": 0.3, "Fsmax": 1.2, "Fsrms": 0.4, "gap_std": 0.05}
    assert ranking_score(signals, settings, config) == pytest.approx(1.0 / 0.5 + 2.0 * 0.05 / 0.1)
    with pytest.raises(ValueError, match="'gap_std' signal"):
        ranking_score({key: value for key, value in signals.items() if key != "gap_std"}, settings, config)


def test_high_score_alone_is_not_eligible():
    config = {**CONFIG, "acquisition": {"strategy": "summed", "w_energy": 100.0, "w_force": 100.0}}
    signals = {"Es": 0.4, "Fs": 0.1, "Fsmax": 0.1, "Fsrms": 0.19}
    decision = assess_frame(signals, 1.0, 1.0, config, acquisition_settings(config))
    assert decision["outcome"] == "continue"


@pytest.mark.parametrize(
    "block,error",
    [
        ({"strategy": "ranked"}, "strategy"),
        ({"strategy": "summed", "w_energy": 1.0}, "w_force"),
        ({"strategy": "summed", "w_energy": -1, "w_force": 1}, "nonnegative"),
        ({"strategy": "summed", "w_energy": 0, "w_force": 0}, "positive"),
        ({"strategy": "summed", "weights": {"unknown": 1.0}}, "Unknown acquisition score terms"),
        ({"strategy": "summed", "weights": {"energy": 1.0}, "w_energy": 1, "w_force": 1}, "not both"),
        ({"strategy": "uncertainty", "w_energy": 1.0}, "only to strategy 'summed'"),
        ({"trajectory_policy": "continue"}, "requires selection.mode 'cohort_top_k'"),
        ({"selection": {"mode": "cohort_top_k", "k": 2}}, "selection.cohort_size"),
        ({"selection": {"mode": "cohort_top_k", "cohort_size": 4}}, "selection.k"),
        ({"selection": {"mode": "cohort_top_k", "cohort_size": 4, "k": 0}}, "positive integer"),
        ({"selection": {"mode": "first_trigger", "k": 2}}, "require acquisition.selection.mode"),
        (
            {"selection": {"mode": "cohort_top_k", "cohort_size": 4, "k": 2, "top_k": 1}},
            "Unknown acquisition.selection",
        ),
        ({"return_top_k": 4}, "Unknown acquisition settings"),
        ({"distcut_frames": "keep"}, "distcut_frames must be one of"),
        (
            {"distcut_frames": "label", "selection": {"mode": "cohort_top_k", "cohort_size": 4, "k": 2}},
            "requires selection.mode 'first_trigger' or 'final_frame'",
        ),
    ],
    ids=[
        "unknown_strategy",
        "missing_force_weight",
        "negative_weight",
        "all_zero_weights",
        "unknown_score_term",
        "weights_plus_w_energy",
        "weights_on_uncertainty_strategy",
        "continue_without_cohorts",
        "cohort_without_size",
        "cohort_without_k",
        "zero_k",
        "k_without_cohort_mode",
        "unknown_selection_key",
        "unknown_setting",
        "unknown_distcut_frames",
        "label_contacts_in_a_cohort",
    ],
)
def test_invalid_settings_are_rejected(block, error):
    with pytest.raises(ValueError, match=error):
        acquisition_settings({**CONFIG, "acquisition": block})


@pytest.mark.parametrize("selector", [{"indices": []}, {"indices": [0, 0]}, {"indices": [True]},
                                      {"indices": [-1]}, {"indices": [0], "array": "active_site"},
                                      {"tags": []}, {"tags": [1, 1]}, {"tags": [True]}, {"tags": [1.0]},
                                      {"tags": "1"}, {"tags": [1], "indices": [0]}])
def test_invalid_force_atom_settings(selector):
    with pytest.raises(ValueError, match="acquisition.force_atoms"):
        acquisition_settings({**CONFIG, "acquisition": {"force_atoms": selector}})


def test_resolving_force_atoms_validates_each_trajectory():
    atoms = WATER.copy()
    with pytest.raises(ValueError, match="trajectory 'water'.*out of range"):
        acquisition.resolve_force_atom_indices({"indices": (3,)}, atoms, "water")
    for mask in (None, np.ones(3, dtype=int), np.ones((3, 1), dtype=bool)):
        if mask is not None:
            atoms.set_array("active_site", None)
            atoms.new_array("active_site", mask)
        with pytest.raises(ValueError, match="trajectory 'water'.*boolean vector"):
            acquisition.resolve_force_atom_indices({"array": "active_site"}, atoms, "water")
    atoms.set_array("active_site", None)
    atoms.new_array("active_site", np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match="trajectory 'water'.*selects no atoms"):
        acquisition.resolve_force_atom_indices({"array": "active_site"}, atoms, "water")


@pytest.mark.parametrize("tags, order, expected", [([0, 1, 1], [2, 0, 1], (0, 2)),
                                                   ([0, 1, 2], [0, 2, 1], (1, 2))])
def test_force_tag_selection_follows_the_slab_atom_order(tags, order, expected):
    atoms = WATER.copy()
    atoms.set_tags(tags)
    settings = acquisition_settings({**CONFIG, "acquisition": {"force_atoms": {"tags": [1, 2]}}})
    indices = acquisition.resolve_force_atom_indices(settings["force_atoms"], atoms[order], "slab")
    assert indices == expected


def test_force_tag_selection_reports_missing_tags_or_matches():
    atoms = WATER.copy()
    with pytest.raises(ValueError, match="trajectory 'slab'.*no explicit ASE tags"):
        acquisition.resolve_force_atom_indices({"tags": (0,)}, atoms, "slab")
    atoms.set_tags([0, 0, 0])
    with pytest.raises(ValueError, match="trajectory 'slab'.*select no atoms"):
        acquisition.resolve_force_atom_indices({"tags": (1, 2)}, atoms, "slab")


def test_force_tag_selection_can_change_rank_without_changing_interface_scores():
    atoms = WATER.copy()
    atoms.set_tags([0, 1, 2])
    interface = acquisition.resolve_force_atom_indices({"tags": (1, 2)}, atoms, "adslab")
    all_atoms = acquisition.resolve_force_atom_indices({"tags": (0, 1, 2)}, atoms, "adslab")
    signal = acquisition.ENSEMBLE_FORCE_SELECTED
    scores = []
    for values in ((4., 1., 1.), (1., 2., 3.)):
        forces = np.zeros((2, 3, 3))
        forces[0, :, 0] = values
        forces[1, :, 0] = -forces[0, :, 0]
        broad, focused = {}, {}
        full = acquisition.selected_force_diagnostics(broad, (signal,), all_atoms, member_forces=forces)
        local = acquisition.selected_force_diagnostics(focused, (signal,), interface, member_forces=forces)
        np.testing.assert_array_equal(local["selected_force_uncertainty"][signal],
                                      full["selected_force_uncertainty"][signal][list(interface)])
        scores.append((broad[signal], focused[signal]))
    assert scores[0][0] > scores[1][0] and scores[0][1] < scores[1][1]


def test_selected_force_and_total_energy_are_independent_triggers():
    force_signal = "ntk_force_selected_max"
    config = {"acquisition": {"strategy": "largest", "force_atoms": {"indices": [0]},
                              "terms": {"energy_ntk": {"uncertainty": "ntk_energy", "cutoff": 0.1},
                                        "force_ntk": {"uncertainty": force_signal, "cutoff": 0.2}},
                              "eligibility": ["energy_ntk", "force_ntk"]}}
    settings = acquisition_settings(config)
    for energy, component, flags in [(0.2, 0.1, (True, False)), (0.05, 0.4, (False, True)),
                                     (0.05, 0.1, (False, False))]:
        signals = {"ntk_energy": energy}
        acquisition.selected_force_diagnostics(signals, settings["selected_force_signals"], (0,),
                                               atomic={"ntk_force": [component, 5.0]})
        decision = assess_frame(signals, 2.0, 0.0, config, settings)
        assert decision["acquisition_trigger_flags"] == dict(zip(["energy_ntk", "force_ntk"], flags, strict=True))
        assert decision["outcome"] == ("eligible" if any(flags) else "continue")
        if any(flags):
            assert decision["ranking_score"] == pytest.approx(2.0)


@pytest.mark.parametrize("mode", ["first_trigger", "final_frame"])
def test_labeled_close_contacts_are_eligible_once_checked(mode):
    calm = {"Es": 0.1, "Fs": 0.1, "Fsmax": 0.1, "Fsrms": 0.1}
    assert acquisition_settings(CONFIG)["distcut_frames"] == "reject"
    config = {**CONFIG, "acquisition": {"selection": {"mode": mode}, "distcut_frames": "label"}}
    settings = acquisition_settings(config)
    contact = assess_frame(calm, 0.5, 0.02, config, settings)
    assert contact["outcome"] == "eligible" and contact["distcrit"] is True and "ranking_score" in contact
    assert assess_frame(calm, 0.5, 0.0, config, settings)["outcome"] == "continue"  # before min_time
    assert assess_frame(calm, 1.0, 0.02, config, settings)["outcome"] == "continue"
    assert assess_frame(calm, 0.5, 0.02, CONFIG, acquisition_settings(CONFIG))["outcome"] == "rejected"


def test_top_k_ignores_input_order():
    candidates = [
        {"trajectory_id": f"mol-{t}", "step": s, "ranking_score": score}
        for t, s, score in [(2, 10, 3.0), (1, 20, 3.0), (1, 10, 3.0), (3, 5, 9.0), (4, 1, 1.0)]
    ]
    expected = [("mol-3", 5), ("mol-1", 10), ("mol-1", 20)]
    rng = np.random.default_rng(0)
    for _ in range(10):
        shuffled = list(rng.permutation(candidates))
        assert [(c["trajectory_id"], c["step"]) for c in top_k(shuffled, 3)] == expected
    assert len(top_k(candidates[:2], 5)) == 2
    assert frame_id("mol-0000-0000000007", 40) == "mol-0000-0000000007:step-000000040"


@pytest.mark.science
@pytest.mark.slow
def test_trained_hippynn_uncertainty_matches_mlmd_calculator(trained_ensemble):

    calculators = HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu")
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(3):
        atoms = WATER.copy()
        atoms.rattle(0.05, seed=int(rng.integers(1 << 30)))
        frames.append(atoms)
    rows = ensemble_statistics(ASEEnsembleEvaluator(calculators).predict(frames))
    for atoms, row in zip(frames, rows, strict=True):
        reference = mlmd_reference(calculators, atoms, {"r_start": 3.0, "force": 0.1})
        # float32 inference: the approved tolerances.
        assert row["Es"] == pytest.approx(float(reference["energy_stdev"]), rel=1e-5, abs=1e-5)
        assert row["Fs"] == pytest.approx(float(reference["forces_stdev_mean"]), rel=1e-5, abs=1e-5)
        assert row["Fsmax"] == pytest.approx(float(reference["forces_stdev_max"]), rel=1e-5, abs=1e-5)


def _gap_statistics():
    """Two members whose energies disagree by 10 in both states, so their gaps agree exactly."""
    energies = np.array([[[10.0], [12.0]], [[20.0], [22.0]]])
    prediction = dict(
        energies=energies[:, 1],
        forces=[np.zeros((2, 2, 3))],
        state_energies=energies,
        state_forces=[np.zeros((2, 2, 2, 3))],
        gap_pair=[0, 1],
    )
    return ensemble_statistics(prediction)[0]


def _gap_config(eligibility):
    return dict(
        Escut=100.0,
        Fscut=100.0,
        distcut=0.7,
        gap_std_cut=0.01,
        model_mode="excited_state",
        gap_uncertainty={"pair": [0, 1]},
        acquisition={"strategy": "summed", "weights": {"energy": 1.0, "gap": 1.0}, "eligibility": eligibility},
    )


def test_gap_spread_ignores_shared_errors():
    stats = _gap_statistics()
    assert stats["Es"] == 5.0 and stats["gap_std"] == 0.0


def test_gap_uncertainty_alone_can_trigger_labeling():
    config = _gap_config(["gap"])
    settings = acquisition_settings(config)
    stats = _gap_statistics()
    assert assess_frame(stats, 1.0, 0.0, config, settings)["outcome"] == "continue"
    stats["gap_std"] = 0.02
    decision = assess_frame(stats, 1.0, 0.0, config, settings)
    assert decision["outcome"] == "eligible" and not decision["Ecrit"]
    assert decision["acquisition_trigger_flags"] == {"gap": True}
    assert decision["acquisition_score_terms"]["gap"] == 2.0


def test_gap_uncertainty_must_be_enabled_to_trigger():
    config = _gap_config(["energy"])
    stats = {**_gap_statistics(), "gap_std": 0.02}
    assert assess_frame(stats, 1.0, 0.0, config, acquisition_settings(config))["outcome"] == "continue"


def test_gap_ranking_requires_the_gap_signal():
    config = _gap_config(["gap"])
    stats = _gap_statistics()
    del stats["gap_std"]
    with pytest.raises(ValueError, match="gap_std"):
        ranking_score(stats, acquisition_settings(config), config)


@pytest.mark.parametrize("noisy", [0, 1, 2], ids=["S0-S1", "S1-S2", "S2-S3"])
def test_adjacent_gap_spread_is_the_largest_adjacent_one(noisy):
    # Two members, four states. Member 1's adjacent gaps differ from member 0's by 0.2, except one by 2.0,
    # so with two members the adjacent spreads are 0.1, except 1.0 for the noisy pair.
    differences = np.full(3, 0.2)
    differences[noisy] = 2.0
    energies = np.zeros((2, 4, 1))
    energies[1, 1:, 0] = np.cumsum(differences)
    prediction = dict(energies=energies[:, 0], forces=[np.zeros((2, 2, 3))], state_energies=energies,
                      state_forces=[np.zeros((2, 4, 2, 3))], gap_pair="adjacent")
    row = ensemble_statistics(prediction)[0]
    assert row["gap_std"] == pytest.approx(1.0)
    assert row["gap_std_lower_state"] == noisy
    assert row["dE03_stdev"] == pytest.approx(1.2), "a wider gap spreads more, but only adjacent ones count"


@pytest.mark.parametrize("gap, message", [
    ({"pairs": "all"}, "either a pair"),
    ({"pairs": "adjacent", "pair": [0, 1]}, "either a pair"),
    ({}, "pair of ordered states"),
], ids=["unknown_pairs", "both", "neither"])
def test_gap_uncertainty_takes_one_pair_or_adjacent_pairs(gap, message):
    from alframework.tools.sampler_coordinator import state_settings

    with pytest.raises(ValueError, match=message):
        state_settings(dict(model_mode="excited_state", gap_uncertainty=gap))
    adjacent = dict(_gap_config(["gap"]), gap_uncertainty={"pairs": "adjacent"})
    assert state_settings(adjacent)["gap_pair"] == "adjacent"
    assert acquisition_settings(adjacent)["eligibility"] == ["gap"]


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_gap_cutoffs_are_rejected(cutoff):
    config = dict(
        model_mode="excited_state",
        gap_uncertainty={"pair": [0, 1]},
        gap_std_cut=cutoff,
        Escut=1.0,
        Fscut=1.0,
        acquisition={"eligibility": ["gap"]},
    )
    with pytest.raises(ValueError, match="positive finite"):
        acquisition_settings(config)


# --- Adaptive NTK -----------------------------------------------------------------------------------
# Selection from fitted tangent rows, independent of the model, workers and reference labels.

def ntk_candidate(index, row, forces=None, *, energy_scale=1.0, force_scale=1.0, n_atoms=1):
    payload = {"basis_id": "frozen-model", "ridge": 0.25, "n_atoms": n_atoms,
               "energy": {"rows": np.array([row], dtype=float), "scale": energy_scale}}
    if forces is not None:
        payload["forces"] = {"rows": np.array(forces, dtype=float), "scale": force_scale}
    return {"trajectory_id": "trajectory", "step": index, "ntk_rows": payload}


def duplicate_pool():
    """Frames 0 and 1 have the same row; frame 2 a smaller, orthogonal one. Given out of order."""
    a, b, c = [ntk_candidate(i, row) for i, row in enumerate(([2., 0.], [2., 0.], [0., 1.8]))]
    return [b, c, a]


def test_adaptive_ntk_passes_over_duplicate_rows():
    adaptive = select_candidates(duplicate_pool(), {"selector": "adaptive_ntk", "k": 2})
    assert [item["step"] for item in adaptive] == [0, 2]
    assert adaptive[1]["adaptive_ntk"]["selection_score"] == pytest.approx(0.81)


def test_adaptive_ntk_breaks_ties_by_frame_identity():
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    assert [item["step"] for item in select_ntk_candidates(duplicate_pool(), 2, adaptive=False)] == [0, 1]
    assert len(select_ntk_candidates(duplicate_pool(), 8)) == 3


def test_adaptive_ntk_refuses_rows_from_two_bases():
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    pool = duplicate_pool()
    pool[0]["ntk_rows"]["basis_id"] = "different-checkpoint"
    with pytest.raises(ValueError, match="one fitted basis"):
        select_ntk_candidates(pool, 2)


@pytest.mark.science
def test_adaptive_ntk_rank_one_updates_match_fresh_solves():
    """36 selections from 43 frames, past the point where the selector refactors its precision."""
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    rng = np.random.default_rng(8)
    rows = rng.normal(size=(43, 6))
    pool = [ntk_candidate(i, row) for i, row in enumerate(rows)]
    precision = np.eye(rows.shape[1])
    remaining = list(range(len(rows)))
    expected = []
    for _ in range(36):
        trial = rows[remaining]
        scores = 0.25 * np.einsum("ij,ij->i", trial, np.linalg.solve(precision, trial.T).T)
        index = int(np.argmax(scores))
        chosen = remaining.pop(index)
        expected.append((chosen, scores[index]))
        precision += np.outer(rows[chosen], rows[chosen])

    result = select_ntk_candidates(pool[::-1], 36)
    assert [item["step"] for item in result] == [index for index, _ in expected]
    np.testing.assert_allclose([item["adaptive_ntk"]["selection_score"] for item in result],
                               [score for _, score in expected], rtol=1e-11)
    assert [item["adaptive_ntk"]["selection_order"] for item in result] == list(range(36))
    np.testing.assert_array_equal([item["ntk_rows"]["energy"]["rows"][0] for item in pool], rows)
    assert all("adaptive_ntk" not in item for item in pool)
    assert [item["step"] for item in select_ntk_candidates(pool, 36)] == [item["step"] for item in result]


def test_adaptive_ntk_divides_each_pick_by_its_scale():
    """A pick enters the information matrix as its frame would enter a refit: each row over its scale."""
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    first, second = (ntk_candidate(i, row, energy_scale=0.5) for i, row in enumerate(([2., 0.], [1., 1.])))
    _, picked = select_ntk_candidates([first, second], 2)
    information = np.eye(2) + np.outer([4., 0.], [4., 0.])
    assert picked["adaptive_ntk"]["selection_score"] == pytest.approx(0.25 * np.array([1., 1.]) @ np.linalg.solve(
        information, [1., 1.]))


def force_pool():
    """Frames 0 and 1 share force rows, larger than frame 2's; energies are equal and small. One atom each."""
    energy = [0.1, 0.0]
    return [ntk_candidate(0, energy, [[3., 0.], [0., 1.]]), ntk_candidate(1, energy, [[3., 0.], [0., 1.]]),
            ntk_candidate(2, energy, [[0., 2.5], [0., 0.]])]


@pytest.mark.parametrize("score", ["forces", "information_gain"])
def test_adaptive_ntk_force_scores_pass_over_duplicate_force_rows(score):
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    fixed = select_ntk_candidates(force_pool(), 2, score=score, adaptive=False)
    adaptive = select_ntk_candidates(force_pool(), 2, score=score)
    assert [row["step"] for row in fixed] == [0, 1] and [row["step"] for row in adaptive] == [0, 2]
    assert adaptive[0]["adaptive_ntk"]["pick_rows"] == {"energy": 1, "forces": 2}
    assert adaptive[0]["adaptive_ntk"]["score"] == score


def test_adaptive_ntk_score_values():
    from alframework.samplers.adaptive_ntk import initial_score

    candidate = ntk_candidate(0, [0.1, 0.0], [[3., 0.], [0., 1.]], force_scale=2.0, n_atoms=2)
    assert initial_score(candidate, "energy") == pytest.approx(0.25 * 0.01)
    assert initial_score(candidate, "forces") == pytest.approx(0.25 * (9 + 1) / 2 / 6)
    scaled = np.array([[0.1, 0.], [1.5, 0.], [0., 0.5]])
    assert initial_score(candidate, "information_gain") == pytest.approx(np.linalg.slogdet(
        np.eye(3) + scaled @ scaled.T)[1])


def test_adaptive_ntk_refuses_mixed_or_missing_row_kinds():
    from alframework.samplers.adaptive_ntk import select_ntk_candidates

    with pytest.raises(ValueError, match="row kinds"):
        select_ntk_candidates([ntk_candidate(0, [1., 0.]), *force_pool()[1:]], 2)
    with pytest.raises(ValueError, match="needs a basis fitted on forces"):
        select_ntk_candidates(duplicate_pool(), 2, score="forces")


def test_adaptive_ntk_score_setting():
    selection = dict(ADAPTIVE_COHORT, max_candidates_per_trajectory=2, ntk_score="information_gain")
    settings = acquisition_settings({"Escut": 0.1, "Fscut": 0.5, "acquisition": {"selection": selection}})
    assert settings["selection"]["ntk_score"] == "information_gain"
    with pytest.raises(ValueError, match="ntk_score must be one of"):
        acquisition_settings({"Escut": 0.1, "Fscut": 0.5, "acquisition": {"selection": dict(selection, ntk_score="max")}})
    with pytest.raises(ValueError, match="only to selector 'adaptive_ntk'"):
        acquisition_settings({"Escut": 0.1, "Fscut": 0.5, "acquisition": {"selection": dict(
            selection, selector="fps")}})


ADAPTIVE_COHORT = {"mode": "cohort_top_k", "cohort_size": 2, "k": 1, "selector": "adaptive_ntk"}


def test_adaptive_ntk_requires_a_per_trajectory_cap():
    with pytest.raises(ValueError, match="max_candidates_per_trajectory"):
        acquisition_settings({"Escut": 0.1, "Fscut": 0.5, "acquisition": {"selection": dict(ADAPTIVE_COHORT)}})


def test_adaptive_ntk_cap_keeps_the_best_initial_scores():
    # The cap applies inside MD workers, before any frame reaches the coordinator.
    from alframework.samplers.batched_mlmd import _prune

    selection = dict(ADAPTIVE_COHORT, max_candidates_per_trajectory=2)
    settings = acquisition_settings({"Escut": 0.1, "Fscut": 0.5, "acquisition": {"selection": selection}})
    pool = [dict(ntk_candidate(i, [i]), ranking_score=3 - i) for i in range(3)]
    # The cap is independent of k and of a scalar used for eligibility.
    assert [item["step"] for item in _prune(pool, settings["selection"])] == [2, 1]


def test_adaptive_ntk_refuses_an_evaluator_that_cannot_report_pick_rows():
    """A basis with several states or Hessian rows has no pick rows ALF's labels match."""
    from alframework.samplers.batched_mlmd import sample_trajectories
    from alframework.tools.molecules import MoleculesObject
    from tests.helpers.molecules import WATER

    class ForceFitted:
        n_models = 1
        reports_ntk_rows = False

        def observe_uncertainty(self, *arguments):
            raise AssertionError("refused before sampling")

    config = {"driver": {"engine": "torchsim"}, "dt": 0.25, "maxt": 0.002, "Ncheck": 2,
              "acquisition": {"terms": {"check": {"uncertainty": "ntk_energy", "cutoff": 0.2}},
                              "eligibility": ["check"], "strategy": "largest",
                              "trajectory_policy": "continue",
                              "selection": dict(ADAPTIVE_COHORT, max_candidates_per_trajectory=2)}}
    with pytest.raises(ValueError, match="one-state basis.*several states"):
        sample_trajectories([MoleculesObject(WATER.copy(), "mol-0000-0000000000")], ForceFitted(), config,
                            device="cpu")


class _Enabled(Exception):
    pass


@pytest.mark.parametrize("score, kinds, refused", [
    ("forces", ("energy",), "needs a basis fitted on forces"), ("forces", ("energy", "forces"), None)])
def test_adaptive_ntk_asks_the_evaluator_for_pick_rows_and_checks_the_score(score, kinds, refused):
    from alframework.samplers.batched_mlmd import sample_trajectories
    from alframework.tools.molecules import MoleculesObject
    from tests.helpers.molecules import WATER

    class Bundled:
        n_models = 1
        reports_ntk_rows = True
        ntk_payload_kinds = kinds

        def enable_ntk_rows(self):
            raise _Enabled

        def observe_uncertainty(self, *arguments):
            raise AssertionError("checked before sampling")

    selection = dict(ADAPTIVE_COHORT, max_candidates_per_trajectory=2, ntk_score=score)
    config = {"driver": {"engine": "torchsim"}, "dt": 0.25, "maxt": 0.002, "Ncheck": 2,
              "acquisition": {"terms": {"check": {"uncertainty": "ntk_force_rms", "cutoff": 0.2}},
                              "eligibility": ["check"], "strategy": "largest",
                              "trajectory_policy": "continue", "selection": selection}}
    expected, match = (_Enabled, None) if refused is None else (ValueError, refused)
    with pytest.raises(expected, match=match):
        sample_trajectories([MoleculesObject(WATER.copy(), "mol-0000-0000000000")], Bundled(), config,
                            device="cpu")
