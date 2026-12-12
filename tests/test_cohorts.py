"""Cohort selection: picking the best k frames across a group of trajectories, however those trajectories finish."""

import numpy as np
import pytest
from ase import Atoms

from alframework.samplers import batched_mlmd
from alframework.samplers.acquisition import acquisition_settings, select_candidates, top_k
from alframework.samplers.batched_mlmd import sample_trajectories
from alframework.tools.cohorts import FINISHED_HISTORY, CohortPool
from alframework.tools.molecules import MoleculesObject
from tests.helpers.fakes import spring_ensemble
from tests.helpers.molecules import SPRING_WATER

SAMPLER = dict(
    dt=0.5,
    maxt=0.05,
    Ncheck=5,
    distcut=0.5,
    min_time=0.0,
    Escut=0.012,
    Fscut=100.0,
    random_seed=9,
    srt_temp=[2500.0, 3500.0],
    end_temp=[2500.0, 3500.0],
    amp_temp=[0.0, 200.0],
    per_temp=[0.01, 0.05],
    amp_dens=None,
    per_dens=None,
    end_dens=None,
)


def member(name):
    return MoleculesObject(Atoms("H"), name)


def cohort_config(cohort_size, k, policy="stop", cap=None, selector=None):
    selection = {"mode": "cohort_top_k", "cohort_size": cohort_size, "k": k}
    if cap is not None:
        selection["max_candidates_per_trajectory"] = cap
    if selector is not None:
        selection["selector"] = selector
    return dict(SAMPLER, acquisition={"trajectory_policy": policy, "selection": selection})


def inputs(count):
    molecules = []
    for index in range(count):
        atoms = SPRING_WATER.copy()
        if index % 7 == 3:
            atoms.positions[2] = atoms.positions[1] + [0.0, 0.3, 0.0]  # distcut rejection
        if index % 7 == 5:
            atoms = Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])  # low spread: few or no candidates
        molecules.append(MoleculesObject(atoms, f"mol-0000-{index:010d}"))
    return molecules


def sampled(count, config):
    """Sample every trajectory once (alone) and return its result keyed by ID."""
    results = {}
    for molecule in inputs(count):
        copy = MoleculesObject(molecule.get_atoms().copy(), molecule.get_moleculeid())
        results[copy.get_moleculeid()] = sample_trajectories([copy], spring_ensemble(), dict(config))[0]
    return results


def selected_ids(frames):
    return [(frame.get_metadata()["frame_id"], frame.get_metadata()["cohort_rank"]) for frame in frames]


def replay(results, cohort_size, k, width, order, selector="top_k"):
    """Admit all trajectories, then return them in tasks of ``width`` in the given order."""
    pool = CohortPool({"cohort_size": cohort_size, "k": k, "selector": selector})
    ids = sorted(results)
    for name in ids:
        pool.admit(member(name), model_id=0)
    tasks = [ids[start : start + width] for start in range(0, len(ids), width)]
    if order == "reversed":
        tasks.reverse()
    elif order == "shuffled":
        tasks = [tasks[i] for i in np.random.default_rng(width).permutation(len(tasks))]
    frames = []
    for task in tasks:
        for name in reversed(task) if order == "reversed" else task:
            pool.record(results[name])
        frames.extend(pool.ready())
    return frames, pool


@pytest.mark.slow
@pytest.mark.parametrize(
    "policy,cap", [("stop", None), ("continue", None), ("continue", 2)], ids=["stop", "continue", "continue_capped"]
)
def test_selection_ignores_how_trajectories_finish(policy, cap):
    # 21 trajectories hold three of each kind inputs() makes; each is sampled alone, which takes most of the time.
    results = sampled(21, cohort_config(21, 8, policy, cap))
    outcomes = {r.get_metadata()["trajectory_outcome"] for r in results.values()}
    assert {"eligible", "rejected"} <= outcomes
    counts = [len(r.get_metadata()["acquisition_candidates"]) for r in results.values()]
    if policy == "continue":
        assert max(counts) > 1
        if cap is not None:
            assert max(counts) <= cap
    else:
        assert max(counts) == 1
    reference, _ = replay(results, 21, 8, 1, "forward")
    assert len(reference) == 8
    for width in (1, 2, 4, 8, 21):
        for order in ("forward", "reversed", "shuffled"):
            frames, pool = replay(results, 21, 8, width, order)
            assert selected_ids(frames) == selected_ids(reference), (width, order)
            assert pool.status()["finished"] == 1


@pytest.mark.slow
def test_selection_takes_the_best_k_overall():
    results = sampled(20, cohort_config(20, 5, "continue"))
    everything = [c for r in results.values() for c in r.get_metadata()["acquisition_candidates"]]
    expected = sorted(everything, key=lambda c: (-c["ranking_score"], c["trajectory_id"], c["step"]))[:5]
    frames, _ = replay(results, 20, 5, 4, "forward")
    assert [f.get_metadata()["frame_id"] for f in frames] == [c["frame_id"] for c in expected]
    frame = frames[0]
    assert frame.get_moleculeid() == "{}-s{:09d}".format(expected[0]["trajectory_id"], expected[0]["step"])
    np.testing.assert_array_equal(frame.get_atoms().get_positions(), expected[0]["positions"])
    assert frame.get_metadata()["ranking_score"] == expected[0]["ranking_score"]


@pytest.mark.slow
def test_worker_pruning_keeps_the_selection():
    unpruned = sampled(14, cohort_config(14, 50, "continue"))
    pruned = sampled(14, cohort_config(14, 3, "continue"))
    full, _ = replay(unpruned, 14, 50, 14, "forward")
    small, _ = replay(pruned, 14, 3, 14, "forward")
    assert selected_ids(small) == selected_ids(full)[:3]


def test_candidate_pruning_as_frames_arrive_matches_pruning_at_the_end():
    # Repeated scores exercise the tie-break on trajectory and step.
    scores = np.random.default_rng(0).integers(0, 6, size=200)
    candidates = [candidate("mol", step, float(score)) for step, score in enumerate(scores)]
    selection = {"k": 5, "max_candidates_per_trajectory": None}
    held = []
    for frame in candidates:
        held = batched_mlmd._prune(held + [frame], selection)
    assert held == batched_mlmd._prune(candidates, selection)


@pytest.mark.slow
@pytest.mark.parametrize(
    "k,cap,limit", [(2, None, 2), (5, 2, 2)], ids=["limited_by_k", "limited_by_cap"]
)
def test_trajectory_holds_only_the_candidates_it_can_return(monkeypatch, k, cap, limit):
    prune = batched_mlmd._prune
    held = []

    def spy(candidates, selection):
        held.append(len(candidates))
        return prune(candidates, selection)

    monkeypatch.setattr(batched_mlmd, "_prune", spy)
    sampled(7, cohort_config(7, k, "continue", cap))
    assert max(held) == limit + 1


def candidate(trajectory_id, step, score):
    return {
        "trajectory_id": trajectory_id,
        "step": step,
        "frame_id": f"{trajectory_id}:step-{step:09d}",
        "time_ps": 0.0,
        "ranking_score": score,
        "signals": {"Es": 1.0},
        "flags": {"Ecrit": True},
        "numbers": np.array([1, 1]),
        "positions": np.zeros((2, 3)),
        "cell": np.zeros((3, 3)),
        "pbc": np.array([False] * 3),
    }


def returned(trajectory_id, outcome, candidates=()):
    molecule = member(trajectory_id)
    molecule.update_atoms(None)
    molecule.update_metadata({"trajectory_outcome": outcome, "acquisition_candidates": list(candidates)})
    return molecule


def test_cohort_edge_cases_still_select_correctly():
    pool = CohortPool({"cohort_size": 4, "k": 3})
    for name in ("b", "a", "c", "d"):
        pool.admit(member(name), model_id=0)
    pool.record(returned("b", "eligible", [candidate("b", 5, 2.0)]))
    # A later failure does not discard frames the trajectory already returned.
    pool.record(returned("a", "failed", [candidate("a", 10, 2.0), candidate("a", 5, 2.0)]))
    pool.record(returned("c", "rejected"))
    assert pool.ready() == []  # "d" has not finished
    pool.record_failed([member("d")])  # whole-task failure: no candidates
    frames = pool.ready()
    assert [f.get_metadata()["frame_id"] for f in frames] == [
        "a:step-000000005",
        "a:step-000000010",
        "b:step-000000005",
    ]
    summary = pool.finished[0]
    assert summary["outcomes"] == {"eligible": 1, "failed": 2, "rejected": 1} and summary["candidates"] == 3
    empty = CohortPool({"cohort_size": 1, "k": 3})
    empty.admit(member("e"), model_id=0)
    empty.record(returned("e", "completed"))
    assert empty.ready() == [] and empty.finished[0]["selected"] == []


def test_unexpected_reports_are_rejected():
    pool = CohortPool({"cohort_size": 2, "k": 1})
    pool.admit(member("a"), model_id=0)
    with pytest.raises(ValueError, match="already admitted"):
        pool.admit(member("a"), model_id=0)
    pool.record(returned("a", "completed"))
    with pytest.raises(ValueError, match="already reported"):
        pool.record(returned("a", "completed"))
    with pytest.raises(ValueError, match="not admitted"):
        pool.record(returned("z", "completed"))


def test_cohort_can_exceed_running_capacity():
    pool = CohortPool({"cohort_size": 10, "k": 2})
    running, selections, admitted = [], [], 0
    while admitted < 10 or running:
        while admitted < 10 and len(running) < 3:  # parallel_samplers = 3
            molecule = member(f"t{admitted}")
            pool.admit(molecule, model_id=0)
            running.append(molecule.get_moleculeid())
            admitted += 1
        name = running.pop(0)
        pool.record(returned(name, "eligible", [candidate(name, 1, float(name[1:]))]))
        selections.append(pool.ready())
    assert sum(1 for frames in selections if frames) == 1
    assert [f.get_metadata()["trajectory_id"] for f in selections[-1]] == ["t9", "t8"]


def test_open_cohort_finishes_on_its_original_model():
    pool = CohortPool({"cohort_size": 3, "k": 1})
    first = [member(n) for n in ("a", "b")]
    assert [pool.admit(m, model_id=0) for m in first] == [0, 0]
    # A promotion happens: the open cohort still fills on model 0 so it can complete.
    late = member("c")
    assert pool.admit(late, model_id=1) == 0
    assert late.get_metadata()["cohort_id"] == "cohort-0000-000000"
    nxt = member("d")
    assert pool.admit(nxt, model_id=1) == 1
    assert nxt.get_metadata()["cohort_id"] == "cohort-0001-000000"
    for name in ("a", "b", "c"):
        pool.record(returned(name, "eligible", [candidate(name, 1, 1.0)]))
    frames = pool.ready()
    assert [f.get_metadata()["cohort_model_id"] for f in frames] == [0]
    assert [c["cohort_id"] for c in pool.status()["open"]] == ["cohort-0001-000000"]


def diatomic(trajectory_id, separation, score):
    frame = candidate(trajectory_id, 0, score)
    frame["positions"] = np.array([[0.0, 0.0, 0.0], [separation, 0.0, 0.0]])
    return frame


def test_cohort_fps_selector_spreads_over_geometry_where_top_k_does_not():
    # The three best scores sit in one tight cluster of bond lengths.
    frames = [
        diatomic("a", 1.00, 9.0),
        diatomic("b", 1.01, 8.0),
        diatomic("c", 1.02, 7.0),
        diatomic("d", 2.00, 2.0),
        diatomic("e", 3.00, 1.0),
    ]
    selection = {"k": 3, "selector": "fps"}
    assert {frame["trajectory_id"] for frame in select_candidates(frames, selection)} == {"a", "d", "e"}
    assert {frame["trajectory_id"] for frame in top_k(frames, 3)} == {"a", "b", "c"}
    assert select_candidates(frames, {"k": 3}) == top_k(frames, 3)


@pytest.mark.slow
def test_cohort_fps_selector_ignores_how_trajectories_finish():
    config = cohort_config(12, 4, "continue", cap=3, selector="fps")
    results = {}
    for index in range(12):
        molecule = MoleculesObject(SPRING_WATER.copy(), f"mol-0000-{index:010d}")
        results[molecule.get_moleculeid()] = sample_trajectories([molecule], spring_ensemble(), dict(config))[0]
    held = [len(r.get_metadata()["acquisition_candidates"]) for r in results.values()]
    assert max(held) == 3, "FPS keeps up to the cap, which is more than top-K of k would need here"
    reference, _ = replay(results, 12, 4, 1, "forward", "fps")
    assert len(reference) == 4
    top_scores, _ = replay(results, 12, 4, 1, "forward", "top_k")
    assert selected_ids(reference) != selected_ids(top_scores), "the pool must use the configured selector"
    for width in (1, 2, 4, 12):
        for order in ("forward", "reversed", "shuffled"):
            frames, _ = replay(results, 12, 4, width, order, "fps")
            assert selected_ids(frames) == selected_ids(reference), (width, order)


def test_cohort_fps_selector_breaks_ties_without_using_arrival_order():
    # After the middle frame, 1.0 and 3.0 are equally far from it, so only the tie-break decides.
    frames = [diatomic("a", 1.0, 1.0), diatomic("b", 2.0, 1.0), diatomic("c", 3.0, 1.0)]
    selection = {"k": 2, "selector": "fps"}
    assert select_candidates(frames, selection) == select_candidates(frames[::-1], selection)


def test_cohort_fps_selector_keeps_more_frames_in_workers_than_k():
    frames = [candidate("mol", step, float(step)) for step in range(10)]
    selection = {"k": 2, "max_candidates_per_trajectory": 5, "selector": "fps"}
    assert [frame["step"] for frame in batched_mlmd._prune(frames, selection)] == [9, 8, 7, 6, 5]


def test_cohort_fps_selector_handles_fewer_candidates_than_k():
    frames = [diatomic("a", 1.0, 1.0), diatomic("b", 2.0, 1.0)]
    assert len(select_candidates(frames, {"k": 5, "selector": "fps"})) == 2
    assert select_candidates([], {"k": 5, "selector": "fps"}) == []


def test_cohort_fps_selector_rejects_mixed_compositions():
    other = diatomic("b", 2.0, 1.0)
    other["numbers"] = np.array([1, 8])
    with pytest.raises(ValueError, match="same composition"):
        select_candidates([diatomic("a", 1.0, 1.0), other], {"k": 1, "selector": "fps"})


def test_cohort_fps_selector_rejects_periodic_frames():
    periodic = diatomic("a", 1.0, 1.0)
    periodic["pbc"] = np.array([True] * 3)
    with pytest.raises(ValueError, match="nonperiodic"):
        select_candidates([periodic], {"k": 1, "selector": "fps"})


@pytest.mark.parametrize(
    "selection,message",
    [
        ({"mode": "cohort_top_k", "cohort_size": 2, "k": 1, "selector": "fps"}, "max_candidates_per_trajectory"),
        ({"mode": "cohort_top_k", "cohort_size": 2, "k": 1, "selector": "random"}, "must be one of"),
        ({"mode": "first_trigger", "selector": "fps"}, "cohort_top_k"),
    ],
    ids=["fps_without_a_cap", "unknown_selector", "fps_without_cohorts"],
)
def test_cohort_selector_settings_are_validated(selection, message):
    with pytest.raises(ValueError, match=message):
        acquisition_settings(dict(SAMPLER, acquisition={"selection": selection}))


def test_cohort_history_is_bounded_while_totals_stay_right():
    pool = CohortPool({"cohort_size": 1, "k": 1})
    cohorts = FINISHED_HISTORY + 5
    for index in range(cohorts):
        name = f"mol-{index}"
        pool.admit(member(name), model_id=0)
        pool.record(returned(name, "eligible", [candidate(name, 1, 1.0)]))
        assert len(pool.ready()) == 1
    assert len(pool.finished) == FINISHED_HISTORY
    assert pool.status()["finished"] == cohorts
    assert pool.status()["selected"] == cohorts


def test_each_state_keeps_its_own_cohort_model():
    pool = CohortPool(dict(cohort_size=2, k=1, group_by_selected_state=True))
    items = []
    for name, state, model, expected in [("a", 0, 0, 0), ("b", 1, 1, 1), ("c", 0, 2, 0), ("d", 1, 2, 1)]:
        molecule = member(name)
        molecule.update_metadata(dict(selected_state=state, trajectory_outcome="completed"))
        assert pool.admit(molecule, model) == expected
        items.append(molecule)
    for molecule in reversed(items):
        pool.record(molecule)
    assert pool.ready() == []
    assert {(c["selected_state"], c["model_id"]) for c in pool.finished} == {(0, 0), (1, 1)}
    assert pool._open == {}
    with pytest.raises(ValueError, match="resolved"):
        pool.admit(member("missing"), 3)
