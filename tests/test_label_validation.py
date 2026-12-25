"""Invalid QM labels are marked unconverged before they're counted, and can't be stored."""

import json
import re
from pathlib import Path

import h5py
import numpy as np
import pytest
from parsl import python_app

from alframework.tools.label_validation import screen_labels
from alframework.tools.restarts import HeldLabels
from alframework.tools.data_shards import store_current_data
from alframework.tools.label_validation import system_checker
from tests.helpers.driver import MODEL_PATTERN, run_alf_driver
from tests.helpers.labels import PROPERTIES, labeled_h2


def corrupt(molecule, properties, damage):
    """Damage one part of a label; ``unit`` makes the energy overflow only once its multiplier is applied."""
    results = molecule.qm_results
    if damage in ("nan energy", "inf energy"):
        results["energy"] = np.nan if damage.startswith("nan") else np.inf
    elif damage in ("nan force", "inf force"):
        results["forces"][0, 0] = np.nan if damage.startswith("nan") else np.inf
    elif damage == "positions":
        molecule.atoms.positions[0, 0] = np.inf
    elif damage == "cell":
        molecule.atoms.cell[0, 0] = np.nan
    elif damage == "missing forces":
        del results["forces"]
    elif damage == "forces for one atom":
        results["forces"] = np.zeros((1, 3))
    elif damage == "two force components":
        results["forces"] = np.zeros((2, 2))
    elif damage == "components by atoms":
        results["forces"] = np.zeros((3, 2))
    elif damage == "energy array":
        results["energy"] = np.zeros(2)
    elif damage == "unit":
        results["energy"] = 1e308
        properties["energy"] = ["energy", "system", 1e308]


#: Each kind of damage, with the reason a label is refused for it.
DAMAGE = {"nan energy": "'energy' is nonfinite", "inf energy": "'energy' is nonfinite",
          "nan force": "'forces' is nonfinite", "inf force": "'forces' is nonfinite",
          "positions": "Nonfinite coordinates", "cell": "Nonfinite coordinates or cell",
          "missing forces": "Missing required label property 'forces'",
          "forces for one atom": r"must have shape \(atoms, 3\)", "two force components": r"must have shape \(atoms, 3\)",
          "components by atoms": r"must have shape \(atoms, 3\)",
          "energy array": r"must be a scalar; received shape \(2,\)", "unit": "'energy' is nonfinite after unit conversion"}


@pytest.mark.parametrize("damage", DAMAGE)
def test_an_invalid_label_is_held_unconverged_and_its_sibling_is_stored(tmp_path, damage):
    good, bad = labeled_h2("good"), labeled_h2("bad")
    properties = dict(PROPERTIES)
    corrupt(bad, properties, damage)
    screen_labels([good, bad], properties)
    assert good.check_convergence() and not bad.check_convergence()
    assert bad.metadata["qm_error"].startswith("Invalid label:")
    assert re.search(DAMAGE[damage], bad.metadata["qm_error"]), bad.metadata["qm_error"]
    held = HeldLabels(tmp_path / "held")
    held.hold([good, bad])
    assert held.successful() == 2 and held.converged() == 1
    assert store_current_data(str(tmp_path / "valid.h5"), held.iter_results(held.pieces()), properties) == 1


@pytest.mark.parametrize("damage", DAMAGE)
def test_storing_an_invalid_label_directly_fails_and_writes_nothing(tmp_path, damage):
    bad = labeled_h2("bad")
    properties = dict(PROPERTIES)
    corrupt(bad, properties, damage)
    with pytest.raises(ValueError, match=DAMAGE[damage]):
        store_current_data(str(tmp_path / "invalid.h5"), [bad], properties)
    assert not (tmp_path / "invalid.h5").exists()


def test_numpy_scalars_and_array_valued_system_properties_are_valid():
    molecule = labeled_h2("valid")
    molecule.qm_results.update(energy=np.float64(-1), dipole=np.ones(3), quadrupole=np.eye(3))
    properties = dict(PROPERTIES, dipole=["dipole", "system", 1], quadrupole=["quadrupole", "system", 1])
    screen_labels([molecule], properties)
    assert molecule.check_convergence() and system_checker(molecule)


def test_an_unconverged_result_is_kept_without_checking_it():
    molecule = labeled_h2("failed", converged=False)
    molecule.update_atoms(None)
    molecule.qm_results.clear()
    assert screen_labels([molecule], PROPERTIES) == [molecule]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), np.array([np.nan])])
def test_the_builder_check_rejects_nonfinite_results(value):
    molecule = labeled_h2("bad")
    molecule.qm_results["energy"] = value
    assert not system_checker(molecule, kill_on_fail=False, print_error=False)


@pytest.mark.integration
@pytest.mark.slow
def test_a_finite_bootstrap_replaces_an_invalid_label_and_trains_only_on_valid_data(tmp_path, monkeypatch):
    trained = []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return labeled_h2(moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        if molecule_object.get_moleculeid().endswith("0000000000"):
            molecule_object.qm_results["energy"] = np.nan
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id, h5_dir):
        shards = list(Path(h5_dir).glob("*.h5"))
        assert shards, "training was given no shards to check"
        for shard in shards:
            with h5py.File(shard) as handle:
                assert all(np.isfinite(group["energy"][()]).all() for group in handle.values())
        trained.append(current_training_id)
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True], current_training_id

    run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=qm, ml=ml,
                   bootstrap_set=2, finite_bootstrap=True, bootstrap_spares=1, parallel_samplers=2,
                   target_queued_QM=2, save_h5_threshold=0, maximum_stored_labels=2, poll_interval=0.01)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["lifetime_stored_labels"] == 2 and trained == [0]


@pytest.mark.parametrize("properties, message", [
    (dict(PROPERTIES, forces=["forces", "system", 1.0]), "holds forces, so its scope is atomic"),
    (dict(PROPERTIES, energy=["energy", "atom", 1.0]), "has scope 'atom'"),
    (dict(PROPERTIES, energy=["energy", "system"]), r"must be \[dataset name, scope, multiplier\]"),
    (dict(PROPERTIES, energy=["energy", "system", True]), "finite number as its multiplier"),
    (dict(PROPERTIES, energy=["energy", "system", float("nan")]), "finite number as its multiplier"),
    (dict(PROPERTIES, energy=["", "system", 1.0]), "nonempty dataset name"),
    (dict(PROPERTIES, dE01=["dE01", "atomic", 1.0]), "is an energy, so its scope is system"),
    (dict(PROPERTIES, stress=["stress", "atomic", 1.0]), "holds a stress, one per periodic cell"),
    (dict(PROPERTIES, dE1_2=["dE1_2", "system", 1.0]), "write 'dE12'"),
    ({}, "nonempty dictionary"),
    (dict(PROPERTIES, forces=["coordinates", "atomic", 1.0]), "'coordinates', a dataset ALF writes itself"),
    (dict(PROPERTIES, energy=["Species", "system", 1.0]), "a dataset ALF writes itself"),
    ({"E0": ["energy", "system", 1.0], "E1": ["energy", "system", 1.0]}, "both store their values as 'energy'"),
])
def test_a_properties_list_that_cant_be_stored_stops_alf_at_startup(properties, message):
    from alframework.tools.label_validation import check_properties_list
    with pytest.raises(ValueError, match=message):
        check_properties_list(properties)


@pytest.mark.parametrize("properties, message", [
    (dict(PROPERTIES, forces=["coordinates", "atomic", 1.0]), "a dataset ALF writes itself"),
    ({"energy": ["energy", "system", 1.0], "E1": ["energy", "system", 1.0]}, "both store their values"),
], ids=["forces_as_coordinates", "two_energies_as_energy"])
def test_the_shard_writer_refuses_a_properties_list_that_would_overwrite_data(tmp_path, properties, message):
    """A one-frame shard is where a duplicate name would replace data silently, so it's the case checked."""
    molecule = labeled_h2("h2")
    molecule.qm_results["E1"] = -0.5
    shard = tmp_path / "data-0000.h5"
    with pytest.raises(ValueError, match=message):
        store_current_data(str(shard), [molecule], properties)
    assert not shard.exists() and not list(tmp_path.iterdir())


COUPLINGS = dict(PROPERTIES, nacs=["nacs", "pair_atomic", 1.0])


def coupled_h2(name, pairs="good"):
    """An H2 label with one coupling vector; ``pairs`` damages its pair index."""
    molecule = labeled_h2(name)
    molecule.qm_results["nacs"] = np.zeros((1, 2, 3))
    index = {"good": [[0, 1]], "reversed": [[1, 0]], "too many": [[0, 1], [0, 2]]}.get(pairs)
    if index is not None:
        molecule.update_metadata({"nac_pairs": np.array(index)})
    return molecule


@pytest.mark.parametrize("pairs, message", [("reversed", "ordered low to high"),
                                            ("too many", "lists 2 pairs, but 'nacs' has 1"),
                                            ("missing", "needs the labeler to record 'nac_pairs'")])
def test_a_bad_coupling_pair_index_is_screened_out_and_its_sibling_is_stored(tmp_path, pairs, message):
    good, bad = coupled_h2("good"), coupled_h2("bad", pairs)
    screen_labels([good, bad], COUPLINGS)
    assert good.check_convergence() and not bad.check_convergence()
    assert message in bad.get_metadata()["qm_error"]
    shard = tmp_path / "data-0000.h5"
    assert store_current_data(str(shard), [good, bad], COUPLINGS) == 1
    with h5py.File(shard) as handle:
        group, = handle.values()
        assert [value.decode() for value in group["_id"][()]] == ["good"]
        np.testing.assert_array_equal(group["nac_pairs"][()], [[0, 1]])


def test_a_coupling_must_have_one_vector_per_atom_and_pair():
    molecule = coupled_h2("flat")
    molecule.qm_results["nacs"] = np.zeros((1, 2, 2))
    screen_labels([molecule], COUPLINGS)
    assert "must have shape [pairs, 2, 3]" in molecule.get_metadata()["qm_error"]


def test_the_startup_checks_include_the_properties_list(tmp_path):
    from alframework.tools.preflight import check_workflow
    master = {"properties_list": dict(PROPERTIES, forces=["forces", "system", 1.0]), "h5_dir": str(tmp_path / "h5"),
              "h5_path": str(tmp_path / "h5" / "data-{:04d}.h5"), "status_path": str(tmp_path / "status.json"),
              "model_path": str(tmp_path / "model-{:04d}")}
    with pytest.raises(ValueError, match="holds forces, so its scope is atomic"):
        check_workflow(master, {}, {}, {}, {})


def test_the_properties_lists_the_examples_ship_pass_the_startup_check():
    from alframework.tools.label_validation import check_properties_list
    root = Path(__file__).resolve().parents[1] / "examples"
    checked = 0
    for path in sorted(root.glob("*/master_config*.json")):
        properties = json.loads(path.read_text()).get("properties_list")
        if properties is not None:
            check_properties_list(properties)
            checked += 1
    assert checked >= 15, "every example's properties_list is checked"


def test_multi_digit_gaps_pass_the_startup_check():
    from alframework.tools.label_validation import check_properties_list
    states = {f"E{n}": [f"E{n}", "system", 1.0] for n in range(11)}
    check_properties_list(dict(states, dE01=["dE01", "system", 1.0], dE0_10=["dE0_10", "system", 1.0]))


@pytest.mark.parametrize("key, value", [("energy", np.array([-1.0])), ("energy", np.array([[-1.0]])),
                                        ("dE0_10", np.zeros(2))])
def test_an_energy_or_gap_must_be_a_scalar(key, value):
    molecule = labeled_h2("shaped")
    molecule.qm_results[key] = value
    screen_labels([molecule], dict(PROPERTIES, **{key: [key, "system", 1.0]}))
    assert not molecule.check_convergence() and "must be a scalar" in molecule.metadata["qm_error"]


def test_a_nonfinite_result_nobody_stores_keeps_the_label(tmp_path):
    molecule = labeled_h2("good")
    molecule.qm_results["magmoms"] = np.full(2, np.nan)
    screen_labels([molecule], PROPERTIES)
    assert molecule.check_convergence()
    assert store_current_data(str(tmp_path / "data.h5"), [molecule], PROPERTIES) == 1


@pytest.mark.parametrize("multiplier", [2, 2.0])
def test_a_system_property_returned_as_a_list_stores_like_an_array(tmp_path, multiplier):
    molecule = labeled_h2("dipole")
    molecule.qm_results["dipole"] = [1.0, 2.0, 3.0]
    properties = dict(PROPERTIES, dipole=["dipole", "system", multiplier])
    screen_labels([molecule], properties)
    store_current_data(str(tmp_path / "data.h5"), [molecule], properties)
    with h5py.File(tmp_path / "data.h5") as handle:
        np.testing.assert_allclose(handle["H02"]["dipole"][()], [[2.0, 4.0, 6.0]])


STRESS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) * 1e-3


@pytest.mark.parametrize("pbc, stress, message", [
    (False, STRESS, r"defined for fully periodic cells, and this structure has pbc \[False, False, False\]"),
    (True, np.diag(STRESS[:3]), r"must have shape \(6,\), in ASE's Voigt order"),
    (True, STRESS[:3], r"must have shape \(6,\)"),
], ids=["nonperiodic", "full_tensor", "three_components"])
def test_a_stress_label_is_a_voigt_vector_of_a_periodic_cell(tmp_path, pbc, stress, message):
    properties = dict(PROPERTIES, stress=["stress", "system", 1.0])
    good, bad = labeled_h2("good", pbc=True), labeled_h2("bad", pbc=pbc)
    good.qm_results["stress"], bad.qm_results["stress"] = STRESS, stress
    screen_labels([good, bad], properties)
    assert good.check_convergence() and not bad.check_convergence()
    assert re.search(message, bad.metadata["qm_error"]), bad.metadata["qm_error"]
    assert "drop 'stress' from properties_list" in bad.metadata["qm_error"] or pbc
    assert store_current_data(str(tmp_path / "stress.h5"), [good], properties) == 1
    with h5py.File(tmp_path / "stress.h5", "r") as handle:
        groups = list(handle)
        assert len(groups) == 1
        np.testing.assert_array_equal(handle[groups[0]]["stress"][()], STRESS[None])
