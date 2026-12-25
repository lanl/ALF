"""HIPPYNN interface: loading checkpoints, the database adapter, multi-state training, and filtering
training data.

Sections below follow that order. Many tests skip without HIPPYNN, and some train small real models
on CPU.
"""

import hashlib
import inspect
import json
import shutil
import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
from ase import Atoms, units

from alframework.ml_interfaces.hippynn import interface as ml
from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_calculator, HIPNN_ASE_load_ensemble
from alframework.tools.excited_state_schema import derive_gap_property_table
from tests.helpers.molecules import WATER


def _properties(with_gap=False):
    properties = {
        "E0": ["E0", "system", 1.0],
        "F0": ["F0", "atomic", 1.0],
        "E1": ["E1", "system", 1.0],
        "F1": ["F1", "atomic", 1.0],
    }
    if with_gap:
        properties["dE01"] = ["dE01", "system", 1.0]
    return properties


def _config(**overrides):
    config = {
        "n_models": 2,
        "cell_key": None,
        "train_forces": True,
        "network_choice": 0,
        "valid_size": 0.2,
        "test_size": 0.2,
        "device_string": "cpu",
        "exports": {"pdf": False, "png": False, "csv": False},
    }
    config.update(overrides)
    return config


def _write_group(
    path: Path,
    name: str,
    *,
    species=("H", "O"),
    count=3,
    missing=None,
    nonfinite=None,
):
    mode = "a" if path.exists() else "w"
    with h5py.File(path, mode) as store:
        group = store.create_group(name)
        values = {
            "species": np.asarray(species, dtype="S2"),
            "coordinates": np.arange(
                count * len(species) * 3,
                dtype=float,
            ).reshape(count, len(species), 3),
            "E0": np.linspace(-2.0, -1.0, count),
            # Forces differ on every frame, atom, axis and state.
            "F0": 0.01 * np.arange(count * len(species) * 3, dtype=float).reshape(count, len(species), 3),
            "E1": np.linspace(-1.5, -0.5, count),
            "F1": 1.0 + 0.01 * np.arange(count * len(species) * 3, dtype=float).reshape(count, len(species), 3),
            "dE01": np.full(count, 0.5),
        }
        if nonfinite is not None:
            values[nonfinite] = np.asarray(values[nonfinite]).copy()
            values[nonfinite].reshape(-1)[0] = np.nan
        for key, value in values.items():
            if key != missing:
                group.create_dataset(key, data=value)


# ---- Deferred imports and checkpoint loading ----


@pytest.mark.slow
def test_importing_the_interface_defers_hippynn():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    assert name.split('.')[0] not in ('torch', 'hippynn'), name
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import alframework.ml_interfaces.hippynn.interface
""",
        ],
        capture_output=True,
        check=True,
    )


@pytest.mark.science
@pytest.mark.slow
def test_trained_hippynn_checkpoints_reload_through_alf(trained_ensemble):
    """Each saved member reloads through HIPPYNN's checkpoint loader, ALF's ASE calculators and ALF's batched
    evaluator, and the two ALF loaders give that member's own predictions."""
    import torch

    from alframework.ml_interfaces.hippynn.compat import checkpoints

    members = sorted(trained_ensemble.glob("model-*"))
    assert [m.name for m in members] == ["model-00", "model-01"]
    for directory in members:
        bundle = checkpoints().load_checkpoint(str(directory / "experiment_structure.pt"),
                                               str(directory / "best_checkpoint.pt"), restart_db=True,
                                               map_location="cpu")
        assert bundle["database"].coordinates_key == "coordinates"
    calculators = HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu")
    assert len(calculators) == len(members)
    atoms = WATER.copy()
    inputs = (torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.positions, dtype=torch.float32),
              torch.zeros(1, 3, 3), torch.zeros(3, dtype=torch.bool), [len(atoms)])
    energies, forces = ml.load_hippynn_batched_ensemble(str(trained_ensemble), device="cpu").evaluate(*inputs)
    assert tuple(energies.shape) == (len(members), 1)
    for index, calculator in enumerate(calculators):
        atoms.calc = calculator
        assert atoms.get_potential_energy() == pytest.approx(float(energies[index, 0]), abs=1e-4)
        np.testing.assert_allclose(atoms.get_forces(), forces[index].numpy(), atol=1e-4)
    assert float(energies[0, 0]) != pytest.approx(float(energies[1, 0]), abs=1e-6), "members were trained apart"


@pytest.mark.real_model
@pytest.mark.slow
def test_packed_hippynn_requires_every_member_to_recognize_each_real_atom(tmp_path):
    """A gap in one member's species map must not turn a real atom into padding."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from hippynn.experiment.assembly import TrainingModules
    from hippynn.graphs import GraphModule, inputs, networks, targets
    from tests.helpers.hippynn import TINY_NETWORK

    for index, elements in enumerate(([0, 1, 6, 8], [0, 1, 7, 8])):
        member = tmp_path / f"model-{index:02d}"
        member.mkdir()
        species, positions = inputs.SpeciesNode("Z"), inputs.PositionsNode("R")
        network = networks.Hipnn("hipnn", (species, positions),
                                 module_kwargs=dict(TINY_NETWORK, possible_species=elements))
        energy = targets.HEnergyNode("henergy", network).system_energy
        energy.db_name = "energy"
        graph = GraphModule([species, positions], [energy])
        torch.save(dict(training_modules=TrainingModules(graph, None, None)), member / "experiment_structure.pt")
        torch.save(graph.state_dict(), member / "best_model.pt")

    ensemble = ml.load_hippynn_batched_ensemble(tmp_path, device="cpu")
    atoms = WATER[:2] + WATER
    numbers = torch.tensor(atoms.numbers)
    batch = (numbers, torch.tensor(atoms.positions), torch.zeros(2, 3, 3), torch.zeros(3, dtype=torch.bool), [2, 3])
    energies, forces = ensemble.evaluate(*batch)
    assert energies.shape == (2, 2) and forces.shape == (2, 5, 3)
    with pytest.raises(ValueError, match="periodic boundary flags"):
        ensemble.evaluate(*batch[:3], None, batch[-1])
    with pytest.raises(ValueError, match="fully periodic or nonperiodic"):
        ensemble.evaluate(*batch[:3], [True, True, False], batch[-1])
    # The shorter molecule needs padding inside the graph. The caller supplies only real atoms.
    for number in (6, 7, 9, 0, -1):
        numbers[-1] = number
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            ensemble.evaluate(*batch)


@pytest.mark.slow
@pytest.mark.parametrize("use_ensemble", [False, True], ids=["member", "ensemble"])
def test_hippynn_ase_rejects_unsupported_atoms_even_after_a_valid_prediction(trained_ensemble, use_ensemble):
    from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator

    atoms = WATER.copy()
    members = HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu")
    atoms.calc = MLMD_calculator(members) if use_ensemble else members[0]
    assert np.isfinite(atoms.get_potential_energy())
    for number in (6, 9, 0, -1):
        atoms.numbers[-1] = number
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            atoms.calc.calculate(atoms, ["energy", "forces"])
        # A retry through ASE must not reuse results from the valid structure.
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            atoms.get_potential_energy()
        with pytest.raises(ValueError, match=f"atomic numbers.*{number}"):
            atoms.get_forces()


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("hipnn_order", ["scalar", "vector", "hiphop"])
def test_ground_state_training_builds_each_hipnn_order(tmp_path, hipnn_order):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    member = train_tiny_member(tmp_path, hipnn_order)
    calculator = HIPNN_ASE_calculator(str(member), energy_key="energy", device="cpu")
    atoms = WATER.copy()
    atoms.calc = calculator
    assert np.isfinite(atoms.get_potential_energy()) and np.isfinite(atoms.get_forces()).all()
    network = {"scalar": "Hipnn(", "vector": "HipnnVec(", "hiphop": "HipHopnnModule("}[hipnn_order]
    assert network in repr(calculator.module)
    # valid_size and test_size 0.25 are fractions of all 16 frames.
    summary = json.loads((member / "training_summary.json").read_text())
    assert summary["split_counts"] == {"train": 8, "valid": 4, "test": 4}


@pytest.mark.real_model
@pytest.mark.slow
def test_a_ground_state_member_with_nonfinite_parameters_fails_though_hippynn_reports_it_complete(
        tmp_path, monkeypatch):
    """HIPPYNN keeps a first epoch whose loss is NaN as the best one, and still logs that training completed."""
    pytest.importorskip("hippynn")
    import hippynn.experiment
    import torch

    from tests.helpers.hippynn import train_tiny_member

    setup_and_train = hippynn.experiment.setup_and_train

    def diverged(**kwargs):
        tracker = setup_and_train(**kwargs)
        with torch.no_grad():
            next(p for p in kwargs["training_modules"].model.parameters() if p.is_floating_point()).fill_(float("nan"))
        return tracker

    monkeypatch.setattr(hippynn.experiment, "setup_and_train", diverged)
    with pytest.raises(RuntimeError, match="nonfinite model parameters"):
        train_tiny_member(tmp_path, epochs=1)
    assert "Training complete" in (tmp_path / "model-00" / "training_log.txt").read_text()


def test_a_missing_lammps_stops_training_that_should_write_a_lammps_model_before_it_starts(tmp_path, monkeypatch):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    monkeypatch.setitem(sys.modules, "hippynn.interfaces.lammps_interface", None)
    with pytest.raises(ImportError, match="build_lammps_pickle .*LAMMPS's Python ML-IAP package.*set it to false"):
        train_tiny_member(tmp_path, build_lammps_pickle=True)
    assert not (tmp_path / "model-00" / "training_log.txt").exists()


@pytest.fixture(scope="module")
def first_is_interacting_members(tmp_path_factory):
    """Two tiny members trained with ``first_is_interacting``, on the same data shifted by 0 and -1000 eV."""
    pytest.importorskip("hippynn")
    import torch

    from tests.helpers.hippynn import train_tiny_member

    members = {}
    for shift in (0.0, -1000.0):
        torch.manual_seed(5)
        np.random.seed(5)
        directory = tmp_path_factory.mktemp(f"shift{shift:+.0f}")
        members[shift] = train_tiny_member(directory, energy_shift=shift, first_is_interacting=True)
    return members


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.slow
def test_a_hippynn_member_trained_with_first_is_interacting_predicts_total_energies(first_is_interacting_members):
    """The per-species reference energies fitted for ``first_is_interacting`` stay in the saved model, so shifting
    every training energy shifts what the reloaded member predicts by the same amount and leaves forces alone."""
    import torch
    from ase.build import molecule

    water = molecule("H2O")
    inputs = (torch.as_tensor(water.numbers), torch.as_tensor(water.positions, dtype=torch.float32),
              torch.zeros(1, 3, 3), torch.zeros(3, dtype=torch.bool), [len(water)])
    predictions = {}
    for shift, member in first_is_interacting_members.items():
        water.calc = HIPNN_ASE_calculator(str(member), device="cpu")
        energies, forces = ml.load_hippynn_batched_ensemble(str(member.parent), device="cpu").evaluate(*inputs)
        # The same model through two loaders: float32 rounding at energies near 1000 eV, not training noise.
        assert float(energies[0, 0]) == pytest.approx(water.get_potential_energy(), abs=1e-3)
        predictions[shift] = water.get_potential_energy(), water.get_forces()
    assert predictions[-1000.0][0] - predictions[0.0][0] == pytest.approx(-1000.0, abs=0.5)
    np.testing.assert_allclose(predictions[-1000.0][1], predictions[0.0][1], atol=0.05)


@pytest.mark.real_model
@pytest.mark.slow
def test_loading_a_hippynn_member_trained_without_its_reference_energies_warns(first_is_interacting_members):
    """Members an older ALF trained with ``first_is_interacting`` have an energy head without the per-species term."""
    import warnings

    from hippynn.graphs import get_subgraph

    member = first_is_interacting_members[0.0]
    model = ml.load_hippynn_checkpoint_model(member)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ml.warn_without_reference_energy(model, member)
    head = next(node for node in get_subgraph(model.nodes_to_compute) if node.name == "node_HEnergy")
    head.torch_module.first_is_interacting = True
    with pytest.warns(UserWarning, match="dropped its per-species reference energies"):
        ml.warn_without_reference_energy(model, member)


@pytest.mark.real_model
@pytest.mark.slow
def test_ground_state_training_reads_any_energy_key(tmp_path):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    member = train_tiny_member(tmp_path, energy_key="total_energy", epochs=1)
    assert "Training complete" in (member / "training_log.txt").read_text()

    # The samplers' loaders find the energy by the key the member was trained with.
    import torch
    from ase.build import molecule

    water = molecule("H2O")
    [calculator] = ml.HIPNN_ASE_load_ensemble(str(tmp_path), device="cpu")
    water.calc = calculator
    inputs = (torch.as_tensor(water.numbers), torch.as_tensor(water.positions, dtype=torch.float32), torch.zeros(1, 3, 3),
              torch.zeros(3, dtype=torch.bool), [len(water)])
    batched = ml.load_hippynn_batched_ensemble(str(tmp_path), device="cpu")
    energies, forces = batched.evaluate(*inputs)
    assert float(energies[0, 0]) == pytest.approx(water.get_potential_energy(), abs=1e-4)
    np.testing.assert_allclose(forces[0].numpy(), water.get_forces(), atol=1e-4)
    # A member without the named force output gets the gradient of its energy.
    _, gradient = ml.load_hippynn_batched_ensemble(str(tmp_path), device="cpu", force_key="no_forces").evaluate(*inputs)
    np.testing.assert_allclose(gradient.numpy(), forces.numpy(), atol=1e-5)


def test_hippynn_ground_state_training_refuses_labels_declared_in_units_other_than_ev(tmp_path):
    """ALF's HIPPYNN calculators and engines take the model's energies as eV and forces as eV/Å, in the run's labels
    and in an external test set's."""
    from alframework.tools.data_shards import store_current_data
    from tests.helpers.labels import PROPERTIES, labeled_h2

    master = {"properties_list": {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}}
    ml.validate_ground_state_training_config({}, {**master, "label_units": {"energy": "eV", "forces": "eV/A"}})
    ml.validate_ground_state_training_config({}, master)
    with pytest.raises(ValueError, match="label_units\\['energy'\\] is 'kcal/mol'"):
        ml.validate_ground_state_training_config({}, {**master, "label_units": {"energy": "kcal/mol"}})
    store_current_data(str(tmp_path / "data-0000.h5"), [labeled_h2("a")], PROPERTIES, label_units={"energy": "Hartree"})
    with pytest.raises(ValueError, match="data-0000.h5: 'energy' declares units 'Hartree', but the trainer works in eV"):
        ml.validate_ground_state_training_config({"h5_test_dir": str(tmp_path)}, master)


STRESS_MASTER = {"properties_list": {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0],
                                     "stress": ["sigma", "system", 1.0]}}


@pytest.mark.parametrize("ML_config, master, message", [
    ({"stress_key": "sigma"}, STRESS_MASTER, "stress_key is 'sigma', but cell_key is not set"),
    ({"stress_key": "stress", "cell_key": "cell"}, STRESS_MASTER,
     "properties_list stores no stress under that name; add \"stress\": \\[\"stress\", \"system\", 1.0\\]"),
    ({"stress_key": "sigma", "cell_key": "cell"},
     {**STRESS_MASTER, "label_units": {"sigma": "GPa"}}, "label_units\\['sigma'\\] is 'GPa'.*eV/Å³"),
], ids=["no_cell", "not_a_stored_stress", "gpa"])
def test_hippynn_stress_training_is_checked_at_startup(ML_config, master, message):
    ml.validate_ground_state_training_config({"stress_key": "sigma", "cell_key": "cell"},
                                             {**STRESS_MASTER, "label_units": {"sigma": "eV/Å^3"}})
    with pytest.raises(ValueError, match=message):
        ml.validate_ground_state_training_config(ML_config, master)


def test_train_hipnn_model_takes_its_stress_settings_by_keyword_only():
    """The stress settings came after positional ones such as hipnn_order; a positional call must keep its meaning."""
    parameters = inspect.signature(ml.train_HIPNN_model).parameters
    stress = [name for name in parameters if "stress" in name]
    assert stress == ["stress_key", "stress_mae_loss_weight", "stress_rmse_loss_weight"]
    assert all(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in stress)
    assert list(parameters).index("hipnn_order") == 13


def test_hippynn_stress_targets_are_full_tensors_of_right_handed_cells():
    """HIPPYNN predicts a 3x3 stress, and divides by det(cell), so a left-handed cell would flip its sign."""
    torch = pytest.importorskip("torch")
    cells = torch.stack([torch.eye(3) * 5.0, torch.tensor([[5.0, 0, 0], [1.0, 6.0, 0], [0, 0, 7.0]])])
    arrays = {"stress": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]]),
              "cell": cells}
    ml.full_stress_targets(arrays, "stress", "cell")
    # ASE's Voigt order is xx, yy, zz, yz, xz, xy.
    expected = np.array([[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]])
    np.testing.assert_array_equal(arrays["stress"].numpy(), np.stack([expected, -expected]))
    assert arrays["stress"].dtype == torch.float32
    left = {"stress": torch.zeros(2, 6), "cell": cells[:, [1, 0, 2]]}
    with pytest.raises(ValueError, match="2 of 2 frames have a left-handed or singular 'cell'"):
        ml.full_stress_targets(left, "stress", "cell")
    with pytest.raises(ValueError, match=r"stored as \(frames, 6\).*shape \(2, 3, 3\)"):
        ml.full_stress_targets({"stress": torch.zeros(2, 3, 3), "cell": cells}, "stress", "cell")


def training_modules_and_data(directory, monkeypatch, **options):
    """What ALF's ground-state trainer hands HIPPYNN for a tiny water member: the assembled model and losses, and the
    prepared database. It stops there, so no optimizer steps or checkpoint are needed."""
    import hippynn.experiment

    from tests.helpers.hippynn import train_tiny_member

    class Prepared(Exception):
        pass

    def capture(training_modules, database, **_):
        raise Prepared(training_modules, database)

    monkeypatch.setattr(hippynn.experiment, "setup_and_train", capture)
    with pytest.raises(Prepared) as result:
        train_tiny_member(directory, **options)
    return result.value.args


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.parametrize("electrostatics", [False, True], ids=["energy_model", "charge_model"])
def test_hippynn_trains_forces_as_the_downhill_slope_of_the_energy(tmp_path, monkeypatch, electrostatics):
    """The output compared with the force labels is minus the gradient of the output compared with the energies, which
    for a model with charges includes their Coulomb energy."""
    pytest.importorskip("hippynn")
    import torch

    torch.manual_seed(0)
    modules, database = training_modules_and_data(tmp_path, monkeypatch, electrostatics=electrostatics)
    model, train = modules.model, database.splits["train"]
    inputs = {node.db_name: train[node.db_name] for node in model.input_nodes}
    positions = inputs["coordinates"] = inputs["coordinates"].clone().requires_grad_()
    outputs = dict(zip([node.db_name for node in model.nodes_to_compute], model(*inputs.values())))
    [gradient] = torch.autograd.grad(outputs["energy"].sum(), positions)
    # HIPPYNN gives one row per atom, and every frame has three. An untrained model's slope can be small, so compare
    # in units of the largest component.
    largest = gradient.abs().max()
    assert largest > 0
    torch.testing.assert_close(outputs["forces"].reshape(gradient.shape) / largest, -gradient / largest)


@pytest.mark.real_model
def test_hippynn_trains_on_energies_per_real_atom_when_frames_differ_in_size(tmp_path, monkeypatch):
    """The smaller frames are padded, and the padding is no atom, in the split of the shards and in a separate test
    set."""
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import write_water_shard

    write_water_shard(tmp_path / "heldout", frames=2, energy_shift=-6.0, hydroxyl=True)
    _, database = training_modules_and_data(tmp_path, monkeypatch, energy_shift=-6.0, hydroxyl=True,
                                            h5_test_dir=str(tmp_path / "heldout"))
    for split in (database.splits["train"], database.splits["test"]):
        hydroxyl = split["species"][:, 2] == 0
        assert 0 < hydroxyl.sum() < len(hydroxyl)
        for frames, atoms in ((hydroxyl, 2), (~hydroxyl, 3)):
            np.testing.assert_allclose(split["energyperatom"][frames], split["energy"][frames] / atoms, rtol=1e-6)


@pytest.mark.real_model
@pytest.mark.parametrize("option", [{"remove_high_energy_cut": 2.0}, {"remove_high_energy_std": 3.0}],
                         ids=["cut", "std"])
def test_hippynn_energy_filters_find_the_wrong_label_when_frames_differ_in_size(tmp_path, monkeypatch, option):
    """Waters lie 20 eV below hydroxyls, and one hydroxyl is mislabeled by 5 eV, which leaves its total energy between
    them: the closest to their mean."""
    pytest.importorskip("hippynn")
    from tests.helpers import hippynn as helpers

    write = helpers.write_water_shard

    def mislabeled(directory, **options):
        write(directory, **options)
        with h5py.File(directory / "data.h5", "a") as shard:
            shard["water/energy"][:] -= 2080.0
            shard["hydroxyl/energy"][:] -= 2060.0
            shard["hydroxyl/energy"][3] -= 5.0

    monkeypatch.setattr(helpers, "write_water_shard", mislabeled)
    _, database = training_modules_and_data(tmp_path, monkeypatch, hydroxyl=True, **option)
    [removed] = [name for name in database.splits if name.startswith("failed")]
    np.testing.assert_allclose(database.splits[removed]["energy"].reshape(-1), [-2064.1], atol=0.3)
    assert sum(len(database.splits[name]["energy"]) for name in ("train", "valid", "test")) == 31


@pytest.mark.real_model
@pytest.mark.science
def test_hippynn_trains_with_both_stress_loss_weights(tmp_path, monkeypatch):
    """The stress weights must affect the optimized loss and its gradient, even if validation logs both metrics."""
    pytest.importorskip("hippynn")
    import torch

    modules, _ = training_modules_and_data(tmp_path, monkeypatch, cell=6.0, stress=True, stress_mae_loss_weight=9.0,
                                           stress_rmse_loss_weight=15.0)
    [stress] = [node for node in modules.model.nodes_to_compute if node.db_name == "stress"]
    # Set all other errors and regularizers to zero. The nine stress entries have MAE 7/9 and RMSE 5/3.
    predicted = torch.diag(torch.tensor([3.0, -4.0, 0.0]))[None].requires_grad_()
    values = {"species": torch.tensor([[8, 1, 1]]), "forces": torch.zeros(1, 3, 3), "stress": torch.zeros(1, 3, 3)}
    inputs = [predicted if node is stress.pred else values.get(node.origin_node.db_name, torch.zeros(1, 1))
              for node in modules.loss.input_nodes]
    [loss] = modules.loss(*inputs)
    assert loss.item() == pytest.approx(7.0 + 25.0)
    [gradient] = torch.autograd.grad(loss, predicted)
    torch.testing.assert_close(gradient, torch.diag(torch.tensor([4.0, -5.0, 0.0]))[None])


def assert_a_zero_error_has_a_zero_gradient(loss, species, shapes):
    """``loss``, a HIPPYNN loss graph, is minimal where every prediction equals its label, for one frame of
    ``species``. ``shapes`` gives the shape of each dataset's labels; everything else in the loss is one zero."""
    import torch

    predictions, inputs = {}, []
    for node in loss.input_nodes:
        name = node.origin_node.db_name
        value = torch.tensor([species]) if name == "species" else torch.zeros(shapes.get(name, (1, 1)))
        if name in shapes and node is node.origin_node.pred:
            if name == "charges":
                value = value.reshape(-1, 1)  # HIPPYNN predicts one row per atom.
            predictions[name] = value.requires_grad_()
        inputs.append(value)
    assert set(predictions) == set(shapes)
    [total] = loss(*inputs)
    assert abs(total.item()) < 1e-6
    total.backward()
    for name, value in predictions.items():
        torch.testing.assert_close(value.grad, torch.zeros_like(value), msg=f"{name} gradient: {value.grad}")


@pytest.mark.real_model
@pytest.mark.science
def test_a_batch_a_hippynn_member_already_fits_exactly_has_a_finite_gradient(tmp_path, monkeypatch):
    """The derivative of a square root is infinite at zero, so one exact batch would make every parameter NaN. A
    batch of one frame gets there: single precision rounds a large total energy to steps of about 1e-3 eV."""
    pytest.importorskip("hippynn")
    modules, _ = training_modules_and_data(tmp_path, monkeypatch, cell=6.0, stress=True, electrostatics=True,
                                           dipole_key="dipole", quadrupole_key="quadrupole")
    assert_a_zero_error_has_a_zero_gradient(modules.loss, [8, 1, 1], {
        "energy": (1, 1), "energyperatom": (1, 1), "forces": (1, 3, 3), "stress": (1, 3, 3), "charges": (1, 3),
        "dipole": (1, 3), "quadrupole": (1, 9)})


@pytest.mark.real_model
@pytest.mark.science
def test_hippynn_fits_the_stored_quadrupole_component_by_component(tmp_path, monkeypatch):
    """HIPPYNN predicts the traceless quadrupole of its charges as nine numbers and compares them with six stored ones,
    in its own order. A member that predicts the labels' charges has no quadrupole error, in the split of the shards
    and in a separate test set."""
    pytest.importorskip("hippynn")
    import torch

    from tests.helpers.hippynn import write_water_shard

    write_water_shard(tmp_path / "heldout", frames=6, charges=True, energy_shift=1.0)
    with h5py.File(tmp_path / "heldout" / "data.h5", "a") as handle:
        handle["water/coordinates"][...] += 0.1 * np.arange(9.0).reshape(3, 3)
        charges, positions = handle["water/charges"][()], handle["water/coordinates"][()]
        # A flattened tensor is accepted too.
        del handle["water/quadrupole"]
        handle["water/quadrupole"] = np.einsum("fa,fai,faj->fij", charges, positions, positions).reshape(-1, 9)
    modules, database = training_modules_and_data(
        tmp_path, monkeypatch, electrostatics=True, quadrupole_key="quadrupole", h5_test_dir=str(tmp_path / "heldout"))
    evaluator = modules.evaluator
    for name in ("train", "test"):
        split = database.splits[name]
        charges, positions = split["charges"].double(), split["coordinates"].double()
        tensor = torch.einsum("fa,fai,faj->fij", charges, positions, positions)
        traceless = tensor - torch.eye(3) * torch.einsum("fii->f", tensor)[:, None, None] / 3
        if name == "test":
            assert traceless.abs().amax(dim=0).min() > 0.02, "every component must count"
        predicted = traceless.reshape(-1, 9).float()

        def quadrupole_mae(predicted):
            values = {"quadrupole": predicted, "charges": split["charges"].reshape(-1, 1)}
            inputs = []
            for item in evaluator.loss.input_nodes:
                key = item.origin_node.db_name
                value = split.get(key, torch.zeros(1, 1))
                inputs.append(values.get(key, value) if item is item.origin_node.pred else value)
            return evaluator.loss(*inputs)[evaluator.loss_names.index("QuadrupoleMAE")].item()

        assert quadrupole_mae(predicted) < 1e-6
        predicted[:, [1, 3]] += 0.9  # XY and YX: two of nine components
        assert quadrupole_mae(predicted) == pytest.approx(0.2, abs=1e-5)


def test_a_quadrupole_that_isnt_a_tensor_is_refused():
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([[[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 10.0]]])
    # XX, YY, ZZ, XY, XZ, YZ, with a third of the trace, 5, off the diagonal's three.
    expected = torch.tensor([[-4.0, -1.0, 5.0, 2.0, 3.0, 5.0]])
    torch.testing.assert_close(ml.packed_quadrupoles(tensor, "quadrupole"), expected)
    torch.testing.assert_close(ml.packed_quadrupoles(tensor.reshape(1, 9), "quadrupole"), expected)
    with pytest.raises(ValueError, match=r"quadrupole_key 'moments' .*\(frames, 3, 3\).*shape \(1, 6\)"):
        ml.packed_quadrupoles(torch.zeros(1, 6), "moments")


@pytest.fixture(scope="module", params=[
    pytest.param(False, id="short_range", marks=pytest.mark.real_model),
    pytest.param(True, id="electrostatics", marks=pytest.mark.real_model),
])
def stress_member(tmp_path_factory, request):
    """One tiny periodic water member trained on energies, forces and stress, built through each of the trainer's two
    energy graphs: short range alone, and with predicted charges and their Coulomb energy."""
    pytest.importorskip("hippynn")
    import torch

    from tests.helpers.hippynn import train_tiny_member

    torch.manual_seed(11)
    np.random.seed(11)
    return train_tiny_member(tmp_path_factory.mktemp("stress"), cell=6.0, stress=True, epochs=2,
                             electrostatics=request.param)


def _dense_triclinic_water():
    """A water in a skewed cell small enough that it interacts with its periodic images."""
    atoms = WATER.copy()
    atoms.set_cell([[3.2, 0.3, 0.0], [0.2, 3.0, 0.1], [0.0, 0.4, 3.3]])
    atoms.pbc = True
    atoms.positions += [1.1, 1.3, 1.5]
    return atoms


def _trained_energy_and_stress(member, dtype):
    """A function of structures and a deformation giving the energies and Voigt stresses of ``member``'s trained graph,
    the outputs training fits, for the structures as one batch, with positions and cell both multiplied by the
    deformation. Given one structure, it gives one energy and one stress."""
    import torch
    from ase.stress import full_3x3_to_voigt_6_stress
    from hippynn.graphs import GraphModule

    from alframework.ml_interfaces.hippynn.compat import checkpoints

    model = checkpoints().load_checkpoint(str(member / "experiment_structure.pt"),
                                          str(member / "best_checkpoint.pt"), map_location="cpu")[
        "training_modules"].model
    [energy] = [node for node in model.nodes_to_compute if node.db_name == "energy"]
    [stress] = [node for node in model.nodes_to_compute if node.db_name == "stress"]
    graph = GraphModule(model.input_nodes, [energy, stress]).to(dtype)

    def evaluate(structures, deformation=np.eye(3)):
        batch = [structures] if isinstance(structures, Atoms) else structures
        values = {"species": torch.as_tensor(np.stack([atoms.numbers for atoms in batch])),
                  "coordinates": torch.as_tensor(np.stack([atoms.positions @ deformation for atoms in batch]),
                                                 dtype=dtype),
                  "cell": torch.as_tensor(np.stack([atoms.cell.array @ deformation for atoms in batch]), dtype=dtype)}
        energies, stresses = graph(*(values[node.db_name] for node in model.input_nodes))
        energies = energies.detach().numpy().reshape(-1)
        stresses = full_3x3_to_voigt_6_stress(stresses.detach().numpy())
        return (float(energies[0]), stresses[0]) if batch is not structures else (energies, stresses)

    return evaluate


@pytest.mark.science
@pytest.mark.slow
def test_a_hippynn_member_trained_on_stress_fits_the_strain_derivative_of_its_energy(stress_member):
    """The stress output that training fits to the labels is (1/V) dE/dε of the member's own energy, with positions
    and cell scaled together as ASE scales them, in ASE's Voigt order and sign."""
    import torch
    from ase.stress import full_3x3_to_voigt_6_stress

    from alframework.ml_interfaces.hippynn.compat import plain_pytorch_kernels

    evaluate = _trained_energy_and_stress(stress_member, torch.float64)
    atoms = _dense_triclinic_water()
    predicted = evaluate(atoms)[1]
    step, derivative = 1e-5, np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            strain = np.zeros((3, 3))
            strain[i, j] = step
            plus, minus = (evaluate(atoms, np.eye(3) + sign * strain)[0] for sign in (1, -1))
            derivative[i, j] = (plus - minus) / (2 * step) / atoms.cell.volume
    expected = full_3x3_to_voigt_6_stress(0.5 * (derivative + derivative.T))
    assert np.abs(expected).max() > 1e-5, "the images must interact for the stress to test anything"
    np.testing.assert_allclose(predicted, expected, rtol=1e-6, atol=1e-10)
    # Training batches frames of different cells; each frame's stress is its own, as when it is alone.
    other = atoms.copy()
    other.set_cell(atoms.cell.array @ [[1.07, 0.05, 0.0], [0.0, 1.04, 0.0], [0.03, 0.0, 0.97]], scale_atoms=True)
    # Numba can drop small sensitivities in only one of the two interaction schedules.
    # Use the same PyTorch kernels for both batch sizes to isolate cell independence.
    with plain_pytorch_kernels():
        alone = np.stack([evaluate(atoms)[1], evaluate(other)[1]])
        assert np.abs(alone[0] - alone[1]).max() > 1e-6
        np.testing.assert_allclose(evaluate([atoms, other])[1], alone, rtol=1e-12, atol=1e-15)


@pytest.mark.slow
def test_alfs_hippynn_evaluators_load_a_member_trained_on_stress(stress_member):
    """Stress training scales the inputs by a strain only training differentiates. The ASE calculator, the batched
    evaluator and the NTK adapter each load the member and give the same energy and forces, and the ASE calculator's
    stress is the trained stress output."""
    import torch

    from alframework.ml_interfaces.hippynn.ntk_basis import _adapter

    atoms = _dense_triclinic_water()
    atoms.calc = HIPNN_ASE_calculator(str(stress_member), device="cpu")
    energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    inputs = (torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.positions, dtype=torch.float32),
              torch.as_tensor(atoms.cell.array, dtype=torch.float32)[None], torch.ones(3, dtype=torch.bool),
              [len(atoms)])
    batched = ml.load_hippynn_batched_ensemble(str(stress_member.parent), device="cpu").evaluate(*inputs)
    ntk = _adapter(ml._load_member(str(stress_member), "cpu"), {"keys": {"energy": "energy"}}, "cpu")
    for name, (energies, member_forces) in {"batched": batched, "ntk": ntk.predict_batch(*inputs)[:2]}.items():
        assert float(energies.reshape(-1)[0]) == pytest.approx(energy, abs=1e-5), name
        np.testing.assert_allclose(np.asarray(member_forces).reshape(-1, 3), forces, atol=1e-5, err_msg=name)
    assert np.abs(stress).max() > 1e-5
    np.testing.assert_allclose(stress, _trained_energy_and_stress(stress_member, torch.float32)(atoms)[1], atol=1e-7)


def test_trained_energy_key_refuses_a_model_it_cant_read():

    def model(*names):
        return SimpleNamespace(nodes_to_compute=[SimpleNamespace(db_name=name) for name in names])

    assert ml.trained_energy_key(model("energy", "energyperatom", "forces")) == "energy"
    assert ml.trained_energy_key(model("E", "Eperatom", "forces")) == "E"
    for unreadable in (model("forces"), model("a", "aperatom", "b", "bperatom")):
        with pytest.raises(ValueError, match="Can't tell which output"):
            ml.trained_energy_key(unreadable)


def test_ground_state_training_refuses_an_unknown_hipnn_order(tmp_path):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    with pytest.raises(RuntimeError, match="Unrecognized hipnn_order 'tensor'.*'hiphop'"):
        train_tiny_member(tmp_path, "tensor")


@pytest.mark.real_model
def test_ground_state_training_refuses_a_train_eval_fraction_that_selects_no_frames(tmp_path):
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    # 16 frames at 0.25 and 0.25 hold out 4 and 4, leaving 8 to train on, and 10% of 8 is none.
    with pytest.raises(ValueError, match="fraction_train_eval 0.1 selects none of the 8 training frames"):
        train_tiny_member(tmp_path, fraction_train_eval=0.1)
    for fraction in (0, 1.5):
        with pytest.raises(ValueError, match="must be in"):
            ml.check_train_eval_fraction(100, fraction)
    ml.check_train_eval_fraction(10, 0.1)


def test_members_load_concurrently_without_changing_directory(tmp_path, monkeypatch):
    barrier = threading.Barrier(2)
    directory = Path.cwd()
    calls = []
    for index in range(2):
        member = tmp_path / str(index)
        member.mkdir()
        (member / "experiment_structure.pt").write_text(f"member-{index}")
        (member / "best_checkpoint.pt").write_text(f"checkpoint-{index}")
        (member / "best_model.pt").write_text("wrong-format")

    def load(structure, state, map_location):
        assert Path(structure).is_absolute() and Path(state).is_absolute()
        assert Path(state).name == "best_checkpoint.pt"
        assert map_location == "cpu"
        barrier.wait(timeout=10)
        identity = (Path(structure).read_text(), Path(state).read_text())
        calls.append(identity)
        model = SimpleNamespace(unique_node_from_name=lambda key: (identity, key))
        return {"training_modules": SimpleNamespace(model=model)}

    class Calculator:
        def __init__(self, energy_node, en_unit):
            self.node = energy_node
            self.unit = en_unit
            self.conversions = []

        def to(self, target):
            self.conversions.append(target)

    from alframework.ml_interfaces.hippynn import compat
    monkeypatch.setattr(compat, "load_checkpoint", load)
    monkeypatch.setitem(vars(compat), "HippynnCalculator", Calculator)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32", device=lambda x: x))

    def forbidden(*args):
        pytest.fail("Inference loading must not change process cwd")

    monkeypatch.setattr(os, "chdir", forbidden)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda i: HIPNN_ASE_calculator(
                    os.path.relpath(tmp_path / str(i), directory), energy_key="custom-energy", device="cpu"
                ),
                range(2),
            )
        )
    for index, calc in enumerate(results):
        assert calc.node == ((f"member-{index}", f"checkpoint-{index}"), "custom-energy")
        assert calc.unit == 1.0
        assert calc.conversions == ["float32", "cpu"]
    assert len(calls) == 2
    assert Path.cwd() == directory

    def missing(structure, state, **kwargs):
        Path(structure).read_bytes()

    monkeypatch.setattr(compat, "load_checkpoint", missing)
    with pytest.raises(FileNotFoundError):
        HIPNN_ASE_calculator(tmp_path / "missing", device="cpu")
    assert Path.cwd() == directory


@pytest.mark.slow
def test_concurrent_loading_matches_legacy_predictions(monkeypatch, trained_ensemble):
    import torch
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    serialization = checkpoints()
    from hippynn.interfaces.ase_interface import HippynnCalculator
    from hippynn.tools import active_directory

    members = [trained_ensemble / f"model-{i:02d}" for i in range(2)]

    expected = []
    # Capture the original loader's predictions before forbidding cwd changes.
    for member in members:
        with active_directory(str(member)):
            bundle = serialization.load_checkpoint_from_cwd(map_location="cpu")
        calc = HippynnCalculator(bundle["training_modules"].model.unique_node_from_name("energy"), en_unit=units.eV)
        calc.to(torch.float32)
        calc.to(torch.device("cpu"))
        atoms = WATER.copy()
        atoms.calc = calc
        expected.append((atoms.get_potential_energy(), atoms.get_forces()))

    original_load = serialization.load_checkpoint
    barrier = threading.Barrier(2)

    def concurrent_load(*args, **kwargs):
        barrier.wait(timeout=30)
        return original_load(*args, **kwargs)

    def forbidden(*args):
        pytest.fail("Inference loading must not change process cwd")

    monkeypatch.setattr(serialization, "load_checkpoint", concurrent_load)
    monkeypatch.setattr(os, "chdir", forbidden)
    before = Path.cwd()

    def predict(index):
        atoms = WATER.copy()
        atoms.calc = HIPNN_ASE_calculator(os.path.relpath(members[index]), device="cpu")
        return atoms.get_potential_energy(), atoms.get_forces()

    with ThreadPoolExecutor(max_workers=2) as pool:
        predictions = list(pool.map(predict, [0, 1, 1, 0]))
    for index, (energy, forces) in zip([0, 1, 1, 0], predictions, strict=True):
        np.testing.assert_allclose(energy, expected[index][0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(forces, expected[index][1], rtol=1e-5, atol=1e-5)
    assert Path.cwd() == before


# ---- Small-molecule database adapter ----
# These need HIPPYNN itself; the loading tests above do not.


@pytest.fixture
def readers():
    pytest.importorskip("hippynn")
    from hippynn.databases.h5_pyanitools import PyAniDirectoryDB

    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    return ALFPyAniDirectoryDB, PyAniDirectoryDB


def group_forces(index, size):
    """Forces for group ``index`` of :func:`write_dataset`, different on every frame, atom and axis."""
    return 0.01 * np.arange(2 * size * 3).reshape(2, size, 3) + index + 1.0


def write_dataset(path, sizes=(3, 6), custom=False):
    coordinates, forces, species = ("xyz", "grad", "Z") if custom else ("coordinates", "forces", "species")
    with h5py.File(path, "w") as handle:
        for index, size in enumerate(sizes):
            group = handle.create_group(f"group-{index}")
            group[species] = np.array(["H"] * size, dtype="S")
            group[coordinates] = np.arange(2 * size * 3, dtype=float).reshape(2, size, 3) + 100 * index
            group[forces] = group_forces(index, size)
            group["energy"] = [index + 1.0, index + 2.0]
            group["cell"] = np.repeat((np.eye(3) * 10)[None], 2, axis=0)
            group["dipole"] = np.array([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]]) + 10.0 * index
            group["quadrupole"] = np.arange(18.0).reshape(2, 3, 3) + 100.0 * index
    return dict(coordinates_key=coordinates, atom_keys=(coordinates, forces), species_key=species)


@pytest.mark.parametrize(
    "sizes",
    [(3,), (6,), (3, 6), (6, 3), (3, 9)],
    ids=["small_only", "large_only", "small_then_large", "large_then_small", "small_then_larger"],
)
def test_small_molecules_are_padded_correctly(tmp_path, sizes, readers):
    ALFPyAniDirectoryDB, PyAniDirectoryDB = readers
    schema = write_dataset(tmp_path / "data.h5", sizes)
    db = ALFPyAniDirectoryDB(str(tmp_path), inputs=None, targets=None, allow_unfound=True, quiet=True, seed=1, **schema)
    arrays = {k: v.numpy() for k, v in db.arr_dict.items()}
    assert arrays["coordinates"].shape == (2 * len(sizes), max(sizes), 3)
    assert arrays["cell"].shape == (2 * len(sizes), 3, 3)
    assert arrays["dipole"].shape == (2 * len(sizes), 3)
    assert arrays["quadrupole"].shape == (2 * len(sizes), 3, 3)
    for index, size in enumerate(sizes):
        frames = slice(2 * index, 2 * index + 2)
        np.testing.assert_allclose(arrays["forces"][frames, :size], group_forces(index, size), rtol=1e-6)  # float32
        np.testing.assert_array_equal(arrays["forces"][frames, size:], 0.0)
        np.testing.assert_array_equal(arrays["species"][frames, :size], 1)
        np.testing.assert_array_equal(arrays["species"][frames, size:], 0)
        expected = np.arange(2 * size * 3).reshape(2, size, 3) + 100 * index
        np.testing.assert_array_equal(arrays["coordinates"][frames, :size], expected)
        np.testing.assert_array_equal(arrays["dipole"][frames], np.array([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]]) + 10.0 * index)
        np.testing.assert_array_equal(arrays["quadrupole"][frames], np.arange(18.0).reshape(2, 3, 3) + 100.0 * index)


@pytest.mark.slow
def test_custom_dataset_names_survive_restart(tmp_path, readers):
    ALFPyAniDirectoryDB, PyAniDirectoryDB = readers
    schema = write_dataset(tmp_path / "data.h5", custom=True)
    db = ALFPyAniDirectoryDB(str(tmp_path), inputs=None, targets=None, allow_unfound=True, quiet=True, seed=1, **schema)
    assert type(db).__module__ == "alframework.ml_interfaces.hippynn.interface"
    assert type(db).__qualname__ == "ALFPyAniDirectoryDB"
    restarted = pickle.loads(pickle.dumps(db.restarter)).attempt_restart()
    assert restarted.coordinates_key == "xyz"
    assert "grad" in restarted.atom_keys
    for key, value in db.arr_dict.items():
        np.testing.assert_array_equal(value.numpy(), restarted.arr_dict[key].numpy())
    # A fresh worker must resolve the class without a previous explicit import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle
import sys
restarter = pickle.loads(sys.stdin.buffer.read())
database = restarter.attempt_restart()
assert type(database).__module__ == 'alframework.ml_interfaces.hippynn.interface'
assert database.coordinates_key == 'xyz'
assert database.arr_dict['xyz'].shape == (4, 6, 3)
""",
        ],
        input=pickle.dumps(db.restarter),
        capture_output=True,
        check=True,
    )


def test_larger_molecules_match_upstream_hippynn_reader(tmp_path, readers):
    ALFPyAniDirectoryDB, PyAniDirectoryDB = readers
    write_dataset(tmp_path / "data.h5", sizes=(8, 10))
    kwargs = dict(directory=str(tmp_path), inputs=None, targets=None, allow_unfound=True, quiet=True, seed=1)
    actual, expected = ALFPyAniDirectoryDB(**kwargs), PyAniDirectoryDB(**kwargs)
    assert set(actual.arr_dict) == set(expected.arr_dict)
    for key, value in expected.arr_dict.items():
        np.testing.assert_array_equal(actual.arr_dict[key].numpy(), value.numpy())


def test_alfs_hippynn_reader_refuses_a_stress_on_a_frame_that_isnt_periodic(tmp_path, readers):
    """Shards from elsewhere may store a stress for a frame whose pbc marks it nonperiodic, inside a valid box."""
    ALFPyAniDirectoryDB, _ = readers
    schema = write_dataset(tmp_path / "data.h5", sizes=(3, 6))
    with h5py.File(tmp_path / "data.h5", "a") as handle:
        for name in ("group-0", "group-1"):
            handle[name]["stress"] = np.full((2, 6), 1e-3)
            handle[name]["pbc"] = np.ones((2, 3), dtype=bool)
        handle["group-1"]["pbc"][1] = [True, True, False]
    options = dict(inputs=None, targets=None, allow_unfound=True, quiet=True, seed=1, stress_key="stress", **schema)
    with pytest.raises(ValueError, match=r"data.h5:group-1 frame 1 stores the stress 'stress' but has pbc "
                                         r"\[True, True, False\]"):
        ALFPyAniDirectoryDB(str(tmp_path), **options)
    with h5py.File(tmp_path / "data.h5", "a") as handle:
        handle["group-1"]["pbc"][1] = True
    assert ALFPyAniDirectoryDB(str(tmp_path), **options).restarter.kwargs["stress_key"] == "stress"
    with h5py.File(tmp_path / "data.h5", "a") as handle:
        for group in handle.values():
            group.move("cell", "lattice")
    options["cell_key"] = "lattice"
    assert ALFPyAniDirectoryDB(str(tmp_path), **options).restarter.kwargs["cell_key"] == "lattice"
    with h5py.File(tmp_path / "data.h5", "a") as handle:
        handle["group-0/stress"][1, 0] = np.nan
    with pytest.raises(ValueError, match="group-0 frame 1 has nonfinite stress"):
        ALFPyAniDirectoryDB(str(tmp_path), **options)


def test_unknown_property_is_rejected_not_guessed(tmp_path, readers):
    ALFPyAniDirectoryDB, PyAniDirectoryDB = readers
    write_dataset(tmp_path / "data.h5")
    with h5py.File(tmp_path / "data.h5", "a") as handle:
        handle["group-0"]["custom_atomic"] = np.zeros((2, 3))
        handle["group-1"]["custom_atomic"] = np.zeros((2, 6))
    with pytest.raises(ValueError, match="custom_atomic"):
        ALFPyAniDirectoryDB(str(tmp_path), inputs=None, targets=None, allow_unfound=True, quiet=True, seed=1)


# ---- Multi-state training ----


@pytest.fixture(scope="module", params=[
    pytest.param(0, id="HipNN", marks=pytest.mark.real_model),
    pytest.param(1, id="HipHopNN", marks=pytest.mark.real_model),
])
def two_state_ensemble(request, tmp_path_factory):
    """A real two-member ensemble of two-state models, trained on CPU for 2 epochs."""
    pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from hippynn.plotting import Hist2D

    directory = tmp_path_factory.mktemp("two_state")
    data = directory / "data"
    data.mkdir()
    coordinates = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    coordinates = np.repeat(coordinates, 12, axis=0)
    coordinates[:, 1, 0] += np.linspace(0.0, 0.1, 12)
    coordinates[-1, 1] = [0.1, 0.0, 0.0]  # Too close together, so training must filter out this frame.
    energies = 0.01 * (coordinates**2).sum(axis=(1, 2))
    with h5py.File(data / "data.h5", "w") as h:
        g = h.create_group("water")
        g["species"] = np.array(["O", "H", "H"], dtype="S")
        g["coordinates"] = coordinates
        g["_id"] = np.array([f"frame-{i}" for i in range(12)], dtype="S")
        g["topology_atom_ids"] = np.tile(np.arange(3), (12, 1))
        for state in range(2):
            g[f"E{state}"] = energies + 0.1 * state
            g[f"F{state}"] = -0.02 * coordinates
        g["dE01"] = np.full(12, 0.1)
        g["nacr"] = np.zeros((12, 1, 3, 3))
        g["nac_pairs"] = [[0, 1]]
    config = _config(
        network_choice=request.param,
        n_models=1,
        max_epochs=2,
        batch_size=4,
        eval_batch_size=4,
        termination_patience=10,
        gap_targets={"enabled": True},
        torch_threads=1,
        fraction_train_eval=1.0,
        exports={"pdf": True, "png": False, "csv": False},
        plot_frequency=1,
        network_params=dict(
            possible_species=[0, 1, 8],
            n_features=4,
            n_sensitivities=4,
            n_interaction_layers=1,
            n_atom_layers=1,
            dist_soft_min=0.4,
            dist_soft_max=2.0,
            dist_hard_max=3.0,
            **({"l_max": 1, "n_max": 2} if request.param else {}),
        ),
    )
    # Keep the real PDF exporter and directory layout. A 200 x 200 vector histogram
    # spends most of the test drawing empty bins for our eleven training and held-out frames.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Hist2D, "compare", partial(Hist2D.compare, bins=8))
        for index in range(2):
            ml.train_single_excited_state_model(
                model_id=index,
                model_dir=str(directory / f"model-{index:02d}"),
                h5_train_dir=str(data),
                properties_list=_properties(with_gap=True),
                # Only the first member's plots are checked.
                ML_config=config if index == 0 else {**config, "exports": {"pdf": False, "png": False, "csv": False}},
            )
    return SimpleNamespace(
        directory=directory, data=data, member=directory / "model-00", coordinates=coordinates, config=config
    )


@pytest.mark.slow
def test_excited_state_plots_keep_their_epoch_and_split_directories(two_state_ensemble):
    plots = two_state_ensemble.member / "plots"
    written = sorted(path.relative_to(plots) for path in plots.rglob("E0.pdf"))
    assert {"epochs/epoch0/train/E0.pdf", "epochs/epoch1/valid/E0.pdf", "FinalTraining/test/E0.pdf"} <= {
        str(path) for path in written}, written
    assert not (plots / "E0.pdf").exists(), "a plot written by absolute path would overwrite the others"


def _reload_checkpoint(ensemble):
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    load_checkpoint = checkpoints().load_checkpoint

    return load_checkpoint(
        str(ensemble.member / "experiment_structure.pt"),
        str(ensemble.member / "best_checkpoint.pt"),
        map_location="cpu",
        restart_db=True,
    )


def _reloaded_predictor(ensemble):
    """Reload one member, returning its E0, E1, F0 and dE01 outputs as a function of coordinates."""
    import torch
    from hippynn.graphs import GraphModule

    model = _reload_checkpoint(ensemble)["training_modules"].model.to(torch.float64)
    graph = GraphModule(model.input_nodes, [ml._target(model, key) for key in ("E0", "E1", "F0", "dE01")])
    species = torch.tensor([[8, 1, 1]])
    return lambda xyz: graph(*[species if node.db_name == "species" else xyz for node in model.input_nodes])


def _molecule_from(ensemble):
    atoms = Atoms("OHH", positions=ensemble.coordinates[0])
    atoms.set_array("topology_atom_ids", np.arange(3))
    return atoms


def _load_evaluator(ensemble, properties=None):
    return ml.load_hippynn_excited_state_ensemble(ensemble.directory, "cpu", properties or _properties(with_gap=True))


@pytest.mark.slow
def test_training_records_what_it_did(two_state_ensemble):
    member = two_state_ensemble.member
    summary = json.loads((member / "training_summary.json").read_text())
    manifest = json.loads((member / "training_input_manifest.json").read_text())
    assert summary["epochs"] == 2 and summary["parameters_changed"]
    # The default, "auto", is recorded as the implementation HIPPYNN chose here.
    import hippynn
    previous = hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE
    try:
        chosen = hippynn.custom_kernels.set_custom_kernels("auto")
    finally:
        hippynn.custom_kernels.set_custom_kernels(previous)
    assert summary["hippynn_kernel"] == chosen
    assert manifest["filtered_indices"] == [11]
    assert sorted(i for split in manifest["splits"].values() for i in split) == list(range(11))


@pytest.mark.slow
def test_training_summary_keeps_its_full_record(two_state_ensemble):
    summary = json.loads((two_state_ensemble.member / "training_summary.json").read_text())
    assert len(summary["data"]["frames"]) == 12 and summary["data"]["files"]
    assert summary["data"]["atomic_numbers"] == [8, 1, 1]
    assert {"seed", "device", "state_table", "gap_table", "metric", "split_counts"} <= set(summary)


@pytest.mark.slow
def test_training_writes_a_small_composition_file(two_state_ensemble):
    written = json.loads((two_state_ensemble.member / "member_composition.json").read_text())
    assert written == {"atomic_numbers": [8, 1, 1]}


def _copied_ensemble(ensemble, tmp_path):
    copy = tmp_path / "ensemble"
    shutil.copytree(ensemble.directory, copy, ignore=shutil.ignore_patterns("data"))
    return SimpleNamespace(directory=copy)


@pytest.mark.slow
def test_evaluator_does_not_need_the_training_summary(two_state_ensemble, tmp_path):
    """Each sampler task loads every member, and a summary can reach hundreds of MB."""
    copy = _copied_ensemble(two_state_ensemble, tmp_path)
    summaries = list(copy.directory.glob("model-*/training_summary.json"))
    assert len(summaries) == 2
    for summary in summaries:
        summary.unlink()
    assert _load_evaluator(copy).n_models == 2


@pytest.mark.slow
def test_evaluator_loads_models_trained_before_the_composition_file(two_state_ensemble, tmp_path):
    copy = _copied_ensemble(two_state_ensemble, tmp_path)
    compositions = list(copy.directory.glob("model-*/member_composition.json"))
    assert len(compositions) == 2
    for composition in compositions:
        composition.unlink()
    assert _load_evaluator(copy).n_models == 2


@pytest.mark.slow
@pytest.mark.parametrize("file_name", ["member_composition.json", "training_summary.json"], ids=["small_file", "summary"])
def test_evaluator_rejects_members_with_different_compositions(two_state_ensemble, tmp_path, file_name):
    copy = _copied_ensemble(two_state_ensemble, tmp_path)
    member = copy.directory / "model-01"
    if file_name == "training_summary.json":
        (member / "member_composition.json").unlink()
        (copy.directory / "model-00/member_composition.json").unlink()
        summary = json.loads((member / file_name).read_text())
        summary["data"]["atomic_numbers"] = [6, 1, 1]
        (member / file_name).write_text(json.dumps(summary))
    else:
        (member / file_name).write_text(json.dumps({"atomic_numbers": [6, 1, 1]}))
    with pytest.raises(ValueError, match="disagree on molecular composition"):
        _load_evaluator(copy)


@pytest.mark.slow
def test_excited_state_composition_must_match_the_member_encoders(two_state_ensemble, tmp_path):
    copy = _copied_ensemble(two_state_ensemble, tmp_path)
    compositions = list(copy.directory.glob("model-*/member_composition.json"))
    assert len(compositions) == 2
    for entry in compositions:
        entry.write_text(json.dumps({"atomic_numbers": [6, 1, 1]}))
    with pytest.raises(ValueError, match="atomic numbers.*6"):
        _load_evaluator(copy)


@pytest.mark.slow
def test_checkpoint_restores_the_training_database(two_state_ensemble):
    manifest = json.loads((two_state_ensemble.member / "training_input_manifest.json").read_text())
    database = _reload_checkpoint(two_state_ensemble)["database"]
    assert database.excited_state_properties == _properties(with_gap=True)
    assert {key: values["indices"].tolist() for key, values in database.splits.items()} == manifest["splits"]


@pytest.mark.slow
def test_predicted_gap_is_the_state_difference(two_state_ensemble):
    import torch

    predict = _reloaded_predictor(two_state_ensemble)
    e0, e1, f0, gap = predict(torch.tensor(two_state_ensemble.coordinates[:1], dtype=torch.float64, requires_grad=True))
    assert all(torch.isfinite(value).all() for value in (e0, e1, f0, gap))
    torch.testing.assert_close(gap, e1 - e0)


@pytest.mark.science
@pytest.mark.slow
def test_model_forces_match_numerical_derivative(two_state_ensemble):
    import torch

    predict = _reloaded_predictor(two_state_ensemble)
    xyz = torch.tensor(two_state_ensemble.coordinates[:1], dtype=torch.float64, requires_grad=True)
    force = predict(xyz)[2][0, 1, 0].item()
    step = 1e-4
    shifted = []
    for sign in (1, -1):
        x = xyz.detach().clone().requires_grad_(True)
        with torch.no_grad():
            x[0, 1, 0] += sign * step
        shifted.append(predict(x)[0])
    assert abs(-(shifted[0] - shifted[1]).item() / (2 * step) - force) < 1e-3


@pytest.mark.slow
def test_training_refuses_to_overwrite_a_member(two_state_ensemble):
    with pytest.raises(FileExistsError):
        ml.train_single_excited_state_model(
            model_id=0,
            model_dir=str(two_state_ensemble.member),
            h5_train_dir=str(two_state_ensemble.data),
            properties_list=_properties(with_gap=True),
            ML_config=two_state_ensemble.config,
        )


@pytest.mark.science
@pytest.mark.slow
def test_evaluator_gives_same_answer_batched(two_state_ensemble):
    evaluator = _load_evaluator(two_state_ensemble)
    atoms = _molecule_from(two_state_ensemble)
    other = atoms.copy()
    other.positions[1, 0] += 0.02
    packed = evaluator.predict_states([atoms, other])
    assert packed["state_energies"].shape == (2, 2, 2)
    assert packed["state_forces"][0].shape == (2, 2, 3, 3)
    for index, a in enumerate([atoms, other]):
        single = evaluator.predict_states([a])
        np.testing.assert_allclose(
            single["state_energies"][:, :, 0], packed["state_energies"][:, :, index], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(single["state_forces"][0], packed["state_forces"][index], rtol=1e-5, atol=1e-5)


@pytest.mark.slow
def test_evaluator_undoes_atom_reordering(two_state_ensemble):
    evaluator = _load_evaluator(two_state_ensemble)
    atoms = _molecule_from(two_state_ensemble)
    reference = evaluator.predict_states([atoms])
    order = [2, 0, 1]
    permuted = evaluator.predict_states([atoms[order]])
    np.testing.assert_allclose(permuted["state_energies"], reference["state_energies"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        permuted["state_forces"][0], reference["state_forces"][0][:, :, order], rtol=1e-5, atol=1e-5
    )


@pytest.mark.slow
def test_evaluator_applies_property_scales(two_state_ensemble):
    atoms = _molecule_from(two_state_ensemble)
    reference = _load_evaluator(two_state_ensemble).predict_states([atoms])
    doubled = {key: [value[0], value[1], 2.0] for key, value in _properties(with_gap=True).items()}
    scaled = _load_evaluator(two_state_ensemble, doubled).predict_states([atoms])
    np.testing.assert_allclose(scaled["state_energies"] * 2, reference["state_energies"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scaled["state_forces"][0] * 2, reference["state_forces"][0], rtol=1e-5, atol=1e-5)


@pytest.mark.science
@pytest.mark.slow
def test_evaluator_forces_match_numerical_derivative(two_state_ensemble):
    import torch

    evaluator = _load_evaluator(two_state_ensemble)
    for graph, _ in evaluator._graphs:
        graph.to(torch.float64)
    atoms = _molecule_from(two_state_ensemble)
    step = 1e-4
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[1, 0] += step
    minus.positions[1, 0] -= step
    numerical = -(
        evaluator.predict_states([plus])["state_energies"] - evaluator.predict_states([minus])["state_energies"]
    ) / (2 * step)
    forces = evaluator.predict_states([atoms])["state_forces"][0]
    np.testing.assert_allclose(numerical[:, :, 0], forces[:, :, 1, 0], atol=1e-3)


def _make_periodic(atoms):
    atoms.pbc = True


def _change_element(atoms):
    atoms.numbers[0] = 6


def _duplicate_atom_ids(atoms):
    atoms.arrays["topology_atom_ids"][:] = 0


@pytest.mark.slow
@pytest.mark.parametrize(
    "corrupt, reason",
    [
        (_make_periodic, "nonperiodic"),
        (_change_element, "composition"),
        (_duplicate_atom_ids, "permutation"),
    ],
    ids=["periodic", "wrong_element", "duplicate_atom_ids"],
)
def test_evaluator_rejects_unsupported_structures(two_state_ensemble, corrupt, reason):
    atoms = _molecule_from(two_state_ensemble)
    corrupt(atoms)
    with pytest.raises(ValueError, match=reason):
        _load_evaluator(two_state_ensemble).predict_states([atoms])


def test_hippynn_ground_state_training_keeps_the_scheduler_mask(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one,GPU-two")
    monkeypatch.setattr(ml.multiprocessing, "current_process", lambda: SimpleNamespace(_identity=(1, 4)))
    assert ml._ensemble_member_device("from_multiprocessing", 4) == "cuda:1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-one,GPU-two"


def test_hippynn_ground_state_training_spreads_over_requested_gpus(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 8)))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    chosen = []
    for worker in range(1, 5):
        monkeypatch.setattr(ml.multiprocessing, "current_process", lambda: SimpleNamespace(_identity=(worker,)))
        chosen.append(ml._ensemble_member_device("from_multiprocessing", 4))
    assert chosen == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]


def test_hippynn_explicit_training_device_still_sets_the_mask(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert ml._ensemble_member_device("3", None) == "cuda:0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_training_gpu_choice_respects_visibility(monkeypatch):
    fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one,GPU-two")
    assert ml.excited_training_device("from_multiprocessing", 3, 4) == "cuda:1"
    assert ml.excited_training_device("cuda:0", 3, 4) == "cuda:0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-one,GPU-two"
    with pytest.raises(ValueError, match="outside"):
        ml.excited_training_device("cuda:2", 0, 4)
    fake.cuda.device_count = lambda: 0
    with pytest.raises(RuntimeError, match="No GPU"):
        ml.excited_training_device("cuda", 0, 4)
    assert ml.excited_training_device("cpu", 0, 0) == "cpu"


def _read_training_shards_in_member(params):
    from alframework.tools.h5_parallel import read_shard

    groups = [group['path'] for shard in params['shards'] for group in read_shard(shard, workers=2)]
    assert groups == ['/HO', '/OH']
    if params['model_id'] == 0:
        member = Path(params['model_dir'])
        member.mkdir(parents=True)
        (member / 'training_log.txt').write_text('Training complete')
    return dict(ok=params['model_id'] == 0,
                payload=dict(model_dir=params['model_dir'], model_id=params['model_id'], error='bad member'))


def _fake_excited_member(params):
    """Each member runs in a spawned child, which imports modules afresh, so the stand-in is the child function."""
    if params['model_id'] == 2:
        os._exit(9)  # A member that dies, as an out-of-memory kill would end it.
    return ml._excited_state_member_complete(_read_training_shards_in_member(params))


@pytest.mark.slow
def test_isolated_members_can_read_shards_in_parallel_and_report_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, '_excited_state_member_child', _fake_excited_member)
    _write_group(tmp_path / 'seed.h5', 'HO')
    _write_group(tmp_path / 'seed.h5', 'OH')
    completed, identity = ml.train_excited_state_ensemble(
        ML_config=dict(_config(), n_models=3),
        h5_dir=str(tmp_path),
        model_path=str(tmp_path / "ensemble-{:d}"),
        current_training_id=3,
        gpus_per_node=0,
        properties_list=_properties(),
    )
    # The member that died loses only itself.
    assert completed == [True, False, False] and identity == 3
    assert (tmp_path / "ensemble-3/label_sources.json").is_file()
    assert json.loads((tmp_path / "ensemble-3/model-01/training_error.json").read_text())["error"] == "bad member"


def test_h5_loader_restores_atom_order(tmp_path):
    pytest.importorskip("hippynn")
    _write_group(tmp_path / "data.h5", "HH", species=("H", "H"), count=3)
    with h5py.File(tmp_path / "data.h5", "a") as h:
        g = h["HH"]
        g["topology_atom_ids"] = [[0, 1], [1, 0], [0, 1]]
        positions = g["coordinates"][:]
        forces = np.arange(18.0).reshape(3, 2, 3)
        g["F1"][...] = forces
    arrays, _ = ml.load_excited_state_h5_arrays(str(tmp_path), _properties())
    np.testing.assert_array_equal(arrays["coordinates"][1], positions[1, ::-1])
    np.testing.assert_array_equal(arrays["F1"][1], forces[1, ::-1])


# ---- Reading multi-state training data ----


def test_excited_state_virtual_shard_matches_native_column_selection(tmp_path):
    pytest.importorskip('hippynn')
    from alframework.tools.label_parts import publish_snapshot

    ordinary = tmp_path / 'ordinary.h5'
    _write_group(ordinary, 'HO', count=4)
    with h5py.File(ordinary, 'r+') as handle:
        group = handle['HO']
        group['_id'] = np.array([b'a', b'b', b'c', b'd'])
        parts = []
        for start in (0, 2):
            part = tmp_path / f'part-{start}.h5'
            with h5py.File(part, 'w') as output:
                target = output.create_group('HO')
                for name, source in group.items():
                    target[name] = source[()] if name == 'species' else source[start:start + 2]
            parts.append(part)

    snapshot = tmp_path / 'snapshot.h5'
    publish_snapshot(snapshot, parts, {})
    before, original = ml.load_excited_state_h5_arrays(ordinary, _properties())
    after, virtual = ml.load_excited_state_h5_arrays(snapshot, _properties())
    assert before.keys() == after.keys()
    for key, value in before.items():
        assert after[key].dtype == value.dtype
        np.testing.assert_array_equal(after[key], value)
    assert [frame['id'] for frame in original['frames']] == [frame['id'] for frame in virtual['frames']]


def test_h5_loader_reads_two_states(tmp_path):
    pytest.importorskip("hippynn")
    shard = tmp_path / "data-0000.h5"
    _write_group(shard, "HO", count=4)

    arrays, summary = ml.load_excited_state_h5_arrays(
        str(tmp_path),
        _properties(),
        configured_n_atoms=2,
        configured_possible_species=[0, 1, 8],
    )

    assert set(arrays) == {"coordinates", "species", "E0", "F0", "E1", "F1"}
    assert arrays["coordinates"].shape == (4, 2, 3)
    assert arrays["species"].shape == (4, 2)
    assert arrays["species"].dtype == np.int64
    assert arrays["E0"].dtype == np.float32
    forces = 0.01 * np.arange(24.0).reshape(4, 2, 3)
    np.testing.assert_allclose(arrays["E0"], np.linspace(-2.0, -1.0, 4), rtol=1e-6)  # float32
    np.testing.assert_allclose(arrays["E1"], np.linspace(-1.5, -0.5, 4), rtol=1e-6)
    np.testing.assert_allclose(arrays["F0"], forces, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(arrays["F1"], 1.0 + forces, rtol=1e-6)
    np.testing.assert_allclose(arrays["coordinates"], np.arange(24.0).reshape(4, 2, 3))
    assert summary["n_structures"] == 4
    assert summary["n_atoms"] == 2
    assert summary["atomic_numbers"] == [1, 8]
    assert [row["energy_db_name"] for row in summary["state_table"]] == [
        "E0",
        "E1",
    ]


def test_h5_loader_uses_configured_names(tmp_path):
    pytest.importorskip("hippynn")
    properties = {
        "E0": ["state_zero_energy", "system", 1.0],
        "F0": ["state_zero_force", "atomic", 1.0],
    }
    shard = tmp_path / "data.h5"
    with h5py.File(shard, "w") as store:
        group = store.create_group("H2")
        group["species"] = np.asarray(["H", "H"], dtype="S2")
        group["coordinates"] = np.zeros((3, 2, 3))
        group["state_zero_energy"] = np.arange(3, dtype=float)
        group["state_zero_force"] = np.zeros((3, 2, 3))

    arrays, summary = ml.load_excited_state_h5_arrays(
        str(shard),
        properties,
    )

    assert set(arrays) == {
        "coordinates",
        "species",
        "state_zero_energy",
        "state_zero_force",
    }
    assert summary["state_table"][0]["energy_key"] == "E0"
    assert summary["state_table"][0]["energy_db_name"] == "state_zero_energy"


def test_h5_loader_reads_gap_targets(tmp_path):
    pytest.importorskip("hippynn")
    _write_group(tmp_path / "data.h5", "HO")

    arrays, summary = ml.load_excited_state_h5_arrays(
        str(tmp_path),
        _properties(with_gap=True),
    )

    np.testing.assert_allclose(arrays["dE01"], arrays["E1"] - arrays["E0"])
    assert summary["gap_table"][0]["gap_key"] == "dE01"


def test_h5_loader_rejects_inconsistent_gaps(tmp_path):
    pytest.importorskip("hippynn")
    path = tmp_path / "data.h5"
    _write_group(path, "HO")
    with h5py.File(path, "a") as store:
        store["HO"]["dE01"][:] = 0.25

    with pytest.raises(ValueError, match="inconsistent"):
        ml.load_excited_state_h5_arrays(
            str(tmp_path),
            _properties(with_gap=True),
        )


@pytest.mark.parametrize(
    ("problem", "with_gap", "message"),
    [
        ({"missing": "dE01"}, True, "missing required datasets"),
        ({"nonfinite": "dE01"}, True, "nonfinite"),
        ({"missing": "F1"}, False, "F1"),
        ({"nonfinite": "coordinates"}, False, "nonfinite"),
        ({"nonfinite": "E0"}, False, "nonfinite"),
        ({"nonfinite": "F1"}, False, "nonfinite"),
    ],
    ids=[
        "gap_missing",
        "gap_nonfinite",
        "force_missing",
        "coordinates_nonfinite",
        "energy_nonfinite",
        "force_nonfinite",
    ],
)
def test_h5_loader_rejects_bad_datasets(tmp_path, problem, with_gap, message):
    pytest.importorskip("hippynn")
    _write_group(tmp_path / "data.h5", "HO", **problem)

    with pytest.raises((KeyError, ValueError), match=message):
        ml.load_excited_state_h5_arrays(str(tmp_path), _properties(with_gap=with_gap))


def test_h5_loader_rejects_mixed_atom_order(tmp_path):
    pytest.importorskip("hippynn")
    shard = tmp_path / "data.h5"
    _write_group(shard, "first", species=("H", "O"))
    _write_group(shard, "second", species=("O", "H"))

    with pytest.raises(ValueError, match="exact atomic-number sequence"):
        ml.load_excited_state_h5_arrays(str(tmp_path), _properties())


def test_h5_loader_checks_configured_atoms(tmp_path):
    pytest.importorskip("hippynn")
    _write_group(tmp_path / "data.h5", "HO")

    with pytest.raises(ValueError, match="n_atoms=3"):
        ml.load_excited_state_h5_arrays(
            str(tmp_path),
            _properties(),
            configured_n_atoms=3,
        )
    with pytest.raises(ValueError, match="missing atomic numbers"):
        ml.load_excited_state_h5_arrays(
            str(tmp_path),
            _properties(),
            configured_possible_species=[0, 1],
        )
    with pytest.raises(ValueError, match="begin with padding"):
        ml.load_excited_state_h5_arrays(
            str(tmp_path),
            _properties(),
            configured_possible_species=[1, 8],
        )


# ---- Validating training settings ----


@pytest.mark.parametrize("count", [0, 2])
def test_too_few_structures_after_filtering_is_rejected(count):
    with pytest.raises(ValueError, match="too few structures"):
        ml.validate_filtered_split_capacity(
            count,
            test_size=0.2,
            valid_size=0.2,
        )
    # Three structures give one frame to each split.
    ml.validate_filtered_split_capacity(3, test_size=0.2, valid_size=0.2)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"cell_key": "cell"}, "nonperiodic"),
        ({"train_forces": False}, "train_forces=true"),
        ({"export_force_gradients": False}, "export_force_gradients=true"),
        ({"network_choice": 2}, "network_choice"),
        ({"optimizer": "SGD"}, "AdamW"),
        ({"gap_targets": {"enabled": True}}, "gap targets"),
        ({"exports": {"csv": True}}, "CSV"),
        ({"remove_high_energy_cut": -1.0}, "remove_high_energy_cut"),
        ({"remove_high_forces_std": np.inf}, "remove_high_forces_std"),
        ({"stress_key": "stress"}, "stress_key is 'stress'.*no stress"),
    ],
    ids=[
        "periodic_cell",
        "no_force_training",
        "no_force_gradients",
        "unknown_network",
        "unsupported_optimizer",
        "gap_targets_without_properties",
        "csv_export",
        "negative_energy_cut",
        "infinite_force_std",
        "stress",
    ],
)
@pytest.mark.parametrize("task", ["train_excited_state_HIPPYNN_ensemble_task",
                                  "train_excited_state_HIPPYNN_ensemble_multinode_task"])
def test_unsupported_training_settings_are_rejected(override, message, task):
    """Each excited-state training task refuses these at startup, as --check_config runs it."""
    from alframework.tools.capabilities import validate_task_config

    validate_task_config(getattr(ml, task), _config(), {"properties_list": _properties()})
    with pytest.raises((ValueError, TypeError), match=message):
        validate_task_config(getattr(ml, task), _config(**override), {"properties_list": _properties()})


def test_training_properties_must_be_well_formed():
    wrong_kind = _properties()
    wrong_kind["F0"] = ["F0", "system", 1.0]
    with pytest.raises(ValueError, match="atomic property"):
        ml.validate_excited_state_training_properties(wrong_kind)

    duplicate_name = _properties()
    duplicate_name["F0"] = ["E0", "atomic", 1.0]
    with pytest.raises(ValueError, match="unique HDF5"):
        ml.validate_excited_state_training_properties(duplicate_name)


# ---- Training loss and graph ----


def test_loss_combines_weighted_errors():
    actual = ml.compose_excited_state_loss(
        [(2.0, 1.0), (4.0, 3.0)],
        [(6.0, 5.0), (8.0, 7.0)],
        9.0,
        n_atoms=2,
        energy_weight=2.0,
        force_weight=3.0,
        l2_weight=0.5,
    )
    expected = 2.0 * ((2.0 + 1.0) + (4.0 + 3.0)) + 3.0 * ((6.0 + 5.0) + (8.0 + 7.0)) / np.sqrt(6.0) + 0.5 * 9.0
    assert actual == pytest.approx(expected)


def test_loss_can_include_gap_errors():
    actual = ml.compose_excited_state_loss(
        [(2.0, 1.0)],
        [(6.0, 5.0)],
        9.0,
        gap_error_terms=[(4.0, 3.0)],
        n_atoms=2,
        energy_weight=2.0,
        force_weight=3.0,
        gap_weight=0.25,
        l2_weight=0.5,
    )
    expected = 2.0 * (2.0 + 1.0) + 3.0 * (6.0 + 5.0) / np.sqrt(6.0) + 0.25 * (4.0 + 3.0) + 0.5 * 9.0
    assert actual == pytest.approx(expected)


def _small_shared_network():
    from hippynn.graphs import inputs

    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    positions.requires_grad = True
    network = ml._build_shared_network(
        species,
        positions,
        network_choice=0,
        network_params={
            "possible_species": [0, 1],
            "n_features": 4,
            "n_sensitivities": 4,
            "dist_soft_min": 0.5,
            "dist_soft_max": 2.0,
            "dist_hard_max": 2.5,
            "n_interaction_layers": 1,
            "n_atom_layers": 1,
            "sensitivity_type": "inverse",
            "resnet": True,
        },
    )
    return network, positions


@pytest.mark.real_model
def test_all_states_share_one_network():
    hippynn = pytest.importorskip("hippynn")
    network, positions = _small_shared_network()
    table = ml.validate_excited_state_training_config(
        _config(),
        _properties(),
    )
    energy_outputs, force_outputs, total_loss, validation = ml.build_excited_state_training_graph(
        network,
        positions,
        table,
        n_atoms=2,
        energy_weight=1.0,
        force_weight=1.0,
        l2_weight=2.0e-5,
    )
    _, db_info = hippynn.experiment.assemble_for_training(
        total_loss,
        validation,
    )

    assert [output.db_name for _, output in energy_outputs] == ["E0", "E1"]
    assert [output.db_name for _, output in force_outputs] == ["F0", "F1"]
    assert set(db_info["inputs"]) == {"species", "coordinates"}
    assert {"E0", "F0", "E1", "F1"}.issubset(db_info["targets"])
    assert all(network in output.parents[0].parents for _, output in energy_outputs)


@pytest.mark.real_model
@pytest.mark.parametrize("choice", [0, 1], ids=["HipNN", "HipHopNN"])
def test_hippynn_four_state_network_predicts_finite_outputs(choice, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from hippynn.graphs import GraphModule, inputs
    import hippynn.custom_kernels as kernels
    from alframework.ml_interfaces.hippynn.compat import KERNEL_GLOBALS

    # set_custom_kernels changes these module globals. Registering each current value with
    # monkeypatch restores it after the test, so other tests keep their kernels.
    for name in KERNEL_GLOBALS:
        if hasattr(kernels, name):
            monkeypatch.setattr(kernels, name, getattr(kernels, name))
    kernels.set_custom_kernels("pytorch")
    params = {
        "possible_species": [0, 1, 8],
        "n_features": 4,
        "n_sensitivities": 4,
        "dist_soft_min": 0.5,
        "dist_soft_max": 2.0,
        "dist_hard_max": 3.0,
        "n_atom_layers": 1,
        "n_interaction_layers": 1,
    }
    if choice:
        params.update(l_max=1, n_max=2)
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    positions.requires_grad = True
    network = ml._build_shared_network(species, positions, network_choice=choice, network_params=params)
    properties = {
        **{f"E{i}": [f"E{i}", "system", 1.0] for i in range(4)},
        **{f"F{i}": [f"F{i}", "atomic", 1.0] for i in range(4)},
    }
    table = ml.validate_excited_state_training_config(_config(), properties)
    energies, forces, _, _ = ml.build_excited_state_training_graph(
        network, positions, table, n_atoms=3, energy_weight=1.0, force_weight=1.0, l2_weight=1e-6
    )
    graph = GraphModule([species, positions], [node for _, node in energies + forces])
    coordinates = torch.tensor([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]], requires_grad=True)
    results = graph(torch.tensor([[8, 1, 1]]), coordinates)
    assert len(results) == 8
    assert all(torch.isfinite(value).all() for value in results)
    assert all(value.shape == (1, 3, 3) for value in results[4:])


@pytest.mark.real_model
@pytest.mark.science
def test_a_batch_an_excited_state_member_already_fits_exactly_has_a_finite_gradient():
    """As for a ground-state member, for each state's energies and forces and for their gap."""
    hippynn = pytest.importorskip("hippynn")
    network, positions = _small_shared_network()
    properties = _properties(with_gap=True)
    table = ml.validate_excited_state_training_config(
        _config(gap_targets={"enabled": True, "pairs": [[0, 1]], "weight": 0.5}), properties)
    gaps = derive_gap_property_table(properties, gap_config={"pairs": [[0, 1]]}, require_properties=True)
    _, _, total_loss, validation = ml.build_excited_state_training_graph(
        network, positions, table, gap_table=gaps, n_atoms=3, energy_weight=1.0, force_weight=1.0, gap_weight=0.5,
        l2_weight=2.0e-5)
    modules, _ = hippynn.experiment.assemble_for_training(total_loss, validation)
    assert_a_zero_error_has_a_zero_gradient(modules.loss, [1, 1, 1], {
        "E0": (1, 1), "E1": (1, 1), "dE01": (1, 1), "F0": (1, 3, 3), "F1": (1, 3, 3)})


@pytest.mark.real_model
def test_gap_target_is_derived_from_states():
    hippynn = pytest.importorskip("hippynn")

    network, positions = _small_shared_network()
    properties = _properties(with_gap=True)
    state_table = ml.validate_excited_state_training_config(
        _config(
            gap_targets={
                "enabled": True,
                "pairs": [[0, 1]],
                "weight": 0.5,
            }
        ),
        properties,
    )
    gap_table = derive_gap_property_table(
        properties,
        gap_config={"pairs": [[0, 1]]},
        require_properties=True,
    )
    _, _, total_loss, validation = ml.build_excited_state_training_graph(
        network,
        positions,
        state_table,
        gap_table=gap_table,
        n_atoms=2,
        energy_weight=1.0,
        force_weight=1.0,
        gap_weight=0.5,
        l2_weight=2.0e-5,
    )
    _, db_info = hippynn.experiment.assemble_for_training(
        total_loss,
        validation,
    )

    assert "dE01" in db_info["targets"]
    assert {"dE01_RMSE", "dE01_MAE"}.issubset(validation)


@pytest.mark.parametrize(
    ("gap_targets", "message"),
    [
        ({"enabled": True, "mode": "head", "pairs": [[0, 1]]}, "derived"),
        ({"enabled": True, "pairs": [[0, 1]], "weight": -1.0}, "weight"),
    ],
    ids=["independent_head", "negative_weight"],
)
def test_invalid_gap_settings_are_rejected(gap_targets, message):
    with pytest.raises(ValueError, match=message):
        ml.validate_excited_state_training_config(_config(gap_targets=gap_targets), _properties(with_gap=True))


def test_each_member_gets_a_predictable_seed():
    config = {"random_seed": 42}
    assert [ml.model_member_seed(config, index) for index in range(3)] == [
        42,
        43,
        44,
    ]


def test_unsafe_task_options_are_rejected(tmp_path, monkeypatch):
    assert ml.train_excited_state_HIPPYNN_ensemble_task.executors == ["alf_ML_executor"]
    with pytest.raises(ValueError, match="remove_existing=True"):
        ml.validate_excited_state_task_options(
            remove_existing=True,
            h5_test_dir=None,
        )
    with pytest.raises(ValueError, match="h5_test_dir"):
        ml.validate_excited_state_task_options(
            remove_existing=False,
            h5_test_dir="separate-test-data",
        )


def test_nacr_is_never_loaded_for_training(tmp_path, monkeypatch):
    """A shard labeled with coupling trains exactly as an E/F-only shard does.

    NACR is stored so a dataset need not be relabeled later, but the MLIP must
    still learn energies and forces only. That holds because the loader reads
    only the names derived from the E#/F#/dE# patterns, so the extra datasets
    are invisible rather than merely unused.
    """
    pytest.importorskip("hippynn")

    plain = tmp_path / "plain"
    with_nacr = tmp_path / "with_nacr"
    plain.mkdir()
    with_nacr.mkdir()
    _write_group(plain / "data-0000.h5", "HO", count=4)
    _write_group(with_nacr / "data-0000.h5", "HO", count=4)

    # Add coupling datasets exactly as store_current_data would.
    with h5py.File(with_nacr / "data-0000.h5", "a") as store:
        store["HO"].create_dataset("nacr", data=np.ones((4, 1, 2, 3)))
        store["HO"].create_dataset("nac_pairs", data=np.asarray([[1, 2]], dtype=np.int64))

    loader_kwargs = {
        "configured_n_atoms": 2,
        "configured_possible_species": [0, 1, 8],
    }
    original_read = h5py.Dataset.__getitem__

    def guarded_read(dataset, key):
        assert not dataset.name.endswith(("/nacr", "/nac_pairs"))
        return original_read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded_read)
    plain_arrays, plain_summary = ml.load_excited_state_h5_arrays(str(plain), _properties(), **loader_kwargs)
    nacr_arrays, nacr_summary = ml.load_excited_state_h5_arrays(str(with_nacr), _properties(), **loader_kwargs)

    assert set(nacr_arrays) == set(plain_arrays)
    assert "nacr" not in nacr_arrays
    assert "nac_pairs" not in nacr_arrays
    for key, values in plain_arrays.items():
        np.testing.assert_allclose(nacr_arrays[key], values)
    assert nacr_summary["n_structures"] == plain_summary["n_structures"]
    assert nacr_summary["state_table"] == plain_summary["state_table"]


# ---- Filtering training data, compared with upstream HIPPYNN ----


PROPERTIES = {"E0": ["E0", "system", 1.0], "F0": ["F0", "atomic", 1.0]}
TABLE = ml.validate_excited_state_training_properties(PROPERTIES)


def arrays(count=12):
    coordinates = np.zeros((count, 2, 3), dtype=np.float64)
    coordinates[:, 1, 0] = 1.0
    return {
        "coordinates": coordinates,
        "species": np.tile([1, 1], (count, 1)).astype(np.int64),
        "E0": np.full(count, -2.0),
        "F0": np.full((count, 2, 3), 10.0),
        "indices": np.arange(count),
        "frame_ids": 500 + np.arange(count),
    }


def upstream_selection(data, options):
    torch = pytest.importorskip("torch")
    Database = pytest.importorskip("hippynn.databases.database").Database
    values = {key: torch.as_tensor(value.copy()) for key, value in data.items()}
    values["E0"] = values["E0"].reshape(-1, 1)
    database = Database(values, inputs=["species", "coordinates"], targets=["E0", "F0"], seed=42, quiet=True)
    database.remove_high_property(
        "F0",
        True,
        species_key="species",
        cut=options.get("remove_high_forces_cut"),
        std_factor=options.get("remove_high_forces_std"),
    )
    database.remove_high_property(
        "E0",
        False,
        species_key="species",
        cut=options.get("remove_high_energy_cut"),
        std_factor=options.get("remove_high_energy_std"),
    )
    return database.arr_dict["indices"].cpu().numpy()


def compare(data, options):
    before = {key: value.copy() for key, value in data.items()}
    expected = upstream_selection(data, options)
    filtered, summary = ml.filter_excited_state_training_arrays(
        data, TABLE, coordinates_key="coordinates", dist_soft_min=0.5, **options
    )
    np.testing.assert_array_equal(filtered["indices"], expected)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)  # Source arrays are unchanged.
        np.testing.assert_array_equal(filtered[key], value[expected])
    return filtered, summary


@pytest.mark.parametrize(
    "options",
    [
        {"remove_high_forces_cut": 40.0, "remove_high_energy_cut": 4.0},
        {"remove_high_forces_std": 2.0, "remove_high_energy_std": 2.0},
        {
            "remove_high_forces_cut": 40.0,
            "remove_high_forces_std": 2.0,
            "remove_high_energy_cut": 4.0,
            "remove_high_energy_std": 2.0,
        },
        {"remove_high_forces_cut": None, "remove_high_forces_std": None},
    ],
    ids=["fixed", "standardized", "combined", "disabled"],
)
def test_filters_match_upstream_hippynn(options):
    data = arrays()
    data["F0"][-1] = 110.0
    data["F0"][-2] = 20.0
    data["E0"][-3] = 8.0
    compare(data, options)


@pytest.mark.parametrize("cut, std_factor", [(4.0, None), (None, 2.0), (4.0, 2.0)], ids=["cut", "std", "both"])
def test_energy_filter_of_one_composition_is_hippynns_own(cut, std_factor):
    torch = pytest.importorskip("torch")
    Database = pytest.importorskip("hippynn.databases.database").Database
    species = np.tile([8, 1, 1], (12, 1))
    species[::2] = [1, 8, 1]  # The order of the atoms doesn't change the composition.
    energies = np.linspace(-2080.5, -2079.5, 12)
    energies[[2, 7]] += [30.0, -3.0]

    def remaining(remove):
        database = Database({"species": torch.as_tensor(species), "energy": torch.as_tensor(energies)},
                            inputs=["species"], targets=["energy"], seed=1, quiet=True)
        remove(database)
        return database.arr_dict["indices"].tolist()

    kept = remaining(lambda database: ml.remove_energy_outliers(database, "energy", "species", cut, std_factor))
    assert kept == remaining(lambda database: database.remove_high_property(
        "energy", False, species_key="species", cut=cut, std_factor=std_factor))
    assert 2 not in kept and len(kept) >= 10


@pytest.mark.parametrize(
    "cut, expected",
    [(2.0, list(range(6))), (np.nextafter(2.0, 0.0), list(range(2, 6)))],
    ids=["at_cutoff", "just_below_cutoff"],
)
def test_force_cutoff_measures_distance_from_the_mean(cut, expected):
    data = arrays(6)
    data["F0"][0], data["F0"][1] = 8.0, 12.0
    filtered, _ = compare(data, {"remove_high_forces_cut": cut})
    assert filtered["indices"].tolist() == expected


@pytest.mark.parametrize(
    "options",
    [
        {"remove_high_forces_cut": 0.0},
        {"remove_high_forces_std": 0.0},
        {"remove_high_forces_cut": 0.0, "remove_high_forces_std": 2.0},
    ],
    ids=["fixed_cut", "std_cut", "both_cuts"],
)
def test_uniform_large_forces_are_kept(options):
    data = arrays()
    # Every vector has a large norm, but every component equals the mean.
    data["F0"][:] = 1000.0
    filtered, _ = compare(data, options)
    assert len(filtered["indices"]) == 12


def test_std_filter_runs_after_fixed_cut():
    data = arrays()
    data["F0"][-1], data["F0"][-2] = 110.0, 20.0
    filtered, summary = compare(data, {"remove_high_forces_cut": 40.0, "remove_high_forces_std": 2.0})
    assert filtered["indices"].tolist() == list(range(10))
    assert summary["static_cut_failures"]["F0"] == 1
    assert summary["standard_deviation_failures"]["F0"] == 1


def test_filtering_leaves_the_data_file_untouched(tmp_path):
    pytest.importorskip("hippynn")
    path = tmp_path / "data-0000.h5"
    data = arrays()
    data["F0"][-1] = 110.0
    data["F0"][-2] = 20.0
    with h5py.File(path, "w") as handle:
        group = handle.create_group("H02")
        for key in ("coordinates", "E0", "F0"):
            group[key] = data[key]
        group["species"] = np.array([b"H", b"H"])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded, _ = ml.load_excited_state_h5_arrays(str(tmp_path), PROPERTIES)
    filtered, _ = ml.filter_excited_state_training_arrays(
        loaded,
        TABLE,
        coordinates_key="coordinates",
        dist_soft_min=0.5,
        remove_high_forces_cut=40.0,
        remove_high_forces_std=2.0,
    )
    assert len(filtered["coordinates"]) == 10
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def multistate_arrays():
    data = arrays(20)
    data["E1"] = data["E0"] + 0.5
    data["F1"] = data["F0"].copy()
    data["dE01"] = data["E1"] - data["E0"]
    properties = {
        **PROPERTIES,
        "E1": ["E1", "system", 1.0],
        "F1": ["F1", "atomic", 1.0],
        "dE01": ["dE01", "system", 1.0],
    }
    return data, ml.validate_excited_state_training_properties(properties)


@pytest.mark.parametrize(
    "options",
    [
        {"remove_high_forces_cut": 5.0, "remove_high_energy_cut": 5.0},
        {"remove_high_forces_std": 2.0, "remove_high_energy_std": 2.0},
        {
            "remove_high_forces_cut": 5.0,
            "remove_high_forces_std": 2.0,
            "remove_high_energy_cut": 5.0,
            "remove_high_energy_std": 2.0,
        },
        {"remove_high_forces_cut": None, "remove_high_forces_std": None},
    ],
    ids=["fixed", "standardized", "combined", "disabled"],
)
def test_frame_failing_any_state_is_dropped(options):
    data, table = multistate_arrays()
    data["E1"][16] = 20.0
    data["F0"][17] = 30.0
    data["F1"][18] = -10.0
    data["dE01"] = data["E1"] - data["E0"]
    before = {key: value.copy() for key, value in data.items()}
    forward, summary = ml.filter_excited_state_training_arrays(
        data, table, coordinates_key="coordinates", dist_soft_min=0.5, **options
    )
    reverse, _ = ml.filter_excited_state_training_arrays(
        data, list(reversed(table)), coordinates_key="coordinates", dist_soft_min=0.5, **options
    )
    expected = (
        [i for i in range(20) if i not in (16, 17, 18)]
        if any(value is not None for value in options.values())
        else list(range(20))
    )
    assert forward["indices"].tolist() == expected
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
        np.testing.assert_array_equal(forward[key], reverse[key])
        np.testing.assert_array_equal(forward[key], value[expected])
    np.testing.assert_array_equal(forward["dE01"], forward["E1"] - forward["E0"])
    if len(expected) < len(data["indices"]):
        stage = "static_cut" if options.get("remove_high_forces_cut") is not None else "standard_deviation"
        assert summary["per_state_failures"]["0"]["forces"][stage] == 1
        assert summary["per_state_failures"]["1"]["forces"][stage] == 1
        assert summary["per_state_failures"]["1"]["energy"][stage] == 1
        assert summary["removed_static_cut_union"] + summary["removed_standard_deviation_union"] == 3
    assert summary["final_structures"] == len(expected)


def test_close_contacts_are_removed_first():
    data, table = multistate_arrays()
    data["coordinates"][0, 1, 0] = 0.4
    data["E1"][0] = 1000.0
    data["dE01"] = data["E1"] - data["E0"]
    filtered, summary = ml.filter_excited_state_training_arrays(
        data, table, coordinates_key="coordinates", dist_soft_min=0.5, remove_high_energy_std=2.0
    )
    expected = list(range(1, 20))
    for key, value in data.items():
        np.testing.assert_array_equal(filtered[key], value[expected])
    assert summary["removed_min_distance"] == 1
    assert summary["removed_standard_deviation_union"] == 0


def test_uniform_multistate_data_is_kept():
    data, table = multistate_arrays()
    filtered, summary = ml.filter_excited_state_training_arrays(
        data,
        table,
        coordinates_key="coordinates",
        dist_soft_min=0.5,
        remove_high_energy_std=2.0,
        remove_high_forces_std=2.0,
    )
    for key, value in data.items():
        np.testing.assert_array_equal(filtered[key], value)
    assert summary["final_structures"] == len(data["indices"])


def test_separate_test_set_matches_the_training_arrays_and_leaves_them_alone(tmp_path):
    """``h5_test_dir`` once changed the training arrays and called numpy methods on tensors."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from alframework.tools.molecules import MoleculesObject
    from alframework.tools.data_shards import store_current_data

    properties = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}

    def shard(path, energies):
        molecules = []
        for index, energy in enumerate(energies):
            molecule = MoleculesObject(WATER.copy(), f"{path.parent.name}-{index}")
            molecule.store_results({"energy": energy, "forces": np.full((3, 3), energy / 10)})
            molecule.set_converged_flag(True)
            molecules.append(molecule)
        path.parent.mkdir()
        store_current_data(str(path), molecules, properties)

    shard(tmp_path / "train" / "data-0000.h5", [-1.0, -2.0, -3.0, -4.0])
    shard(tmp_path / "test" / "data-0000.h5", [-30.0, -60.0])
    schema = dict(species_key="species", coordinates_key="coordinates", atom_keys=("coordinates", "forces", None))
    db_info = {"inputs": ["species", "coordinates"], "targets": ["energyperatom", "energy", "forces"]}
    database = ml.ALFPyAniDirectoryDB(directory=str(tmp_path / "train"), allow_unfound=True, quiet=True, seed=0,
                                      inputs=None, targets=None, **schema)
    arrays = database.arr_dict
    arrays["energyperatom"] = arrays["energy"] / 3
    database.inputs, database.targets = db_info["inputs"], db_info["targets"]
    for key in [key for key in arrays if key not in db_info["inputs"] + db_info["targets"] + ["indices"]]:
        del arrays[key]
    before = {key: value.clone() for key, value in arrays.items()}
    database.make_random_split("valid", 0.25)

    ml.use_separate_test_set(database, str(tmp_path / "test"), db_info, schema, "species", "energy")

    test, train = database.splits["test"], database.splits["train"]
    rows = train["indices"]
    for key, value in before.items():
        torch.testing.assert_close(train[key], value[rows], msg=f"training {key} changed")
    used = db_info["inputs"] + db_info["targets"]  # What training reads from each split.
    assert set(used) <= set(test) and set(used) <= set(train)
    assert all(test[key].dtype == train[key].dtype for key in used), "test arrays must match training dtypes"
    assert sorted(test["energy"].tolist()) == [-60.0, -30.0]
    torch.testing.assert_close(test["energyperatom"], test["energy"] / 3)
    assert len(train["energy"]) + len(database.splits["valid"]["energy"]) == 4


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.science
@pytest.mark.parametrize("periodic,force_key", [
    pytest.param(False, "forces", id="internal-test-molecules"),
    pytest.param(True, "forces", id="external-test-periodic"),
    pytest.param(False, None, id="energy-only", marks=pytest.mark.hippynn_only),
])
def test_ground_state_ntk_uses_exact_training_rows_and_scores_at_checks(tmp_path, monkeypatch, periodic, force_key):
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from hippynn import experiment

    from alframework.ml_interfaces.hippynn import ntk_basis
    from alframework.ml_interfaces.ntk import NTKEstimator
    from alframework.ml_interfaces.ntk import estimator as estimator_module
    from alframework.samplers.engines.packed import PackedMLMDEngine
    from tests.helpers.hippynn import TINY_NETWORK, write_water_shard

    # Smaller than twice the 3 Angstrom cutoff, so the rows depend on the periodic images and on the cell's skew.
    skewed = np.array([[3.6, 0.0, 0.0], [1.2, 3.7, 0.0], [0.4, 0.9, 3.8]])
    data = tmp_path / "train"
    write_water_shard(data)
    shard = data / "data.h5"
    with h5py.File(shard, "a") as handle:
        water = handle["water"]
        water["coordinates"][0, 1] = [0.1, 0.0, 0.0]  # Removed by the close-atom screen.
        hydrogen = handle.create_group("hydrogen")
        coords = water["coordinates"][1:, :2]
        if periodic:
            # Atom-count groups can store a different composition in each frame.
            hydrogen["species"] = np.array([["H", "H"]] + [["H", "O"]] * (len(coords) - 1), dtype="S")
        else:
            hydrogen["species"] = np.array(["H", "H"], dtype="S")
        hydrogen["coordinates"] = coords
        hydrogen["energy"] = (coords ** 2).sum(axis=(1, 2))
        hydrogen["forces"] = -2 * coords
        if periodic:
            for group in (water, hydrogen):
                group["cell"] = np.tile(skewed, (len(group["coordinates"]), 1, 1))
    heldout = None
    if periodic:
        heldout = tmp_path / "heldout"
        write_water_shard(heldout, frames=6)
        with h5py.File(heldout / "data.h5", "a") as handle:
            handle["water"]["cell"] = np.tile(skewed, (6, 1, 1))

    member = tmp_path / "ensemble" / "model-00"
    member.mkdir(parents=True)
    observed = {}
    train_model = experiment.setup_and_train

    def capture_split(training_modules, database, **options):
        for name in ("train", "valid", "test"):
            observed[name] = {key: value.detach().cpu().numpy().copy()
                              for key, value in database.splits[name].items()}
        return train_model(training_modules, database, **options)

    monkeypatch.setattr(experiment, "setup_and_train", capture_split)
    ml.train_HIPNN_model(str(member), str(data), energy_key="energy", coordinates_key="coordinates",
                         species_key="species", force_key=force_key, cell_key="cell" if periodic else None,
                         network_params=dict(TINY_NETWORK), device_string="cpu", valid_size=0.25, test_size=0.25,
                         controller_options=dict(batch_size=4, eval_batch_size=4, max_epochs=1,
                                                 termination_patience=10, fraction_train_eval=1.0),
                         plot_every=1000, h5_test_dir=None if heldout is None else str(heldout),
                         record_ntk_training_split=True)

    manifest_path = member / ntk_basis.MANIFEST_FILE
    manifest_text = manifest_path.read_text()
    manifest = json.loads(manifest_text)
    [source] = manifest["files"]
    assert source["path"] == str(shard)
    assert 0 not in next(group["rows"] for group in source["groups"] if group["path"] == "/water")
    with pytest.raises(ValueError, match="ntk_basis prepare"):
        ntk_basis.load_hippynn_ground_state_ntk_estimator(member.parent)
    relocated = tmp_path / "relocated.h5"
    shutil.copyfile(shard, relocated)
    fit = dict(energy_scale=0.2, force_scale=0.4 if force_key else None, sketch_dim=8)
    if force_key is None:
        with pytest.raises(ValueError, match="trained on forces"):
            ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, energy_scale=0.2, force_scale=0.4)
    prepared = ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, shards=[relocated], **fit)
    assert prepared.energy_only == (force_key is None)

    split = observed["train"]
    training = [Atoms(numbers=numbers[numbers > 0], positions=positions[numbers > 0],
                      cell=split["cell"][i] if periodic else None, pbc=periodic)
                for i, (numbers, positions) in enumerate(zip(split["species"], split["coordinates"], strict=True))]
    assert {len(atoms) for atoms in training} == {2, 3}
    assert prepared.training_structure_count == len(training)
    assert len(observed["valid"]["indices"]) and len(observed["test"]["indices"])
    direct_fit = NTKEstimator(prepared.adapter, training, **fit)
    torch.testing.assert_close(prepared.posterior.information, direct_fit.posterior.information)
    assert ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, **fit).basis_id == prepared.basis_id
    with pytest.raises(ValueError, match="Choose another --basis-file"):
        ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, **dict(fit, sketch_dim=9))
    with h5py.File(relocated, "a") as handle:
        handle.attrs["changed"] = True
    with pytest.raises(ValueError, match="does not match the NTK training manifest"):
        ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, shards=[relocated], **fit)

    def unexpected_shard_read(*args, **kwargs):
        pytest.fail("Loading a prepared basis must not reopen the training shards")

    monkeypatch.setattr(ntk_basis, "_checked_shards", unexpected_shard_read)
    monkeypatch.setattr(ntk_basis, "_training_geometries", unexpected_shard_read)
    offline = ntk_basis.load_hippynn_ground_state_ntk_estimator(member.parent)
    systems = [next(atoms.copy() for atoms in training if len(atoms) == count) for count in (2, 3)]
    projected = ntk_basis.load_hippynn_ground_state_ntk(member.parent, device="cpu")
    exact = ntk_basis.load_hippynn_ground_state_ntk(member.parent, device="cpu", force_score="exact")
    assert offline.basis_id == projected.estimator.basis_id == exact.estimator.basis_id == prepared.basis_id
    reference = ml.HippynnBatchedEnsemble(member.parent, device="cpu")
    expected_scores = [offline.predict(atoms, force_probes=8)["force_rms_uncertainty"][0].item()
                       for atoms in systems]
    requests = []
    row_counts = []
    score_rows = estimator_module.compute_rows

    def record_rows(adapter, structure, request, *args, **kwargs):
        requests.append(request.row_keys)
        row_counts.append(request.output_count(len(adapter.state_names), structure.n_atoms))
        return score_rows(adapter, structure, request, *args, **kwargs)

    monkeypatch.setattr(estimator_module, "compute_rows", record_rows)

    class TestPackedEngine(PackedMLMDEngine):
        def _baoab(self):
            return self._evaluate()

    rngs = [np.random.RandomState(1), np.random.RandomState(2)]
    engine = TestPackedEngine(systems, projected, 0.5, [300, 300], rngs)
    assert not engine.step([0, 1], 2)
    assert not requests
    state = engine.state
    tensors = (state.atomic_numbers, state.positions, state.cell.transpose(-1, -2), state.pbc, [2, 3])
    # The prepared evaluator uses the same checkpoint for scoring and dynamics.
    # The physical prediction must check the packed atoms only once.
    adapter = projected.estimator.adapter
    with (
        patch.object(adapter, "validate_inputs", wraps=adapter.validate_inputs) as validate_adapter,
        patch.object(ml.compat, "validate_species", wraps=ml.compat.validate_species) as validate_member,
    ):
        prediction = projected.evaluate(*tensors)
        assert validate_adapter.call_count + validate_member.call_count == 1
    for actual, baseline in zip(prediction, reference.evaluate(*tensors), strict=True):
        torch.testing.assert_close(actual, baseline[:1])
    unsupported = tensors[0].clone()
    unsupported[-1] = 6
    with pytest.raises(ValueError, match="atomic numbers.*6"):
        projected.evaluate(unsupported, *tensors[1:])
    if periodic:
        assert projected.inference.pairs.builds == 1
    # Ordinary inference can change periodicity, but a prepared graph cannot.
    wrong_pbc = (*tensors[:2], 8.0 * torch.eye(3).repeat(2, 1, 1), ~state.pbc, [2, 3])
    expected_pbc = "fully periodic" if periodic else "nonperiodic"
    with pytest.raises(ValueError, match=expected_pbc):
        projected.evaluate(*wrong_pbc)
    # A separately supplied evaluator must still pass the adapter's checks.
    external = estimator_module.GroundStateNTKPackedEvaluator(offline, reference)
    with pytest.raises(ValueError, match=expected_pbc):
        external.evaluate(*wrong_pbc)
    for i, expected in enumerate(expected_scores):
        prediction = engine.observe(i)["prediction"]
        assert prediction["uncertainty"][0] == {"ntk_force_rms": pytest.approx(expected)}
        assert "atomic_uncertainty" not in prediction
    assert requests == [("force_projection",), ("force_projection",)]

    batched = ntk_basis.load_hippynn_ground_state_ntk(member.parent, device="cpu", ntk_batch_size=2)
    physical = batched.evaluate(*tensors)
    assert len(physical) == 2
    for actual, baseline in zip(physical, projected.evaluate(*tensors), strict=True):
        torch.testing.assert_close(actual, baseline)
    with pytest.raises(ValueError, match="atomic numbers.*6"):
        batched.observe_uncertainty_batch(unsupported, *tensors[1:], *physical)
    with pytest.raises(ValueError, match="fully periodic" if periodic else "nonperiodic"):
        batched.observe_uncertainty_batch(*tensors[:3], ~state.pbc, tensors[-1], *physical)
    reports = batched.observe_uncertainty_batch(*tensors, *physical)
    assert len(reports) == len(expected_scores) == 2
    for report, expected_score in zip(reports, expected_scores, strict=True):
        assert report["uncertainty"] == {"ntk_force_rms": pytest.approx(expected_score)}
    assert len(requests) == 2, "batched scoring must not repeat the single-structure derivative calls"

    expected = offline.predict(systems[1])["force_uncertainty_score"][0].numpy()
    report = exact.observe_uncertainty(tensors[0][2:], tensors[1][2:], tensors[2][1], tensors[3])
    np.testing.assert_allclose(report["atomic_uncertainty"]["ntk_force"], expected)
    assert report["uncertainty"]["ntk_force_max"] == pytest.approx(expected.max())
    assert requests[-1] == ("forces",)
    for i in range(len(systems)):
        engine.finish(i)

    selected = ntk_basis.load_hippynn_ground_state_ntk(
        member.parent, device="cpu", force_score="selected", energy_score=True)
    selected_engine = TestPackedEngine(systems, selected, 0.5, [300, 300], rngs)
    atom_indices = [(1,), (2, 0)]
    selected_engine.set_force_atom_indices(atom_indices)
    expected = [offline.predict(atoms) for atoms in systems]
    requests.clear()
    row_counts.clear()
    assert not selected_engine.step([0, 1], 1)
    assert not requests
    observations = []
    observe_batch = selected.observe_uncertainty_batch

    def retry_batch(numbers, positions, cells, pbc, counts, energies, forces, *, force_atom_indices):
        observations.append(force_atom_indices)
        if len(counts) == 2:
            raise RuntimeError("check single-trajectory retry")
        return observe_batch(numbers, positions, cells, pbc, counts, energies, forces,
                             force_atom_indices=force_atom_indices)

    monkeypatch.setattr(selected, "observe_uncertainty_batch", retry_batch)
    for i, indices in enumerate(atom_indices):
        prediction = selected_engine.observe(i)["prediction"]
        np.testing.assert_allclose(
            prediction["selected_force_uncertainty"][0]["ntk_force_selected_max"],
            expected[i]["force_uncertainty_score"][0, list(indices)].numpy())
        assert prediction["uncertainty"][0]["ntk_energy"] == pytest.approx(
            float(expected[i]["energy_uncertainty_score"][0]))
        assert "atomic_uncertainty" not in prediction
        assert "ntk_force_rms" not in prediction["uncertainty"][0]
    selected_engine.finish(0)
    assert not selected_engine.step([1], 1)
    selected_engine.observe(1)
    assert observations == [atom_indices, [(1,)], [(2, 0)], [(2, 0)]]
    assert requests == [("energy", "forces")] * 3
    assert row_counts == [4, 7, 7]
    selected_engine.finish(1)

    manifest["files"][0]["groups"][0]["rows"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match the recorded training split"):
        ntk_basis.load_hippynn_ground_state_ntk_estimator(member.parent)
    manifest_path.write_text(manifest_text)
    # A checkpoint can change without altering the energy graph's state_dict.
    structure_path = member / "experiment_structure.pt"
    original_structure = structure_path.read_bytes()
    structure = torch.load(structure_path, map_location="cpu", weights_only=False)
    structure["description"] = "different checkpoint"
    torch.save(structure, structure_path)
    try:
        with pytest.raises(ValueError, match="does not match the checkpoint recorded"):
            ntk_basis.load_hippynn_ground_state_ntk(member.parent, device="cpu")
    finally:
        structure_path.write_bytes(original_structure)

    weights_path = member / "best_model.pt"
    original_weights = weights_path.read_bytes()
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    next(value for value in weights.values() if value.is_floating_point() and value.numel()).add_(0.1)
    torch.save(weights, weights_path)
    try:
        with pytest.raises(ValueError, match="does not match the checkpoint recorded"):
            ntk_basis.load_hippynn_ground_state_ntk_estimator(member.parent)
        with pytest.raises(ValueError, match="does not match the checkpoint recorded"):
            ntk_basis.prepare_hippynn_ground_state_ntk(member.parent, **fit)
    finally:
        weights_path.write_bytes(original_weights)


@pytest.mark.slow
def test_a_prepared_ntk_basis_loads_whichever_network_of_a_charge_model_comes_first_in_memory(
        tmp_path, trained_charge_ensemble, monkeypatch):
    """The networks for the charges and the energy share a name, and HIPPYNN lists nodes in the order of their memory
    addresses before it sorts them by name. The worker that loads a basis may not have the order that prepared it."""
    import torch
    from hippynn import graphs

    from alframework.ml_interfaces.hippynn import ntk_basis

    get_subgraph = graphs.get_subgraph

    def list_first(charge_network):
        def listed(nodes):
            return sorted(get_subgraph(nodes), reverse=charge_network,
                          key=lambda node: any(child.name == "node_HCharge" for child in node.children))

        for module in (graphs, sys.modules["hippynn.graphs.graph"]):
            monkeypatch.setattr(module, "get_subgraph", listed)

    path = str(tmp_path / "basis.npz")
    list_first(charge_network=True)
    prepared = ntk_basis.prepare_hippynn_ground_state_ntk(trained_charge_ensemble, energy_scale=0.2, force_scale=0.4,
                                                          sketch_dim=8, basis_file=path)
    assert [node.name for node in prepared.adapter.graph.names_dict].count("HIPNN") == 2
    list_first(charge_network=False)
    loaded = ntk_basis.load_hippynn_ground_state_ntk_estimator(trained_charge_ensemble, basis_file=path)
    expected, scores = (estimator.predict(WATER, forces=True) for estimator in (prepared, loaded))
    for key in ("energy", "energy_uncertainty_score", "force_uncertainty_score"):
        torch.testing.assert_close(scores[key], expected[key])


@pytest.mark.slow
def test_excited_state_ntk_predicts_like_the_ensemble_and_caches_its_basis(two_state_ensemble, monkeypatch):
    import torch
    from alframework.ml_interfaces.hippynn.ntk import (NTK_BASIS_FILE, load_hippynn_excited_state_ntk,
                                                      load_hippynn_excited_state_ntk_estimator)
    from alframework.ml_interfaces.ntk import NTKASECalculator, NTKEstimator

    properties = _properties(with_gap=True)
    manifest = json.loads((two_state_ensemble.member / "training_input_manifest.json").read_text())
    indices = manifest["splits"]["train"]
    split = _reload_checkpoint(two_state_ensemble)["database"].splits["train"]
    assert split["indices"].tolist() == indices
    training = [Atoms(numbers=numbers.numpy(), positions=positions.numpy())
                for numbers, positions in zip(split["species"], split["coordinates"], strict=True)]

    def unexpected_shard_read(*args, **kwargs):
        pytest.fail("A matching NTK basis should load without rereading the training shards")

    for scale in (1.0, 2.0):
        scaled = {key: [value[0], value[1], scale] for key, value in properties.items()}
        options = dict(sketch_dim=8, dtype=torch.float64, basis_file=f"ntk-{scale}.npz")
        estimator = load_hippynn_excited_state_ntk_estimator(two_state_ensemble.directory, scaled, **options)
        assert estimator.state_names == ("E0", "E1") and estimator.training_structure_count == len(indices)
        assert manifest["splits"]["valid"] and manifest["splits"]["test"] and manifest["filtered_indices"]
        exact = NTKEstimator(estimator.adapter, training, energy_scale=0.05, force_scale=0.1, sketch_dim=8)
        torch.testing.assert_close(estimator.posterior.information, exact.posterior.information)
        assert (two_state_ensemble.member / f"ntk-{scale}.npz").is_file()
        atoms = _molecule_from(two_state_ensemble)
        reference = _load_evaluator(two_state_ensemble, scaled).predict_states([atoms])
        result = estimator.predict(atoms, forces=True, hessian_probes=2)
        # predict_states gives energies as [member, state, structure].
        np.testing.assert_allclose(result["energy"].numpy(), reference["state_energies"][0, :, 0], rtol=1e-5, atol=1e-6)
        # The ensemble evaluates in float32.
        np.testing.assert_allclose(result["forces"].numpy(), reference["state_forces"][0][0], rtol=1e-5, atol=1e-6)
        with monkeypatch.context() as patch:
            patch.setattr(ml, "load_excited_state_h5_arrays", unexpected_shard_read)
            restored = load_hippynn_excited_state_ntk_estimator(two_state_ensemble.directory, scaled, **options)
        assert restored.basis_id == estimator.basis_id
    calculator = NTKASECalculator(estimator, selected_state=1, hessian_probes=2)
    calculator.calculate(atoms)
    assert {"ntk_energy_E1", "ntk_hessian_E1", "ntk_dE01", "ntk_near_crossing_E0"} <= set(calculator.results["alf_uncertainty"])
    evaluator = load_hippynn_excited_state_ntk(two_state_ensemble.directory, "cpu", properties_list=properties,
                                               selected_state=1, basis_file="ntk-1.0.npz", dtype=torch.float64)
    energies, forces = evaluator.evaluate(torch.tensor(atoms.numbers), torch.tensor(atoms.positions), None,
                                          torch.tensor(atoms.pbc), [3])
    np.testing.assert_allclose(energies[0, 0].item(), reference["state_energies"][0, 1, 0] * 2.0, rtol=1e-5)
    assert NTK_BASIS_FILE == "ntk_basis.npz"


@pytest.mark.slow
def test_excited_state_ntk_refits_on_split_or_fit_changes(two_state_ensemble, tmp_path):
    from alframework.ml_interfaces.hippynn.ntk import (NTK_BASIS_FILE, excited_state_ntk_adapter,
                                                      load_hippynn_excited_state_ntk_estimator)
    from alframework.ml_interfaces.ntk import NTKEstimator

    copy = _copied_ensemble(two_state_ensemble, tmp_path)
    member = copy.directory / "model-00"
    properties = _properties(with_gap=True)
    manifest_path = member / "training_input_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    original = Atoms("OHH", positions=two_state_ensemble.coordinates[0])
    adapter = excited_state_ntk_adapter(member, properties)
    legacy = NTKEstimator(adapter, [original], energy_scale=0.05, force_scale=0.1, sketch_dim=8)
    legacy.save_basis(member / NTK_BASIS_FILE)

    relocated = tmp_path / "relocated.h5"
    shutil.copyfile(two_state_ensemble.data / "data.h5", relocated)
    fitted = load_hippynn_excited_state_ntk_estimator(copy.directory, properties, shards=[relocated], sketch_dim=8)
    assert fitted.basis_id != legacy.basis_id
    assert fitted.training_structure_count == len(manifest["splits"]["train"])

    train, test = (manifest["splits"][name] for name in ("train", "test"))
    train[0], test[0] = test[0], train[0]
    manifest_path.write_text(json.dumps(manifest))
    refitted = load_hippynn_excited_state_ntk_estimator(copy.directory, properties, sketch_dim=8)
    assert refitted.training_structure_count == fitted.training_structure_count
    assert refitted.metadata["fit_provenance"] != fitted.metadata["fit_provenance"]
    assert refitted.basis_id != fitted.basis_id

    changed = load_hippynn_excited_state_ntk_estimator(copy.directory, properties, sketch_dim=8, ridge_factor=0.01)
    assert changed.ridge == pytest.approx(10 * refitted.ridge)
    assert changed.basis_id != refitted.basis_id
    with h5py.File(relocated, "a") as handle:
        handle.attrs["changed"] = True
    with pytest.raises(ValueError, match="shards must match the member's training manifest"):
        load_hippynn_excited_state_ntk_estimator(copy.directory, properties, shards=[relocated], sketch_dim=8)


@pytest.mark.slow
def test_gap_stratified_split_is_used_recorded_and_restored(two_state_ensemble, tmp_path):
    # Only the split matters here: one epoch, no plots. This seed alone would hold out the only frame with fluorine.
    data = tmp_path / "data"
    shutil.copytree(two_state_ensemble.data, data)
    with h5py.File(data / "data.h5", "a") as handle:
        rare = handle.create_group("rare")
        for key, dataset in handle["water"].items():
            rare[key] = dataset[()] if key in ("species", "nac_pairs") else dataset[:1]
        rare["species"][...] = np.array(["F", "H", "H"], dtype="S")
        for name, group in handle.items():
            group["molecule_id"] = np.full(len(group["_id"]), name, dtype="S")
    config = dict(two_state_ensemble.config, split={"method": "gap_stratified", "bins": 2, "pairs": [[0, 1]]},
                  valid_size=0.2, test_size=0.2, max_epochs=1, exports={"pdf": False, "png": False, "csv": False})
    config.update(mixed_molecules=True, random_seed=0,
                  network_params=dict(config["network_params"], possible_species=[0, 1, 8, 9]))
    member = tmp_path / "model-00"
    ml.train_single_excited_state_model(model_id=0, model_dir=str(member), h5_train_dir=str(data),
                                        properties_list=_properties(with_gap=True), ML_config=config)
    manifest = json.loads((member / "training_input_manifest.json").read_text())
    assert manifest["split_method"]["method"] == "gap_stratified"
    assert sorted(sum(manifest["splits"].values(), [])) == manifest["retained_indices"]
    assert all(len(manifest["splits"][name]) >= 1 for name in ("train", "valid", "test"))
    assert [frame["group"] for frame in manifest["frames"]].index("rare") in manifest["splits"]["train"]
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    restored = checkpoints().load_checkpoint(str(member / "experiment_structure.pt"),
                                             str(member / "best_checkpoint.pt"), map_location="cpu",
                                             restart_db=True)["database"]
    assert {key: values["indices"].tolist() for key, values in restored.splits.items()} == manifest["splits"]
    with pytest.raises(ValueError, match="split.method"):
        ml.validate_excited_state_training_config(dict(config, split={"method": "kmeans"}), _properties(with_gap=True))


def test_the_training_screen_without_a_cell_keeps_what_hippynn_kept():
    pytest.importorskip("hippynn")
    import torch
    from hippynn.pretraining import calculate_min_dists
    rng = np.random.default_rng(3)
    sizes = rng.integers(2, 15, size=200)
    positions = np.zeros((200, 14, 3))
    species = np.zeros((200, 14), dtype=np.int64)
    for frame, size in enumerate(sizes):
        positions[frame, :size] = rng.uniform(0, 1.5 + 0.02 * frame, size=(size, 3))
        species[frame, :size] = 1
    arrays = {"species": torch.as_tensor(species), "coordinates": torch.as_tensor(positions)}
    ours = ml.training_minimum_distances(arrays, "species", "coordinates", None, "cpu")
    theirs = calculate_min_dists(arrays, species_name="species", positions_name="coordinates", dist_hard_max=6.0,
                                 cell_name=None, batch_size=64, device="cpu")
    close = theirs < 6.0
    np.testing.assert_allclose(ours[close].numpy(), theirs[close].numpy(), rtol=1e-12)
    for soft_min in (0.3, 0.7, 1.0):
        np.testing.assert_array_equal((ours > soft_min).numpy(), (theirs > soft_min).numpy())


@pytest.mark.real_model
@pytest.mark.science
@pytest.mark.slow
def test_a_periodic_electrostatic_model_is_unchanged_by_moving_an_atom_a_lattice_vector(tmp_path):
    """The Coulomb term's pairs include periodic images, as the short-range network's do: the same structure, one
    atom moved by a lattice vector, gives the same energy and forces from the trained graph."""
    pytest.importorskip("hippynn")
    import torch
    from hippynn.graphs import Predictor

    from alframework.ml_interfaces.hippynn.interface import load_hippynn_checkpoint_model
    from tests.helpers.hippynn import train_tiny_member

    member = train_tiny_member(tmp_path / "ensemble", electrostatics=True, cell=10.0, epochs=1)
    predictor = Predictor.from_graph(load_hippynn_checkpoint_model(member))
    water = WATER.copy()
    water.positions += 4.0
    shifted = water.positions.copy()
    shifted[1, 0] -= 10.0  # One lattice vector: the same periodic structure.

    def evaluate(positions):
        outputs = predictor(species=torch.tensor(water.numbers[None]),
                            coordinates=torch.tensor(positions[None], dtype=torch.float32),
                            cell=torch.tensor(np.eye(3)[None] * 10.0, dtype=torch.float32))
        return outputs["energy"].detach().numpy().ravel(), outputs["forces"].detach().numpy()

    (energy, forces), (moved_energy, moved_forces) = evaluate(water.positions), evaluate(shifted)
    np.testing.assert_allclose(moved_energy, energy, rtol=0, atol=1e-4)
    np.testing.assert_allclose(moved_forces, forces, rtol=0, atol=1e-4)


def _shard_directory(path, *names):
    path.mkdir(parents=True)
    for name in names:
        (path / name).write_bytes(b"")
    return path


@pytest.mark.parametrize("layout", ["same", "symlinked_directory", "inside", "symlinked_shard", "hard_linked_shard"])
def test_an_external_test_set_that_shares_training_data_is_refused(tmp_path, layout):
    from alframework.tools.label_hdf5 import check_external_test_set

    train = _shard_directory(tmp_path / "h5", "data-0000.h5", "data-0001.h5")
    test = {"same": lambda: train, "inside": lambda: _shard_directory(train / "test"),
            "symlinked_directory": lambda: (tmp_path / "test").symlink_to(train) or tmp_path / "test"}.get(layout)
    if test is None:
        test = _shard_directory(tmp_path / "test")
        link = os.symlink if layout == "symlinked_shard" else os.link
        link(train / "data-0001.h5", test / "benchmark.h5")
    else:
        test = test()
    with pytest.raises(ValueError, match="h5_test_dir"):
        check_external_test_set(train, test)
    with pytest.raises(ValueError, match="h5_test_dir"):
        ml.validate_ground_state_training_config({"h5_test_dir": str(test)}, {"h5_dir": str(train)})


def test_hippynn_ground_state_training_refuses_a_missing_external_test_set_at_startup(tmp_path):
    """As HIPPYNN fine-tuning does, rather than when the first member reads it."""
    with pytest.raises(ValueError, match="h5_test_dir not found: .*benchmark"):
        ml.validate_ground_state_training_config({"h5_test_dir": str(tmp_path / "benchmark")},
                                                 {"h5_dir": str(tmp_path / "h5")})


def test_a_separate_external_test_set_passes(tmp_path):
    from alframework.tools.label_hdf5 import check_external_test_set

    train, test = tmp_path / "h5", tmp_path / "benchmark"
    _labeled_shard(train / "data-0000.h5", ["train-0"])
    _labeled_shard(test / "data-0000.h5", ["test-0"], offset=1.0)
    check_external_test_set(train, test)
    check_external_test_set([str(train / "data-0000.h5")], test)
    ml.validate_ground_state_training_config({"h5_test_dir": str(test)}, {"h5_dir": str(train)})


def _labeled_shard(path, ids, offset=0.0):
    from alframework.tools import data_shards
    from alframework.tools.molecules import MoleculesObject

    molecules = []
    for index, frame_id in enumerate(ids):
        atoms = WATER.copy()
        atoms.positions += offset + 0.01 * index
        molecule = MoleculesObject(atoms, frame_id)
        molecule.store_results({"energy": -1.0, "forces": np.zeros((3, 3))})
        molecule.set_converged_flag(True)
        molecules.append(molecule)
    path.parent.mkdir(parents=True, exist_ok=True)
    data_shards.store_current_data(str(path), molecules, {"energy": ["energy", "system", 1.0],
                                                          "forces": ["forces", "atomic", 1.0]})


def test_an_external_test_set_holding_a_copy_of_a_training_shard_is_refused(tmp_path):
    """A copy is another file, so only its frames show it holds training data."""
    from alframework.tools.label_hdf5 import check_external_test_set

    _labeled_shard(tmp_path / "h5" / "data-0000.h5", ["mol-0000-0000000001", "mol-0000-0000000002"])
    (tmp_path / "test").mkdir()
    shutil.copy(tmp_path / "h5" / "data-0000.h5", tmp_path / "test" / "benchmark.h5")
    with pytest.raises(ValueError, match="holds training frames, such as mol-0000-0000000001"):
        check_external_test_set(tmp_path / "h5", tmp_path / "test")
    with pytest.raises(ValueError, match="holds training frames"):
        check_external_test_set([str(tmp_path / "h5" / "data-0000.h5")], tmp_path / "test")


def test_an_external_test_set_from_another_run_may_reuse_frame_ids(tmp_path):
    """Runs name frames the same way, so an ID alone doesn't make a test frame a training frame."""
    from alframework.tools.label_hdf5 import check_external_test_set

    _labeled_shard(tmp_path / "h5" / "data-0000.h5", ["mol-0000-0000000001"])
    _labeled_shard(tmp_path / "test" / "data-0000.h5", ["mol-0000-0000000001"], offset=0.5)
    check_external_test_set(tmp_path / "h5", tmp_path / "test")


def test_training_refuses_a_test_set_holding_its_shards_before_reading_it(tmp_path):
    """The trainer and HIPPYNN fine-tuning both read the external test set through use_separate_test_set."""
    train = _shard_directory(tmp_path / "h5", "data-0000.h5")
    test = _shard_directory(tmp_path / "benchmark")
    os.symlink(train / "data-0000.h5", test / "data-0000.h5")
    database = SimpleNamespace(directory=None, files=[str(train / "data-0000.h5")])
    with pytest.raises(ValueError, match="holds training shards"):
        ml.use_separate_test_set(database, str(test), {}, {}, "species", "energy")
