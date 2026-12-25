"""Check builder output in the coordinator and in standalone geometry previews."""

import json

import numpy as np
import parsl
import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms
from ase.io import read, write
from parsl import python_app

from alframework.builders.external_geometry_builder import external_geometry_builder_task
from alframework.builders.surface_builder import surface_builder_task
from alframework.tools.builder_outputs import builder_outputs
from alframework.tools.molecules import MoleculesObject
from tests.helpers.driver import MODEL_PATTERN, coordinator_builders, run_alf_driver


def test_one_structure_or_a_list_comes_back_as_the_same_objects():
    molecule = MoleculesObject(Atoms("H"), "id")
    assert builder_outputs(molecule, "builder") == [molecule]
    assert builder_outputs([molecule], "builder")[0] is molecule
    assert builder_outputs([], "builder") == []


UNSUPPORTED = {
    "tuple": lambda moleculeid: (MoleculesObject(Atoms("H"), moleculeid),),
    "legacy record": lambda moleculeid: [{"moleculeid": moleculeid}, Atoms("H"), {}],
    "atoms": lambda moleculeid: Atoms("H"),
    "none": lambda moleculeid: None,
}


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("phase", ["bootstrap", "active learning", "--test_builder"])
@pytest.mark.parametrize("returned", UNSUPPORTED, ids=str)
def test_an_unsupported_builder_return_stops_the_coordinator_naming_the_builder(tmp_path, monkeypatch,
                                                                                phase, returned):
    if phase == "active learning":
        (tmp_path / MODEL_PATTERN.format(0)).mkdir(parents=True)
    if phase == "--test_builder":
        preview, code = run_preview(tmp_path, monkeypatch, coordinator_builders(UNSUPPORTED[returned]))
        assert code == 1
        assert preview["error"]["type"] == "TypeError"
        assert "Builder mock.builder" in preview["error"]["message"]
        assert "MoleculesObject" in preview["error"]["message"]
        return
    with pytest.raises(TypeError, match="Builder mock.builder.*MoleculesObject"):
        run_alf_driver(tmp_path, monkeypatch, **coordinator_builders(UNSUPPORTED[returned]),
                       bootstrap_set=1, parallel_samplers=1, target_queued_QM=1, save_h5_threshold=0,
                       poll_interval=0.01)


def run_preview(tmp_path, monkeypatch, tasks, args=(), **settings):
    with pytest.raises(SystemExit) as stopped:
        run_alf_driver(tmp_path, monkeypatch, **tasks, parallel_samplers=1, target_queued_QM=1,
                       arguments=["--test_builder", "--builder_output_dir", "preview", *args], **settings)
    return json.loads((tmp_path / "preview/report.json").read_text()), stopped.value.code


@pytest.mark.integration
def test_test_builder_refuses_a_builder_that_returns_no_structures(tmp_path, monkeypatch):
    preview, code = run_preview(tmp_path, monkeypatch, coordinator_builders(lambda moleculeid: []), bootstrap_set=1)
    assert code == 1
    assert preview["missing_ids"] == ["mol-boot-0000000000"]
    assert "returned no structures for --test_builder" in preview["error"]["message"]
    assert not (tmp_path / "preview/structures.extxyz").exists()


@pytest.mark.integration
def test_builder_preview_exports_geometry_without_starting_or_touching_the_campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(parsl, "load", lambda *_: pytest.fail("The local builder preview must not load Parsl"))
    status = tmp_path / "status.json"
    status.write_text('{"current_h5_id": 99}')
    atoms = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[5, 6, 7], pbc=True, tags=[1, 2])
    atoms.set_constraint(FixAtoms(indices=[0]))

    def build(moleculeid):
        structure = MoleculesObject(atoms, moleculeid)
        structure.update_metadata({"surface_builder": {"miller_index": np.array([1, 1, 0]), "material_id": "test"}})
        return structure

    tasks = coordinator_builders(build)
    tasks["ml"].func.validate_config = lambda *_: pytest.fail("The preview must not validate the ML checkpoint")
    preview, code = run_preview(tmp_path, monkeypatch, tasks, ["--builder_count", "2"],
                                maximum_builder_structures=4)
    assert code == 0 and preview["error"] is None
    frames = read(tmp_path / "preview/structures.extxyz", index=":")
    assert [frame.info["molecule_id"] for frame in frames] == ["mol-boot-0000000000", "mol-boot-0000000001"]
    for frame, row in zip(frames, preview["structures"], strict=True):
        np.testing.assert_allclose(frame.positions, atoms.positions)
        np.testing.assert_allclose(frame.cell.array, atoms.cell.array)
        np.testing.assert_array_equal(frame.pbc, atoms.pbc)
        np.testing.assert_array_equal(frame.get_tags(), atoms.get_tags())
        constraint, = frame.constraints
        assert isinstance(constraint, FixAtoms) and constraint.get_indices().tolist() == [0]
        assert row["atom_count"] == 2 and row["fixed_atom_indices"] == [0]
        assert row["metadata"]["surface_builder"] == {"miller_index": [1, 1, 0], "material_id": "test"}
    assert status.read_text() == '{"current_h5_id": 99}'
    for name in ("status.json.lock", "runinfo", "models", "h5"):
        assert not (tmp_path / name).exists()


@pytest.mark.integration
@pytest.mark.parametrize("settings", [
    {"maximum_builder_structures": 2},
    {"sizing": {"trajectories_per_sampler_task": 2}},
], ids=["explicit-width", "sized-width"])
def test_builder_preview_uses_bootstrap_batch_width_and_reports_unreturned_ids(tmp_path, monkeypatch, settings):
    calls = []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeids, current_molecule_id, current_h5_id):
        calls.append((moleculeids, current_molecule_id, current_h5_id))
        return [MoleculesObject(Atoms("H"), moleculeids[-1])]

    tasks = coordinator_builders(None) | {"builder": builder}
    preview, code = run_preview(tmp_path, monkeypatch, tasks, ["--builder_count", "3"], **settings)
    first, second, third = [f"mol-boot-{i:010d}" for i in range(3)]
    assert calls == [([first, second], 2, 0), ([third], 3, 0)]
    assert code == 0
    assert preview["requested_ids"] == [first, second, third]
    assert preview["missing_ids"] == [first]
    assert [record["moleculeid"] for record in preview["structures"]] == [second, third]
    assert not (tmp_path / "status.json").exists()


@pytest.mark.integration
def test_builder_preview_honors_the_finite_bootstrap_limit_for_a_sequential_source(tmp_path, monkeypatch):
    write(tmp_path / "source.extxyz", [Atoms("H", positions=[[i, 0, 0]]) for i in range(3)])
    tasks = coordinator_builders(None) | {"builder": external_geometry_builder_task}
    builder_config = dict(sources=["source.extxyz"], selection_mode="sequential")
    preview, code = run_preview(tmp_path, monkeypatch, tasks, ["--builder_count", "8"], builder_config=builder_config,
                                bootstrap_set=3, finite_bootstrap=True, maximum_builder_structures=2)
    assert code == 0 and preview["requested_count"] == 8
    assert len(preview["requested_ids"]) == 3 and preview["missing_ids"] == []
    assert [entry["metadata"]["geometry_index"] for entry in preview["structures"]] == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("mode, repeated", [("deterministic_hash", 3), ("shuffled", 0)])
def test_builder_preview_counts_structures_that_repeat_a_source_frame(tmp_path, monkeypatch, capsys, mode, repeated):
    write(tmp_path / "source.extxyz", [Atoms("He", positions=[[n, 0, 0]]) for n in range(8)])
    tasks = coordinator_builders(None) | {"builder": external_geometry_builder_task}
    preview, code = run_preview(tmp_path, monkeypatch, tasks, ["--builder_count", "8"],
                                builder_config=dict(sources=["source.extxyz"], selection_mode=mode))
    used = {entry["metadata"]["geometry_index"] for entry in preview["structures"]}
    assert code == 0 and preview["repeated_source_frames"] == 8 - len(used) == repeated
    assert (f"{repeated} of 8 structures repeat a source frame" in capsys.readouterr().out) == bool(repeated)


def test_a_misspelled_selection_mode_stops_before_the_builder_runs(tmp_path, monkeypatch):
    write(tmp_path / "source.extxyz", Atoms("He"))
    tasks = coordinator_builders(None) | {"builder": external_geometry_builder_task}
    preview, code = run_preview(tmp_path, monkeypatch, tasks,
                                builder_config=dict(sources=["source.extxyz"], selection_mode="shuffle"))
    assert code == 1 and preview["requested_ids"] == []
    assert "selection_mode must be one of" in preview["error"]["message"]


def test_builder_preview_saves_earlier_structures_after_a_geometry_error(tmp_path, monkeypatch, capsys):
    def build(moleculeid):
        atoms = Atoms("H")
        if moleculeid.endswith("1"):
            atoms.positions[0, 0] = np.nan
        return MoleculesObject(atoms, moleculeid)

    preview, code = run_preview(tmp_path, monkeypatch, coordinator_builders(build), ["--builder_count", "3"])
    assert code == 1
    assert preview["requested_ids"] == ["mol-boot-0000000000", "mol-boot-0000000001"]
    assert [record["moleculeid"] for record in preview["structures"]] == ["mol-boot-0000000000"]
    frame, = read(tmp_path / "preview/structures.extxyz", index=":")
    assert frame.info["molecule_id"] == "mol-boot-0000000000"
    assert preview["error"]["requested_ids"] == ["mol-boot-0000000001"]
    assert "Nonfinite coordinates" in capsys.readouterr().err


@pytest.mark.integration
def test_builder_preview_reports_a_surface_atom_cap_error(tmp_path, monkeypatch, capsys):
    write(tmp_path / "copper.extxyz", bulk("Cu", "fcc", cubic=True))
    tasks = coordinator_builders(None) | {"builder": surface_builder_task}
    config = dict(bulk_file="copper.extxyz", miller_indices=[[1, 1, 1]], max_atoms=1)
    preview, code = run_preview(tmp_path, monkeypatch, tasks, builder_config=config)
    assert code == 1 and preview["structures"] == []
    # The builder's startup check refuses the cap before any ID is requested.
    assert preview["requested_ids"] == preview["error"]["requested_ids"] == []
    assert "max_atoms=1" in preview["error"]["message"]
    assert "max_atoms=1" in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.slow
def test_combined_builder_and_qm_check_still_runs_on_the_debug_path(tmp_path, monkeypatch):
    def build(moleculeid):
        return MoleculesObject(Atoms("H"), moleculeid)

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        assert molecule_object.get_moleculeid() == "test_builder"
        molecule_object.store_results({"energy": np.array(-1.), "forces": np.zeros((1, 3))})
        molecule_object.set_converged_flag(True)
        return molecule_object

    tasks = coordinator_builders(build) | {"qm": qm}
    with pytest.raises(SystemExit) as stopped:
        run_alf_driver(tmp_path, monkeypatch, **tasks, arguments=["--test_builder", "--test_qm"],
                       parallel_samplers=1, target_queued_QM=1)
    assert stopped.value.code in (None, 0)
    assert (tmp_path / "qm_test.h5").is_file()
    assert not list(tmp_path.glob("builder_preview-*"))


def test_a_builder_gets_one_id_unless_it_takes_a_list():
    from alframework.tools.builder_outputs import builder_width, builds_batches

    def one(moleculeid, builder_config):
        pass

    def many(moleculeids, builder_config):
        pass

    assert not builds_batches(one) and builds_batches(python_app(executors=["x"])(many))
    assert builder_width(one, {"maximum_builder_structures": 8}) == 1
    assert builder_width(many, {"maximum_builder_structures": 8}) == 8
    assert builder_width(many, {}) == 1
    for bad in (0, True):  # The full set of bad values is tested on integer() itself.
        with pytest.raises(ValueError, match="maximum_builder_structures must be a positive integer"):
            builder_width(one, {"maximum_builder_structures": bad})


@pytest.mark.integration
@pytest.mark.slow
def test_a_single_id_builder_gets_every_id_once_whatever_maximum_builder_structures_says(tmp_path, monkeypatch):
    """The bootstrap reserves one ID per task for a builder that takes one, so none is skipped or overcounted."""
    import numpy as np
    from tests.helpers.driver import stored_ids
    from tests.helpers.molecules import SPRING_WATER

    calls, training = [], []

    @python_app(executors=["finite_executor"])
    def builder(moleculeid):
        calls.append(moleculeid)
        return MoleculesObject(SPRING_WATER.copy(), moleculeid)

    @python_app(executors=["finite_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["finite_executor"])
    def label(molecule_objects):
        for molecule in molecule_objects:
            molecule.store_results(dict(energy=-1.0, forces=np.zeros((3, 3))))
            molecule.set_converged_flag(True)
        return molecule_objects

    @python_app(executors=["finite_executor"])
    def train(current_training_id):
        training.extend(stored_ids(tmp_path / "h5"))
        return [True] * 4, current_training_id

    run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=label, ml=train,
                   executors=("finite_executor",),
                   qm_config={"batching": {"mode": "native", "batch_size": 4, "partial_policy": "timeout",
                                           "max_wait_seconds": 0.001}},
                   stop_when=lambda status: status["current_model_id"] >= 0, bootstrap_set=5, finite_bootstrap=True,
                   maximum_builder_structures=4, parallel_samplers=8, target_queued_QM=8, save_h5_threshold=4,
                   gpus_per_node=0)
    assert sorted(name for name in calls if name.startswith("mol-boot-")) == [f"mol-boot-{i:010d}" for i in range(5)]
    assert len(training) == 5
    learning = sorted(int(name.rsplit("-", 1)[1]) for name in calls if not name.startswith("mol-boot-"))
    assert learning and learning == list(range(learning[0], learning[0] + len(learning)))


@pytest.mark.integration
@pytest.mark.slow
def test_shuffled_external_geometries_never_repeat_a_frame_from_one_model_to_the_next(tmp_path, monkeypatch):
    """Molecule IDs count from 0 again for each newer model, so the coordinator tells builders how many came before."""
    write(tmp_path / "source.extxyz", [Atoms("He", positions=[[n, 0, 0]]) for n in range(400)])
    picked = []

    @python_app(executors=["finite_executor"])
    def builder(moleculeids, builder_config, master_directory, earlier_molecule_ids=0):
        built = external_geometry_builder_task.func(moleculeids=moleculeids, builder_config=builder_config,
                                                    master_directory=master_directory,
                                                    earlier_molecule_ids=earlier_molecule_ids)
        picked.extend((m.get_moleculeid(), m.get_metadata()["geometry_index"]) for m in built)
        return built

    @python_app(executors=["finite_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["finite_executor"])
    def label(molecule_objects):
        for molecule in molecule_objects:
            molecule.store_results(dict(energy=-1.0, forces=np.zeros((1, 3))))
            molecule.set_converged_flag(True)
        return molecule_objects

    @python_app(executors=["finite_executor"])
    def train(current_training_id):
        return [True] * 4, current_training_id

    run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=label, ml=train,
                   executors=("finite_executor",),
                   builder_config=dict(sources=["source.extxyz"], selection_mode="shuffled"),
                   qm_config={"batching": {"mode": "native", "batch_size": 4, "partial_policy": "timeout",
                                           "max_wait_seconds": 0.001}},
                   stop_when=lambda status: status["current_model_id"] >= 2, bootstrap_set=4,
                   maximum_builder_structures=2, parallel_samplers=4, target_queued_QM=8, save_h5_threshold=4,
                   gpus_per_node=0)
    numbers = [int(name.rsplit("-", 1)[1]) for name, _ in picked]
    assert len({name[:8] for name, _ in picked}) >= 3 and len(set(numbers)) < len(numbers) < 400
    frames = [frame for _, frame in picked]
    assert len(set(frames)) == len(frames)
