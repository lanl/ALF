"""Every reader of label shards, replay, fine-tuning and excited-state training, reads a frame's periodicity the same
way, and replay keeps the electronic state a label was made in and refuses a virtual shard with a missing part."""

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from alframework.builders import external_geometry_builder
from alframework.builders.external_geometry_builder import build_external_geometries
from alframework.ml_interfaces.fine_tuning import shard_atoms
from alframework.tools.data_shards import store_current_data
from alframework.tools.molecules import MoleculesObject
from tests.helpers.labels import PROPERTIES, labeled_h2

TWO_STATES = {"E0": ["E0", "system", 1.0], "F0": ["F0", "atomic", 1.0],
              "E1": ["E1", "system", 1.0], "F1": ["F1", "atomic", 1.0]}


def write_group(path, frames=2, **datasets):
    """One shard group of H2 frames with ground- and excited-state labels, plus ``datasets`` such as cell or pbc."""
    with h5py.File(path, "w") as handle:
        group = handle.create_group("H02")
        group["species"] = np.array(["H", "H"], dtype="S")
        group["coordinates"] = np.tile([[4.0, 4.0, 4.0], [4.74, 4.0, 4.0]], (frames, 1, 1))
        for name in ("energy", "E0", "E1"):
            group[name] = np.full(frames, -1.0)
        for name in ("forces", "F0", "F1"):
            group[name] = np.zeros((frames, 2, 3))
        for name, values in datasets.items():
            group[name] = values
    return path


def replay(tmp_path, source, **config):
    return build_external_geometries(["replay-0"], {"sources": [source], "selection_mode": "sequential", **config},
                                     str(tmp_path))[0]


# The electronic state a label was made in.


def test_replay_keeps_the_charge_and_multiplicity_a_label_was_made_in(tmp_path):
    ion = labeled_h2("h2+")
    ion.update_metadata({"charge": 1, "mult": 2})
    store_current_data(str(tmp_path / "ions.h5"), [ion], PROPERTIES)
    metadata = replay(tmp_path, "ions.h5").get_metadata()
    assert (metadata["charge"], metadata["mult"]) == (1, 2)
    metadata = replay(tmp_path, "ions.h5", keep_stored_state=False).get_metadata()
    assert "charge" not in metadata and "mult" not in metadata


def test_an_extxyz_frame_keeps_its_charge_and_multiplicity(tmp_path):
    frames = [Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], info=info)
              for info in ({"charge": -1, "mult": 2, "energy": -3.0}, {"charge": 1}, {})]
    write(tmp_path / "ions.extxyz", frames)
    config = {"sources": ["ions.extxyz"], "selection_mode": "sequential"}

    def states(**settings):
        built = build_external_geometries(["m-0", "m-1", "m-2"], config | settings, str(tmp_path))
        return [{key: value for key, value in molecule.get_metadata().items() if key in ("charge", "mult")}
                for molecule in built]

    assert states() == [{"charge": -1, "mult": 2}, {"charge": 1}, {}]
    assert states(keep_stored_state=False) == [{}, {}, {}]


@pytest.mark.parametrize("info, named", [({"charge": 0.5}, "frame 0: charge must be an integer"),
                                         ({"mult": 0}, "frame 0: mult must be a positive integer")])
def test_an_impossible_state_in_an_extxyz_frame_names_the_file_and_frame(tmp_path, info, named):
    write(tmp_path / "ions.extxyz", Atoms("H", info=info))
    with pytest.raises(ValueError, match="ions.extxyz, " + named):
        replay(tmp_path, "ions.extxyz")


def test_replay_adds_no_state_where_the_shard_stores_none(tmp_path):
    store_current_data(str(tmp_path / "plain.h5"), [labeled_h2("h2")], PROPERTIES)
    metadata = replay(tmp_path, "plain.h5").get_metadata()
    assert "charge" not in metadata and "mult" not in metadata


def test_keep_stored_state_must_be_true_or_false(tmp_path):
    store_current_data(str(tmp_path / "plain.h5"), [labeled_h2("h2")], PROPERTIES)
    with pytest.raises(ValueError, match="keep_stored_state must be true or false"):
        replay(tmp_path, "plain.h5", keep_stored_state="yes")


# Virtual shards.


def test_replay_refuses_a_virtual_shard_whose_part_is_missing(tmp_path):
    """HDF5 would read the missing part as zeros: two atoms at the origin. The index may already be cached."""
    from alframework.tools.label_parts import HDF5HeldLabels, part_directory

    snapshot = tmp_path / "data-0000.h5"
    held = HDF5HeldLabels(snapshot, PROPERTIES, batch_size=1)
    held.hold([labeled_h2("h2")])
    held.commit(snapshot, PROPERTIES, {})
    np.testing.assert_allclose(replay(tmp_path, "data-0000.h5").get_atoms().positions, [[0, 0, 0], [1, 0, 0]])
    next(part_directory(snapshot).glob("part-*.h5")).rename(tmp_path / "moved.h5")
    with pytest.raises(FileNotFoundError, match="required label part"):
        replay(tmp_path, "data-0000.h5")
    external_geometry_builder._SOURCE_INDEX.clear()
    with pytest.raises(FileNotFoundError, match="required label part"):
        replay(tmp_path, "data-0000.h5")


# Periodicity.

# Skewed, with a different cell per frame, so a transposed cell or another frame's shows. Rows are lattice vectors.
CELL = np.array([[[8.0, 0.0, 0.0], [2.0, 9.0, 0.0], [1.0, 3.0, 10.0]],
                 [[8.5, 0.0, 0.0], [-1.0, 9.5, 0.0], [2.5, 0.5, 10.5]]])


@pytest.mark.parametrize("datasets, periodic", [
    ({"cell": CELL}, True),  # ALF's own shards: a cell means periodic
    ({"cell": CELL, "pbc": np.zeros(3, dtype=bool)}, False),  # a molecule in a box
    ({"cell": CELL, "pbc": np.ones((2, 3), dtype=bool)}, True),
    ({}, False),
], ids=["cell_only", "boxed_molecule", "explicit_periodic", "no_cell"])
def test_replay_and_fine_tuning_agree_on_periodicity(tmp_path, datasets, periodic):
    path = write_group(tmp_path / "frames.h5", **datasets)
    replayed = replay(tmp_path, "frames.h5").get_atoms()
    [first, second] = shard_atoms([path])
    for atoms, row in ((replayed, 0), (first, 0), (second, 1)):
        assert atoms.pbc.tolist() == [periodic] * 3
        if "cell" in datasets:
            np.testing.assert_allclose(atoms.cell.array, CELL[row])


def test_fine_tuning_refuses_a_partly_periodic_frame(tmp_path):
    path = write_group(tmp_path / "slab.h5", cell=CELL, pbc=np.array([True, True, False]))
    with pytest.raises(ValueError, match="periodic in some directions but not others"):
        shard_atoms([path])


def test_fine_tuning_reads_a_cell_stored_once_for_its_group(tmp_path):
    frames = shard_atoms([write_group(tmp_path / "static.h5", cell=CELL[0])])
    assert len(frames) == 2
    for atoms in frames:
        assert atoms.pbc.all()
        np.testing.assert_allclose(atoms.cell.array, CELL[0])


@pytest.mark.parametrize("datasets, refused", [
    ({"cell": CELL}, True),
    ({"cell": CELL, "pbc": np.zeros(3, dtype=bool)}, False),
    ({}, False),
], ids=["cell_only", "boxed_molecule", "no_cell"])
def test_excited_state_training_takes_nonperiodic_molecules_only(tmp_path, datasets, refused):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import load_excited_state_h5_arrays

    write_group(tmp_path / "frames.h5", **datasets)
    if refused:
        with pytest.raises(ValueError, match="excited-state training takes nonperiodic molecules"):
            load_excited_state_h5_arrays(str(tmp_path), TWO_STATES)
    else:
        arrays = load_excited_state_h5_arrays(str(tmp_path), TWO_STATES)
        assert arrays is not None


@pytest.mark.parametrize("read_all", [True, False], ids=["every_dataset", "inputs_and_targets_only"])
@pytest.mark.parametrize("datasets, refused", [
    ({"cell": CELL}, 0),
    ({"cell": CELL, "pbc": np.array([[False] * 3, [True] * 3])}, 1),
    ({"cell": CELL, "pbc": np.zeros((2, 3), dtype=bool)}, None),
    ({}, None),
], ids=["cell_only", "one_periodic_frame", "boxed_molecule", "no_cell"])
def test_hippynn_training_without_a_cell_key_takes_nonperiodic_frames_only(tmp_path, datasets, refused, read_all):
    """Without the cell, HIPPYNN would fit periodic labels to isolated clusters. Naming the cell trains on them."""
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    write_group(tmp_path / "frames.h5", **datasets)
    options = dict(quiet=True, seed=1, species_key="species", allow_unfound=read_all,
                   inputs=None if read_all else ["species", "coordinates"],
                   targets=None if read_all else ["energy", "forces"])
    assert len(ALFPyAniDirectoryDB(str(tmp_path), cell_key="cell", **options)) == 2
    if refused is None:
        assert len(ALFPyAniDirectoryDB(str(tmp_path), cell_key=None, **options)) == 2
    else:
        with pytest.raises(ValueError, match=rf"frames.h5:H02 frame {refused} is periodic, but cell_key is not set"):
            ALFPyAniDirectoryDB(str(tmp_path), cell_key=None, **options)


def test_excited_state_training_refuses_periodic_frames_written_by_alf(tmp_path):
    """ALF's writer marks periodic frames with their cell alone, which the loader used to miss."""
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import load_excited_state_h5_arrays

    frames = []
    for index in range(4):
        molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0.74 + 0.01 * index, 0, 0]], cell=[8.0] * 3,
                                         pbc=True), f"h2-{index}")
        molecule.store_results({"E0": -1.0, "F0": np.zeros((2, 3)), "E1": -0.5, "F1": np.zeros((2, 3))})
        molecule.set_converged_flag(True)
        frames.append(molecule)
    store_current_data(str(tmp_path / "data-0000.h5"), frames, TWO_STATES)
    with pytest.raises(ValueError, match="excited-state training takes nonperiodic molecules"):
        load_excited_state_h5_arrays(str(tmp_path), TWO_STATES)
