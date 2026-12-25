"""Foundation-model teacher labeling: batches, failures, label sources, startup checks, and the real loop.

Uses a real TorchSim Lennard-Jones model for batching, which needs torch and TorchSim, and an ASE
calculator or scripted teacher otherwise. Tiny MACE and UMA models with random weights are labeled
with in the CI jobs that install those packages.
"""

import hashlib
import json

import h5py
import numpy as np
import pytest
from ase import Atoms
from parsl import python_app

from alframework.qm_interfaces import teacher_interface as ti
from alframework.tools import data_shards, label_sources
from alframework.tools.labeling_coordinator import LabelingCoordinator
from alframework.tools.molecules import MoleculesObject
from tests.helpers import teachers
from tests.helpers.driver import MODEL_PATTERN, run_alf_driver
from tests.helpers.labels import PROPERTIES
from tests.helpers.molecules import WATER

LOADER = "tests.helpers.teachers.load_{}_teacher"
# A QM labeler's configuration, for runs that switch between a teacher and QM.
EMT = {"ASE_calculator": "ase.calculators.emt.EMT"}


@pytest.fixture(autouse=True)
def fresh_workers():
    ti._TEACHERS.clear()
    teachers.LOADS.clear()
    yield
    ti._TEACHERS.clear()


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "teacher.model"
    path.write_bytes(b"weights")
    return path


def config(checkpoint, kind="scripted", **options):
    return {"teacher": {"loader": LOADER.format(kind), "checkpoint": str(checkpoint), "device": "cpu",
                        "name": f"{kind}-teacher", "options": options}}


def structures(count=6, periodic=(), seed=0):
    rng = np.random.default_rng(seed)
    result = []
    for index in range(count):
        atoms = Atoms("H" * (2 + index % 3), positions=rng.uniform(0, 3, (2 + index % 3, 3)))
        if index in periodic:
            atoms.set_cell([6.0, 6.0, 6.0])
            atoms.pbc = True
        result.append(MoleculesObject(atoms, f"mol-0000-{index:010d}"))
    return result


def label(molecules, qm_config, **kw):
    return ti.label_with_teacher(molecules, qm_config, PROPERTIES, **kw)


def results(molecules):
    return [(m.get_results()["energy"], m.get_results()["forces"]) for m in molecules]


# Batches.


@pytest.mark.science
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_teacher_batches_match_one_at_a_time(checkpoint, width):
    pytest.importorskip("torch_sim")
    qm_config = config(checkpoint, "lennard_jones")
    single = [label([m], qm_config)[0] for m in structures(8, periodic={2, 5})]
    batched = structures(8, periodic={2, 5})
    for start in range(0, len(batched), width):
        label(batched[start:start + width], qm_config)
    for (e1, f1), (e2, f2) in zip(results(single), results(batched), strict=True):
        assert e2 == pytest.approx(e1, abs=1e-12)
        np.testing.assert_allclose(f2, f1, atol=1e-12)
    assert all(m.check_convergence() for m in batched)


def test_teacher_returns_labels_on_the_right_molecules_in_input_order(checkpoint):
    pytest.importorskip("torch_sim")
    qm_config = config(checkpoint, "lennard_jones")
    molecules = structures(6, periodic={0, 3})
    order = [4, 0, 5, 2, 1, 3]
    shuffled = [molecules[index] for index in order]
    returned = label(shuffled, qm_config)
    assert [m.get_moleculeid() for m in returned] == [m.get_moleculeid() for m in shuffled]
    alone = {m.get_moleculeid(): label([m], qm_config)[0].get_results() for m in structures(6, periodic={0, 3})}
    for molecule in returned:
        assert molecule.get_results()["energy"] == pytest.approx(alone[molecule.get_moleculeid()]["energy"], abs=1e-12)
        np.testing.assert_allclose(molecule.get_results()["forces"], alone[molecule.get_moleculeid()]["forces"],
                                   atol=1e-12)


def test_teacher_evaluates_periodic_and_open_structures_separately(checkpoint):
    molecules = structures(6, periodic={1, 4})
    label(molecules, config(checkpoint))
    teacher = next(iter(ti._TEACHERS.values()))
    assert sorted(len(call) for call in teacher.calls) == [2, 4]


def test_ase_teacher_matches_its_calculator(checkpoint):
    from tests.helpers.fakes import PairSpringCalculator

    molecule = structures(1)[0]
    label([molecule], config(checkpoint, "spring"))
    atoms = molecule.get_atoms().copy()
    atoms.calc = PairSpringCalculator(3.5)
    assert molecule.get_results()["energy"] == pytest.approx(atoms.get_potential_energy())
    np.testing.assert_allclose(molecule.get_results()["forces"], atoms.get_forces())


# Failures.


def test_teacher_isolates_a_structure_that_breaks_a_batch(checkpoint):
    molecules = structures(8)
    label(molecules, config(checkpoint, fail_on_size=4))
    bad = [m for m in molecules if len(m.get_atoms()) == 4]
    assert bad and all(not m.check_convergence() for m in bad)
    assert all(m.check_convergence() for m in molecules if len(m.get_atoms()) != 4)
    error = bad[0].get_metadata()["qm_error"]
    assert "unsupported structure" in error and "batch error" in error


def test_teacher_that_returns_too_few_labels_leaves_no_structure_unlabeled(checkpoint):
    """Results paired with structures would leave the extra one with no label and no reason."""
    molecules = label(structures(4), config(checkpoint, drop_last=True))
    # The batch is split until each structure is labeled alone, which the stand-in answers in full.
    assert len(molecules) == 4 and all(m.check_convergence() for m in molecules)
    for molecule in molecules:  # Each its own label, not a neighbor's of the same size.
        energy, forces = teachers.scripted_label(molecule.get_atoms())
        assert molecule.get_results()["energy"] == pytest.approx(energy)
        np.testing.assert_allclose(molecule.get_results()["forces"], forces)


@pytest.mark.parametrize("options, properties, returned", [
    ({"unasked_stress": True}, PROPERTIES, 3),
    ({}, dict(PROPERTIES, stress=["stress", "system", 1.0]), 2)], ids=["unasked_stress", "missing_stress"])
def test_teacher_whose_evaluate_returns_the_wrong_lists_stops_without_splitting_the_batch(checkpoint, options,
                                                                                        properties, returned):
    """A loader's mistake is named once, rather than recorded as a failure of every structure after the batch is
    split down to single structures."""
    with pytest.raises(TypeError, match=f"teacher.loader '{LOADER.format('scripted')}' built a teacher whose "
                                        f"evaluate returned {returned} lists"):
        ti.label_with_teacher(structures(4, periodic=range(4)), config(checkpoint, **options), properties)
    [teacher] = ti._TEACHERS.values()
    assert teacher.calls == [[2, 3, 4, 2]]


def test_teacher_marks_non_finite_labels_unconverged(checkpoint):
    molecules = label(structures(2), config(checkpoint, energy=float("nan")))
    assert not any(m.check_convergence() for m in molecules)
    assert "non-finite" in molecules[0].get_metadata()["qm_error"]


def test_teacher_keeps_large_finite_forces(checkpoint):
    molecules = label(structures(2), config(checkpoint, force=5000.0))
    assert all(m.check_convergence() for m in molecules)


def test_teacher_that_cannot_load_fails_the_task(checkpoint):
    with pytest.raises(RuntimeError, match="checkpoint is corrupt"):
        label(structures(1), config(checkpoint, "broken"))


def test_teacher_loads_once_per_worker_and_again_for_new_settings(checkpoint):
    qm_config = config(checkpoint)
    label(structures(2), qm_config)
    label(structures(2), qm_config)
    assert len(teachers.LOADS) == 1
    label(structures(2), config(checkpoint, energy=-2.0))
    assert len(teachers.LOADS) == 2 and len(ti._TEACHERS) == 1, "only one teacher is held per worker"


def test_teacher_rejects_elements_it_has_no_parameters_for(checkpoint):
    molecules = structures(2)
    molecules[1].get_atoms().set_atomic_numbers([8] * len(molecules[1].get_atoms()))
    label(molecules, config(checkpoint, elements=[1]))
    assert molecules[0].check_convergence() and not molecules[1].check_convergence()
    assert "atomic numbers [8]" in molecules[1].get_metadata()["qm_error"]


@pytest.mark.parametrize("metadata", [{"charge": 1}, {"mult": 3}], ids=["charged", "open_shell"])
def test_teacher_without_charge_and_spin_rejects_other_states(checkpoint, metadata):
    molecule = structures(1)[0]
    molecule.update_metadata(metadata)
    label([molecule], config(checkpoint))
    assert not molecule.check_convergence()
    assert "neutral singlets" in molecule.get_metadata()["qm_error"]


def test_a_teacher_checkpoint_replaced_in_place_is_loaded_again_and_recorded(checkpoint):
    """A worker that already holds a teacher reloads it when its checkpoint changes, and records the new hash."""
    import os
    first = structures(1)
    label(first, config(checkpoint))
    before = checkpoint.stat()
    # The same size in place, until the file system records a new change time, then the old modified time restored.
    while checkpoint.stat().st_ctime_ns == before.st_ctime_ns:
        checkpoint.write_bytes(b"weightz")
    os.utime(checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
    second = structures(1)
    label(second, config(checkpoint))
    recorded = [m[0].get_metadata()[label_sources.LABEL_SOURCE]["checkpoint_sha256"] for m in (first, second)]
    assert recorded == [hashlib.sha256(b"weights").hexdigest(), hashlib.sha256(b"weightz").hexdigest()]
    [teacher] = ti._TEACHERS.values()
    assert teacher.weights == b"weightz", "the recorded hash names the checkpoint the worker loaded"


def test_teacher_with_charge_and_spin_receives_them(checkpoint):
    molecules = structures(3)  # H2, H3 and H4.
    molecules[0].update_metadata({"charge": -1, "mult": 2})
    molecules[1].update_metadata({"mult": 2})
    label(molecules, config(checkpoint, charge_spin=True))
    teacher = next(iter(ti._TEACHERS.values()))
    assert {(info["charge"], info["spin"]) for info in teacher.infos} == {(-1, 2), (0, 2), (0, 1)}
    assert all(m.check_convergence() for m in molecules)


def test_teacher_with_charge_and_spin_refuses_a_state_the_electrons_cannot_have(checkpoint):
    molecules = structures(2)  # H2 and H3: three electrons can't be a singlet.
    label(molecules, config(checkpoint, charge_spin=True))
    assert [m.check_convergence() for m in molecules] == [True, False]
    assert "Multiplicity 1 is impossible with 3 electrons" in molecules[1].get_metadata()["qm_error"]


def test_non_periodic_teacher_refuses_periodic_structures(checkpoint):
    molecules = structures(4, periodic={1, 2})
    label(molecules, config(checkpoint, periodic=False))
    assert [m.check_convergence() for m in molecules] == [True, False, False, True]
    assert "allow_periodic" in molecules[1].get_metadata()["qm_error"]
    teacher = next(iter(ti._TEACHERS.values()))
    assert sorted(len(call) for call in teacher.calls) == [2]  # Only the open pair was evaluated.


def test_non_periodic_teacher_labels_periodic_structures_when_allowed(checkpoint):
    qm_config = config(checkpoint, periodic=False)
    qm_config["teacher"]["allow_periodic"] = True
    molecules = label(structures(4, periodic={1, 2}), qm_config)
    assert all(m.check_convergence() for m in molecules)
    assert molecules[1].get_metadata()["label_source"]["allow_periodic"] is True


def test_teacher_that_does_not_say_labels_periodic_structures(checkpoint):
    molecules = label(structures(3, periodic={0, 2}), config(checkpoint))
    assert not hasattr(next(iter(ti._TEACHERS.values())), "supports_periodic")
    assert all(m.check_convergence() for m in molecules)


@pytest.mark.parametrize("cls", [ti.TorchSimTeacher, ti.AseTeacher])
def test_library_teachers_support_periodic_structures_by_default(cls):
    assert cls(None, "package").supports_periodic is True
    assert cls(None, "package", supports_periodic=False).supports_periodic is False


@pytest.mark.parametrize("task,periodic", [("omol", False), ("omat", True), ("oc20", True), ("omc", True),
                                           ("odac", True)])
def test_uma_omol_is_the_only_non_periodic_task(task, periodic):
    assert ti.uma_task_supports_periodic(task) is periodic


# Reference values.


def _constrained_pair():
    from ase.constraints import FixAtoms, Hookean

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.6]])
    free = MoleculesObject(atoms.copy(), "mol-0000-0000000000")
    atoms.set_constraint([FixAtoms(indices=[0]), Hookean(a1=0, a2=1, rt=0.5, k=10.0)])
    return free, MoleculesObject(atoms, "mol-0000-0000000001")


def test_a_teacher_labels_a_constrained_structure_with_its_physical_energy_and_forces(checkpoint):
    """A builder's FixAtoms, or a Hookean restraint, belongs to sampling: the label is the potential's own energy
    and forces, and the structure keeps its constraints."""
    free, constrained = _constrained_pair()
    (free_energy, free_forces), (energy, forces) = results(label([free, constrained], config(checkpoint, "spring")))
    assert np.abs(free_forces[0]).max() > 0.1
    assert energy == pytest.approx(free_energy)
    np.testing.assert_allclose(forces, free_forces)
    assert [type(c).__name__ for c in constrained.get_atoms().constraints] == ["FixAtoms", "Hookean"]


class _StateCalculator:
    """An ASE calculator whose energy is the charge plus a tenth of the multiplicity, read from ``atoms.info``, and
    whose forces are that energy on every component. ASE's cache compares positions, numbers and cell, not info."""

    def __new__(cls):
        from ase.calculators.calculator import Calculator

        class StateCalculator(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=()):
                super().calculate(atoms, properties, system_changes)
                value = atoms.info["charge"] + 0.1 * atoms.info["spin"]
                self.results = {"energy": value, "forces": np.full((len(atoms), 3), value)}

        return StateCalculator()


def test_an_ase_teacher_never_reuses_a_result_across_charge_or_multiplicity():
    teacher = ti.AseTeacher(_StateCalculator(), "ase", supports_charge_spin=True)
    states = [(0, 1), (1, 2), (1, 2), (0, 1), (0, 3)]
    molecules = []
    for index, (charge, mult) in enumerate(states):
        molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]), f"mol-0000-{index:010d}")
        molecule.update_metadata({"charge": charge, "mult": mult})
        molecules.append(molecule)
    energies, forces = teacher.evaluate([ti._atoms(molecule, teacher) for molecule in molecules])
    expected = [charge + 0.1 * mult for charge, mult in states]
    np.testing.assert_allclose(energies, expected)
    np.testing.assert_allclose([f[0, 0] for f in forces], expected)


# Provenance.


def test_teacher_is_named_after_its_checkpoint_by_default(checkpoint):
    qm_config = config(checkpoint)
    qm_config["teacher"].pop("name")
    molecule = label(structures(1), qm_config)[0]
    assert molecule.get_metadata()["label_source"]["teacher"] == "teacher"


def test_teacher_checks_properties_again_when_labeling(checkpoint):
    """``properties_list`` is re-read every loop, so an edit after startup must still be caught."""
    hartree = dict(PROPERTIES, energy=["energy", "system", 27.211386])
    with pytest.raises(ValueError, match="unit factor"):
        ti.label_with_teacher(structures(1), config(checkpoint), hartree)


def test_teacher_labels_record_the_teacher(checkpoint):
    molecule = label(structures(1), config(checkpoint))[0]
    source = molecule.get_metadata()["label_source"]
    assert source["teacher"] == "scripted-teacher"
    assert source["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert source["units"] == {"energy": "eV", "forces": "eV/Å"}
    assert source["loader"] == LOADER.format("scripted")
    assert source["allow_periodic"] is False


def test_store_writes_the_teacher_onto_the_shard_as_its_label_source(checkpoint, tmp_path):
    molecules = label(structures(4, periodic=set()), config(checkpoint, fail_on_size=4))
    path = tmp_path / "data-0000.h5"
    data_shards.store_current_data(str(path), molecules, PROPERTIES)
    (source,) = label_sources.read_label_sources(path)
    assert source["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()
    with h5py.File(path) as handle:
        assert sum(len(group["energy"]) for group in handle.values()) == sum(m.check_convergence() for m in molecules)


def test_shard_without_converged_teacher_labels_records_no_teacher(checkpoint, tmp_path):
    molecules = label(structures(2), config(checkpoint, energy=float("nan")))
    path = tmp_path / "data-0000.h5"
    data_shards.store_current_data(str(path), molecules, PROPERTIES)
    assert label_sources.read_label_sources(path) == []


def test_qm_shards_are_unchanged(tmp_path):
    molecule = structures(1)[0]
    molecule.store_results({"energy": -1.0, "forces": np.zeros((2, 3))})
    molecule.set_converged_flag(True)
    path = tmp_path / "data-0000.h5"
    data_shards.store_current_data(str(path), [molecule], PROPERTIES)
    with h5py.File(path) as handle:
        assert "label_sources" not in handle.attrs
    assert label_sources.read_label_sources(path) == []


def test_hippynn_reads_a_shard_that_records_label_sources(checkpoint, tmp_path):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    data_shards.store_current_data(str(tmp_path / "data-0000.h5"), label(structures(4), config(checkpoint)), PROPERTIES)
    database = ALFPyAniDirectoryDB(directory=str(tmp_path), inputs=["species", "coordinates"],
                                   targets=["energy", "forces"], quiet=True, seed=0)
    assert len(database.arr_dict["energy"]) == 4


def test_label_sources_record_what_a_model_learned_from(checkpoint, tmp_path):
    h5 = tmp_path / "h5"
    h5.mkdir()
    data_shards.store_current_data(str(h5 / "data-0000.h5"), label(structures(2), config(checkpoint)), PROPERTIES)
    qm = structures(1)[0]
    qm.store_results({"energy": -1.0, "forces": np.zeros((2, 3))})
    qm.set_converged_flag(True)
    data_shards.store_current_data(str(h5 / "data-0001.h5"), [qm], PROPERTIES)
    label_sources.write_label_sources(tmp_path / "models/model-0001", h5)
    record = json.loads((tmp_path / "models/model-0001/label_sources.json").read_text())
    assert [source["teacher"] for source in record["label_sources"]] == ["scripted-teacher"]
    assert record["shards_without_label_sources"] == ["data-0001.h5"] and record["shards"] == 2


def test_label_sources_failure_is_reported_not_raised(tmp_path, capsys):
    (tmp_path / "file").write_text("")
    label_sources.write_label_sources(tmp_path / "file" / "ensemble", tmp_path)
    assert "Could not record label sources" in capsys.readouterr().out


# Startup checks.


def master(tmp_path, **settings):
    return dict(properties_list=PROPERTIES, master_directory=str(tmp_path), **settings)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda c: c["teacher"].pop("loader"), "teacher.loader"),
        (lambda c: c["teacher"].pop("checkpoint"), "teacher.checkpoint"),
        (lambda c: c["teacher"].update(checkpoint="missing.model"), "checkpoint not found"),
        (lambda c: c["teacher"].update(dtype="float16"), "teacher.dtype"),
        (lambda c: c["teacher"].update(allow_mixed_labels="yes"), "allow_mixed_labels"),
        (lambda c: c["teacher"].update(allow_periodic=1), "allow_periodic"),
        (lambda c: c["teacher"].update(options={"compute_stress": "no"}),
         "teacher.options.compute_stress must be true or false, not 'no'"),
        (lambda c: c.pop("teacher"), "'teacher' block"),
    ],
    ids=["no_loader", "no_checkpoint", "missing_checkpoint", "bad_dtype", "bad_mixed_flag", "bad_periodic_flag",
         "bad_stress_flag", "no_block"],
)
def test_teacher_config_mistakes_stop_alf_at_startup(checkpoint, tmp_path, change, message):
    qm_config = config(checkpoint)
    change(qm_config)
    with pytest.raises(ValueError, match=message):
        ti.validate_teacher_config(qm_config, master(tmp_path))


@pytest.mark.parametrize(
    "properties,message",
    [
        ({"energy": ["energy", "system", 27.211386]}, "unit factor"),
        ({"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 51.42]}, "unit factor"),
        ({"energy": ["energy", "system", 1.0], "dipole": ["dipole", "system", 1.0]}, "not 'dipole'"),
        ({"energy": ["energy", "atomic", 1.0]}, "must be 'system'"),
        ({"forces": ["forces", "atomic", 1.0]}, "needs an 'energy'"),
        ({"energy": ["energy", "system", 1.0], "stress": ["stress", "atomic", 1.0]}, "'stress'\\] must be 'system'"),
        ({"energy": ["energy", "system", 1.0], "stress": ["stress", "system", 160.2]}, "eV, eV/Å and eV/Å³"),
        ({"energy": ["energy", "system", 1.0], "stress": ["stress", "system", 1.0]},
         "teacher.loader 'tests.helpers.teachers.load_scripted_teacher' doesn't declare supports_stress"),
    ],
    ids=["hartree_energy", "hartree_forces", "other_property", "wrong_scope", "no_energy", "stress_scope", "gpa_stress",
         "stress_unsupported"],
)
def test_teacher_refuses_properties_it_cannot_give(checkpoint, tmp_path, properties, message):
    with pytest.raises(ValueError, match=message):
        ti.validate_teacher_config(config(checkpoint), dict(master(tmp_path), properties_list=properties))


def _stress_teacher(kind, checkpoint, directory):
    """The QM configuration of a real TorchSim teacher with random weights, after skipping if its package is missing,
    and the strain step and tolerances its precision allows."""
    pytest.importorskip("torch_sim")
    if kind == "lennard_jones":
        return config(checkpoint, kind), dict(step=1e-6, rtol=1e-5, atol=1e-9)
    if kind == "mace":
        pytest.importorskip("mace")
        import torch

        from tests.helpers.mace import tiny_mace

        torch.save(tiny_mace([1]), directory / "tiny.model")
        teacher = dict(loader="alframework.qm_interfaces.teacher_interface.load_mace_teacher",
                       checkpoint=str(directory / "tiny.model"))
        tolerances = dict(step=1e-6, rtol=1e-5, atol=1e-9)
    else:
        pytest.importorskip("fairchem.core")
        from alframework.ml_interfaces.fine_tuning.uma import MODEL_NAME
        from tests.helpers.uma import tiny_uma_member

        source = tiny_uma_member(directory / "uma", "omat", [Atoms("H", cell=[3.0] * 3, pbc=True)])
        teacher = dict(loader="alframework.qm_interfaces.teacher_interface.load_uma_teacher",
                       checkpoint=str(source / MODEL_NAME), task="omat")
        # UMA computes in float32 whatever the teacher's dtype. Its energy's rounding, which varies with the CPU, enters
        # the difference divided by the step; a 1% strain keeps it, and the step's own error, well inside atol.
        tolerances = dict(step=1e-2, rtol=1e-3, atol=1e-7)
    return {"teacher": dict(teacher, device="cpu", name=f"tiny-{kind}")}, tolerances


@pytest.mark.science
@pytest.mark.parametrize("kind", ["lennard_jones",
                                  pytest.param("mace", marks=[pytest.mark.slow, pytest.mark.real_model]),
                                  pytest.param("uma", marks=[pytest.mark.slow, pytest.mark.real_model])])
def test_a_teacher_labels_the_stress_of_a_periodic_cell_as_the_strain_derivative_of_its_energy(
        kind, checkpoint, tmp_path):
    """A teacher's stress, from TorchSim or from the MACE and UMA loaders, is stored as ASE's Voigt (1/V) dE/dε of its
    own energy, and a structure that isn't periodic is refused without failing its batch."""
    qm_config, tolerances = _stress_teacher(kind, checkpoint, tmp_path)
    stressed = dict(PROPERTIES, stress=["stress", "system", 1.0])
    ti.validate_teacher_config(qm_config, {"properties_list": stressed})
    # properties_list decides what is stored; the models' own compute_stress option can't turn requested stress off,
    # and without stress requested it reaches the model once.
    unstressed = {"teacher": dict(qm_config["teacher"], options={"compute_stress": False})}
    with pytest.raises(ValueError, match="teacher.options.compute_stress is false, but properties_list asks for stress"):
        ti.validate_teacher_config(unstressed, {"properties_list": stressed})
    rng = np.random.default_rng(4)
    # Sparse enough that no atom has more than 20 neighbors within 5 Å, the tiny UMA's limit.
    box = Atoms("H4", positions=rng.uniform(0, 6.0, (4, 3)), cell=[[6.0, 0.3, 0.0], [0.0, 6.3, 0.4], [0.2, 0.0, 6.6]],
                pbc=True)
    periodic, molecule = MoleculesObject(box, "box"), structures(1)[0]
    ti.label_with_teacher([periodic, molecule], qm_config, stressed)
    assert periodic.check_convergence() and not molecule.check_convergence()
    assert "defined for fully periodic cells" in molecule.get_metadata()["qm_error"]
    assert periodic.get_metadata()[label_sources.LABEL_SOURCE]["units"]["stress"] == "eV/Å³"

    def energy(deformation):
        strained = box.copy()
        strained.set_cell(box.cell.array @ deformation, scale_atoms=True)
        labeled = MoleculesObject(strained, "strained")
        ti.label_with_teacher([labeled], unstressed, PROPERTIES)
        return labeled.get_results()["energy"]

    step, derivative = tolerances["step"], np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            strain = np.zeros((3, 3))
            strain[i, j] = step
            derivative[i, j] = (energy(np.eye(3) + strain) - energy(np.eye(3) - strain)) / (2 * step) / box.get_volume()
    from ase.stress import full_3x3_to_voigt_6_stress

    expected = full_3x3_to_voigt_6_stress(0.5 * (derivative + derivative.T))
    assert np.abs(expected).max() > 1e-4
    np.testing.assert_allclose(periodic.get_results()["stress"], expected, rtol=tolerances["rtol"],
                               atol=tolerances["atol"])


def test_uma_teacher_needs_a_task(checkpoint, tmp_path):
    qm_config = config(checkpoint)
    qm_config["teacher"]["loader"] = "alframework.qm_interfaces.teacher_interface.load_uma_teacher"
    with pytest.raises(ValueError, match="teacher.task"):
        ti.validate_teacher_config(qm_config, master(tmp_path))
    qm_config["teacher"]["task"] = "omol"
    ti.validate_teacher_config(qm_config, master(tmp_path))


def _mace_config(checkpoint, **teacher):
    qm_config = config(checkpoint)
    qm_config["teacher"].update(dict(loader="alframework.qm_interfaces.teacher_interface.load_mace_teacher"), **teacher)
    return qm_config


@pytest.mark.parametrize("teacher,message", [
    ({}, r"several heads, \['pbe', 'r2scan'\].*teacher.options.head.*came from 'pbe'"),
    ({"options": {"head": "omol"}}, r"head is 'omol', but.*\['pbe', 'r2scan'\]"),
    ({"options": {"head": 2}}, "head is 2"),
    ({"options": {"head": True}}, "name or index"),
    ({"task": "r2scan", "options": {"head": "pbe"}}, "takes no task"),
], ids=["none_named", "unknown", "index_out_of_range", "not_a_name", "task"])
def test_a_mace_teacher_with_several_heads_needs_one_named_at_startup(checkpoint, tmp_path, monkeypatch, teacher, message):
    monkeypatch.setattr(ti, "_mace_heads", lambda settings: ("pbe", "r2scan"))
    with pytest.raises(ValueError, match=message):
        ti.validate_teacher_config(_mace_config(checkpoint, **teacher), master(tmp_path))
    ti.validate_teacher_config(_mace_config(checkpoint, options={"head": "r2scan"}), master(tmp_path))


@pytest.mark.parametrize("stored,head,known,message", [
    ("pbe", "pbe", True, None),
    ("pbe", 0, True, None),
    (None, "pbe", True, None),  # Labels from before ALF required a head came from MACE's default, its first.
    ("pbe", "r2scan", True, "labels from the teacher's head 'pbe', but this configuration uses the teacher's head 'r2scan'"),
    (None, "r2scan", True, "labels from the teacher's head 'pbe'"),
    (None, "pbe", False, "labels from the teacher's default head"),  # MACE isn't installed here to say which that is.
])
def test_a_run_keeps_the_teacher_head_its_labels_came_from(checkpoint, tmp_path, monkeypatch, stored, head, known, message):
    monkeypatch.setattr(ti, "_mace_heads", lambda settings: ("pbe", "r2scan") if known else None)
    h5 = tmp_path / "h5"
    h5.mkdir()
    [molecule] = label(structures(1), config(checkpoint))
    source = dict(molecule.get_metadata()[label_sources.LABEL_SOURCE], options={} if stored is None else {"head": stored},
                  loader="alframework.qm_interfaces.teacher_interface.load_mace_teacher")
    molecule.update_metadata({label_sources.LABEL_SOURCE: source})
    shard(h5 / "data-0000.h5", [molecule])
    settings = _mace_config(checkpoint, options={"head": head})
    if message is None:
        ti.validate_teacher_config(settings, master(tmp_path, h5_dir=str(h5)))
        return
    with pytest.raises(ValueError, match=message):
        ti.validate_teacher_config(settings, master(tmp_path, h5_dir=str(h5)))


def test_a_restart_with_another_teacher_head_is_refused_from_the_record(checkpoint, tmp_path):
    from alframework.tools import label_settings

    run = master(tmp_path, h5_path=str(tmp_path / "h5" / "data-{:04d}.h5"))
    label_settings.record_task(run, ti.teacher_task, config(checkpoint, head="pbe"))
    label_settings.record_task(run, ti.teacher_task, config(checkpoint, head="pbe"))
    with pytest.raises(ValueError, match="records teacher_head = 'pbe'.*gives 'r2scan'"):
        label_settings.check_task(run, ti.teacher_task, config(checkpoint, head="r2scan"))
    # A run recorded before ALF recorded the head goes on; its shards' label sources are checked instead.
    path = label_settings.record_path(run)
    recorded = json.loads(path.read_text())
    del recorded["teacher_head"]
    path.write_text(json.dumps(recorded))
    label_settings.check_task(run, ti.teacher_task, config(checkpoint, head="pbe"))


@pytest.mark.slow
@pytest.mark.real_model
def test_a_mace_teacher_labels_with_the_head_it_names(tmp_path):
    pytest.importorskip("mace")
    pytest.importorskip("torch_sim")
    import torch

    from tests.helpers.mace import tiny_mace

    path = tmp_path / "two_heads.model"
    torch.save(tiny_mace([1], heads=("pbe", "r2scan")), path)
    with pytest.raises(ValueError, match="several heads"):
        ti.validate_teacher_config(_mace_config(path), master(tmp_path))
    with pytest.raises(ValueError, match="several heads"):  # A worker checks too, for a coordinator without MACE.
        label(structures(1), _mace_config(path))
    energies = {}
    for head in ("pbe", "r2scan"):
        settings = _mace_config(path, options={"head": head})
        ti.validate_teacher_config(settings, master(tmp_path))
        [molecule] = label(structures(1), settings)
        assert molecule.check_convergence(), molecule.get_metadata()
        energies[head] = molecule.get_results()["energy"]
    # The second head's atomic energies are 100 eV higher. The rest, a few eV, comes from its readout weights.
    assert energies["r2scan"] - energies["pbe"] == pytest.approx(100 * len(structures(1)[0].get_atoms()), abs=10)


def test_relative_checkpoint_is_found_from_the_master_directory(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/teacher.model").write_bytes(b"weights")
    ti.validate_teacher_config(config("models/teacher.model"), master(tmp_path))


def shard(path, molecules):
    data_shards.store_current_data(str(path), molecules, PROPERTIES)


@pytest.mark.parametrize("suffix", [".h5", ".hdf5"])
def test_teacher_refuses_an_h5_dir_with_qm_labels(checkpoint, tmp_path, suffix):
    h5 = tmp_path / "h5"
    h5.mkdir()
    qm = structures(1)[0]
    qm.store_results({"energy": -1.0, "forces": np.zeros((2, 3))})
    qm.set_converged_flag(True)
    shard(h5 / f"data-0000{suffix}", [qm])
    with pytest.raises(ValueError, match="no source recorded"):
        ti.validate_teacher_config(config(checkpoint), master(tmp_path, h5_dir=str(h5)))
    allowed = config(checkpoint)
    allowed["teacher"]["allow_mixed_labels"] = True
    ti.validate_teacher_config(allowed, master(tmp_path, h5_dir=str(h5)))


def test_teacher_refuses_labels_from_another_teacher(checkpoint, tmp_path):
    h5 = tmp_path / "h5"
    h5.mkdir()
    other = tmp_path / "other.model"
    other.write_bytes(b"other weights")
    shard(h5 / "data-0000.h5", label(structures(1), config(other)))
    with pytest.raises(ValueError, match="another source"):
        ti.validate_teacher_config(config(checkpoint), master(tmp_path, h5_dir=str(h5)))


def test_teacher_refuses_labels_from_an_ase_calculator(checkpoint, tmp_path):
    from alframework.qm_interfaces.ase.generic import ase_calculator_task

    h5 = tmp_path / "h5"
    h5.mkdir()
    qm = ase_calculator_task.func(structures(1)[0], {"ASE_calculator": "ase.calculators.emt.EMT"},
                                  str(tmp_path / "scratch"), PROPERTIES)
    assert qm.check_convergence(), qm.metadata
    shard(h5 / "data-0000.h5", [qm])
    with pytest.raises(ValueError, match="another source"):
        ti.validate_teacher_config(config(checkpoint), master(tmp_path, h5_dir=str(h5)))


def test_teacher_accepts_its_own_earlier_labels(checkpoint, tmp_path):
    h5 = tmp_path / "h5"
    h5.mkdir()
    shard(h5 / "data-0000.h5", label(structures(1), config(checkpoint)))
    ti.validate_teacher_config(config(checkpoint), master(tmp_path, h5_dir=str(h5)))


@pytest.mark.parametrize("task,batching", [(ti.teacher_batch_task, {"mode": "native", "batch_size": 4}), (ti.teacher_task, None)],
                         ids=["teacher_batch_task", "teacher_task"])
def test_labeling_coordinator_runs_the_teacher_check_at_startup(checkpoint, tmp_path, task, batching):
    bad = config(checkpoint)
    bad["teacher"]["checkpoint"] = str(tmp_path / "missing.model")
    with pytest.raises(ValueError, match="checkpoint not found"):
        LabelingCoordinator(task, "teacher", dict(bad, **({"batching": batching} if batching else {})), master(tmp_path))
    good = LabelingCoordinator(task, "teacher", dict(config(checkpoint), **({"batching": batching} if batching else {})),
                               master(tmp_path))
    assert good.batched is bool(batching)


def test_labeling_coordinator_ignores_labelers_without_a_check():
    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        return molecule_object

    assert LabelingCoordinator(qm, "qm", {}, {}).describe() == "one structure per QM task"


# The real coordinator.


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "task,batching",
    [(ti.teacher_batch_task, {"mode": "native", "batch_size": 3, "max_wait_seconds": 0.05}),
     (ti.teacher_task, {"mode": "sequential", "batch_size": 3, "max_wait_seconds": 0.05}),
     (ti.teacher_task, None)],
    ids=["native", "sequential", "unbatched"],
)
def test_teacher_labels_a_full_training_cycle(tmp_path, monkeypatch, task, batching):
    checkpoint = tmp_path / "teacher.model"
    checkpoint.write_bytes(b"weights")
    trained = []

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id, h5_dir):
        trained.append(current_training_id)
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        label_sources.write_label_sources(tmp_path / MODEL_PATTERN.format(current_training_id), h5_dir)
        return [True] * 4, current_training_id

    qm_config = config(checkpoint, "spring")
    if batching:
        qm_config["batching"] = batching
    run = run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=task, ml=ml, qm_config=qm_config,
                         bootstrap_set=4, parallel_samplers=2, target_queued_QM=3, save_h5_threshold=3,
                         maximum_completed_QM=8)
    assert run.status["current_model_id"] >= 1 and run.status["lifetime_failed_QM_tasks"] == 0
    shards = sorted((tmp_path / "h5").glob("data-*.h5"))
    assert len(shards) >= 2
    for path in shards:
        (source,) = label_sources.read_label_sources(path)
        assert source["teacher"] == "spring-teacher" and source["adapter"] == "AseTeacher"
    record = json.loads((tmp_path / MODEL_PATTERN.format(1) / "label_sources.json").read_text())
    assert [source["teacher"] for source in record["label_sources"]] == ["spring-teacher"]


def test_teacher_is_used_from_one_thread_at_a_time(checkpoint):
    """Thread-based executors share a worker's teacher, and models such as MACE keep state between calls."""
    from concurrent.futures import ThreadPoolExecutor

    qm_config = config(checkpoint, "stateful")
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(lambda seed: label(structures(3, seed=seed), qm_config), range(12)))
    errors = {m.get_metadata().get("qm_error") for batch in batches for m in batch} - {None}
    assert not errors and all(m.check_convergence() for batch in batches for m in batch)


def test_teacher_restarts_on_a_shard_in_which_no_label_converged(checkpoint, tmp_path):
    """Such a shard records no source, which isn't a sign of labels from elsewhere."""
    h5 = tmp_path / "h5"
    h5.mkdir()
    shard(h5 / "data-0000.h5", label(structures(2), config(checkpoint, energy=float("nan"))))
    ti.validate_teacher_config(config(checkpoint), master(tmp_path, h5_dir=str(h5)))


def run_master(tmp_path):
    return master(tmp_path, h5_dir=str(tmp_path / "h5"), h5_path=str(tmp_path / "h5" / "data-{:04d}.h5"))


def test_a_reloaded_teacher_with_another_checkpoint_or_task_is_refused(checkpoint, tmp_path):
    from alframework.tools import label_settings

    label_settings.record_task(run_master(tmp_path), ti.teacher_task, config(checkpoint))
    label_settings.check_task(run_master(tmp_path), ti.teacher_batch_task, config(checkpoint))
    other = tmp_path / "other.model"
    other.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="records teacher"):
        label_settings.check_task(run_master(tmp_path), ti.teacher_task, config(other))
    retasked = config(checkpoint)
    retasked["teacher"]["task"] = "omat"
    with pytest.raises(ValueError, match="records teacher"):
        label_settings.check_task(run_master(tmp_path), ti.teacher_task, retasked)


def test_a_qm_labeler_is_refused_where_a_teacher_labeled(checkpoint, tmp_path):
    from alframework.qm_interfaces.ase.generic import ase_calculator_task
    from alframework.tools import label_settings

    label_settings.record_task(run_master(tmp_path), ti.teacher_task, config(checkpoint))
    with pytest.raises(ValueError, match="records labeler = 'alframework.qm_interfaces.teacher_interface'"):
        label_settings.check_task(run_master(tmp_path), ase_calculator_task, EMT)


def test_a_qm_labeler_is_refused_on_teacher_shards_from_before_the_record(checkpoint, tmp_path):
    from alframework.qm_interfaces.ase.generic import ase_calculator_task
    from alframework.tools import label_settings

    (tmp_path / "h5").mkdir()
    shard(tmp_path / "h5" / "data-0000.h5", label(structures(1), config(checkpoint)))
    with pytest.raises(ValueError, match="holds labels from a teacher, but this run labels with "
                                         "alframework.qm_interfaces.ase"):
        label_settings.check_task(run_master(tmp_path), ase_calculator_task, EMT)
    label_settings.record_task(run_master(tmp_path), ti.teacher_task, config(checkpoint))


def test_a_teacher_allowed_to_mix_labels_joins_any_run_and_leaves_it_mixed(checkpoint, tmp_path):
    from alframework.qm_interfaces.ase.generic import ase_calculator_task
    from alframework.tools import label_settings

    label_settings.record_task(run_master(tmp_path), ase_calculator_task, EMT)
    allowed = config(checkpoint)
    allowed["teacher"]["allow_mixed_labels"] = True
    label_settings.record_task(run_master(tmp_path), ti.teacher_task, allowed)
    label_settings.check_task(run_master(tmp_path), ase_calculator_task, EMT)
