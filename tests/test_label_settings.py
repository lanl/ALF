"""Labeler settings that change what a label means are recorded beside a run's shards, and a run that would mix
labels made two ways stops at startup."""
import json

import pytest

from alframework.tools import label_settings

ON = {"vasp_molecule_dipole_correction": True}
OFF = {"vasp_molecule_dipole_correction": False}


def master(tmp_path):
    return {"h5_path": str(tmp_path / "h5" / "data-{:04d}.h5")}


def recorded(tmp_path):
    return json.loads((tmp_path / "h5" / label_settings.RECORD).read_text())


def test_a_new_run_records_its_settings_and_keeps_to_them(tmp_path):
    label_settings.record(master(tmp_path), ON)
    assert recorded(tmp_path) == ON
    label_settings.record(master(tmp_path), ON)
    with pytest.raises(ValueError, match="records vasp_molecule_dipole_correction = True.*gives False"):
        label_settings.check(master(tmp_path), OFF, explicit=set(OFF))


def test_labels_from_before_the_record_need_the_setting_given_explicitly(tmp_path):
    (tmp_path / "h5").mkdir()
    (tmp_path / "h5" / "data-0000.h5").write_bytes(b"")
    with pytest.raises(ValueError, match="made before ALF recorded vasp_molecule_dipole_correction"):
        label_settings.check(master(tmp_path), ON)
    label_settings.record(master(tmp_path), OFF, explicit=set(OFF))
    assert recorded(tmp_path) == OFF
    label_settings.check(master(tmp_path), OFF)  # The record now says what the stored labels are.


def test_hdf5_shards_from_before_the_record_count_too(tmp_path):
    (tmp_path / "h5").mkdir()
    (tmp_path / "h5" / "data-0000.hdf5").write_bytes(b"")
    with pytest.raises(ValueError, match="made before ALF recorded vasp_molecule_dipole_correction"):
        label_settings.check(master(tmp_path), ON)


def test_a_task_without_label_settings_records_nothing(tmp_path):
    from alframework.tools.capabilities import task_label_settings

    assert task_label_settings(lambda: None, {}) == ({}, set())
    label_settings.record(master(tmp_path), {})
    label_settings.record({}, ON)
    assert not (tmp_path / "h5").exists()


VASP_DEFAULTS = {"vasp_slab_dipole_correction": False, "vasp_kpoint_spacing": None, "vasp_electronic_state": {}}
ALWAYS_EXPLICIT = set(VASP_DEFAULTS)


@pytest.mark.parametrize("config, settings, explicit", [
    ({"input": {}}, ON, set()),
    ({"input": {}, "molecule_dipole_correction": False}, OFF, set(OFF)),
    ({"input": {"idipol": 3}}, OFF, set(OFF)),
])
def test_vasp_declares_its_dipole_setting(tmp_path, config, settings, explicit):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task, validate_vasp_config, vasp_label_settings
    from alframework.tools.capabilities import task_label_settings

    expected = ({**settings, **VASP_DEFAULTS}, explicit | ALWAYS_EXPLICIT)
    assert vasp_label_settings(config) == expected
    assert task_label_settings(VASP_ase_calculator_task, config) == expected
    (tmp_path / "h5").mkdir(exist_ok=True)
    (tmp_path / "h5" / "data-0000.h5").write_bytes(b"")
    if explicit:
        validate_vasp_config(config, master(tmp_path))
    else:
        with pytest.raises(ValueError, match="set molecule_dipole_correction: false matches labels without"):
            validate_vasp_config(config, master(tmp_path))


def vasp_config(spacing=0.2, slab=True):
    return {"input": {}, "molecule_dipole_correction": False, "kpoint_spacing_A_inv": spacing,
            "slab_dipole_correction": slab}


@pytest.mark.parametrize("change, key", [({"spacing": 0.5}, "vasp_kpoint_spacing"),
                                         ({"slab": False}, "vasp_slab_dipole_correction")])
def test_a_vasp_restart_keeps_its_k_point_spacing_and_slab_correction(tmp_path, change, key):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config, vasp_label_settings

    label_settings.record(master(tmp_path), *vasp_label_settings(vasp_config()))
    validate_vasp_config(vasp_config(), master(tmp_path))
    with pytest.raises(ValueError, match=f"records {key} = .*labels made both ways would be mixed"):
        validate_vasp_config(vasp_config(**change), master(tmp_path))


def test_a_record_from_before_the_new_vasp_settings_is_extended(tmp_path):
    """A run recorded by an earlier ALF holds only the molecule correction; its first restart records the rest."""
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config, vasp_label_settings

    (tmp_path / "h5").mkdir()
    (tmp_path / "h5" / "data-0000.h5").write_bytes(b"")
    (tmp_path / "h5" / label_settings.RECORD).write_text(json.dumps(OFF))
    validate_vasp_config(vasp_config(), master(tmp_path))
    label_settings.record(master(tmp_path), *vasp_label_settings(vasp_config()))
    assert recorded(tmp_path) == {**OFF, "vasp_slab_dipole_correction": True,
                                  "vasp_kpoint_spacing": {"kpoint_spacing_A_inv": 0.2}, "vasp_electronic_state": {}}
    with pytest.raises(ValueError, match="vasp_kpoint_spacing"):
        validate_vasp_config(vasp_config(spacing=0.5), master(tmp_path))


def test_a_reloaded_configuration_that_changes_the_labels_is_refused(tmp_path):
    """The coordinator's reload calls check_task; a refused reload keeps the run's previous configuration."""
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task, vasp_label_settings

    label_settings.record(master(tmp_path), *vasp_label_settings(vasp_config()))
    label_settings.check_task(master(tmp_path), VASP_ase_calculator_task, vasp_config())
    with pytest.raises(ValueError, match="records vasp_kpoint_spacing"):
        label_settings.check_task(master(tmp_path), VASP_ase_calculator_task, vasp_config(spacing=0.5))


def test_the_coordinator_checks_label_settings_on_every_reload():
    """The reload block of the coordinator calls check_task inside its try, so a refusal keeps the old settings."""
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "alframework" / "__main__.py").read_text()
    reloads = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Try)
               and "load_workflow_configs" in ast.unparse(node.body[0])]
    assert len(reloads) == 1 and "label_settings.check_task(reloaded.master, qm_task" in ast.unparse(reloads[0].body)


def test_a_setting_the_record_lacks_must_be_explicit_when_labels_exist(tmp_path):
    (tmp_path / "h5").mkdir()
    (tmp_path / "h5" / "data-0000.h5").write_bytes(b"")
    (tmp_path / "h5" / label_settings.RECORD).write_text(json.dumps(OFF))
    with pytest.raises(ValueError, match="made before ALF recorded new_setting"):
        label_settings.check(master(tmp_path), {**OFF, "new_setting": 1})
    label_settings.check(master(tmp_path), {**OFF, "new_setting": 1}, explicit={"new_setting"})


def test_the_coordinator_records_its_labelers_settings(tmp_path, monkeypatch):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    tasks = restart_tasks(tmp_path, [])
    tasks["qm"].func.label_settings = lambda config: ({"stand_in_setting": 1}, set())
    run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, stop_when=lambda status: True)
    assert recorded(tmp_path) == {"stand_in_setting": 1, "labeler": "tests.helpers.driver",
                                  "label_properties": {"energy": ["energy", "system", 1.0],
                                                       "forces": ["forces", "atomic", 1.0]}}


PROPERTIES = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}


def schema_master(tmp_path, energy=1.0, units=None):
    config = {**master(tmp_path), "properties_list": {**PROPERTIES, "energy": ["energy", "system", energy]}}
    if units is not None:
        config["label_units"] = units
    return config


def stand_in_labeler():
    """A labeler task without label settings of its own, as every labeler but VASP is."""


def test_a_run_records_its_properties_list_whatever_its_labeler(tmp_path):
    label_settings.record_task(schema_master(tmp_path), stand_in_labeler, {})
    assert recorded(tmp_path) == {"label_properties": PROPERTIES, "labeler": "tests.test_label_settings"}
    label_settings.check_task(schema_master(tmp_path), stand_in_labeler, {})


def test_a_reloaded_energy_multiplier_is_refused_once_labels_are_recorded(tmp_path):
    """An edit to a multiplier during a run would convert the labels not yet stored differently from those stored."""
    label_settings.record_task(schema_master(tmp_path), stand_in_labeler, {})
    with pytest.raises(ValueError, match="records label_properties = .*labels made both ways would be mixed"):
        label_settings.check_task(schema_master(tmp_path, energy=627.5), stand_in_labeler, {})


def test_changed_label_units_are_refused_once_recorded(tmp_path):
    label_settings.record_task(schema_master(tmp_path, units={"energy": "eV"}), stand_in_labeler, {})
    with pytest.raises(ValueError, match="records label_units"):
        label_settings.check_task(schema_master(tmp_path, units={"energy": "kcal/mol"}), stand_in_labeler, {})


def shard_with_schema(tmp_path, properties):
    import h5py

    from alframework.tools.label_hdf5 import label_schema_attributes

    (tmp_path / "h5").mkdir(exist_ok=True)
    with h5py.File(tmp_path / "h5" / "data-0000.h5", "w") as handle:
        handle.attrs.update(label_schema_attributes(properties))


@pytest.mark.parametrize("record", [None, OFF])
def test_a_run_recorded_without_its_schema_is_checked_against_its_shards(tmp_path, record):
    """Runs from before ALF recorded the schema: the shards' own attributes say how their labels were converted."""
    shard_with_schema(tmp_path, PROPERTIES)
    if record is not None:
        (tmp_path / "h5" / label_settings.RECORD).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="data-0000.h5 stores labels with properties_list"):
        label_settings.check_task(schema_master(tmp_path, energy=627.5), stand_in_labeler, {})
    label_settings.record_task(schema_master(tmp_path), stand_in_labeler, {})
    assert recorded(tmp_path)["label_properties"] == PROPERTIES


def test_the_tasks_of_one_labeler_share_its_name_across_batching_modes():
    from alframework.qm_interfaces import teacher_interface
    from alframework.qm_interfaces.ase.generic import ase_calculator_task
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task

    assert label_settings.labeler_name(teacher_interface.teacher_task) == \
        label_settings.labeler_name(teacher_interface.teacher_batch_task) == label_settings.TEACHER
    assert label_settings.labeler_name(ase_calculator_task) == label_settings.labeler_name(VASP_ase_calculator_task)
    assert label_settings.labeler_name(stand_in_labeler) == "tests.test_label_settings"


def test_a_reloaded_pyscf_functional_or_basis_is_refused(tmp_path):
    from alframework.qm_interfaces.pyscf import pyscf_task

    config = {"xc": "pbe", "basis": "def2-svp"}
    label_settings.record_task(schema_master(tmp_path), pyscf_task, config)
    label_settings.check_task(schema_master(tmp_path), pyscf_task, {**config, "max_memory_mb": 4000})
    for change in ({"xc": "b3lyp"}, {"basis": "def2-tzvp"}):
        with pytest.raises(ValueError, match="records pyscf_method"):
            label_settings.check_task(schema_master(tmp_path), pyscf_task, {**config, **change})
