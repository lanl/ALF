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


@pytest.mark.parametrize("config, settings, explicit", [
    ({"input": {}}, ON, set()),
    ({"input": {}, "molecule_dipole_correction": False}, OFF, set(OFF)),
    ({"input": {"idipol": 3}}, OFF, set(OFF)),
])
def test_vasp_declares_its_dipole_setting(tmp_path, config, settings, explicit):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task, validate_vasp_config, vasp_label_settings
    from alframework.tools.capabilities import task_label_settings

    assert vasp_label_settings(config) == (settings, explicit)
    assert task_label_settings(VASP_ase_calculator_task, config) == (settings, explicit)
    (tmp_path / "h5").mkdir(exist_ok=True)
    (tmp_path / "h5" / "data-0000.h5").write_bytes(b"")
    if explicit:
        validate_vasp_config(config, master(tmp_path))
    else:
        with pytest.raises(ValueError, match="set molecule_dipole_correction: false matches labels without"):
            validate_vasp_config(config, master(tmp_path))


def test_the_coordinator_records_its_labelers_settings(tmp_path, monkeypatch):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    tasks = restart_tasks(tmp_path, [])
    tasks["qm"].func.label_settings = lambda config: ({"stand_in_setting": 1}, set())
    run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, stop_when=lambda status: True)
    assert recorded(tmp_path) == {"stand_in_setting": 1}
