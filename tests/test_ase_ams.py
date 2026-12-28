"""PLAMS builds real AMS inputs and converts results. Only the licensed job execution is replaced."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import units

from alframework.qm_interfaces.ase import generic
from alframework.qm_interfaces.ase.workflow import ase_workflow_task
from alframework.testing import check_labeler_task
from alframework.tools import label_settings
from tests.helpers.ase_qm import distinct_gradient, label_with_ase
from tests.helpers.labels import PROPERTIES, unlabeled_h2

plams = pytest.importorskip('scm.plams')
CALCULATOR = 'scm.plams.interfaces.adfsuite.ase_calculator.AMSCalculator'


def config(engine='ADF', **options):
    return {'ASE_calculator': CALCULATOR, 'input': {'settings': {'input': {'ams': {}, engine: {}}}, **options}}


@pytest.fixture
def jobs(monkeypatch):
    """Keep PLAMS's ASE conversion, scratch manager, input writer and property extractors."""
    submitted = []

    def readrkf(section, variable, file='ams'):
        assert file == 'engine'
        return {('General', 'scfmod'): 'CONVERGED   ', ('SCCLogger', 'Converged'): True}[section, variable]

    def run(job, jobmanager=None, **kwargs):
        submitted.append((Path(jobmanager.workdir), job.get_input()))
        return SimpleNamespace(ok=lambda: True, readrkf=readrkf, get_energy=lambda: -1.25,
                               get_gradients=lambda: distinct_gradient(2),
                               get_stresstensor=lambda: np.array([[1., 6., 5.], [6., 2., 4.], [5., 4., 3.]]))

    monkeypatch.setattr(plams.AMSJob, 'run', run)
    return submitted


@pytest.mark.science
def test_adf_receives_the_molecular_charge_once_and_returns_ase_forces(tmp_path, jobs):
    settings = json.loads((Path(__file__).parents[1] / 'examples/simple_water/qm_config_ams.json').read_text())
    original = deepcopy(settings)
    molecule = unlabeled_h2()
    molecule.atoms.set_initial_charges([0.75, 0.25])
    molecule.atoms.info.update(charge=0, mult=1)
    molecule.update_metadata({'charge': 1, 'mult': 2})
    label, = check_labeler_task(generic.ase_calculator_task, [molecule], QM_config=settings,
                                properties_list=PROPERTIES, QM_scratch_dir=str(tmp_path))
    assert label.check_convergence(), label.metadata
    (directory, text), = jobs
    assert directory == tmp_path / 'h2' / 'plams'
    assert 'Engine ADF' in text and 'Type DZP' in text and 'GGA PBE' in text
    assert 'Task SinglePoint' in text and 'Gradients Yes' in text and 'StressTensor' not in text
    assert 'Charge 1.0' in text and 'Unrestricted Yes' in text and 'SpinPolarization 1' in text
    assert label.metadata['charge'] == 1 and label.metadata['mult'] == 2
    assert settings == original and label.metadata['label_source']['input'] == original['input']
    assert molecule.atoms.info == {'charge': 0, 'mult': 1}
    np.testing.assert_array_equal(molecule.atoms.get_initial_charges(), [0.75, 0.25])
    assert label.get_results()['energy'] == pytest.approx(-1.25 * units.Hartree)
    np.testing.assert_allclose(label.get_results()['forces'], -distinct_gradient(2) * units.Hartree / units.Bohr)


@pytest.mark.science
def test_band_uses_the_cell_spin_and_returns_stress_in_ase_order(tmp_path, jobs):
    molecule = unlabeled_h2()
    molecule.atoms.set_cell([[3, 0, 0], [1, 4, 0], [1, 2, 5]])
    molecule.atoms.pbc = True
    molecule.atoms.info.update(mult=3)
    properties = dict(PROPERTIES, stress=['stress', 'system', 1.0])
    label = label_with_ase(molecule, config('BAND'), str(tmp_path), properties)
    assert label.check_convergence(), label.metadata
    (_, text), = jobs
    assert 'Lattice' in text and 'EnforcedSpinPolarization 2' in text and 'Unrestricted Yes' in text
    assert 'StressTensor Yes' in text and 'Gradients Yes' in text and label.metadata['mult'] == 3
    np.testing.assert_allclose(label.get_results()['stress'], np.arange(1, 7) * units.Hartree / units.Bohr ** 3)


def test_adf_uses_configured_state_defaults_and_only_requests_the_needed_properties(tmp_path, jobs):
    settings = config(charge=-1, mult=2)
    settings['input']['settings']['input'] = {'AmS': {}, 'adf': {}}
    label = label_with_ase(unlabeled_h2(), settings, str(tmp_path), {'energy': PROPERTIES['energy']})
    assert label.check_convergence(), label.metadata
    (_, text), = jobs
    assert 'Task SinglePoint' in text and 'Gradients' not in text and 'StressTensor' not in text
    assert 'Charge -1.0' in text and 'SpinPolarization 1' in text
    assert label.metadata['charge'] == -1 and label.metadata['mult'] == 2


@pytest.mark.parametrize('engine, status', [
    ('ADF', 'NOT CONVERGED'), ('ADF', 'MODERATELY CONVERGED'), ('ADF', None),
    ('BAND', False), ('DFTB', False), ('DFTB', None),
])
def test_ams_checks_engine_convergence_even_after_normal_termination(tmp_path, monkeypatch, engine, status):
    def run(job, jobmanager=None, **kwargs):
        return SimpleNamespace(ok=lambda: True, get_energy=lambda: -1.0,
                               readrkf=lambda section, variable, file='ams': status)

    monkeypatch.setattr(plams.AMSJob, 'run', run)
    molecule = unlabeled_h2()
    label = label_with_ase(molecule, config(engine), str(tmp_path), {'energy': PROPERTIES['energy']})
    if engine == 'DFTB' and status is None:  # Non-self-consistent methods have no SCC loop.
        assert label.check_convergence(), label.metadata
    else:
        assert not label.check_convergence() and 'convergence' in label.metadata['qm_error']


def test_a_failed_ams_job_reports_the_solver_error_and_directory(tmp_path, monkeypatch):
    def fail(job, jobmanager=None, **kwargs):
        job.path = str(Path(jobmanager.workdir) / job.name)
        return SimpleNamespace(ok=lambda: False)

    monkeypatch.setattr(plams.AMSJob, 'run', fail)
    monkeypatch.setattr(plams.AMSJob, 'get_errormsg', lambda self: 'SCF did not converge')
    label = label_with_ase(unlabeled_h2(), config(), str(tmp_path), PROPERTIES)
    assert not label.check_convergence() and label.metadata['qm_failed_stage'] == 'calculation'
    assert 'SCF did not converge' in label.metadata['qm_error'] and 'plams/ams' in label.metadata['qm_error']


@pytest.mark.parametrize('engine, mult, periodic, stress, message', [
    ('ADF', 2, False, False, 'impossible'),
    ('ADF', 1, True, False, 'nonperiodic'),
    ('DFTB', 3, False, False, 'multiplicity 3'),
    ('BAND', 1, False, True, 'fully periodic'),
])
def test_unsupported_ams_structures_fail_before_the_job(tmp_path, jobs, engine, mult, periodic, stress, message):
    molecule = unlabeled_h2()
    molecule.atoms.info['mult'] = mult
    molecule.atoms.set_cell([5] * 3)
    molecule.atoms.pbc = periodic
    properties = dict(PROPERTIES, stress=['stress', 'system', 1.0]) if stress else PROPERTIES
    label = label_with_ase(molecule, config(engine), str(tmp_path), properties)
    assert not label.check_convergence() and not jobs
    assert message in label.metadata['qm_error']


@pytest.mark.parametrize('change, message', [
    ({'QM_run_command': 'ams'}, 'QM_run_command'),
    ({'initial_magnetic_moments': {'H': 1.0}}, r"multiplicity.*initial_magnetic_moments.*'H': 1\.0"),
    ({'input': {'nproc': 4}}, 'nproc.*4.*settings'),
    ({'input': {'settings': {'runscript': {'other': 5}}}}, 'settings.runscript.other.*5.*nproc'),
    ({'input': {'settings': {}}}, 'input'),
    ({'input': {'settings': {'input': {'ams': {}, 'ADF': {}, 'DFTB': {}}}}}, 'one engine'),
    ({'input': {'settings': {'input': {'ams': {}, 'ADF': 'PBE'}}}}, 'ADF'),
    ({'input': {'settings': {'input': {'ams': {'task': 'GeometryOptimization'}, 'ADF': {}}}}}, 'SinglePoint'),
    ({'input': {'settings': {'input': {'ams': {'SYSTEM': {}}, 'ADF': {}}}}}, r'ams.System.*\{\}'),
    ({'input': {'settings': {'input': {'ams': {'Engine': 'ADF'}, 'ADF': {}}}}}, "ams.Engine.*'ADF'"),
    ({'input': {'settings': {'input': {'ams': {'EngineRestart A.rkf': True}, 'ADF': {}}}}},
     'settings.input.ams.*EngineRestart A.rkf.*True.*value'),
    ({'input': {'settings': {'input': {'ams': {'Task': 'SinglePoint', 'task': 'MD'}, 'ADF': {}}}}},
     "twice.*'SinglePoint'.*'MD'"),
    ({'input': {'settings': {'input': {'ams': {'Properties': {'_o': []}}, 'ADF': {}}}}}, '_o'),
    ({'input': {'settings': {'input': {'ams': {}, 'ADF': {'spinpolarization': 2}}}}},
     'settings.input.ADF.spinpolarization.*2.*mult'),
    ({'input': {'settings': {'input': {'ams': {}, 'BAND': {'Unrestricted': 'No'}}}}},
     "BAND.Unrestricted.*'No'"),
    ({'input': {'settings': {'input': {'ams': {}, 'ADF': {'_o': ['Basis']}}}}}, '_o'),
    ({'input': {'settings': {'input': {'ams': {}, 'DFTB': {'UnpairedElectrons': 2}}}}}, 'UnpairedElectrons'),
    ({'input': {'settings': {'input': {'ams': {'Properties': {'StressTensor': 'Yes'}}, 'ADF': {}}}}},
     "ams.Properties.StressTensor.*'Yes'.*properties_list"),
])
def test_bad_ams_settings_stop_at_startup(change, message):
    with pytest.raises(ValueError, match=message):
        generic.validate_ase_config({**config(), **change}, {'properties_list': PROPERTIES})


def test_adf_rejects_unsupported_properties_at_startup():
    with pytest.raises(ValueError, match='stress'):
        generic.validate_ase_config(config(), {'properties_list': dict(PROPERTIES, stress=['stress', 'system', 1.])})


def test_adf_rejects_duplicate_keywords_in_a_nested_block_before_plams_selects_a_value():
    settings = config()
    settings['input']['settings']['input']['ADF']['Basis'] = {'Type': 'DZP', 'type': 'TZP'}
    with pytest.raises(ValueError, match="ADF.Basis.*twice.*'DZP'.*'TZP'"):
        generic.validate_ase_config(settings)


def test_ams_restart_checks_the_method_and_state_but_allows_changing_the_core_count(tmp_path):
    master = {'h5_path': str(tmp_path / 'data-{:04d}.h5'), 'properties_list': PROPERTIES}
    task = generic.ase_calculator_task
    label_settings.record_task(master, task, config())
    settings = config(charge=0, mult=1)
    settings['input']['settings']['runscript'] = {'nproc': 2}
    settings['input']['settings']['input']['ams']['Task'] = 'SinglePoint'
    label_settings.check_task(master, task, settings)
    settings['input']['settings']['input'] = {'AmS': {'task': 'singlepoint'}, 'adf': {}}
    label_settings.check_task(master, task, settings)
    for changed in (config('DFTB'), config(mult=3)):
        with pytest.raises(ValueError, match='ase_method'):
            label_settings.check_task(master, task, changed)


def test_ams_restart_ignores_keyword_case_but_preserves_values_and_block_order(tmp_path):
    master = {'h5_path': str(tmp_path / 'data-{:04d}.h5'), 'properties_list': PROPERTIES}
    task = generic.ase_calculator_task
    settings = config()
    engine = settings['input']['settings']['input']['ADF']
    engine['Fragments'] = [{'_h': 'First', '_o': ['File'], 'File': 'A.rkf'}, {'_h': 'Second', 'File': 'B.rkf'}]
    label_settings.record_task(master, task, settings)
    record = label_settings.record_path(master)
    before = record.read_bytes()
    blocks = [{'_h': 'First', '_o': ['file'], 'file': 'A.rkf'}, {'_h': 'Second', 'file': 'B.rkf'}]
    settings['input']['settings']['input']['ADF'] = {'fragments': blocks}
    label_settings.check_task(master, task, settings)
    blocks.reverse()
    with pytest.raises(ValueError, match='ase_method'):
        label_settings.check_task(master, task, settings)
    blocks.reverse()
    blocks[0]['file'] = 'a.rkf'
    with pytest.raises(ValueError, match='A.rkf.*a.rkf'):
        label_settings.check_task(master, task, settings)
    assert record.read_bytes() == before


@pytest.mark.parametrize('task', [generic.ase_calculator_task, ase_workflow_task], ids=['single', 'workflow'])
def test_ams_accepts_records_with_original_keyword_spelling_and_checks_the_basis(tmp_path, task):
    master = {'h5_path': str(tmp_path / 'data-{:04d}.h5'), 'properties_list': PROPERTIES}
    stage = config()
    basis = {'type': 'DZP'}
    stage['input']['settings']['input']['ADF'] = {'basis': basis}
    settings = {'stages': [dict(stage, name='single')]} if task is ase_workflow_task else stage
    stored, explicit = label_settings.task_settings(master, task, settings)
    method = stored['ase_method']
    if task is ase_workflow_task:
        method, = method['stages']
    method['input']['settings']['input'] = {'ams': {'Task': 'SinglePoint'}, 'ADF': {'Basis': {'Type': 'DZP'}}}
    label_settings.record(master, stored, explicit)
    label_settings.check_task(master, task, settings)
    basis['type'] = 'TZP'
    with pytest.raises(ValueError, match='ase_method.*DZP.*TZP'):
        label_settings.check_task(master, task, settings)
