"""A quantum dot's own charge and multiplicity in each QM labeler, and its ligands through sampling and cohorts."""

from pathlib import Path

import numpy as np
import pytest

from alframework.builders.quantum_dot_builder import build_quantum_dot
from alframework.qm_interfaces.ase.generic import label_one
from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task, vasp_input_for_structure
from alframework.qm_interfaces.pyscf import gpu4pyscf
from alframework.samplers.batched_mlmd import ASEEngine, sample_trajectories
from alframework.tools.cohorts import CohortPool
from tests.helpers.fakes import FixedCalculator
from tests.helpers.labels import PROPERTIES


BULKS = Path(__file__).resolve().parents[1] / 'examples' / 'surface_training' / 'chalcogenide_bulks'
BASE = dict(radius_A=12.5, min_radius_A=8., max_atoms=200, bulk_file='CdSe.extxyz')


def dot(charge=0, mult=None, name='dot'):
    config = dict(BASE, charge=charge) | ({} if mult is None else dict(mult=mult))
    return build_quantum_dot(name, config, BULKS)


# --- VASP --------------------------------------------------------------------------------------

@pytest.mark.parametrize('charge', [0, -1])
def test_vasp_labels_a_periodic_gamma_copy_with_the_dot_charge(tmp_path, monkeypatch, charge):
    molecule = dot(charge)

    class FakeVasp:
        def __init__(self, directory, command, **options):
            self.directory = Path(directory)
            assert options == {'ispin': 2, 'charge': charge, 'kpts': [1, 1, 1], 'gamma': True,
                               'ldipol': True, 'idipol': 4, 'dipol': [0.5, 0.5, 0.5]}

        def calculate(self, atoms, properties):
            assert atoms.pbc.all()
            # The dipole correction labels a copy moved so its center of mass is at the middle of the cell.
            original = molecule.get_atoms()
            np.testing.assert_allclose(atoms.get_center_of_mass(), original.cell.array.sum(axis=0) / 2)
            shift = atoms.positions - original.positions
            np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape))  # A rigid move.
            self.directory.mkdir()
            (self.directory / 'OUTCAR').write_text('aborting loop because EDIFF is reached\n')
            self.results = {'energy': 0., 'forces': np.zeros((len(atoms), 3))}

    monkeypatch.setattr('ase.calculators.vasp.Vasp', FakeVasp)
    VASP_ase_calculator_task.func(molecule, {'QM_run_command': 'fake', 'input': {'ispin': 2}}, str(tmp_path), PROPERTIES)
    assert molecule.check_convergence()


def test_vasp_returns_the_dot_nonperiodic(tmp_path, monkeypatch):
    molecule = dot()

    class FakeVasp:
        def __init__(self, directory, command, **options):
            self.directory = Path(directory)

        def calculate(self, atoms, properties):
            self.directory.mkdir()
            (self.directory / 'OUTCAR').write_text('aborting loop because EDIFF is reached\n')
            self.results = {'energy': 0., 'forces': np.zeros((len(atoms), 3))}

    monkeypatch.setattr('ase.calculators.vasp.Vasp', FakeVasp)
    VASP_ase_calculator_task.func(molecule, {'QM_run_command': 'fake', 'input': {}}, str(tmp_path), PROPERTIES)
    assert not molecule.get_atoms().pbc.any()


def test_vasp_uses_the_dot_charge_ahead_of_the_configured_one():
    molecule = dot(-1)
    inputs = vasp_input_for_structure(molecule.get_atoms(), {'input': {'charge': 2}}, molecule.get_metadata())
    assert inputs['charge'] == -1


@pytest.mark.parametrize(('qm_config', 'message'), [
    ({'input': {'net_charge': 1}}, "can't also set the deprecated VASP net_charge"),
    ({'input': {'nelect': 400}}, "can't also set VASP nelect"),
    ({'input': {'kspacing': 0.2}}, 'explicit Γ-only VASP mesh'),
    ({'input': {'gamma': False}}, 'explicit Γ-only VASP mesh'),
    ({'input': {'kpts': [2, 2, 2]}}, 'Γ-only 1 × 1 × 1 VASP mesh'),
    ({'input': {'idipol': 3}}, 'cannot use slab-specific VASP settings'),
], ids=['net-charge', 'nelect', 'kspacing', 'not-gamma', 'kpoints', 'dipole'])
def test_vasp_refuses_settings_that_contradict_a_quantum_dot(qm_config, message):
    molecule = dot(-1)
    with pytest.raises(ValueError, match=message):
        vasp_input_for_structure(molecule.get_atoms(), qm_config, molecule.get_metadata())


# --- ORCA through the generic ASE path ---------------------------------------------------------

def run_orca(tmp_path, monkeypatch, molecule, **input_options):
    def calculate(calculator, atoms, properties, system_changes):
        calculator.write_inputfiles(atoms, properties)
        (Path(calculator.directory) / 'orca.out').write_text('ORCA TERMINATED NORMALLY\n')
        calculator.results = {'energy': 0., 'forces': np.zeros((len(atoms), 3))}

    monkeypatch.setattr('ase.calculators.orca.ORCA.calculate', calculate)
    config = {'ASE_calculator': 'ase.calculators.orca.ORCA', 'QM_run_command': '/mock/orca',
              'input': {'orcasimpleinput': 'EnGrad HF STO-3G', **input_options}}
    label_one(molecule, config, str(tmp_path / 'scratch'), PROPERTIES)
    return molecule


@pytest.mark.parametrize(('charge', 'mult'), [(0, 1), (-1, 2)])
def test_orca_input_uses_the_dot_charge_and_multiplicity(tmp_path, monkeypatch, charge, mult):
    run_orca(tmp_path, monkeypatch, dot(charge, mult))
    assert f'*xyz {charge} {mult}' in (tmp_path / 'scratch/dot/orca.inp').read_text()


@pytest.mark.parametrize('option', [{'charge': 3}, {'mult': 4}], ids=['charge', 'multiplicity'])
def test_orca_uses_the_dot_state_ahead_of_the_configured_one(tmp_path, monkeypatch, option):
    run_orca(tmp_path, monkeypatch, dot(-1, 2), **option)
    assert '*xyz -1 2' in (tmp_path / 'scratch/dot/orca.inp').read_text()


# --- GPU4PySCF ---------------------------------------------------------------------------------

def run_gpu4pyscf(monkeypatch, molecule, qm_config=None):
    called = []

    def capture_input(atoms, options, **kwargs):
        assert not atoms.pbc.any()
        called.append(options['charge'])
        return np.array([-1.]), np.zeros((1, len(atoms), 3)), None, (), {}

    device = {'index': 0, 'label': 'mock GPU', 'visible_count': 1, 'worker_rank': 0, 'cuda_visible_devices': ''}
    monkeypatch.setattr(gpu4pyscf, 'select_gpu4pyscf_device', lambda *_: device)
    monkeypatch.setattr(gpu4pyscf, 'run_gpu4pyscf_states', capture_input)
    props = {'E0': ['energy', 'system', 1.], 'F0': ['forces', 'atomic', 1.]}
    return gpu4pyscf.label_gpu4pyscf_excited_state_molecule(molecule, QM_config=qm_config or {'nroots': 0},
                                                            properties_list=props), called


@pytest.mark.parametrize('charge', [0, -2])
def test_gpu4pyscf_labels_an_even_electron_singlet_with_the_dot_charge(monkeypatch, charge):
    result, called = run_gpu4pyscf(monkeypatch, dot(charge, 1))
    assert called == [charge] and result.check_convergence()


def test_gpu4pyscf_uses_the_dot_charge_ahead_of_the_configured_one(monkeypatch):
    _, called = run_gpu4pyscf(monkeypatch, dot(-2, 1), {'nroots': 0, 'charge': 0})
    assert called == [-2]


def test_gpu4pyscf_refuses_an_open_shell_dot_before_dispatch(monkeypatch):
    result, called = run_gpu4pyscf(monkeypatch, dot(0, 3))
    assert not called and 'even-electron singlet' in result.get_metadata()['qm_error']


# --- Sampling and cohorts ----------------------------------------------------------------------

class BreakOneLigand(ASEEngine):
    """Pulls the last atom of trajectory 0's first ligand 5 Å away from step 2."""
    ligand = None

    def step(self, indices, n):
        failures = super().step(indices, n)
        if 0 in indices and self.steps[0] >= 2:
            self.atoms(0).positions[self.ligand[-1], 2] += 5.
        return failures


@pytest.fixture(scope='module')
def sampled(tmp_path_factory):
    """A dot whose CO ligand breaks and one that stays intact, sampled together into one cohort."""
    tmp_path = tmp_path_factory.mktemp('ligand')
    (tmp_path / 'co.xyz').write_text('2\nCO\nC 0 0 0\nO 0 0 1.13\n')
    config = dict(BASE, bulk_file=str(BULKS / 'CdSe.extxyz'), charge=-1, mult=2,
                  adsorbates=[dict(file=str(tmp_path / 'co.xyz'), anchor_indices=[0], count=2, surface_elements=['Cd'])])
    broken, intact = build_quantum_dot('fragment', config, tmp_path), build_quantum_dot('intact', config, tmp_path)
    tags = broken.get_atoms().get_tags().copy()
    ligand = broken.get_metadata()['quantum_dot_builder']['adsorbates'][0]['atom_indices']
    engine = type('Breaking', (BreakOneLigand,), {'ligand': ligand})
    sampler = dict(dt=.5, maxt=.002, Ncheck=1, Escut=.1, Fscut=10., distcut=.3, min_time=0.,
                   srt_temp=[0, 0], end_temp=[0, 0], amp_temp=[0, 0], per_temp=[1, 1],
                   amp_dens=None, per_dens=None, end_dens=None, anomaly_check={'enabled': True},
                   acquisition=dict(trajectory_policy='continue',
                                    selection=dict(mode='cohort_top_k', cohort_size=2, k=2)))
    pool = CohortPool({'cohort_size': 2, 'k': 2})
    for molecule in (broken, intact):
        pool.admit(molecule, 0)
    models = [FixedCalculator(energy, np.zeros((len(broken), 3))) for energy in (0., 1.)]
    broken, intact = sample_trajectories([broken, intact], models, sampler, engine_class=engine)
    for molecule in (broken, intact):
        pool.record(molecule)
    return dict(broken=broken.get_metadata(), intact=intact.get_metadata(), ligand=ligand, tags=tags,
                frames=pool.ready())


@pytest.mark.slow
def test_a_broken_ligand_ends_its_trajectory(sampled):
    assert sampled['broken']['screen_reject_reason'] == 'adsorbate_fragmentation'


def test_the_screen_names_the_broken_ligands_atoms(sampled):
    assert sampled['broken']['surface_adsorbates'][0]['fragments'] == [[i] for i in sampled['ligand']]


def test_the_broken_frame_is_not_a_candidate(sampled):
    assert len(sampled['broken']['acquisition_candidates']) == 1


def test_the_intact_dot_keeps_sampling(sampled):
    assert sampled['intact']['step'] > sampled['broken']['step']


def test_cohort_frames_keep_the_dot_charge_and_multiplicity(sampled):
    assert sampled['frames'] and all((frame.get_metadata()['charge'], frame.get_metadata()['mult']) == (-1, 2)
                                     for frame in sampled['frames'])


def test_cohort_frames_stay_nonperiodic(sampled):
    assert not any(frame.get_atoms().pbc.any() for frame in sampled['frames'])


def test_cohort_frames_keep_the_builder_tags(sampled):
    for frame in sampled['frames']:
        np.testing.assert_array_equal(frame.get_atoms().get_tags(), sampled['tags'])
