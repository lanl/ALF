"""Metal complex selection, isolated Architector execution and transfer of molecular electronic state."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from ase import Atoms
import numpy as np
import pytest

from alframework.builders import metal_complex_builder as builder
from alframework.builders._architector import select_conformer
from alframework.testing import check_builder_task
from alframework.tools.capabilities import validate_task_config


CORE = {'metal': 'Fe', 'coreCN': 6}
LIGAND = {'smiles': 'O', 'coordList': [0]}
ENTRY = {'core': CORE, 'ligands': [LIGAND] * 6}


def conformer(energy, distance=2., unpaired=4):
    atoms = Atoms('FeO', positions=[[0, 0, 0], [distance, 0, 0]], charges=[1., 0.], magmoms=[1., 0.])
    return {'ase_atoms': atoms, 'energy': energy, 'total_charge': 2, 'calc_n_unpaired_electrons': unpaired,
            'xtb_total_charge': 1, 'xtb_n_unpaired_electrons': 1, 'metal_ox': 2}


@pytest.fixture
def builds(monkeypatch):
    requests = []

    def run(python, request, draw):
        requests.append((python, request))
        return select_conformer({'failed_init_only': conformer(-5), 'higher': conformer(-1, 3., 0),
                                 'lower': conformer(-2)}, draw)

    monkeypatch.setattr(builder, '_run_architector', run)
    return requests


@pytest.mark.science
def test_metal_complex_builder_uses_the_lowest_successful_geometry_and_its_full_state(builds):
    settings = {'complexes': [dict(ENTRY, name='complex', parameters={'metal_ox': 2, 'seed': 17})]}
    before = deepcopy(settings)
    molecule, = check_builder_task(builder.metal_complex_builder_task, builder_config=settings, count=1)
    (python, request), = builds
    assert settings == before and python == sys.executable
    assert request == dict(ENTRY, parameters={'metal_ox': 2, 'seed': 17})
    assert molecule.metadata['charge'] == 2 and molecule.metadata['mult'] == 5
    assert molecule.metadata['vacuum_axes'] == ['a', 'b', 'c']
    report = molecule.metadata['metal_complex_builder']
    assert report == {'complex': 'complex', 'index': 0, 'seed': 17, 'ligands': ['O'] * 6, 'metal_ox': 2,
                      'conformer': 'lower', 'conformers': 2}
    atoms = molecule.atoms
    assert not atoms.pbc.any() and atoms.calc is None
    assert not atoms.has('initial_charges') and not atoms.has('initial_magmoms')
    np.testing.assert_allclose(atoms.cell.lengths(), [12, 10, 10])
    np.testing.assert_allclose(atoms.positions, [[5, 5, 5], [7, 5, 5]])


def test_weighted_complex_and_random_conformer_draws_repeat_by_molecule_id(builds):
    config = {'complexes': [ENTRY, dict(ENTRY, name='second', weight=3)],
              'conformer': 'random', 'seed': 4, 'vacuum_A': 0}

    def draw(i):
        molecule = builder.build_metal_complex(f'complex-{i}', config)
        assert not molecule.atoms.cell.any()
        report = molecule.metadata['metal_complex_builder']
        return report['index'], report['conformer'], report['seed']

    first = [draw(i) for i in range(40)]
    indices, conformers, seeds = zip(*first)
    assert 0 < indices.count(0) < indices.count(1)
    assert set(conformers) == {'lower', 'higher'} and len(set(seeds)) == len(first)
    assert [draw(i) for i in reversed(range(40))] == first[::-1]
    assert builds[0][1]['parameters'] == {'seed': seeds[0]}


@pytest.mark.slow
def test_architector_runs_in_a_private_directory_and_returns_only_the_selected_geometry(tmp_path, monkeypatch):
    # A child process must import the optional package itself. Its native input may be mutated in place.
    (tmp_path / 'architector.py').write_text("""
from ase import Atoms
import numpy as np
from pathlib import Path

def build_complex(inputDict):
    Path('scratch').touch()
    assert inputDict['ligands'] == ['water', {'name': 'ammonia'}, {'smiles': 'O', 'coordList': [[0, 2]]}]
    assert set(inputDict['parameters']) == {'seed', 'crest_sampling'}
    assert inputDict['parameters']['crest_sampling'] is False
    inputDict['core']['metal'] = 'La'
    print('building')
    return {'one': {'ase_atoms': Atoms('FeO', positions=[[0, 0, 0], [1.8, 0, 0]]), 'energy': -1.,
                    'total_charge': 2, 'calc_n_unpaired_electrons': np.int64(4)}}
""")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    settings = {'complexes': [{'core': CORE, 'parameters': {'crest_sampling': False},
                               'ligands': ['water', {'name': 'ammonia'}, {'smiles': 'O', 'coordList': [[0, 2]]}]}]}
    molecule = builder.build_metal_complex('one', settings)
    assert molecule.metadata['metal_complex_builder']['complex'] == 'Fe'
    assert molecule.metadata['mult'] == 5 and molecule.atoms.get_distance(0, 1) == pytest.approx(1.8)
    assert not Path('scratch').exists() and not Path('result.json').exists()


@pytest.mark.slow
def test_missing_architector_names_the_interpreter_and_dependency(tmp_path, monkeypatch):
    (tmp_path / 'architector.py').write_text("raise ImportError('missing xtb')")
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    with pytest.raises(ImportError, match='missing xtb.*architector_python'):
        builder.build_metal_complex('one', {'complexes': [ENTRY]})


@pytest.mark.parametrize('unpaired, message', [(1, 'impossible'), (2.5, 'calc_n_unpaired_electrons')])
def test_metal_complex_builder_refuses_invalid_electronic_states(monkeypatch, unpaired, message):
    data = select_conformer({'one': conformer(-1, unpaired=unpaired)}, None)
    monkeypatch.setattr(builder, '_run_architector', lambda *args: data)
    with pytest.raises(ValueError, match=message):
        builder.build_metal_complex('bad', {'complexes': [ENTRY]})


@pytest.mark.parametrize('key, requested', [('full_charge', 0), ('full_spin', 3)])
def test_the_builder_reports_when_architector_adjusts_an_explicit_state(builds, key, requested):
    entry = dict(ENTRY, parameters={key: requested})
    with pytest.raises(ValueError, match=f'{key} requested {requested}.*returned'):
        builder.build_metal_complex('adjusted', {'complexes': [entry]})


def test_architector_cannot_supply_only_failed_or_nonfinite_conformers():
    with pytest.raises(ValueError, match='no successful conformers'):
        select_conformer({'one_init_only': conformer(1.e4), 'two': conformer(float('nan'))}, None)


@pytest.mark.parametrize('config, message', [
    ({'complexes': []}, 'at least one'),
    ({'complexes': [ENTRY, {'ligands': []}]}, r'complexes\[1\].*core'),
    ({'complexes': [{'core': {'coreCN': 4}}]}, 'core.metal'),
    ({'complexes': [dict(ENTRY, weight=np.inf)]}, 'weight'),
    ({'complexes': [dict(ENTRY, ligands=[{'smiles': 'O'}])]}, 'coordList'),
    ({'complexes': [dict(ENTRY, ligands=[dict(LIGAND, coordList=[-1])])]}, 'coordList'),
    ({'complexes': [dict(ENTRY, parameters={'seed': -1})]}, 'parameters.seed'),
    ({'complexes': [dict(ENTRY, parameters=[])]}, 'parameters'),
    ({'complexes': [dict(ENTRY, parameters={'full_charge': 0.5})]}, 'full_charge'),
    ({'complexes': [dict(ENTRY, parameters={'full_spin': -1})]}, 'full_spin'),
    ({'complexes': [ENTRY], 'architector_python': ''}, 'architector_python'),
    ({'complexes': [ENTRY], 'conformer': 'best'}, "'lowest' or 'random'"),
    ({'complexes': [ENTRY], 'vacuum_A': np.nan}, 'vacuum_A'),
    ({'complexes': [ENTRY], 'relax': True}, 'Unknown metal complex builder settings'),
])
def test_metal_complex_builder_checks_the_whole_pool_at_startup(config, message):
    with pytest.raises(ValueError, match=message):
        validate_task_config(builder.metal_complex_builder_task, config, {})


@pytest.mark.parametrize('value', [True, 0, None, [], 'false'])
def test_metal_complex_builder_requires_false_for_crest_sampling(value):
    config = {'complexes': [ENTRY, dict(ENTRY, parameters={'crest_sampling': value})]}
    with pytest.raises(ValueError, match=r'complexes\[1\]\.parameters\.crest_sampling.*false') as error:
        validate_task_config(builder.metal_complex_builder_task, config, {})
    assert f'Received {value!r}' in str(error.value)


def test_the_metal_complex_preview_passes_startup_validation():
    path = Path(__file__).parents[1] / 'examples/structure_builders/metal_complex_builder.json'
    validate_task_config(builder.metal_complex_builder_task, json.loads(path.read_text()), {})
