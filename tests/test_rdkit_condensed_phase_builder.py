"""The RDKit condensed-phase builder: SMILES fragments packed into periodic boxes by the shared packer."""
import numpy as np
from functools import wraps

import pytest
from ase import Atoms

pytest.importorskip('rdkit')
from alframework.builders import rdkit_condensed_phase_builder as rdkit_builder
from alframework.tools.molecules import MoleculesObject


@pytest.mark.parametrize('solvents', [['O'], {'O': 0.25, 'C': 0.75}])
def test_task_preserves_solvent_specification_and_returns_object(monkeypatch, solvents):
    real_packer = rdkit_builder.condensed_phase_builder
    observed = {}

    @wraps(real_packer)
    def pack(**kwargs):
        observed.update(kwargs)
        return real_packer(**kwargs)

    monkeypatch.setattr(rdkit_builder, 'condensed_phase_builder', pack)
    monkeypatch.setattr(rdkit_builder, 'ASEfromSMILES', lambda smiles, **_: Atoms('H2O',
        positions=[[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]]))
    options = [['O']]
    # No duplicate solvent entry in builder_config: the explicit task argument must survive.
    molecule = rdkit_builder.rdkit_condensed_phase_builder_task.func(
        'rdkit-0', {'min_dist': 0.5, 'max_patience': 10}, [[6, 6]]*3,
        [0.1, 0.1], options, solvents)
    assert isinstance(molecule, MoleculesObject)
    assert molecule.get_moleculeid() == 'rdkit-0'
    assert molecule.get_atoms().pbc.all()
    assert len(molecule) == 3
    assert molecule.get_metadata()['actual_density'] >= 0.1
    assert observed['solvent_molecules'] == solvents
    assert set(observed['molecule_library']) == set(['O'] + list(solvents))
    assert options == [['O']]


def test_task_can_fill_a_solvent_only_box(monkeypatch):
    monkeypatch.setattr(rdkit_builder, 'ASEfromSMILES', lambda smiles, **_: Atoms('H2O',
        positions=[[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]]))
    molecule = rdkit_builder.rdkit_condensed_phase_builder_task.func(
        'solvent-only', {'min_dist': 0.5}, [[6, 6]]*3, [0.1, 0.1], [[]], {'O': 1.0})
    assert isinstance(molecule, MoleculesObject)
    assert molecule.get_atoms().get_chemical_formula() == 'H2O'
    assert molecule.get_metadata()['actual_density'] >= 0.1


def test_task_builds_real_rdkit_geometry_and_can_reuse_solutes():
    options = [['O']]
    for name in ['first', 'second']:
        molecule = rdkit_builder.rdkit_condensed_phase_builder_task.func(
            name, {'min_dist': 0.5, 'max_patience': 10}, [[6, 6]]*3,
            [0.1, 0.1], options, {'O': 1.0})
        assert molecule.get_moleculeid() == name
        assert molecule.get_atoms().get_chemical_formula() == 'H2O'
        assert molecule.get_atoms().pbc.all()
    assert options == [['O']]


ELECTROLYTE = dict(cell_range=[[10, 10]] * 3, Rrange=[0.4, 0.5],
                   solute_molecule_options=[["[Li+]", "F[P-](F)(F)(F)(F)F"]], solvent_molecules={"COC(=O)OC": 1.0})


def build(moleculeid, config=None, **changes):
    settings = dict(ELECTROLYTE, **changes)
    result = rdkit_builder.rdkit_condensed_phase_builder_task.func(
        moleculeid, dict({'min_dist': 1.5, 'max_patience': 50}, **(config or {})), settings['cell_range'],
        settings['Rrange'], settings['solute_molecule_options'], settings['solvent_molecules'])
    if hasattr(result, 'reraise'):  # Tasks hand back their errors wrapped, as Parsl apps do.
        result.reraise()
    return result


def test_rdkit_condensed_phase_builder_draws_the_same_box_for_the_same_id():
    first, again, other = build('salt-0'), build('salt-0'), build('salt-1')
    np.testing.assert_array_equal(first.get_atoms().positions, again.get_atoms().positions)
    np.testing.assert_array_equal(first.get_atoms().cell, again.get_atoms().cell)
    assert not np.array_equal(first.get_atoms().positions[:7], other.get_atoms().positions[:7])
    reseeded = build('salt-0', {'seed': 1})
    assert not np.array_equal(first.get_atoms().positions[:7], reseeded.get_atoms().positions[:7])


def test_rdkit_condensed_phase_builder_places_neutral_salt_pairs():
    symbols = build('salt-2').get_atoms().get_chemical_symbols()
    assert symbols.count('Li') == 1 and symbols.count('P') == 1


@pytest.mark.parametrize('changes,message', [
    ({'solute_molecule_options': [['[Li+]']]}, r"\['\[Li\+\]'\] has net charge \+1"),
    ({'solute_molecule_options': [['[Li+]', '[Cl-]'], ['[Na+]']]}, 'net charge \\+1'),
    ({'solvent_molecules': {'COC(=O)OC': 1.0, '[Cl-]': 0.1}}, 'Solvents must be neutral'),
    ({'solvent_molecules': ['C1CC(']}, 'not valid SMILES'),
])
def test_rdkit_condensed_phase_builder_refuses_charged_boxes(changes, message):
    with pytest.raises(ValueError, match=message):
        build('charged', **changes)


def test_rdkit_condensed_phase_builder_refuses_a_non_integer_seed():
    with pytest.raises(ValueError, match='seed must be an integer'):
        build('bad-seed', {'seed': '1'})


@pytest.mark.parametrize('smiles,center,neighbors,angles', [
    ('F[P-](F)(F)(F)(F)F', 'P', 6, {90, 180}),
    ('FS(F)(F)(F)(F)C(F)(F)F', 'S', 6, {90, 180}),
    ('FP(F)(F)(F)F', 'P', 5, {90, 120, 180}),
])
def test_rdkit_condensed_phase_builder_embeds_five_and_six_coordinate_centers(smiles, center, neighbors, angles):
    atoms = rdkit_builder.ASEfromSMILES(smiles, random_seed=3)
    index = atoms.get_chemical_symbols().index(center)
    bonded = [other for other in range(len(atoms)) if other != index and atoms.get_distance(index, other) < 2.0]
    assert len(bonded) == neighbors
    found = {round(atoms.get_angle(first, index, second))
             for k, first in enumerate(bonded) for second in bonded[k + 1:]}
    assert found == angles
    distances = atoms.get_all_distances()
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1.3  # RDKit alone leaves these neighbors about 1 A apart


def test_rdkit_condensed_phase_builder_refuses_a_molecule_it_cannot_embed_soundly(monkeypatch):
    monkeypatch.setattr(rdkit_builder, 'embedding_problem',
                        lambda molecule, positions: 'a 10° bond angle at atom 0 (C)')
    with pytest.raises(ValueError, match=r'could not embed CCO soundly in 10 attempts \(the last: a 10° bond angle'):
        rdkit_builder.ASEfromSMILES('CCO', random_seed=0)


def test_rdkit_condensed_phase_builder_retries_an_embedding_rdkit_could_not_find(monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    embed, seeds = AllChem.EmbedMolecule, []

    def first_fails(molecule, **options):
        seeds.append(options['randomSeed'])
        return -1 if len(seeds) == 1 else embed(molecule, **options)

    monkeypatch.setattr(AllChem, 'EmbedMolecule', first_fails)
    assert len(rdkit_builder.ASEfromSMILES('CCO', random_seed=0)) == 9
    assert len(seeds) == 2 and seeds[0] != seeds[1]
    monkeypatch.setattr(AllChem, 'EmbedMolecule', lambda molecule, **options: -1)
    with pytest.raises(ValueError, match=r'\(the last: no embedding found\)'):
        rdkit_builder.ASEfromSMILES('CCO', random_seed=0)
