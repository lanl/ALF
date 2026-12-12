"""The quantum dot builder: screened spherical cuts, prepared dots, vacancies, ligand sites and material pools."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.data import covalent_radii
from ase.io import write
from ase.neighborlist import neighbor_list

from alframework.builders.quantum_dot_builder import build_quantum_dot, quantum_dot_builder_task
from alframework.builders.ligand_placement import load_adsorbate
from alframework.tools.capabilities import validate_task_config
from tests.helpers.clearance import assert_vdw_clearance


BULKS = Path(__file__).resolve().parents[1] / 'examples' / 'surface_training' / 'chalcogenide_bulks'
BASE = dict(radius_A=12.5, min_radius_A=8., max_atoms=200)
METHYLAMINE = dict(smiles='CN', anchor_elements=['N'], surface_elements=['Cd'])


def unlike_neighbors(atoms, cutoff):
    """Each atom's neighbors of the other element within ``cutoff``."""
    left, right = neighbor_list('ij', atoms, cutoff)
    unlike = atoms.numbers[left] != atoms.numbers[right]
    neighbors = [set() for _ in atoms]
    for i, j in zip(left[unlike], right[unlike], strict=True):
        neighbors[i].add(int(j))
    return neighbors


def core(molecule):
    """The dot without its ligands."""
    atoms = molecule.get_atoms()
    return atoms[atoms.get_tags() != 2]


def report(molecule):
    return molecule.get_metadata()['quantum_dot_builder']


# --- A capped dot, its vacancy-only twin and its parent ----------------------------------------

@pytest.fixture(scope='module', params=['CdSe', 'HgTe'])
def paired(request):
    """One ID built with a surface metal vacancy and two methylamines, without ligands, and without either."""
    pytest.importorskip('rdkit')
    metal = request.param[:2]
    config = dict(BASE, bulk_file=f'{request.param}.extxyz',
                  vacancies=[dict(element=metal, region='surface', count=1)],
                  adsorbates=[dict(METHYLAMINE, surface_elements=[metal], count=2)])
    capped = build_quantum_dot('paired', config, BULKS)
    bare = build_quantum_dot('paired', dict(config, decorate=False), BULKS)
    parent = build_quantum_dot('paired', dict(config, decorate=False, vacancies=[]), BULKS)
    return dict(config=config, metal=metal, capped=capped, bare=bare, parent=parent)


@pytest.mark.slow
def test_spherical_parent_is_stoichiometric(paired):
    assert len(set(Counter(paired['parent'].get_atoms().numbers).values())) == 1


def test_spherical_parent_keeps_min_coordination(paired):
    neighbors = unlike_neighbors(paired['parent'].get_atoms(), report(paired['capped'])['neighbor_cutoff_A'])
    assert min(map(len, neighbors)) >= 2


def test_spherical_parent_radius_lies_within_its_bounds(paired):
    assert 8 <= report(paired['capped'])['realized_radius_A'] <= 12.5


def test_max_atoms_reserves_room_for_the_ligands(paired):
    assert report(paired['capped'])['parent_atoms'] <= 200 - 14 and len(paired['capped']) <= 200


def test_a_vacancy_removes_one_parent_atom(paired):
    assert report(paired['capped'])['parent_atoms'] == len(paired['parent']) == len(paired['bare']) + 1


def test_without_ligands_the_same_id_draws_the_same_vacancies(paired):
    assert report(paired['capped'])['vacancies'] == report(paired['bare'])['vacancies']


def test_without_ligands_the_same_id_keeps_the_dot_geometry(paired):
    capped, bare = core(paired['capped']).positions, paired['bare'].get_atoms().positions
    np.testing.assert_allclose(capped - capped[0], bare - bare[0], atol=1e-12)


def test_dot_formula_matches_the_built_dot(paired):
    assert report(paired['capped'])['dot_formula'] == paired['bare'].get_atoms().get_chemical_formula()


def test_dot_is_nonperiodic_and_centered_in_its_vacuum_box(paired):
    atoms = paired['capped'].get_atoms()
    assert not atoms.pbc.any()
    np.testing.assert_allclose(atoms.positions.min(axis=0), [10.] * 3)
    np.testing.assert_allclose(atoms.cell.lengths() - np.ptp(atoms.positions, axis=0), [20.] * 3)


def test_tags_mark_interior_exposed_and_ligand_atoms(paired):
    tags = paired['capped'].get_atoms().get_tags()
    ligands = [i for ligand in report(paired['capped'])['adsorbates'] for i in ligand['atom_indices']]
    assert set(tags) == {0, 1, 2} and set(np.flatnonzero(tags == 2)) == set(ligands)


def test_ligands_bind_through_their_anchor_element(paired):
    atoms = paired['capped'].get_atoms()
    assert {atoms[ligand['anchor_atom_index']].symbol for ligand in report(paired['capped'])['adsorbates']} == {'N'}


def test_ontop_ligands_sit_on_the_requested_surface_element(paired):
    atoms = paired['capped'].get_atoms()
    for ligand in report(paired['capped'])['adsorbates']:
        site, = ligand['site_atom_indices']
        assert atoms[site].symbol == paired['metal'] and atoms.get_tags()[site] == 1


def test_ligands_keep_their_geometry(paired):
    atoms = paired['capped'].get_atoms()
    expected = load_adsorbate(paired['config']['adsorbates'][0], BULKS, 0).atoms.get_all_distances()
    for ligand in report(paired['capped'])['adsorbates']:
        np.testing.assert_allclose(atoms[ligand['atom_indices']].get_all_distances(), expected, atol=1e-12)


def test_ligands_clear_the_dot_and_each_other(paired):
    atoms = paired['capped'].get_atoms()
    radii, distances = covalent_radii[atoms.numbers], atoms.get_all_distances()
    for ligand in report(paired['capped'])['adsorbates']:
        group = ligand['atom_indices']
        other = np.setdiff1d(np.arange(len(atoms)), group)
        assert np.all(distances[np.ix_(group, other)] + 1e-8 >= radii[group, None] + radii[other] + 0.1)


def test_vdw_clearance_keeps_crowded_ligands_apart_from_each_other_and_the_dot_by_default():
    pytest.importorskip('rdkit')
    # Near upright, as one 15-degree tilt bin keeps them, these ligands crowd enough to show the contrast.
    config = dict(bulk_file='CdSe.extxyz', radius_A=7.,
                  adsorbates=[dict(smiles='CCCCN', anchor_elements=['N'], surface_elements=['Cd'], count=12,
                                   max_tilt_deg=15)])
    broken = 0
    for index in range(4):
        loose = build_quantum_dot(f'vdw-{index}', dict(config, vdw_clearance=0), BULKS)
        assert report(loose)['vdw_clearance'] == 0
        try:
            assert_vdw_clearance(loose.get_atoms(), report(loose)['adsorbates'], 0.5)
        except AssertionError:
            broken += 1
        dot = build_quantum_dot(f'vdw-{index}', config, BULKS)
        assert_vdw_clearance(dot.get_atoms(), report(dot)['adsorbates'], 0.5)
        assert report(dot)['vdw_clearance'] == 0.5
        explicit = build_quantum_dot(f'vdw-{index}', dict(config, vdw_clearance=0.5), BULKS)
        assert np.array_equal(explicit.get_atoms().positions, dot.get_atoms().positions)
    assert broken  # At 0, the covalent clearances alone let some of these dots break it.


@pytest.mark.slow
def test_ligands_name_vdw_clearance_when_they_do_not_fit():
    pytest.importorskip('rdkit')
    config = dict(BASE, bulk_file='CdSe.extxyz', vdw_clearance=0.5, adsorbates=[dict(METHYLAMINE, count=200)])
    config.pop('max_atoms')
    with pytest.raises(ValueError, match=r'or lower vdw_clearance \(0\.5\)'):
        build_quantum_dot('crowded', config, BULKS)


def test_ligands_point_away_from_the_dot(paired):
    atoms = paired['capped'].get_atoms()
    center = core(paired['capped']).positions.mean(axis=0)
    for ligand in report(paired['capped'])['adsorbates']:
        carbon, = [i for i in ligand['atom_indices'] if atoms[i].symbol == 'C']
        nitrogen = ligand['anchor_atom_index']
        assert np.linalg.norm(atoms.positions[carbon] - center) > np.linalg.norm(atoms.positions[nitrogen] - center)


def test_the_same_id_rebuilds_the_same_dot(paired):
    replay = build_quantum_dot('paired', paired['config'], BULKS)
    np.testing.assert_array_equal(paired['capped'].get_atoms().positions, replay.get_atoms().positions)


# --- Vacancies ---------------------------------------------------------------------------------

def vacancy_dots(vacancy, ids=range(20), **options):
    config = dict(BASE, bulk_file='CdSe.extxyz', decorate=False, vacancies=[vacancy], **options)
    return [build_quantum_dot(f'vacancy-{i}', config, BULKS) for i in ids]


@pytest.mark.slow
@pytest.mark.parametrize('element', ['Cd', 'Se'])
def test_vacancies_keep_every_remaining_atom_at_min_coordination(element):
    for dot in vacancy_dots(dict(element=element, region='surface', count=3)):
        assert min(map(len, unlike_neighbors(dot.get_atoms(), report(dot)['neighbor_cutoff_A']))) >= 2


def test_vacancy_count_range_draws_every_count():
    counts = {len(report(dot)['vacancies']) for dot in vacancy_dots(dict(element='Cd', region='surface', max_count=2))}
    assert counts == {0, 1, 2}


def test_surface_vacancies_remove_exposed_atoms():
    for dot in vacancy_dots(dict(element='Cd', region='surface', count=2), ids=range(5)):
        assert all(vacancy['region'] == 'surface' for vacancy in report(dot)['vacancies'])


def test_interior_vacancies_remove_unexposed_atoms():
    parent = build_quantum_dot('vacancy-0', dict(BASE, bulk_file='CdSe.extxyz', decorate=False), BULKS).get_atoms()
    dot, = vacancy_dots(dict(element='Cd', region='interior', count=1), ids=[0])
    site = report(dot)['vacancies'][0]['parent_site']
    assert parent.get_tags()[site] == 0 and parent[site].symbol == 'Cd'


def test_vacancies_refuse_when_too_few_sites_keep_coordination():
    with pytest.raises(ValueError, match='surface Cd vacancies leave every remaining atom with min_coordination=2'):
        vacancy_dots(dict(element='Cd', region='surface', count=60), ids=[0])


@pytest.mark.parametrize(('vacancy', 'message'), [
    (dict(element='Cd', region='edge', count=1), 'region surface or interior'),
    (dict(element='Xx', region='surface', count=1), 'needs an element'),
    (dict(element='Cd', region='surface', count=1, max_count=2), 'Set either count or min_count and max_count'),
    (dict(element='Cd', region='surface', min_count=3, max_count=2), 'min_count must be an integer from zero'),
    (dict(element='Cd', region='surface', count=0), 'vacancy count must be a positive integer'),
    (dict(element='Cd', region='surface', count=1, where='top'), 'Unknown vacancy settings: where'),
], ids=['region', 'element', 'count-and-range', 'inverted-range', 'zero-count', 'unknown-key'])
def test_vacancy_entries_refuse_invalid_settings(vacancy, message):
    with pytest.raises(ValueError, match=message):
        vacancy_dots(vacancy, ids=[0])


# --- Ligand sites ------------------------------------------------------------------------------

def site_dots(entry, count=3, ids=range(5)):
    pytest.importorskip('rdkit')
    config = dict(BASE, bulk_file='CdSe.extxyz', max_atoms=None, adsorbates=[dict(METHYLAMINE, count=count, **entry)])
    config.pop('max_atoms')
    return [build_quantum_dot(f'site-{i}', config, BULKS) for i in ids]


def share_a_neighbor(atoms, cutoff, members):
    neighbors = unlike_neighbors(atoms, cutoff)
    return all(neighbors[a] & neighbors[b] for i, a in enumerate(members) for b in members[i + 1:])


@pytest.mark.parametrize(('kind', 'size'), [('bridge', 2), ('hollow', 3)])
def test_bridge_and_hollow_sites_join_neighboring_metal_atoms(kind, size):
    for dot in site_dots(dict(site_types=[kind])):
        atoms = core(dot)
        for ligand in report(dot)['adsorbates']:
            members = ligand['site_atom_indices']
            assert ligand['site_type'] == kind and len(members) == size
            assert {atoms[i].symbol for i in members} == {'Cd'}
            assert share_a_neighbor(atoms, report(dot)['neighbor_cutoff_A'], members)


def test_random_mode_places_ligands_over_a_triangle_of_neighboring_atoms():
    for dot in site_dots(dict(mode='random')):
        for ligand in report(dot)['adsorbates']:
            assert ligand['site_type'] == 'random'
            assert share_a_neighbor(core(dot), report(dot)['neighbor_cutoff_A'], ligand['site_atom_indices'])


def test_each_binding_site_holds_one_ligand():
    for dot in site_dots({}, count=8, ids=range(3)):
        sites = [tuple(ligand['site_atom_indices']) for ligand in report(dot)['adsorbates']]
        assert len(set(sites)) == len(sites) == 8


@pytest.mark.parametrize('kind', ['bridge', 'hollow', 'random'])
def test_other_site_types_point_ligands_away_from_the_dot(kind):
    entry = dict(mode='random') if kind == 'random' else dict(site_types=[kind])
    for dot in site_dots(entry):
        atoms = dot.get_atoms()
        center = core(dot).positions.mean(axis=0)
        for ligand in report(dot)['adsorbates']:
            radial = atoms.positions[ligand['anchor_atom_index']] - center
            assert np.dot(ligand['outward_normal'], radial / np.linalg.norm(radial)) > 0.9


def test_ligands_refuse_a_surface_element_that_is_not_exposed():
    with pytest.raises(ValueError, match=r"No exposed quantum dot sites match \['Zn'\]"):
        site_dots(dict(surface_elements=['Zn']), ids=[0])


def test_ligands_refuse_more_molecules_than_the_dot_can_hold():
    with pytest.raises(ValueError, match='Could not place the requested quantum dot ligands'):
        site_dots({}, count=200, ids=[0])


# --- Material pools and radii ------------------------------------------------------------------

POOL = dict(max_atoms=250, radius_A=[9., 12.], min_radius_A=6.,
            materials=[dict(id='CdSe', bulk_file='CdSe.extxyz'), dict(id='HgTe', bulk_file='HgTe.extxyz', weight=3)])


@pytest.fixture(scope='module')
def pool_draws():
    return [report(build_quantum_dot(f'pool-{i}', POOL, BULKS)) for i in range(40)]


@pytest.mark.slow
def test_material_pool_draws_materials_by_weight(pool_draws):
    drawn = Counter(draw['material_id'] for draw in pool_draws)
    assert set(drawn) == {'CdSe', 'HgTe'} and drawn['HgTe'] > 2 * drawn['CdSe']


def test_radius_list_draws_each_radius(pool_draws):
    assert {draw['radius_A'] for draw in pool_draws} == {9., 12.}


def test_each_material_cuts_its_own_bulk(pool_draws):
    for draw in pool_draws:
        assert Path(draw['bulk_file']).name == f"{draw['material_id']}.extxyz"


def test_a_larger_radius_gives_a_larger_dot(pool_draws):
    sizes = {(draw['material_id'], draw['radius_A']): draw['parent_atoms'] for draw in pool_draws}
    assert sizes['CdSe', 12.] > sizes['CdSe', 9.] and sizes['HgTe', 12.] > sizes['HgTe', 9.]


def test_a_dot_file_material_ignores_the_shared_radii(tmp_path):
    parent = build_quantum_dot('parent', dict(BASE, bulk_file='CdSe.extxyz'), BULKS).get_atoms()
    write(tmp_path / 'dot.extxyz', parent)
    pool = dict(radius_A=12., materials=[dict(id='prepared', dot_file='dot.extxyz', neighbor_cutoff_A=3.1)])
    assert len(build_quantum_dot('prepared', pool, tmp_path)) == len(parent)


@pytest.mark.parametrize(('materials', 'message'), [
    ([], 'materials must be a nonempty list'),
    ([dict(bulk_file='CdSe.extxyz')], 'unique nonempty string id'),
    ([dict(id='a', bulk_file='CdSe.extxyz'), dict(id='a', bulk_file='HgTe.extxyz')], 'unique nonempty string id'),
    ([dict(id='a', bulk_file='CdSe.extxyz', weight=0)], "material 'a' weight must be a finite positive number"),
], ids=['empty', 'missing-id', 'duplicate-id', 'zero-weight'])
def test_material_pools_refuse_invalid_entries(materials, message):
    with pytest.raises(ValueError, match=message):
        build_quantum_dot('pool', dict(BASE, materials=materials), BULKS)


def test_an_impossible_material_stops_every_build():
    pool = dict(BASE, materials=[dict(id='fine', bulk_file='CdSe.extxyz'),
                                 dict(id='tiny', bulk_file='HgTe.extxyz', max_atoms=8, weight=1e-9)])
    with pytest.raises(ValueError, match="material 'tiny': .*no spherical cut.*atom budget"):
        build_quantum_dot('pool-0', pool, BULKS)


def test_quantum_dot_builder_task_checks_its_settings_and_cuts_at_startup():
    master = dict(master_directory=str(BULKS))
    config = dict(BASE, bulk_file='CdSe.extxyz')
    validate_task_config(quantum_dot_builder_task, config, master)
    with pytest.raises(ValueError, match=r'vdw_clearance must be a number .*, not 2'):
        validate_task_config(quantum_dot_builder_task, dict(config, vdw_clearance=2), master)
    pool = dict(BASE, materials=[dict(id='fine', bulk_file='CdSe.extxyz'),
                                 dict(id='tiny', bulk_file='HgTe.extxyz', max_atoms=8, weight=1e-9)])
    with pytest.raises(ValueError, match="material 'tiny': .*no spherical cut.*atom budget"):
        validate_task_config(quantum_dot_builder_task, pool, master)


# --- Prepared dots -----------------------------------------------------------------------------

@pytest.fixture
def prepared(tmp_path):
    """A CdSe parent written with source tags 1 and 2, and the dot built from that file."""
    parent = build_quantum_dot('parent', dict(BASE, bulk_file='CdSe.extxyz'), BULKS).get_atoms()
    source_tags = np.where(parent.get_tags() == 1, 2, 1)
    parent.set_tags(source_tags)
    write(tmp_path / 'dot.extxyz', parent)
    return parent, source_tags, build_quantum_dot('import', {'dot_file': 'dot.extxyz', 'neighbor_cutoff_A': 3.1},
                                                  tmp_path)


def test_prepared_dot_keeps_its_source_tags_separately(prepared):
    _, source_tags, dot = prepared
    assert report(dot)['parent_source_tags'] == source_tags.tolist()


def test_prepared_dot_retags_its_surface(prepared):
    _, _, dot = prepared
    assert set(dot.get_atoms().get_tags()) == {0, 1}


def test_prepared_dot_keeps_its_composition(prepared):
    parent, _, dot = prepared
    np.testing.assert_array_equal(dot.get_atoms().numbers, parent.numbers)


def test_prepared_dot_refuses_more_atoms_than_max_atoms(prepared, tmp_path):
    with pytest.raises(ValueError, match='exceed max_atoms'):
        build_quantum_dot('import', dict(dot_file='dot.extxyz', neighbor_cutoff_A=3.1, max_atoms=20), tmp_path)


def test_prepared_dot_refuses_a_file_charge_that_disagrees(prepared, tmp_path):
    parent, _, _ = prepared
    charged = parent.copy()
    charged.set_initial_charges(np.r_[-1., np.zeros(len(parent) - 1)])
    write(tmp_path / 'charged.extxyz', charged)
    with pytest.raises(ValueError, match='conflicts with the requested charge 0'):
        build_quantum_dot('import', dict(dot_file='charged.extxyz', neighbor_cutoff_A=3.1), tmp_path)


def test_prepared_dot_refuses_wrapped_coordinates(prepared, tmp_path):
    parent, _, _ = prepared
    wrapped = parent.copy()
    wrapped.positions[0] += 30.
    write(tmp_path / 'wrapped.extxyz', wrapped)
    with pytest.raises(ValueError, match='disconnected; supply contiguous coordinates'):
        build_quantum_dot('import', dict(dot_file='wrapped.extxyz', neighbor_cutoff_A=3.1), tmp_path)


# --- Electronic state and settings -------------------------------------------------------------

def test_a_possible_multiplicity_is_recorded():
    dot = build_quantum_dot('state', dict(BASE, bulk_file='CdSe.extxyz', charge=-1, mult=2), BULKS)
    assert (dot.get_metadata()['charge'], dot.get_metadata()['mult']) == (-1, 2)


@pytest.mark.parametrize(('charge', 'mult'), [(0, 2), (-1, 1)])
def test_an_impossible_multiplicity_is_refused(charge, mult):
    with pytest.raises(ValueError, match=f'Multiplicity {mult} is impossible'):
        build_quantum_dot('state', dict(BASE, bulk_file='CdSe.extxyz', charge=charge, mult=mult), BULKS)


@pytest.fixture
def copper_bulk(tmp_path):
    write(tmp_path / 'Cu.extxyz', bulk('Cu', 'fcc', cubic=True))
    return tmp_path


@pytest.mark.parametrize(('config', 'message'), [
    (dict(BASE), 'exactly one of bulk_file and dot_file'),
    (dict(BASE, bulk_file='CdSe.extxyz', dot_file='dot.extxyz'), 'exactly one of bulk_file and dot_file'),
    (dict(BASE, bulk_file='CdSe.extxyz', min_radius_A=13.), 'min_radius_A cannot exceed radius_A'),
    (dict(BASE, bulk_file='CdSe.extxyz', radius_A=[]), 'nonempty list'),
    (dict(dot_file='dot.extxyz'), 'dot_file requires neighbor_cutoff_A'),
    (dict(dot_file='dot.extxyz', neighbor_cutoff_A=3.1, radius_A=12.), 'takes its size from the input geometry'),
    (dict(BASE, bulk_file='CdSe.extxyz', decorate='no'), 'decorate must be Boolean'),
    (dict(BASE, bulk_file='CdSe.extxyz', charge=0.5), 'charge must be an integer'),
    (dict(BASE, bulk_file='CdSe.extxyz', max_atoms=12, adsorbates=[dict(METHYLAMINE, count=2)]),
     'fewer than four parent atoms'),
], ids=['no-source', 'two-sources', 'inverted-radii', 'empty-radii', 'dot-file-cutoff', 'dot-file-radius',
        'decorate', 'charge', 'ligands-fill-max-atoms'])
def test_builder_refuses_invalid_settings(config, message):
    if 'adsorbates' in config:
        pytest.importorskip('rdkit')
    with pytest.raises(ValueError, match=message):
        build_quantum_dot('invalid', config, BULKS)


def test_quantum_dot_builder_refuses_a_bulk_that_is_not_binary(copper_bulk):
    with pytest.raises(ValueError, match='ordered periodic binary compound'):
        build_quantum_dot('copper', dict(BASE, bulk_file='Cu.extxyz'), copper_bulk)


@pytest.mark.slow
@pytest.mark.parametrize(('formula', 'structure', 'lattice'), [('GaAs', 'zincblende', 5.65), ('PbS', 'rocksalt', 5.94)])
def test_quantum_dot_builder_cuts_a_dot_from_any_binary_compound(tmp_path, formula, structure, lattice):
    write(tmp_path / f'{formula}.extxyz', bulk(formula, structure, a=lattice, cubic=True))
    dot = build_quantum_dot(formula, dict(BASE, bulk_file=f'{formula}.extxyz'), tmp_path)
    atoms = dot.get_atoms()
    assert len(set(Counter(atoms.numbers).values())) == 1 and len(set(atoms.numbers)) == 2
    assert min(map(len, unlike_neighbors(atoms, report(dot)['neighbor_cutoff_A']))) >= 2


def test_builder_refuses_an_impossible_atom_budget():
    with pytest.raises(ValueError, match='no spherical cut.*atom budget'):
        build_quantum_dot('impossible', dict(BASE, bulk_file='CdSe.extxyz', max_atoms=8), BULKS)


def test_anchor_indices_choose_the_binding_atom():
    pytest.importorskip('rdkit')
    config = dict(BASE, bulk_file='CdSe.extxyz', adsorbates=[dict(smiles='CN', anchor_indices=[1], count=2)])
    built = build_quantum_dot('anchor', config, BULKS)
    for ligand in report(built)['adsorbates']:
        assert ligand['anchor_index'] == 1 and built.get_atoms()[ligand['anchor_atom_index']].symbol == 'N'


def test_surface_elements_choose_the_dot_atoms_ligands_bind_to():
    for dot in site_dots(dict(surface_elements=['Se']), ids=range(2)):
        assert {core(dot)[i].symbol for ligand in report(dot)['adsorbates'] for i in ligand['site_atom_indices']} == {'Se'}


# --- Fractional coverage -----------------------------------------------------------------------

@pytest.fixture
def butylamine_coverage(prepared):
    """The 190-atom CdSe dot capped with butylamine at a target of 50% of exposed Cd sites."""
    pytest.importorskip('rdkit')
    return dict(dot_file='dot.extxyz', neighbor_cutoff_A=report(prepared[2])['neighbor_cutoff_A'], seed=17,
                adsorbates=[dict(METHYLAMINE, smiles='CCCCN')], adsorbate_sampling=dict(site_fraction=0.5))


@pytest.mark.parametrize(('fraction', 'count'), [(0, 0), (0.5, 27), (1, 54)], ids=['bare', 'half', 'full'])
def test_site_fraction_places_butylamine_on_exposed_cd(butylamine_coverage, tmp_path, fraction, count):
    config = dict(butylamine_coverage, adsorbate_sampling=dict(site_fraction=fraction), max_atoms=190 + 16 * count)
    built = build_quantum_dot('cdse-dot-saturation', config, tmp_path)
    atoms, metadata = built.get_atoms(), report(built)
    coverage, ligands = metadata['site_coverage'], metadata['adsorbates']
    eligible = {atom.index for atom in atoms if atom.tag == 1 and atom.symbol == 'Cd'}
    sites = {site for ligand in ligands for site in ligand['site_atom_indices']}
    assert eligible.issuperset(sites)
    assert len(eligible) == coverage['eligible_sites'] == 54
    assert len(sites) == len(ligands) == coverage['requested_count'] == coverage['placed_count'] == count
    assert coverage['requested_fraction'] == coverage['achieved_fraction'] == fraction
    assert len(core(built)) == 190 and len(built) == config['max_atoms']
    assert all(atoms[ligand['anchor_atom_index']].symbol == 'N' for ligand in ligands)


def test_site_fraction_counts_exposed_cd_after_vacancies(butylamine_coverage, tmp_path):
    config = dict(butylamine_coverage, vacancies=[dict(element='Cd', region='surface', count=2)])
    built = build_quantum_dot('vacancy-0', config, tmp_path)
    metadata = report(built)
    eligible = {atom.index for atom in core(built) if atom.tag == 1 and atom.symbol == 'Cd'}
    coverage = metadata['site_coverage']
    assert len(metadata['vacancies']) == 2
    assert coverage['eligible_sites'] == len(eligible) == 52
    assert coverage['placed_count'] == len(metadata['adsorbates']) == 26
    assert all(set(entry['site_atom_indices']) <= eligible for entry in metadata['adsorbates'])


def test_site_fraction_range_scales_across_dot_radii():
    pytest.importorskip('rdkit')
    bounds = [0.1, 0.22]
    config = dict(bulk_file='CdSe.extxyz', radius_A=[9., 12.5], min_radius_A=8., adsorbates=[METHYLAMINE],
                  adsorbate_sampling=dict(site_fraction=bounds))
    frames = [build_quantum_dot(f'coverage-{index}', config, BULKS) for index in range(8)]
    eligible_counts, targets = set(), set()
    for built in frames:
        metadata = report(built)
        eligible = sum(atom.tag == 1 and atom.symbol == 'Cd' for atom in core(built))
        coverage = metadata['site_coverage']
        target = coverage['requested_fraction']
        assert coverage['fraction_range'] == bounds
        assert coverage['eligible_sites'] == eligible
        assert bounds[0] <= target <= bounds[1]
        assert len(metadata['adsorbates']) == int(target * eligible + 0.5)
        targets.add(target)
        eligible_counts.add(eligible)
    assert len(eligible_counts) == 2 and len(targets) > 1
    replay = build_quantum_dot('coverage-0', config, BULKS)
    assert frames[0].get_metadata() == replay.get_metadata()
    np.testing.assert_array_equal(frames[0].get_atoms().positions, replay.get_atoms().positions)


@pytest.mark.parametrize(('options', 'message'), [
    (dict(adsorbates=[dict(METHYLAMINE, surface_elements=['Hg'])]), 'no eligible exposed atop sites'),
    (dict(max_atoms=621), 'requires 622 atoms.*exceeding max_atoms=621'),
    (dict(inter_adsorbate_gap_A=30, max_arrangement_attempts=1), '27 ligands on 54 eligible sites'),
], ids=['no-sites', 'atom-cap', 'packing'])
def test_dot_site_fraction_reports_unsatisfiable_coverage(butylamine_coverage, tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        build_quantum_dot('failed-coverage', butylamine_coverage | options, tmp_path)
