"""The surface builder: facets, slab cuts and symmetry, adsorbate placement from coordinates, SMILES or bond files,
material pools, and its run through ALF's builder contract and the coordinator's builder test mode."""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.build import bcc100, bulk, fcc100, fcc110, fcc111, fcc211, molecule, surface
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read, write
from ase.neighborlist import neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from alframework.builders.external_geometry_builder import build_external_geometries
from alframework.builders.surface_builder import _placement_sites, build_surface, surface_builder_task
from alframework.testing import check_builder_task
from alframework.tools.capabilities import validate_task_config
from alframework.tools.data_shards import store_current_data
from alframework.tools.geometry import bulk_operations, slab_has_equivalent_faces
from tests.helpers.clearance import assert_vdw_clearance
from tests.helpers.driver import coordinator_builders, run_alf_driver
from tests.helpers.labels import PROPERTIES


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'surface_adsorption'


@pytest.fixture
def copper(tmp_path):
    write(tmp_path / 'copper.extxyz', bulk('Cu', 'fcc', cubic=True))
    return dict(bulk_file='copper.extxyz', miller_indices=[[1, 1, 1]])


def _co_placement(**settings):
    return dict(file=str(EXAMPLE / 'co.xyz'), anchor_indices=[0], **settings)


def _miller_index_of(candidate):
    return tuple(candidate.get_metadata()['surface_builder']['miller_index'])


def _check_cell(atoms, vacuum):
    np.testing.assert_allclose(atoms.cell[2, :2], 0, atol=1e-10)
    normal = np.cross(atoms.cell[0], atoms.cell[1])
    np.testing.assert_allclose(normal / np.linalg.norm(normal), [0, 0, 1], atol=1e-10)
    assert atoms.cell[2, 2] > 0 and atoms.pbc.all()
    z = atoms.positions[:, 2]
    np.testing.assert_allclose((z.min(), atoms.cell[2, 2] - z.max()), [vacuum / 2] * 2)


@pytest.mark.parametrize('kind', ['random', 'ontop', 'bridge', 'hollow'])
def test_co_placement_preserves_geometry_and_uses_the_periodic_surface(copper, tmp_path, kind):
    mode = 'random' if kind == 'random' else 'binding_sites'
    config = dict(copper, adsorbates=[_co_placement(mode=mode, site_types=[kind])], vacuum_A=18, face='bottom')
    molecule = build_surface('seed', config, tmp_path)
    atoms = molecule.get_atoms()
    metadata = molecule.get_metadata()['surface_builder']
    site = np.array(metadata['site'])
    anchor = metadata['anchor_atom_index']
    assert metadata['site_type'] == kind
    assert metadata['anchor_index'] == 0 and atoms[anchor].symbol == 'C'
    np.testing.assert_allclose(atoms.positions[anchor, :2], site[:2])
    assert atoms.positions[anchor, 2] > site[2]
    assert atoms.get_distance(anchor, anchor + 1) == pytest.approx(1.13)
    _check_cell(atoms, 18)
    assert not atoms.constraints
    assert set(atoms.get_tags()) == {0, 1, 2}
    distances = atoms.get_all_distances(mic=True)[-2:, :-2]
    radii = covalent_radii[atoms.numbers]
    assert np.all(distances + 1e-8 >= radii[-2:, None] + radii[:-2] + 0.1)
    if kind == 'ontop':
        vectors = atoms.positions[:-2] - site
        assert np.min(find_mic(vectors, atoms.cell, pbc=(True, True, False))[1]) < 1e-6


@pytest.mark.parametrize('decorate', [False, True], ids=['clean', 'decorated'])
def test_fixed_cell_height_preserves_minimum_vacuum(copper, tmp_path, decorate):
    config = dict(copper, vacuum_A=20, cell_height_A=40, adsorbates=[_co_placement()] if decorate else [])
    atoms = build_surface('seed', config, tmp_path).get_atoms()
    assert atoms.cell[2, 2] == pytest.approx(40)
    vacuum = 40 - np.ptp(atoms.positions[:, 2])
    assert vacuum >= 20
    _check_cell(atoms, vacuum)


def test_fixed_cell_height_refuses_less_than_the_minimum_vacuum(copper, tmp_path):
    config = dict(copper, vacuum_A=20, cell_height_A=25, adsorbates=[_co_placement()])
    with pytest.raises(ValueError, match='increase it to preserve vacuum_A=20'):
        build_surface('seed', config, tmp_path)


def test_alf_builder_contract_and_periodic_hdf5_round_trip(copper, tmp_path):
    clean, = check_builder_task(surface_builder_task, builder_config=copper, master_directory=tmp_path, count=1)
    assert clean.get_atoms().get_chemical_symbols() == ['Cu'] * len(clean)
    assert np.ptp(clean.get_atoms().positions[:, 2]) >= 10 - 1e-8
    assert np.all(clean.get_atoms().cell.lengths()[:2] >= 8)
    config = dict(copper, adsorbates=[_co_placement()], seed=12)
    candidates = check_builder_task(surface_builder_task, builder_config=config, master_directory=tmp_path)
    sample = candidates[0]
    replay = build_surface(sample.get_moleculeid(), config, tmp_path)
    np.testing.assert_array_equal(sample.get_atoms().positions, replay.get_atoms().positions)
    assert sample.get_metadata() == replay.get_metadata()
    assert not np.allclose(sample.get_atoms().positions[-2:], candidates[1].get_atoms().positions[-2:])

    for item in candidates:
        item.store_results(dict(energy=-1.0, forces=np.zeros((len(item), 3))))
        item.set_converged_flag(True)
    shard = tmp_path / 'slab.h5'
    store_current_data(str(shard), candidates, PROPERTIES)
    with h5py.File(shard) as handle:
        group, = handle.values()
        assert group['coordinates'].shape == (2, len(sample), 3)
        assert group['cell'].shape == (2, 3, 3)
    restored, = build_external_geometries(['mol-0'], dict(sources=[str(shard)], selection_mode='sequential'))
    assert restored.get_atoms().pbc.all()
    np.testing.assert_allclose(restored.get_atoms().cell, sample.get_atoms().cell)


def _organic_components(slab, cutoffs):
    slab = slab.copy()
    slab.pbc = (True, True, False)
    left, right = neighbor_list('ij', slab, cutoffs)
    graph = csr_matrix((np.ones(len(left)), (left, right)), shape=(len(slab), len(slab)))
    _, components = connected_components(graph, directed=False)
    symbols = np.asarray(slab.get_chemical_symbols())
    return [Counter(symbols[components == component])
            for component in np.unique(components[np.isin(symbols, ['C', 'N', 'H'])])]


def test_mapi_cleavage_keeps_wrapped_methylammonium_intact():
    config = json.loads((EXAMPLE / 'builder_config.json').read_text())
    config.update(bulk_file='mapi_100K.extxyz', face='both', min_slab_thickness_A=15,
                  min_in_plane_A=10, vacuum_A=18, surface_depth_A=4)
    for key in ('target_a_A', 'target_b_A', 'max_atoms'):
        config.pop(key)
    cutoffs = {(x, y): r for x, y, r in config['protected_bonds']}
    crystal = read(EXAMPLE / config['bulk_file'])
    offsets = neighbor_list('S', crystal, cutoffs)
    assert np.any(offsets[:, 0] != 0)

    cuts = set()
    faces = set()
    ion = {'C': 1, 'N': 1, 'H': 6}
    for index in range(16):
        molecule = build_surface(f'mapi-{index}', config, EXAMPLE)
        metadata = molecule.get_metadata()['surface_builder']
        cuts.add(metadata['termination_shift'])
        faces.add(metadata['face'])
        components = _organic_components(molecule.get_atoms()[:-2], cutoffs)
        assert components and all(component == ion for component in components)
    assert len(cuts) > 1
    assert faces == {'top', 'bottom'}

    # Removing protection permits a real (100) termination with a split ion.
    bare = dict(config, adsorbates=[], protected_bonds=[])
    unprotected = (build_surface(f'mapi-{index}', bare, EXAMPLE) for index in range(16))
    assert any(any(component != ion for component in _organic_components(m.get_atoms(), cutoffs))
               for m in unprotected)


def test_mp_mapi_builds_co_on_the_smaller_unit_cell():
    config = json.loads((EXAMPLE / 'builder_config.json').read_text())
    cutoffs = {(x, y): r for x, y, r in config['protected_bonds']}
    for index in range(16):
        sample = build_surface(f'preview-{index}', config, EXAMPLE)
        substrate = sample.atoms[sample.atoms.get_tags() != 2]
        assert len(sample) == 98 and sample.atoms[-2:].get_chemical_symbols() == ['C', 'O']
        assert 10 <= np.ptp(substrate.positions[:, 2]) <= 13
        np.testing.assert_allclose(sample.atoms.cell.lengths()[:2], [12.87672, 12.98422], atol=0.001)
        assert _organic_components(substrate, cutoffs) == [{'C': 1, 'N': 1, 'H': 6}] * 8
        _check_cell(sample.atoms, 20)


def test_mapi_binds_co_atop_lead_only_where_no_iodide_covers_it():
    """The lead iodide termination leaves Pb open. On the other one, an iodide sits straight above each Pb."""
    config = json.loads((EXAMPLE / 'builder_config.json').read_text())
    config['adsorbates'][0].update(mode='binding_sites', site_types=['ontop'])
    built, covered = 0, 0
    for index in range(16):
        try:
            sample = build_surface(f'preview-{index}', config, EXAMPLE)
        except ValueError as error:
            assert 'Higher atoms cover every exposed atom of' in str(error)
            covered += 1
            continue
        built += 1
        offsets = sample.atoms.positions[:-2] - sample.get_metadata()['surface_builder']['site']
        sideways = find_mic(offsets * [1, 1, 0], sample.atoms.cell, pbc=(True, True, False))[1]
        above = sample.atoms[:-2][(sideways < 1) & (offsets[:, 2] > -0.1)]
        assert above.get_chemical_symbols() == ['Pb']
    assert built and covered


def test_mp_pool_builds_all_four_saved_materials():
    config = json.loads((EXAMPLE / 'builder_mp_materials.json').read_text())
    expected = {
        'mp-977013': ({'C': 1, 'H': 6, 'N': 1, 'Pb': 1, 'I': 3}, 8),
        'mp-977014': ({'C': 1, 'H': 5, 'N': 2, 'Pb': 1, 'I': 3}, 8),
        'mp-600089': ({'Cs': 1, 'Pb': 1, 'Br': 3}, 12),
        'mp-1069538': ({'Cs': 1, 'Pb': 1, 'I': 3}, 12),
    }
    for material in config['materials']:
        source = read(EXAMPLE / material['bulk_file'])
        formula, _ = expected[material['id']]
        assert source.info['materials_project_id'] == material['id']
        assert Counter(source.symbols) == formula and source.pbc.all()
    observed = set()
    for index in range(24):
        sample = build_surface(f'pool-{index}', config, EXAMPLE)
        name = sample.metadata['surface_builder']['material_id']
        observed.add(name)
        formula, repeats = expected[name]
        assert Counter(sample.atoms.symbols) == {symbol: count * repeats for symbol, count in formula.items()}
        assert _miller_index_of(sample) == (1, 0, 0) and len(sample) <= 200
        _check_cell(sample.atoms, 20)
    assert observed == set(expected)


@pytest.mark.parametrize('decorate', [False, True])
def test_independent_cuts_make_a_thinner_stoichiometric_symmetric_mapi_slab(decorate):
    config = json.loads((EXAMPLE / 'builder_config.json').read_text())
    config.update(bulk_file='mapi_100K.extxyz', slab_symmetry='require', allow_independent_terminations=True)
    if not decorate:
        config.pop('adsorbates')
    cutoffs = {(x, y): r for x, y, r in config['protected_bonds']}
    for min_b, expected_b, formulas in [(8, 8.57689, 6), (9, 17.15378, 12)]:
        sample = build_surface('compact', dict(config, min_b_A=min_b), EXAMPLE)
        info = sample.metadata['surface_builder']
        substrate = sample.atoms[sample.atoms.get_tags() != 2]
        assert info['slab_symmetric'] and slab_has_equivalent_faces(substrate, 0.001)
        assert info['upper_termination_shift'] - info['termination_shift'] == pytest.approx(1.5)
        assert np.ptp(substrate.positions[:, 2]) == pytest.approx(12.209898)
        assert Counter(substrate.symbols) == {'C': formulas, 'H': 6 * formulas, 'N': formulas,
                                              'I': 3 * formulas, 'Pb': formulas}
        assert _organic_components(substrate, cutoffs) == [{'C': 1, 'N': 1, 'H': 6}] * formulas
        np.testing.assert_allclose(sample.atoms.cell.lengths()[:2], [12.6293, expected_b])
        assert len(sample) == 12 * formulas + (2 if decorate else 0)
        _check_cell(sample.atoms, 20)
    whole = build_surface('compact', dict(config, allow_independent_terminations=False), EXAMPLE)
    substrate = whole.atoms[whole.atoms.get_tags() != 2]
    assert np.ptp(substrate.positions[:, 2]) == pytest.approx(16.642768)
    assert 'upper_termination_shift' not in whole.metadata['surface_builder']


def test_rejects_a_facet_that_must_cross_a_protected_bond(tmp_path):
    # Every (100) cut through a simple cubic one-atom lattice breaks a protected C–C bond.
    write(tmp_path / 'network.extxyz', Atoms('C', cell=[2, 2, 2], pbc=True))
    config = dict(bulk_file='network.extxyz', miller_indices=[[1, 0, 0]], protected_bonds=[['C', 'C', 2.1]])
    with pytest.raises(ValueError, match=r'no intact slab for Miller \(1, 0, 0\)'):
        build_surface('seed', config, tmp_path)


def test_automatic_and_explicit_facets_and_xyz_need_no_extras(copper, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'spglib', None)
    monkeypatch.setitem(sys.modules, 'rdkit', None)
    config = dict(copper, adsorbates=[_co_placement()])
    explicit = build_surface('seed', config, tmp_path)
    assert _miller_index_of(explicit) == (1, 1, 1)
    metadata = explicit.metadata['surface_builder']
    assert metadata['adsorbate_charge'] == dict(net=0, assumed=True, sources=[])
    assert metadata['bulk_charge'] == dict(net=0, assumed=True, sources=[])
    config.pop('miller_indices')
    automatic = build_surface('seed', dict(config, max_miller=1, slab_symmetry='require'), tmp_path)
    assert automatic.metadata['surface_builder']['slab_symmetric'] is True
    with pytest.raises(ValueError, match='exactly one'):
        build_surface('seed', dict(copper, max_miller=1), tmp_path)


def test_enumerates_crystal_specific_facet_families(copper, tmp_path):
    config = dict(bulk_file=copper['bulk_file'], max_miller=1)
    samples = [build_surface(f'facet-{i}', config, tmp_path) for i in range(300)]
    counts = Counter(map(_miller_index_of, samples))
    assert set(counts) == {(1, 0, 0), (1, 1, 0), (1, 1, 1)}
    assert all(75 <= count <= 125 for count in counts.values())
    replay = build_surface('facet-0', config, tmp_path)
    assert replay.metadata == samples[0].metadata
    np.testing.assert_array_equal(replay.atoms.positions, samples[0].atoms.positions)

    expanded = dict(config, max_miller=2)
    observed = {_miller_index_of(build_surface(f'facet-{i}', expanded, tmp_path)) for i in range(100)}
    assert observed == set(counts) | {(2, 1, 0), (2, 1, 1), (2, 2, 1)}

    # Different axis lengths prevent the symmetry from identifying these Miller directions.
    write(tmp_path / 'orthorhombic.extxyz', Atoms('Cu', cell=[3, 4, 5], pbc=True))
    orthorhombic = dict(config, bulk_file='orthorhombic.extxyz')
    observed = {_miller_index_of(build_surface(f'facet-{i}', orthorhombic, tmp_path)) for i in range(100)}
    assert observed == {(1, 0, 0), (0, 1, 0), (0, 0, 1),
                        (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)}


def test_bulk_symmetry_checks_the_motif_and_handles_skew_cell_bases():
    crystal = bulk('Cu', cubic=True)
    transform = np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]])
    original = bulk_operations(crystal, 0.001)
    crystal.set_cell(transform @ crystal.cell)
    skew = bulk_operations(crystal, 0.001)
    inverse = np.rint(np.linalg.inv(transform)).astype(int)
    expected = transform @ original @ inverse
    assert {tuple(op.flat) for op in skew} == {tuple(op.flat) for op in expected}

    # A cubic lattice alone does not imply cubic symmetry for the decorated crystal.
    motif = Atoms('CuNO', scaled_positions=[[0, 0, 0], [0.17, 0.23, 0.39], [0.41, 0.11, 0.28]],
                  cell=[5, 5, 5], pbc=True)
    np.testing.assert_array_equal(bulk_operations(motif, 0.001), [np.eye(3, dtype=int)])
    hexagonal = bulk('Mg', 'hcp', a=3.2, c=5.2)
    assert len(bulk_operations(hexagonal, 0.001)) == 24


def test_slab_symmetry_matches_face_swaps_and_filters_before_placement(tmp_path):
    face_swap = Atoms('CuNCuN', positions=[[0, 0, 0], [1, 1, 0.6], [2, 0, 3], [3, 1, 2.4]],
                      cell=[4, 4, 8], pbc=(True, True, False))
    assert slab_has_equivalent_faces(face_swap, 0.001)
    face_swap.positions[3, 2] += 0.01
    assert not slab_has_equivalent_faces(face_swap, 0.001)
    assert slab_has_equivalent_faces(face_swap, 0.02)

    asymmetric = Atoms('CuNCu', positions=[[0, 0, 0], [0.4, 0.2, 1], [0.2, 0.3, 3]],
                       cell=[4, 4, 6], pbc=True)
    write(tmp_path / 'asymmetric.extxyz', asymmetric)
    config = dict(bulk_file='asymmetric.extxyz', miller_indices=[[0, 0, 1]])
    candidate = build_surface('seed', dict(config, slab_symmetry='report'), tmp_path)
    assert candidate.metadata['surface_builder']['slab_symmetric'] is False
    with pytest.raises(ValueError, match='top and bottom faces are inequivalent'):
        build_surface('seed', dict(config, slab_symmetry='require'), tmp_path)


@pytest.mark.science
@pytest.mark.parametrize('crystal, miller', [('wurtzite', [0, 0, 1]), ('zincblende', [1, 1, 1])])
@pytest.mark.parametrize('independent', [False, True], ids=['one-cut', 'independent-cuts'])
def test_a_negative_miller_index_exposes_the_opposite_polar_face(tmp_path, crystal, miller, independent):
    """The bonds from Cd to the Se straight above or below it point along +hkl in the bulk, so they point up in a slab
    whose top is (hkl) and down in one whose top is (-h-k-l)."""
    cell = dict(a=4.30, c=7.01) if crystal == 'wurtzite' else dict(a=6.05, cubic=True)
    source = bulk('CdSe', crystal, **cell)
    write(tmp_path / 'CdSe.extxyz', source)
    opposite = [-index for index in miller]

    def cd_se_direction(atoms, normal):
        first, _, vectors = neighbor_list('ijD', atoms, 2.8)
        heights = (vectors @ normal / np.linalg.norm(normal))[atoms.numbers[first] == 48]
        [direction] = set(np.sign(heights[abs(heights) > 2.5]))
        return direction

    along = cd_se_direction(source, np.linalg.solve(source.cell.array, miller))
    config = dict(bulk_file='CdSe.extxyz', min_slab_thickness_A=6, allow_independent_terminations=independent)
    for facet, face, expected in ((miller, 'top', along), (opposite, 'top', -along), (miller, 'bottom', -along),
                                  (opposite, 'bottom', along)):
        built = build_surface('polar', dict(config, miller_indices=[facet], face=face), tmp_path)
        assert _miller_index_of(built) == tuple(facet)
        assert cd_se_direction(built.atoms, [0, 0, 1]) == expected
        assert np.linalg.det(built.atoms.cell) > 0
    both = {_miller_index_of(build_surface(f'pool-{index}', dict(config, miller_indices=[miller, opposite]), tmp_path))
            for index in range(12)}
    assert both == {tuple(miller), tuple(opposite)}


def test_the_sign_of_a_miller_index_does_not_matter_between_equivalent_faces(copper, tmp_path):
    plus, minus = (build_surface('sign', dict(copper, miller_indices=[index]), tmp_path)
                   for index in ([1, 1, 1], [-1, -1, -1]))
    assert plus.get_metadata() == minus.get_metadata()
    np.testing.assert_array_equal(plus.atoms.positions, minus.atoms.positions)


@pytest.mark.parametrize('independent, thickness', [(False, 15), (True, 8), (True, 11)])
def test_a_negated_facet_records_its_own_termination(tmp_path, independent, thickness):
    """Both cuts are recorded along the requested index: planes at 0, 0.25 and 0.6 of c lie at 0, 0.75 and 0.4 of -c."""
    write(tmp_path / 'layers.extxyz', Atoms('CuNO', scaled_positions=[[0, 0, 0], [0, 0, 0.25], [0, 0, 0.6]],
                                            cell=[4, 4, 9], pbc=True))
    config = dict(bulk_file='layers.extxyz', allow_independent_terminations=independent,
                  min_slab_thickness_A=thickness)
    planes = {(0, 0, 1): {'Cu': 0, 'N': 0.25, 'O': 0.6}, (0, 0, -1): {'Cu': 0, 'N': 0.75, 'O': 0.4}}
    faces = {}
    for index, heights in planes.items():
        for number in range(20):
            built = build_surface(f'cut-{number}', dict(config, miller_indices=[list(index)]), tmp_path)
            record = built.get_metadata()['surface_builder']
            order = np.argsort(built.atoms.positions[:, 2])
            bottom, top = built.atoms[int(order[0])].symbol, built.atoms[int(order[-1])].symbol
            lower = record['termination_shift']
            upper = record.get('upper_termination_shift')
            upper = lower if upper is None else upper
            assert 0 <= lower < 1
            assert bottom == min(heights, key=lambda name: (heights[name] - lower) % 1)
            assert top == min(heights, key=lambda name: (upper - heights[name]) % 1)
            faces.setdefault(index, set()).add((bottom, top))
    # The slabs are the same ones, turned over.
    assert faces[0, 0, -1] == {(top, bottom) for bottom, top in faces[0, 0, 1]}


def test_axis_bounds_and_atom_cap(copper, tmp_path):
    config = dict(copper, miller_indices=[[1, 0, 0]], min_in_plane_A=6,
                  min_a_A=9, max_a_A=11, max_b_A=8)
    slab = build_surface('seed', config, tmp_path).get_atoms()
    lattice_a = read(tmp_path / copper['bulk_file']).cell.lengths()[0]
    np.testing.assert_allclose(slab.cell.lengths()[:2], [3 * lattice_a, 2 * lattice_a])
    with pytest.raises(ValueError, match=r'no intact slab for Miller .*\|a\| cannot fit'):
        build_surface('seed', dict(config, max_a_A=10), tmp_path)
    with pytest.raises(ValueError, match=r'min_b_A must not exceed max_b_A'):
        build_surface('seed', dict(config, min_b_A=9), tmp_path)

    write(tmp_path / 'water.xyz', molecule('H2O'))
    adsorbates = [_co_placement(), dict(file='water.xyz', anchor_indices=[0])]
    at_limit = dict(config, adsorbates=adsorbates, max_atoms=len(slab) + 3)
    observed = {len(build_surface(f'cap-{i}', at_limit, tmp_path)) for i in range(15)}
    assert observed == {len(slab) + 2, len(slab) + 3}
    with pytest.raises(ValueError, match=r'3 reserved for the adsorbate .*max_atoms='):
        build_surface('seed', dict(at_limit, max_atoms=len(slab) + 2), tmp_path)


def test_lateral_targets_choose_the_closest_feasible_integer_repeats(tmp_path):
    write(tmp_path / 'bulk.extxyz', Atoms('Cu', cell=[4, 5, 3], pbc=True))
    config = dict(bulk_file='bulk.extxyz', miller_indices=[[0, 0, 1]], min_slab_thickness_A=2,
                  min_a_A=4, min_b_A=5, target_a_A=8, target_b_A=10, adsorbates=[_co_placement()])
    assert len(build_surface('seed', config, tmp_path)) == 10
    capped = build_surface('seed', dict(config, max_atoms=6), tmp_path)
    assert len(capped) == 6
    np.testing.assert_allclose(capped.atoms.cell.lengths()[:2], [4, 10])
    tied = build_surface('seed', dict(config, target_a_A=6), tmp_path)
    np.testing.assert_allclose(tied.atoms.cell.lengths()[:2], [4, 10])
    bounded = build_surface('seed', dict(config, max_b_A=8), tmp_path)
    np.testing.assert_allclose(bounded.atoms.cell.lengths()[:2], [8, 5])


def test_automatic_sweep_tries_an_equivalent_orientation_and_reports_rejections(copper, tmp_path):
    # (110) has its long vector along a. An equivalent (011) orientation fits the requested bounds.
    config = dict(bulk_file=copper['bulk_file'], max_miller=1, min_a_A=3.4, max_a_A=4,
                  min_b_A=4.9, max_b_A=5.4)
    with pytest.warns(UserWarning, match=r'skipped facet families: \(1, 0, 0\).*\(1, 1, 1\)'):
        assert _miller_index_of(build_surface('seed', config, tmp_path)) == (0, 1, 1)
    with pytest.raises(ValueError, match=r'no facet families survived max_miller.*max_atoms=1'):
        build_surface('seed', dict(config, max_atoms=1), tmp_path)


def test_mapi_sweep_preserves_ions_and_respects_the_atom_cap():
    config = json.loads((EXAMPLE / 'builder_sweep.json').read_text())
    cutoffs = {(x, y): r for x, y, r in config['protected_bonds']}
    with pytest.warns(UserWarning, match=r'skipped facet families: \(0, 1, 0\).*max_atoms=300'):
        structures = [build_surface(f'sweep-{i}', config, EXAMPLE) for i in range(30)]
    facets = set()
    for item in structures:
        facets.add(_miller_index_of(item))
        atoms = item.get_atoms()
        assert len(atoms) <= config['max_atoms']
        _check_cell(atoms, 18)
        components = _organic_components(atoms, cutoffs)
        assert components and all(component == {'C': 1, 'N': 1, 'H': 6} for component in components)
    assert len(facets) > 1 and (0, 1, 0) not in facets


def test_smiles_embeds_explicit_hydrogens_and_counts_them(copper, tmp_path):
    pytest.importorskip('rdkit')
    size = len(build_surface('seed', copper, tmp_path))
    config = dict(copper, adsorbates=[dict(smiles='O', anchor_indices=[0])], max_atoms=size + 3)
    structure = build_surface('seed', config, tmp_path)
    assert structure.atoms[-3:].get_chemical_symbols() == ['O', 'H', 'H']
    np.testing.assert_array_equal(build_surface('seed', config, tmp_path).atoms.positions, structure.atoms.positions)
    metadata = structure.metadata['surface_builder']
    assert metadata['adsorbate_smiles'] == 'O'
    assert metadata['adsorbate_charge'] == dict(net=0, assumed=False, sources=['rdkit:formal_charge'])
    with pytest.raises(ValueError, match='3 reserved for the adsorbate'):
        build_surface('seed', dict(config, max_atoms=size + 2), tmp_path)
    for bad, reason in [('[Na+].[Cl-]', 'disconnected fragments'), ('[NH4+]', 'nonzero net charge'),
                        ('not_a_smiles', 'could not parse')]:
        with pytest.raises(ValueError, match=reason):
            build_surface('seed', dict(copper, adsorbates=[dict(smiles=bad, anchor_indices=[0])]), tmp_path)
    with pytest.raises(ValueError, match='input atom indices'):
        build_surface('seed', dict(config, adsorbates=[dict(smiles='O', anchor_indices=[1])]), tmp_path)


def test_smiles_anchor_elements_sample_matching_atoms(copper, tmp_path):
    pytest.importorskip('rdkit')
    # At the default clearance the amine's hydrogens often meet the copper; the held anchor keeps N in the draw.
    config = dict(copper, adsorbates=[dict(smiles='NCCO', anchor_elements=['N', 'O'], mode='binding_sites',
                                           site_types=['ontop'])])
    observed = set()
    for i in range(12):
        structure = build_surface(f'anchor-{i}', config, tmp_path)
        placement = structure.metadata['surface_builder']
        symbol = structure.atoms[placement['anchor_atom_index']].symbol
        observed.add((placement['anchor_index'], symbol))
    assert observed == {(0, 'N'), (3, 'O')}


def test_one_adsorbate_keeps_its_anchor_when_drawn_again(copper, tmp_path, monkeypatch):
    from alframework.builders import surface_builder

    sample, draws = surface_builder.sample_adsorbate, []

    def too_tall_three_times(*args, **kwargs):
        adsorbate, metadata = sample(*args, **kwargs)
        draws[-1].append(metadata['anchor_index'])
        if len(draws[-1]) <= 3:
            adsorbate.positions[:, 2] += 30.0  # Taller than cell_height_A leaves room for, so it is drawn again.
        return adsorbate, metadata

    monkeypatch.setattr(surface_builder, 'sample_adsorbate', too_tall_three_times)
    both_ends = dict(_co_placement(), anchor_indices=[0, 1])  # C or O may bind.
    config = dict(copper, vacuum_A=20, cell_height_A=40, adsorbates=[both_ends])
    for index in range(8):
        draws.append([])
        build_surface(f'held-{index}', config, tmp_path)
        assert len(draws[-1]) >= 4 and len(set(draws[-1])) == 1
    assert {anchors[0] for anchors in draws} == {0, 1}


def _tilts(config, tmp_path, count=12):
    return [build_surface(f'tilt-{index}', config, tmp_path).get_metadata()['surface_builder']['tilt_deg']
            for index in range(count)]


def test_default_tilt_bins_spread_tilts_over_the_hemisphere_and_max_tilt_deg_keeps_them_upright(copper, tmp_path):
    default = _tilts(dict(copper, adsorbates=[_co_placement()]), tmp_path)
    assert max(default) > 15 and max(default) <= 90 and min(default) <= 15
    assert max(_tilts(dict(copper, adsorbates=[_co_placement(max_tilt_deg=15)]), tmp_path)) <= 15
    assert set(_tilts(dict(copper, adsorbates=[_co_placement(tilt_bins=[{'max_tilt_deg': 0}])]), tmp_path)) == {0}


def test_max_tilt_deg_is_one_tilt_bin(copper, tmp_path):
    for index in range(4):
        one = build_surface(f'bin-{index}', dict(copper, adsorbates=[_co_placement(max_tilt_deg=35)]), tmp_path)
        binned = build_surface(f'bin-{index}', dict(copper, adsorbates=[_co_placement(
            tilt_bins=[{'max_tilt_deg': 35, 'weight': 2}])]), tmp_path)
        assert np.array_equal(one.get_atoms().positions, binned.get_atoms().positions)


@pytest.mark.parametrize('settings,message', [
    (dict(tilt_bins=[]), r'tilt_bins must be a nonempty list'),
    (dict(tilt_bins=[{'max_tilt_deg': 95}]), r'tilt_bins\[0\]\.max_tilt_deg must not exceed 90 degrees, not 95'),
    (dict(tilt_bins=[{'max_tilt_deg': 15, 'weight': 0}]), r'tilt_bins\[0\]\.weight must be a finite positive'),
    (dict(tilt_bins=[{'max_tilt': 15}]), r'tilt_bins\[0\] must be an object with max_tilt_deg'),
    (dict(tilt_bins=[{'max_tilt_deg': 15}], max_tilt_deg=15), r'sets max_tilt_deg or tilt_bins, not both'),
], ids=['empty', 'too-wide', 'zero-weight', 'misspelled', 'both'])
def test_tilt_bins_refuse_bad_settings(copper, tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        build_surface('tilt', dict(copper, adsorbates=[_co_placement(**settings)]), tmp_path)


def test_smiles_anchor_elements_refuse_an_absent_element(copper, tmp_path):
    pytest.importorskip('rdkit')
    with pytest.raises(ValueError, match='no input atoms match anchor_elements'):
        build_surface('seed', dict(copper, adsorbates=[dict(smiles='NCCO', anchor_elements=['H'])]), tmp_path)


CO_ANCHORED_BY_ELEMENT = dict(file=str(EXAMPLE / 'co.xyz'), anchor_elements=['O', 'S'])


def test_coordinate_file_anchor_elements_select_the_matching_atom(copper, tmp_path):
    structure = build_surface('seed', dict(copper, adsorbates=[CO_ANCHORED_BY_ELEMENT]), tmp_path)
    placement = structure.metadata['surface_builder']
    assert placement['anchor_index'] == 1
    assert structure.atoms[placement['anchor_atom_index']].symbol == 'O'


@pytest.mark.parametrize(('change', 'message'), [
    ({'anchor_indices': [0]}, 'specify only one'),
    ({'anchor_elements': 'O'}, 'nonempty list of chemical element symbols'),
    ({'anchor_elements': ['Ox']}, 'nonempty list of chemical element symbols'),
    ({'anchor_elements': ['S']}, 'no input atoms match anchor_elements'),
], ids=['with-indices', 'not-a-list', 'not-an-element', 'absent-element'])
def test_coordinate_file_anchor_elements_refuse_invalid_choices(copper, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        build_surface('seed', dict(copper, adsorbates=[dict(CO_ANCHORED_BY_ELEMENT, **change)]), tmp_path)


def test_bond_file_preserves_geometry_and_validates_formal_charge(copper, tmp_path):
    chem = pytest.importorskip('rdkit.Chem')
    from rdkit.Chem import AllChem

    water = chem.AddHs(chem.MolFromSmiles('O'))
    AllChem.EmbedMolecule(water, randomSeed=4)
    path = tmp_path / 'water.sdf'
    with chem.SDWriter(str(path)) as writer:
        writer.write(water)
    config = dict(copper, adsorbates=[dict(file=path.name, anchor_indices=[0])])
    structure = build_surface('seed', config, tmp_path)
    positions = water.GetConformer().GetPositions()
    expected = Atoms('OH2', positions=positions)
    np.testing.assert_allclose(structure.atoms[-3:].get_all_distances(), expected.get_all_distances(), atol=2e-4)
    assert structure.metadata['surface_builder']['adsorbate_charge']['sources'] == ['rdkit:formal_charge']
    # Labeling a neutral bond graph with a nonzero input charge is a conflicting assertion.
    config['adsorbates'][0]['charge'] = 1
    with pytest.raises(ValueError, match='water.sdf: conflicting charge declarations'):
        build_surface('seed', config, tmp_path)


def test_smiles_cleanup_is_reproducible_and_preserves_the_anchor(copper, tmp_path):
    pytest.importorskip('rdkit')
    from alframework.builders.ligand_placement import load_adsorbate

    entry = dict(smiles='CCO', anchor_indices=[2])
    embedded = load_adsorbate(entry, tmp_path, 0)
    entry['relax_smiles'] = True
    relaxed = load_adsorbate(entry, tmp_path, 0)
    assert relaxed.anchor_count == embedded.anchor_count == 3
    np.testing.assert_array_equal(relaxed.atoms.numbers, embedded.atoms.numbers)
    assert not np.allclose(relaxed.atoms.get_all_distances(), embedded.atoms.get_all_distances())
    config = dict(copper, adsorbates=[entry])
    candidate = build_surface('seed', config, tmp_path)
    metadata = candidate.get_metadata()['surface_builder']
    assert metadata['adsorbate_force_field'] == 'MMFF94'
    assert metadata['anchor_index'] == 2 and candidate.atoms[metadata['anchor_atom_index']].symbol == 'O'
    np.testing.assert_array_equal(candidate.atoms.positions, build_surface('seed', config, tmp_path).atoms.positions)


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_fixed_layers_match_the_oriented_substrate_without_selecting_adsorbates(copper, tmp_path, face):
    from ase.geometry import get_layers

    config = dict(copper, fixed_bottom_layers=2, face=face, adsorbates=[_co_placement()])
    molecule = build_surface('seed', config, tmp_path)
    atoms = molecule.get_atoms()
    substrate = atoms.get_tags() != 2
    layers, _ = get_layers(atoms[substrate], (0, 0, 1))
    expected = np.flatnonzero(substrate)[layers < 2]
    np.testing.assert_array_equal(molecule.get_metadata()['fixed_substrate_indices'], expected)
    np.testing.assert_array_equal(atoms.constraints[0].get_indices(), expected)


def test_fixed_layers_refuse_to_freeze_every_layer(copper, tmp_path):
    with pytest.raises(ValueError, match='must leave a mobile substrate layer'):
        build_surface('seed', dict(copper, fixed_bottom_layers=1000), tmp_path)


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_fixed_depth_matches_the_oriented_substrate_without_selecting_adsorbates(copper, tmp_path, face):
    config = dict(copper, fixed_bottom_depth_A=5., face=face, adsorbates=[_co_placement()])
    molecule = build_surface('seed', config, tmp_path)
    atoms = molecule.get_atoms()
    substrate = np.flatnonzero(atoms.get_tags() != 2)
    heights = atoms.positions[substrate, 2]
    expected = substrate[heights - heights.min() <= 5.]
    np.testing.assert_array_equal(molecule.get_metadata()['fixed_substrate_indices'], expected)
    np.testing.assert_array_equal(atoms.constraints[0].get_indices(), expected)


def test_fixed_depth_refuses_to_freeze_an_exposed_atom(copper, tmp_path):
    # Two exposed planes, so the depth reaches the lower one and leaves the top plane mobile.
    config = dict(copper, surface_depth_A=3.)
    atoms = build_surface('seed', config, tmp_path).get_atoms()
    heights = atoms.positions[:, 2]
    reaches_the_face = heights[atoms.get_tags() == 1].min() - heights.min()
    with pytest.raises(ValueError, match='must leave the exposed atoms within surface_depth_A=3 mobile'):
        build_surface('seed', dict(config, fixed_bottom_depth_A=reaches_the_face), tmp_path)


def test_fixed_depth_may_reach_just_below_the_exposed_atoms(copper, tmp_path):
    atoms = build_surface('seed', copper, tmp_path).get_atoms()
    heights = atoms.positions[:, 2]
    below_the_face = heights[atoms.get_tags() == 0].max() - heights.min()
    fixed = build_surface('seed', dict(copper, fixed_bottom_depth_A=below_the_face), tmp_path).get_atoms()
    assert set(fixed.constraints[0].get_indices()) == set(np.flatnonzero(atoms.get_tags() == 0))


@pytest.mark.parametrize(('positions', 'reason'), [
    ([[0, 0, 0], [0, 0, 4]], 'disconnected fragments'),
    ([[0, 0, 0], [0, 0, 0.01]], 'overlapping atoms'),
])
def test_rejects_invalid_coordinate_adsorbates_even_when_other_entries_are_valid(copper, tmp_path, positions, reason):
    write(tmp_path / 'bad.xyz', Atoms('OH', positions=positions))
    config = dict(copper, adsorbates=[_co_placement(), dict(file='bad.xyz', anchor_indices=[0])])
    with pytest.raises(ValueError, match=f'bad.xyz:.*{reason}'):
        build_surface('seed', config, tmp_path)


def test_rejects_charged_bulk_and_adsorbate_files(copper, tmp_path):
    ion = Atoms('OH', positions=[[0, 0, 0], [0, 0, 1]], info={'charge': -1})
    write(tmp_path / 'ion.extxyz', ion)
    config = dict(copper, adsorbates=[dict(file='ion.extxyz', anchor_indices=[0])])
    with pytest.raises(ValueError, match='ion.extxyz: nonzero net charge'):
        build_surface('seed', config, tmp_path)
    config['adsorbates'][0]['charge'] = 0
    with pytest.raises(ValueError, match='ion.extxyz: conflicting charge declarations'):
        build_surface('seed', config, tmp_path)
    with pytest.raises(ValueError, match='nonzero net charge'):
        build_surface('seed', dict(copper, bulk_charge=1), tmp_path)

    crystal = read(tmp_path / copper['bulk_file'])
    crystal.set_initial_charges([0, 0.3, 0, 0])
    write(tmp_path / 'charged_bulk.extxyz', crystal)
    with pytest.raises(ValueError, match='charged_bulk.extxyz: nonzero net charge.*file:initial_charges'):
        build_surface('seed', dict(copper, bulk_file='charged_bulk.extxyz'), tmp_path)


def test_material_pool_samples_by_weight_and_applies_per_material_overrides():
    config = json.loads((EXAMPLE / 'builder_materials.json').read_text())
    candidates = [build_surface(f'pool-{i}', config, EXAMPLE) for i in range(60)]
    counts = Counter(item.metadata['surface_builder']['material_id'] for item in candidates)
    assert set(counts) == {'copper', 'mapi'}
    assert counts['copper'] > counts['mapi']
    first = build_surface('pool-0', config, EXAMPLE)
    assert first.metadata == candidates[0].metadata
    np.testing.assert_array_equal(first.atoms.positions, candidates[0].atoms.positions)
    for item in candidates:
        metadata = item.metadata['surface_builder']
        if metadata['material_id'] == 'copper':
            assert item.atoms[-2:].get_chemical_symbols() == ['C', 'O']
            assert metadata['slab_symmetric'] is True
        else:
            assert _miller_index_of(item) == (1, 0, 0)
            assert not (item.atoms.get_tags() == 2).any()
    config['materials'][1]['bulk_charge'] = 1
    with pytest.raises(ValueError, match="Material 'mapi': .*nonzero net charge"):
        build_surface('pool-0', config, EXAMPLE)


@pytest.mark.integration
@pytest.mark.parametrize('automatic', [False, True])
def test_coordinator_test_builder_mode_uses_surface_app(copper, tmp_path, monkeypatch, capsys, automatic):
    config = dict(copper, adsorbates=[_co_placement()])
    if automatic:
        material = dict(config, id='copper')
        material.pop('miller_indices')
        config = dict(materials=[dict(material, max_miller=1, max_atoms=250, slab_symmetry='require')],
                      min_a_A=8, max_a_A=13, min_b_A=7, max_b_A=13)
    with pytest.raises(SystemExit) as stopped:
        run_alf_driver(tmp_path, monkeypatch, **coordinator_builders(None) | {'builder': surface_builder_task},
                       builder_config=config,
                       arguments=['--test_builder'], parallel_samplers=1, target_queued_QM=1)
    assert stopped.value.code in (0, None)
    assert 'mol-boot-0000000000  C' in capsys.readouterr().out


@pytest.fixture
def prepared_copper(tmp_path):
    """A prepared six-layer Cu(111) slab with c along +z, as a slab_file names it."""
    from ase.build import fcc111

    write(tmp_path / 'cu111.extxyz', fcc111('Cu', size=(3, 3, 6), vacuum=0, periodic=True))
    return dict(slab_file='cu111.extxyz', miller_indices=[[1, 1, 1]], min_slab_thickness_A=5)


def test_slab_file_keeps_the_prepared_lateral_cell(prepared_copper, tmp_path):
    original = read(tmp_path / 'cu111.extxyz')
    molecule = build_surface('seed', dict(prepared_copper, adsorbates=[_co_placement()], vacuum_A=16), tmp_path)
    atoms, metadata = molecule.get_atoms(), molecule.get_metadata()['surface_builder']
    np.testing.assert_allclose(atoms.cell[:2], original.cell[:2])
    assert len(atoms) == len(original) + 2
    assert metadata['slab_file'] == str(tmp_path / 'cu111.extxyz') and 'bulk_file' not in metadata
    assert metadata['termination_shift'] is None
    _check_cell(atoms, 16)


def test_slab_file_ignores_constraints_stored_with_the_slab(prepared_copper, tmp_path):
    from ase.constraints import FixAtoms

    path = tmp_path / prepared_copper['slab_file']
    relaxed = read(path)
    middle = np.flatnonzero(np.abs(relaxed.positions[:, 2] - relaxed.positions[:, 2].mean()) < 2.5)
    relaxed.set_constraint(FixAtoms(indices=middle))
    write(path, relaxed)
    assert read(path).constraints
    free = build_surface('seed', dict(prepared_copper, adsorbates=[_co_placement()]), tmp_path)
    assert not free.get_atoms().constraints and 'fixed_substrate_indices' not in free.get_metadata()
    frozen = build_surface('seed', dict(prepared_copper, adsorbates=[_co_placement()], fixed_bottom_layers=2),
                           tmp_path)
    [constraint] = frozen.get_atoms().constraints
    heights = frozen.get_atoms().positions[:, 2]
    assert sorted(constraint.index.tolist()) == frozen.get_metadata()['fixed_substrate_indices']
    assert np.all(heights[constraint.index] < np.sort(np.unique(np.round(heights[:len(relaxed)], 3)))[2])


def build_wrapped_and_contiguous(prepared_copper, tmp_path, face, freeze):
    """The same decorated slab built from a contiguous file and from one wrapped across c."""
    path = tmp_path / prepared_copper['slab_file']
    slab = read(path)
    slab.center(vacuum=8., axis=2)
    write(path, slab)
    wrapped = slab.copy()
    z = slab.positions[:, 2]
    wrapped.positions[:, 2] = (z - (z.max() + z.min()) / 2) % slab.cell[2, 2]
    write(tmp_path / 'wrapped.extxyz', wrapped)
    options = dict(prepared_copper, face=face, adsorbates=[_co_placement()], vacuum_A=16., cell_height_A=36., **freeze)
    return (build_surface('seed', dict(options, slab_file='wrapped.extxyz'), tmp_path),
            build_surface('seed', options, tmp_path))


WRAP_CASES = pytest.mark.parametrize(('face', 'freeze'), [
    (face, freeze) for face in ('top', 'bottom') for freeze in ({'fixed_bottom_depth_A': 5.}, {'fixed_bottom_layers': 2})
], ids=['top-depth', 'top-planes', 'bottom-depth', 'bottom-planes'])


@WRAP_CASES
def test_wrapped_prepared_slab_builds_the_contiguous_geometry(prepared_copper, tmp_path, face, freeze):
    wrapped, contiguous = build_wrapped_and_contiguous(prepared_copper, tmp_path, face, freeze)
    atoms, expected = wrapped.get_atoms(), contiguous.get_atoms()
    np.testing.assert_allclose(atoms.positions, expected.positions, atol=1e-8)
    np.testing.assert_allclose(atoms.cell, expected.cell)
    np.testing.assert_array_equal(atoms.get_tags(), expected.get_tags())


@WRAP_CASES
def test_wrapped_prepared_slab_freezes_the_contiguous_atoms(prepared_copper, tmp_path, face, freeze):
    wrapped, contiguous = build_wrapped_and_contiguous(prepared_copper, tmp_path, face, freeze)
    fixed = wrapped.get_metadata()['fixed_substrate_indices']
    assert fixed == contiguous.get_metadata()['fixed_substrate_indices']
    np.testing.assert_array_equal(wrapped.get_atoms().constraints[0].get_indices(), fixed)


def buckled_copper(prepared_copper, tmp_path):
    """The prepared slab with one bottom atom raised 0.15 Å, and the bottom atoms' indices."""
    path = tmp_path / prepared_copper['slab_file']
    slab = read(path)
    z = slab.positions[:, 2]
    bottom = np.flatnonzero(np.isclose(z, z.min()))
    z[bottom[0]] += .15
    write(path, slab)
    return dict(prepared_copper, id='copper', fixed_bottom_depth_A=.2), bottom


def test_fixed_depth_overrides_a_layer_count_for_a_buckled_slab(prepared_copper, tmp_path):
    material, bottom = buckled_copper(prepared_copper, tmp_path)
    molecule = build_surface('seed', dict(fixed_bottom_layers=1, materials=[material]), tmp_path)
    np.testing.assert_array_equal(molecule.get_metadata()['fixed_substrate_indices'], bottom)


def test_fixed_depth_refuses_a_layer_count_on_the_same_material(prepared_copper, tmp_path):
    material, _ = buckled_copper(prepared_copper, tmp_path)
    with pytest.raises(ValueError, match='Set only one of fixed_bottom_layers and fixed_bottom_depth_A'):
        build_surface('seed', dict(materials=[dict(material, fixed_bottom_layers=1)]), tmp_path)


def test_slab_file_refuses_a_bulk_file_too(prepared_copper, copper, tmp_path):
    with pytest.raises(ValueError, match='only one of slab_file and bulk_file'):
        build_surface('seed', dict(prepared_copper, bulk_file=copper['bulk_file']), tmp_path)


BULK_CUTTING = 'one explicit facet and no bulk-cutting options'
SLAB_FILE_REFUSALS = {
    'two_facets': ({'miller_indices': [[1, 1, 1], [1, 0, 0]]}, BULK_CUTTING),
    'symmetry': ({'slab_symmetry': 'report'}, BULK_CUTTING),
    'independent_cuts': ({'allow_independent_terminations': True}, BULK_CUTTING),
    'protected_bonds': ({'protected_bonds': [{'elements': ['Cu', 'Cu'], 'max_A': 3.0}]}, BULK_CUTTING),
    'target_a_A': ({'target_a_A': 10.}, 'remove target_a_A'),
    'min_in_plane_A': ({'min_in_plane_A': 8.}, 'remove min_in_plane_A'),
    'max_b_A': ({'max_b_A': 12.}, 'remove max_b_A'),
    'too_thin': ({'min_slab_thickness_A': 20}, 'thinner than 20'),
    # 54 substrate atoms and CO's two leave no room under 55.
    'max_atoms': ({'adsorbates': [_co_placement()], 'max_atoms': 55}, 'exceed max_atoms'),
}


@pytest.mark.parametrize('options, message', SLAB_FILE_REFUSALS.values(), ids=SLAB_FILE_REFUSALS.keys())
def test_slab_file_refuses_options_it_cannot_honor(prepared_copper, tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        build_surface('seed', dict(prepared_copper, **options), tmp_path)


def test_slab_file_refuses_a_cell_without_c_along_z(prepared_copper, tmp_path):
    slab = read(tmp_path / 'cu111.extxyz')
    slab.cell[2, 0] = 1.0
    write(tmp_path / 'cu111.extxyz', slab)
    with pytest.raises(ValueError, match='c along \\+z'):
        build_surface('seed', prepared_copper, tmp_path)


def test_adsorbate_offsets_stay_within_their_bounds(copper, tmp_path):
    config = dict(copper, adsorbates=[_co_placement(mode='binding_sites', site_types=['ontop'],
                                                    max_lateral_offset_A=0.6, max_additional_height_A=0.4)])
    for seed in range(8):
        molecule = build_surface(f'seed-{seed}', config, tmp_path)
        atoms, metadata = molecule.get_atoms(), molecule.get_metadata()['surface_builder']
        offset = np.array(metadata['lateral_offset_A'])
        assert np.linalg.norm(offset) <= 0.6 and 0 <= metadata['additional_height_A'] <= 0.4
        # The anchor sits over the site moved by the recorded offset.
        moved = atoms.positions[metadata['anchor_atom_index']] - (np.array(metadata['site']) + [*offset, 0])
        moved[2] = 0
        assert find_mic(moved, atoms.cell, pbc=(True, True, False))[1] < 1e-8


def test_adsorbates_without_offsets_record_none(copper, tmp_path):
    metadata = build_surface('seed', dict(copper, adsorbates=[_co_placement()]), tmp_path).get_metadata()
    assert not {'lateral_offset_A', 'additional_height_A'} & set(metadata['surface_builder'])


# --- Several adsorbates per cell -------------------------------------------------------------

MIXTURE_GAP_A = 0.4


@pytest.fixture
def fixed_mixture(prepared_copper, tmp_path):
    """Two CO and one NH3 on the 54-atom Cu(111) slab, with its config."""
    pytest.importorskip('rdkit')
    config = dict(prepared_copper, adsorbates=[_co_placement(count=2),
                                              dict(smiles='N', anchor_elements=['N'], count=1)],
                  max_atoms=62, fixed_bottom_layers=1, inter_adsorbate_gap_A=MIXTURE_GAP_A,
                  vacuum_A=20, cell_height_A=36)
    return build_surface('fixed-mixture', config, tmp_path), config


def placed(built):
    return built.get_metadata()['surface_builder']['adsorbates']


def test_fixed_composition_places_every_requested_molecule(fixed_mixture):
    built, _ = fixed_mixture
    assert Counter(len(entry['atom_indices']) for entry in placed(built)) == {2: 2, 4: 1}


def test_fixed_composition_appends_tagged_adsorbates_after_the_substrate(fixed_mixture):
    built, _ = fixed_mixture
    assert [i for entry in placed(built) for i in entry['atom_indices']] == list(range(54, 62))
    np.testing.assert_array_equal(built.get_atoms().get_tags() == 2, np.arange(len(built)) >= 54)


def test_fixed_composition_records_its_area_and_coverage(fixed_mixture):
    built, _ = fixed_mixture
    metadata = built.get_metadata()['surface_builder']
    assert metadata['surface_area_A2'] == pytest.approx(np.linalg.norm(np.cross(*built.get_atoms().cell[:2])))
    assert metadata['coverage_molecules_per_nm2'] == pytest.approx(300 / metadata['surface_area_A2'])


def test_each_adsorbate_sits_over_its_site_through_its_anchor(fixed_mixture):
    built, _ = fixed_mixture
    atoms = built.get_atoms()
    for entry in placed(built):
        anchor = entry['anchor_atom_index']
        assert entry['atom_indices'][entry['anchor_index']] == anchor
        np.testing.assert_allclose(atoms.positions[anchor, :2], entry['site'][:2])


def test_smiles_adsorbates_anchor_through_their_chosen_element(fixed_mixture):
    built, _ = fixed_mixture
    ammonia, = [entry for entry in placed(built) if 'adsorbate_smiles' in entry]
    assert built.get_atoms()[ammonia['anchor_atom_index']].symbol == 'N'


def test_file_adsorbates_keep_their_geometry(fixed_mixture):
    built, _ = fixed_mixture
    for entry in placed(built):
        if 'adsorbate_file' in entry:
            assert built.get_atoms().get_distance(*entry['atom_indices']) == pytest.approx(1.13)


def assert_adsorbates_keep_their_gap(atoms, adsorbates, gap):
    radii = covalent_radii[atoms.numbers]
    distances = atoms.get_all_distances(mic=True)
    for index, entry in enumerate(adsorbates):
        for other in adsorbates[:index]:
            first, second = entry['atom_indices'], other['atom_indices']
            assert np.all(distances[np.ix_(first, second)] + 1e-8 >= radii[first, None] + radii[second] + gap)


def test_fixed_composition_keeps_the_inter_adsorbate_gap(fixed_mixture):
    built, _ = fixed_mixture
    assert_adsorbates_keep_their_gap(built.get_atoms(), placed(built), MIXTURE_GAP_A)


def test_crowded_adsorbates_keep_the_gap_across_periodic_boundaries(prepared_copper, tmp_path):
    # Eight CO molecules on a 7.7 Å hexagonal cell: neighbours meet across the skewed lateral boundary.
    built = build_surface('crowded', dict(prepared_copper, adsorbates=[_co_placement(count=8)]), tmp_path)
    assert_adsorbates_keep_their_gap(built.get_atoms(), placed(built), 0.1)


def test_fixed_composition_keeps_the_fixed_cell_height(fixed_mixture):
    built, _ = fixed_mixture
    atoms = built.get_atoms()
    assert atoms.cell[2, 2] == pytest.approx(36)
    _check_cell(atoms, 36 - np.ptp(atoms.positions[:, 2]))


def test_fixed_composition_freezes_only_substrate_atoms(fixed_mixture):
    built, _ = fixed_mixture
    fixed = built.get_metadata()['fixed_substrate_indices']
    assert len(fixed) == 9 and max(fixed) < 54
    np.testing.assert_array_equal(built.get_atoms().constraints[0].get_indices(), fixed)


def test_fixed_composition_rebuilds_the_same_adslab_from_its_id(fixed_mixture, tmp_path):
    built, config = fixed_mixture
    replay = build_surface('fixed-mixture', config, tmp_path)
    np.testing.assert_array_equal(built.get_atoms().positions, replay.get_atoms().positions)
    assert built.get_metadata() == replay.get_metadata()


def test_adsorbate_metadata_survives_pickle_and_json(fixed_mixture):
    built, _ = fixed_mixture
    metadata = built.get_metadata()
    assert pickle.loads(pickle.dumps(built)).get_metadata() == metadata
    assert json.loads(json.dumps(metadata['surface_builder'])) == metadata['surface_builder']


@pytest.fixture(params=['same', 'any', None], ids=['same', 'any', 'default'])
def sampled_compositions(request, prepared_copper, tmp_path):
    """Twenty-four adslabs drawn with 0 to 3 molecules from a CO and O pool, with the sampling mode."""
    write(tmp_path / 'oxygen.xyz', Atoms('O'))
    pool = [_co_placement(), dict(file='oxygen.xyz', anchor_elements=['O'])]
    sampling = dict(min_count=0, max_count=3)
    if request.param is not None:
        sampling['mode'] = request.param
    config = dict(prepared_copper, adsorbates=pool, adsorbate_sampling=sampling, max_atoms=60)
    return [build_surface(f'coverage-{index}', config, tmp_path) for index in range(24)], request.param


def sources(built):
    return [entry['adsorbate_file'] for entry in placed(built)]


def test_adsorbate_sampling_draws_every_count_in_its_range(sampled_compositions):
    frames, _ = sampled_compositions
    assert {len(sources(built)) for built in frames} == {0, 1, 2, 3}


def test_adsorbate_sampling_repeats_one_entry(sampled_compositions):
    frames, _ = sampled_compositions
    assert any(len(sources(built)) > 1 and len(set(sources(built))) == 1 for built in frames)


def test_adsorbate_sampling_mixes_entries_except_in_same_mode(sampled_compositions):
    frames, mode = sampled_compositions
    assert any(len(set(sources(built))) > 1 for built in frames) == (mode != 'same')


def test_adsorbate_sampling_records_each_draws_coverage(sampled_compositions):
    frames, _ = sampled_compositions
    for built in frames:
        metadata = built.get_metadata()['surface_builder']
        assert metadata['coverage_molecules_per_nm2'] == pytest.approx(
            100 * len(sources(built)) / metadata['surface_area_A2'])


def test_adsorbate_sampling_with_zero_molecules_builds_the_pristine_slab(sampled_compositions):
    frames, _ = sampled_compositions
    assert all(len(built) == 54 for built in frames if not sources(built))


def atom_cap_case(copper, prepared_copper, tmp_path, prepared, sampled):
    """A two-entry pool on either substrate, with the atoms it should reserve and a cap one atom short."""
    substrate = prepared_copper if prepared else copper
    base_count = len(build_surface('clean', substrate, tmp_path))
    pool = [_co_placement(), dict(smiles='N', anchor_elements=['N'])]
    if sampled:
        options, reservation = dict(adsorbate_sampling={'min_count': 0, 'max_count': 2}), 8
    else:
        pool = [dict(entry, count=1) for entry in pool]
        options, reservation = {}, 6
    return dict(substrate, adsorbates=pool, max_atoms=base_count + reservation - 1, **options), reservation


ATOM_CAP_CASES = pytest.mark.parametrize(('prepared', 'sampled'), [
    (False, False), (False, True), (True, False), (True, True)],
    ids=['bulk-fixed', 'bulk-sampled', 'prepared-fixed', 'prepared-sampled'])


@ATOM_CAP_CASES
def test_adsorbate_atom_cap_refuses_too_little_room_for_the_full_composition(
        copper, prepared_copper, tmp_path, prepared, sampled):
    pytest.importorskip('rdkit')
    config, reservation = atom_cap_case(copper, prepared_copper, tmp_path, prepared, sampled)
    with pytest.raises(ValueError, match=rf'{reservation} reserved.*exceed max_atoms'):
        build_surface('budget', config, tmp_path)


@ATOM_CAP_CASES
def test_adsorbate_atom_cap_accepts_exactly_enough_room(copper, prepared_copper, tmp_path, prepared, sampled):
    pytest.importorskip('rdkit')
    config, _ = atom_cap_case(copper, prepared_copper, tmp_path, prepared, sampled)
    config['max_atoms'] += 1
    assert len(build_surface('budget', config, tmp_path)) <= config['max_atoms']


@pytest.mark.parametrize(('changes', 'message'), [
    ({'adsorbates': [_co_placement(count=0)]}, 'count must be a positive integer'),
    ({'adsorbates': [_co_placement(count=True)]}, 'count must be a positive integer'),
    ({'adsorbates': [_co_placement(count=1), _co_placement()]}, 'Set count on every adsorbate entry'),
    ({'adsorbates': [_co_placement(count=1)], 'adsorbate_sampling': {'max_count': 2}}, 'cannot be combined'),
    ({'adsorbates': [], 'adsorbate_sampling': {'max_count': 2}}, 'needs a nonempty adsorbates list'),
    ({'adsorbate_sampling': {'max_count': 0}}, 'max_count must be a positive integer'),
    ({'adsorbate_sampling': {'min_count': 3, 'max_count': 2}}, 'min_count must be an integer'),
    ({'adsorbate_sampling': {'max_count': 2, 'mode': 'mixed'}}, 'mode must be same or any'),
    ({'inter_adsorbate_gap_A': -0.1}, 'inter_adsorbate_gap_A must be a finite nonnegative number'),
    ({'max_placement_attempts': False}, 'max_placement_attempts must be a positive integer'),
    ({'max_arrangement_attempts': 0}, 'max_arrangement_attempts must be a positive integer'),
])
def test_adsorbate_composition_options_are_validated(copper, tmp_path, changes, message):
    config = dict(copper, adsorbates=[_co_placement()]) | changes
    with pytest.raises(ValueError, match=message):
        build_surface('invalid', config, tmp_path)


@pytest.mark.parametrize(('material', 'expected'), [
    (dict(adsorbate_sampling={'max_count': 1}), 1),
    (dict(adsorbate_sampling=None, adsorbates=[_co_placement(count=2)]), 2),
    (dict(adsorbate_sampling=None, adsorbates=[]), None),
], ids=['override', 'fixed-count', 'pristine'])
def test_material_can_override_or_disable_shared_adsorbate_sampling(prepared_copper, tmp_path, material, expected):
    common = dict(adsorbates=[_co_placement()], adsorbate_sampling=dict(min_count=3, max_count=3))
    config = dict(common, materials=[dict(prepared_copper, id='copper', **material)])
    metadata = build_surface('material', config, tmp_path).get_metadata()['surface_builder']
    assert (len(metadata['adsorbates']) if 'adsorbates' in metadata else None) == expected


UPRIGHT_ONTOP_CO = _co_placement(mode='binding_sites', site_types=['ontop'], max_tilt_deg=0)


@pytest.mark.parametrize(('fraction', 'count'), [(0, 0), (0.5, 5), ([0.5, 0.5], 5), (1, 9)],
                         ids=['bare', 'half-rounds-up', 'equal-bounds', 'full'])
def test_site_fraction_places_the_requested_number_on_distinct_sites(prepared_copper, tmp_path, fraction, count):
    config = dict(prepared_copper, adsorbates=[UPRIGHT_ONTOP_CO], adsorbate_sampling=dict(site_fraction=fraction))
    built = build_surface('coverage', config, tmp_path)
    atoms = built.get_atoms()
    coverage = built.get_metadata()['surface_builder']['site_coverage']
    atop_sites = {tuple(np.round(entry['site'][:2], 6)) for entry in placed(built)}
    eligible = np.count_nonzero(atoms.get_tags() == 1)
    assert eligible == coverage['eligible_sites'] == 9
    assert len(atop_sites) == len(placed(built)) == coverage['requested_count'] == coverage['placed_count'] == count
    assert np.count_nonzero(atoms.get_tags() == 2) == 2 * count
    assert coverage['achieved_fraction'] == pytest.approx(count / eligible)
    assert coverage['requested_fraction'] == (fraction[0] if isinstance(fraction, list) else fraction)


@pytest.mark.parametrize('mode', ['any', 'same'])
def test_site_fraction_range_draws_replayable_coverage_and_ligand_types(prepared_copper, tmp_path, mode):
    write(tmp_path / 'oxygen.xyz', Atoms('O'))
    oxygen = dict(file='oxygen.xyz', anchor_elements=['O'], mode='binding_sites', site_types=['ontop'])
    bounds = [0.25, 0.75]
    config = dict(prepared_copper, adsorbates=[UPRIGHT_ONTOP_CO, oxygen],
                  adsorbate_sampling=dict(site_fraction=bounds, mode=mode))
    ids = [f'coverage-{index}' for index in range(10)]
    frames = [build_surface(moleculeid, config, tmp_path) for moleculeid in ids]
    targets = set()
    for frame in frames:
        coverage = frame.get_metadata()['surface_builder']['site_coverage']
        target = coverage['requested_fraction']
        assert coverage['fraction_range'] == bounds
        assert bounds[0] <= target <= bounds[1]
        assert len(placed(frame)) == int(target * 9 + 0.5)
        targets.add(target)
    assert len(targets) > 1
    assert any(len(set(sources(frame))) > 1 for frame in frames) == (mode == 'any')
    replay = build_surface(ids[0], config, tmp_path)
    assert frames[0].get_metadata() == replay.get_metadata()
    np.testing.assert_array_equal(frames[0].get_atoms().positions, replay.get_atoms().positions)


def test_site_fraction_counts_periodically_equivalent_atop_positions_once(tmp_path):
    slab = Atoms('Cu3', positions=[[1, 1, 0], [1, 1, 10], [13, 1, 7]], cell=[12, 12, 40], pbc=True)
    write(tmp_path / 'stacked.extxyz', slab)
    config = dict(slab_file='stacked.extxyz', miller_indices=[[0, 0, 1]], surface_depth_A=4,
                  adsorbates=[UPRIGHT_ONTOP_CO], adsorbate_sampling=dict(site_fraction=[0.51, 0.6]))
    built = build_surface('unique', config, tmp_path)
    coverage = built.get_metadata()['surface_builder']['site_coverage']
    assert np.count_nonzero(built.get_atoms().get_tags() == 1) == 2
    assert coverage['eligible_sites'] == coverage['placed_count'] == len(placed(built)) == 1
    assert coverage['achieved_fraction'] == 1


@pytest.mark.science
@pytest.mark.parametrize('slab, per_layer', [
    (fcc111('Cu', (4, 4, 4), vacuum=8), 16), (fcc100('Cu', (4, 4, 4), vacuum=8), 16),
    (fcc110('Cu', (4, 4, 4), vacuum=8), 16), (bcc100('Fe', (4, 4, 4), vacuum=8), 16),
    # Each step edge and the terrace atom below it, but not the atom at the foot of the next step.
    (fcc211('Pt', (3, 4, 4), vacuum=8), 8),
], ids=['Cu111', 'Cu100', 'Cu110', 'Fe100', 'Pt211'])
def test_site_fraction_counts_only_atoms_an_adsorbate_can_reach(tmp_path, slab, per_layer):
    """The 2 angstrom depth band also holds the second layer of the open facets, whose atoms sit below hollows."""
    slab.pbc = True
    write(tmp_path / 'slab.extxyz', slab)
    config = dict(slab_file='slab.extxyz', miller_indices=[[0, 0, 1]], min_slab_thickness_A=2,
                  adsorbates=[UPRIGHT_ONTOP_CO],
                  adsorbate_sampling=dict(site_fraction=0.25))
    built = build_surface('coverage', config, tmp_path)
    coverage = built.get_metadata()['surface_builder']['site_coverage']
    assert (coverage['eligible_sites'], coverage['placed_count']) == (per_layer, per_layer // 4)
    substrate = built.atoms[built.atoms.get_tags() != 2]
    for site in (np.array(entry['site']) for entry in placed(built)):
        sideways = find_mic((substrate.positions - site) * [1, 1, 0], substrate.cell, pbc=(True, True, False))[1]
        assert substrate.positions[sideways < 0.1, 2].max() == pytest.approx(site[2])


def test_a_lower_cation_with_room_above_it_is_a_binding_site(tmp_path):
    """Wurtzite CdSe(10-10) exposes a Cd 1.2 angstroms below its outermost atoms, in the open. The Se beside it is
    covered."""
    slab = surface(bulk('CdSe', 'wurtzite', a=4.3, c=7.01), (1, 0, 0), 3, vacuum=8).repeat((2, 2, 1))
    slab.pbc = True
    write(tmp_path / 'slab.extxyz', slab)
    sites = {}
    for element in ('Cd', 'Se'):
        config = dict(slab_file='slab.extxyz', miller_indices=[[1, 0, 0]], min_slab_thickness_A=2,
                      adsorbates=[dict(UPRIGHT_ONTOP_CO, surface_elements=[element])],
                      adsorbate_sampling=dict(site_fraction=0))
        sites[element] = build_surface('rough', config, tmp_path).get_metadata()['surface_builder']['site_coverage']
    heights = slab.positions[:, 2].max() - slab.positions[:, 2]
    assert {element: np.count_nonzero((heights < 2) & (slab.symbols == element)) for element in sites} == {
        'Cd': 8, 'Se': 8}
    assert {element: coverage['eligible_sites'] for element, coverage in sites.items()} == {'Cd': 8, 'Se': 4}


def test_half_coverage_places_four_butylamines_on_eight_exposed_cd_sites():
    pytest.importorskip('rdkit')
    root = EXAMPLE.parent / 'surface_training'
    config = json.loads((root / 'builder_chalcogenide.json').read_text())
    config.pop('materials')
    config.update(bulk_file='chalcogenide_bulks/CdSe.extxyz', cell_height_A=55, max_atoms=208,
                  adsorbate_sampling=dict(site_fraction=0.5),
                  adsorbates=[dict(smiles='CCCCN', anchor_elements=['N'], surface_elements=['Cd'],
                                   mode='binding_sites', site_types=['ontop'])])
    built = build_surface('cdse110-saturation', config, root)
    atoms = built.get_atoms()
    exposed_cd = (atoms.get_tags() == 1) & (np.array(atoms.get_chemical_symbols()) == 'Cd')
    coverage = built.get_metadata()['surface_builder']['site_coverage']
    assert coverage['eligible_sites'] == np.count_nonzero(exposed_cd) == 8
    assert coverage['placed_count'] == len(placed(built)) == 4
    assert len(built) == 208
    for ligand in placed(built):
        assert atoms[ligand['anchor_atom_index']].symbol == 'N'
        vectors = atoms.positions[exposed_cd] - ligand['site']
        assert find_mic(vectors, atoms.cell, pbc=(True, True, False))[1].min() < 1e-6


@pytest.mark.parametrize('fraction', [-0.01, 1.01, True, '0.5', float('nan'), [0, float('inf')], [0.5], [0.9, 0.2]])
def test_site_fraction_rejects_invalid_targets(prepared_copper, tmp_path, fraction):
    config = dict(prepared_copper, adsorbates=[UPRIGHT_ONTOP_CO], adsorbate_sampling=dict(site_fraction=fraction))
    with pytest.raises(ValueError, match='site_fraction must be a finite number'):
        build_surface('invalid', config, tmp_path)


@pytest.mark.parametrize(('sampling', 'pool', 'message'), [
    (dict(site_fraction=0.5, max_count=2), [UPRIGHT_ONTOP_CO], 'cannot be combined with min_count or max_count'),
    (dict(site_fraction=0.5), [dict(UPRIGHT_ONTOP_CO, count=1)], 'cannot be combined with explicit'),
    (dict(site_fraction=0.5), [_co_placement()], 'requires binding_sites mode'),
    (dict(site_fraction=0.5), [dict(UPRIGHT_ONTOP_CO, site_types=['bridge'])], 'requires binding_sites mode'),
    (dict(site_fraction=0.5), [UPRIGHT_ONTOP_CO, dict(UPRIGHT_ONTOP_CO, surface_elements=['Cu'])],
     'requires the same surface_elements'),
], ids=['count-range', 'fixed-count', 'random', 'bridge', 'different-elements'])
def test_site_fraction_requires_one_atop_site_pool(prepared_copper, tmp_path, sampling, pool, message):
    config = dict(prepared_copper, adsorbates=pool, adsorbate_sampling=sampling)
    with pytest.raises(ValueError, match=message):
        build_surface('invalid', config, tmp_path)


def test_zero_site_fraction_allows_a_substrate_with_no_eligible_sites(prepared_copper, tmp_path):
    config = dict(prepared_copper, adsorbates=[dict(UPRIGHT_ONTOP_CO, surface_elements=['Cd'])],
                  adsorbate_sampling=dict(site_fraction=0))
    built = build_surface('bare', config, tmp_path)
    coverage = built.get_metadata()['surface_builder']['site_coverage']
    assert coverage['eligible_sites'] == coverage['placed_count'] == 0
    assert coverage['achieved_fraction'] is None and not placed(built)


@pytest.mark.parametrize(('options', 'message'), [
    (dict(adsorbates=[dict(UPRIGHT_ONTOP_CO, surface_elements=['Cd'])]), 'no eligible exposed atop sites'),
    (dict(max_atoms=63), 'requires 64 atoms.*exceeding max_atoms=63'),
    (dict(inter_adsorbate_gap_A=15, max_arrangement_attempts=1), '5 ligands on 9 eligible sites'),
], ids=['no-sites', 'atom-cap', 'packing'])
def test_site_fraction_reports_unsatisfiable_coverage(prepared_copper, tmp_path, options, message):
    config = dict(prepared_copper, adsorbates=[UPRIGHT_ONTOP_CO], adsorbate_sampling=dict(site_fraction=0.5)) | options
    with pytest.raises(ValueError, match=message):
        build_surface('failed-coverage', config, tmp_path)


def test_binding_site_molecules_take_distinct_sites(prepared_copper, tmp_path):
    # The 3 × 3 cell has nine ontop sites, and nine upright CO molecules fill them.
    built = build_surface('full', dict(prepared_copper, adsorbates=[dict(UPRIGHT_ONTOP_CO, count=9)]), tmp_path)
    sites = {tuple(np.round(entry['site'][:2], 6)) for entry in placed(built)}
    assert len(sites) == 9


def test_more_binding_site_molecules_than_sites_are_refused(prepared_copper, tmp_path):
    config = dict(prepared_copper, adsorbates=[dict(UPRIGHT_ONTOP_CO, count=10)])
    with pytest.raises(ValueError, match=r'Miller \(1, 1, 1\).*10 × .*co.xyz.*reduce coverage'):
        build_surface('crowded', config, tmp_path)


def test_a_molecule_wider_than_the_cell_is_refused(prepared_copper, tmp_path):
    pytest.importorskip('rdkit')
    from ase.build import fcc111

    write(tmp_path / 'cu1.extxyz', fcc111('Cu', size=(1, 1, 6), vacuum=0, periodic=True))
    config = dict(prepared_copper, slab_file='cu1.extxyz',
                  adsorbates=[dict(smiles='c1ccccc1', anchor_indices=[0], count=1)])
    with pytest.raises(ValueError, match='could not fit the requested adsorbates'):
        build_surface('wide', config, tmp_path)


CROWDED_CO = [_co_placement(count=8)]


def test_crowded_adsorbates_fit_with_the_default_retries(prepared_copper, tmp_path):
    assert len(placed(build_surface('x-0', dict(prepared_copper, adsorbates=CROWDED_CO), tmp_path))) == 8


def test_crowded_adsorbates_fail_with_one_attempt_each(prepared_copper, tmp_path):
    config = dict(prepared_copper, adsorbates=CROWDED_CO, max_placement_attempts=1, max_arrangement_attempts=1)
    with pytest.raises(ValueError, match='could not fit the requested adsorbates'):
        build_surface('x-0', config, tmp_path)


def test_vdw_clearance_keeps_crowded_adsorbates_apart_across_periodic_boundaries(prepared_copper, tmp_path):
    upright = [_co_placement(count=8, max_tilt_deg=15)]  # Dense packing needs the molecules near upright.
    for index in range(2):
        loose = build_surface(f'x-{index}', dict(prepared_copper, adsorbates=upright, vdw_clearance=0), tmp_path)
        with pytest.raises(AssertionError):  # The covalent clearances alone let these CO molecules break it.
            assert_vdw_clearance(loose.get_atoms(), placed(loose), 0.6)
        built = build_surface(f'x-{index}', dict(prepared_copper, adsorbates=upright, vdw_clearance=0.6),
                              tmp_path)
        assert len(placed(built)) == 8
        assert_vdw_clearance(built.get_atoms(), placed(built), 0.6)
        assert built.get_metadata()['surface_builder']['vdw_clearance'] == 0.6


def test_vdw_clearance_keeps_a_single_adsorbate_off_its_own_lateral_images(tmp_path):
    from ase.build import fcc111

    # A one-atom-wide Cu(111) cell: the CO meets its own image 2.55 Å away.
    write(tmp_path / 'cu1.extxyz', fcc111('Cu', size=(1, 1, 6), vacuum=0, periodic=True))
    config = dict(slab_file='cu1.extxyz', miller_indices=[[1, 1, 1]], min_slab_thickness_A=5,
                  adsorbates=[_co_placement()])
    build_surface('single', config, tmp_path)
    built = build_surface('single', dict(config, vdw_clearance=0.7), tmp_path)
    atoms, metadata = built.get_atoms(), built.get_metadata()['surface_builder']
    record = dict(atom_indices=np.flatnonzero(atoms.get_tags() == 2), anchor_atom_index=metadata['anchor_atom_index'])
    assert_vdw_clearance(atoms, [record], 0.7)
    with pytest.raises(ValueError,
                       match=r'anchored at atom 0 \(C\): no placement clears .* or lower vdw_clearance \(0\.8\)'):
        build_surface('single', dict(config, vdw_clearance=0.8), tmp_path)


def test_surface_builder_task_checks_its_settings_at_startup(copper, tmp_path):
    master = dict(master_directory=str(tmp_path))
    config = dict(copper, adsorbates=[_co_placement(count=1)])
    validate_task_config(surface_builder_task, config, master)
    with pytest.raises(ValueError, match=r'vdw_clearance must be a number .*, not 2'):
        validate_task_config(surface_builder_task, dict(config, vdw_clearance=2), master)
    with pytest.raises(ValueError, match='specify only one of slab_file and bulk_file'):
        validate_task_config(surface_builder_task, dict(config, slab_file='copper.extxyz'), master)


def test_crowded_adsorbates_name_vdw_clearance_when_they_do_not_fit(prepared_copper, tmp_path):
    config = dict(prepared_copper, adsorbates=CROWDED_CO, max_placement_attempts=1, max_arrangement_attempts=1,
                  vdw_clearance=0.5)
    with pytest.raises(ValueError, match=r'or lower vdw_clearance \(0\.5\)'):
        build_surface('x-0', config, tmp_path)


def test_material_retry_limits_override_the_shared_ones(prepared_copper, tmp_path):
    material = dict(prepared_copper, id='copper', max_placement_attempts=1, max_arrangement_attempts=1)
    config = dict(materials=[material], adsorbates=CROWDED_CO)
    with pytest.raises(ValueError, match='could not fit the requested adsorbates'):
        build_surface('x-0', config, tmp_path)


# --- Bridge and hollow sites join neighboring atoms ---------------------------------------------

@pytest.fixture
def cadmium_bridges(tmp_path):
    """A CdSe(110) config placing methylamine on Cd bridges; Cd atoms there pair up across one Se."""
    pytest.importorskip('rdkit')
    bulks = Path(__file__).resolve().parents[1] / 'examples' / 'surface_training' / 'chalcogenide_bulks'
    write(tmp_path / 'CdSe.extxyz', read(bulks / 'CdSe.extxyz'))
    entry = dict(smiles='CN', anchor_elements=['N'], surface_elements=['Cd'], mode='binding_sites',
                 site_types=['bridge'])
    return dict(bulk_file='CdSe.extxyz', miller_indices=[[1, 1, 0]], adsorbates=[entry])


@pytest.mark.science
@pytest.mark.parametrize('slab, bridges, hollows, corners, radius', [
    (fcc111('Cu', (3, 3, 4), a=3.6, vacuum=8), 3, 2, 3, 3.6 / np.sqrt(6)),
    (fcc100('Cu', (3, 3, 4), a=3.6, vacuum=8), 2, 1, 4, 3.6 / 2),
    (fcc110('Cu', (3, 3, 4), a=3.6, vacuum=8), 2, 1, 4, 3.6 * np.sqrt(3 / 8)),
    (bcc100('Fe', (3, 3, 4), a=2.9, vacuum=8), 2, 1, 4, 2.9 / np.sqrt(2)),
], ids=['fcc111', 'fcc100', 'fcc110', 'bcc100'])
def test_metal_facets_have_the_textbook_bridge_and_hollow_sites(slab, bridges, hollows, corners, radius):
    """Bridges and hollows per surface atom, and each hollow's number of atoms and distance from them, sideways. The
    diagonal across a four-fold hollow is not a bridge."""
    entry = SimpleNamespace(mode='binding_sites', site_types=('bridge', 'hollow'), surface_elements=())
    height = slab.positions[:, 2].max() - slab.positions[:, 2]
    slab.pbc = True
    _, sites = _placement_sites(slab, height < 2, entry, {})
    assert Counter(kind for kind, _ in sites) == {'bridge': 9 * bridges, 'hollow': 9 * hollows}
    top = slab.positions[height < 0.01]
    for kind, site in sites:
        sideways = np.sort(find_mic((top - site) * [1, 1, 0], slab.cell, pbc=(True, True, False))[1])
        count = corners if kind == 'hollow' else 2
        np.testing.assert_allclose(sideways[:count], radius if kind == 'hollow' else sideways[0], atol=1e-6)
        assert sideways[count] > sideways[0] + 0.1


def test_a_slightly_distorted_square_keeps_its_four_fold_hollows():
    slab = fcc100('Cu', (3, 3, 4), a=3.6, vacuum=8)
    slab.pbc = True
    slab.positions += np.random.default_rng(0).normal(0, 0.03, slab.positions.shape)
    entry = SimpleNamespace(mode='binding_sites', site_types=('bridge', 'hollow'), surface_elements=())
    exposed = slab.positions[:, 2] > slab.positions[:, 2].max() - 2
    _, sites = _placement_sites(slab, exposed, entry, {})
    assert Counter(kind for kind, _ in sites) == {'bridge': 18, 'hollow': 9}


def test_bridge_sites_lie_between_cadmium_atoms_that_share_a_selenium(cadmium_bridges, tmp_path):
    for index in range(3):
        built = build_surface(f'bridge-{index}', cadmium_bridges, tmp_path)
        atoms, site = built.get_atoms(), np.array(built.get_metadata()['surface_builder']['site'])
        exposed = atoms[(atoms.get_tags() == 1) & (atoms.numbers == 48)]
        offsets = exposed.positions - site
        offsets[:, 2] = 0
        nearest = np.sort(find_mic(offsets, atoms.cell, pbc=(True, True, False))[1])[:2]
        # The midpoint of a Cd–Se–Cd step, half the bulk Cd–Cd distance of 4.28 Å from each Cd.
        np.testing.assert_allclose(nearest, [4.28 / 2] * 2, atol=0.02)


def test_hollow_sites_need_three_neighboring_atoms(cadmium_bridges, tmp_path):
    entry = dict(cadmium_bridges['adsorbates'][0], site_types=['hollow'])
    with pytest.raises(ValueError, match=r"No \('hollow',\) binding sites found"):
        build_surface('hollow', dict(cadmium_bridges, adsorbates=[entry]), tmp_path)


def test_one_adsorbate_drawn_too_tall_for_the_cell_height_is_drawn_again(copper, tmp_path, monkeypatch):
    from alframework.builders import surface_builder

    draws, sample = [], surface_builder.sample_adsorbate

    def first_too_tall(*args, **kwargs):
        adsorbate, metadata = sample(*args, **kwargs)
        draws.append(len(draws))
        if len(draws) == 1:
            adsorbate.positions[:, 2] += 30.0  # Taller than cell_height_A leaves room for.
        return adsorbate, metadata

    monkeypatch.setattr(surface_builder, 'sample_adsorbate', first_too_tall)
    atoms = build_surface('seed', dict(copper, vacuum_A=20, cell_height_A=40, adsorbates=[_co_placement()]),
                          tmp_path).get_atoms()
    assert len(draws) >= 2 and atoms.cell[2, 2] == pytest.approx(40)


def test_explicit_facets_are_grouped_so_each_is_equally_likely(copper, tmp_path):
    from alframework.builders.surface_builder import _material_pools

    material, = _material_pools(dict(copper, miller_indices=[[1, 1, 1], [1, 0, 0]]), tmp_path, 0)
    # One group per facet; a build draws the facet first, then one of its terminations.
    assert [{tuple(slab[0]) for slab in group} for group in material.slabs] == [{(1, 1, 1)}, {(1, 0, 0)}]


def test_a_material_pool_mixes_bulk_and_prepared_slab_entries(copper, prepared_copper, tmp_path):
    config = {"min_in_plane_A": 7.0, "materials": [dict(copper, id="cut"), dict(prepared_copper, id="prepared")]}
    built = {build_surface(f'pool-{i}', config, tmp_path).metadata['surface_builder']['material_id']
             for i in range(12)}
    assert built == {"cut", "prepared"}
    with pytest.raises(ValueError, match="slab_file sets the lateral size"):
        build_surface('pool-0', {"materials": [dict(prepared_copper, id="prepared", min_in_plane_A=7.0)]}, tmp_path)


def test_an_adsorbate_keeps_the_gap_from_its_own_lateral_images():
    from alframework.builders.surface_builder import _has_image_clash, _has_lateral_self_clash

    # Two hydrogens 0.7 Å apart across a lateral boundary: clear of their summed radii (0.62 Å), not of 0.62 + 0.2.
    atom = Atoms('H', positions=[[0.0, 0.0, 5.0]], tags=[2])
    cell = [[0.7, 0, 0], [0, 10, 0], [0, 0, 20]]
    assert not _has_lateral_self_clash(atom.copy(), cell)
    assert _has_lateral_self_clash(atom.copy(), cell, gap=0.2)
    atom.set_cell(cell)
    atom.pbc = True
    assert not _has_image_clash(atom) and _has_image_clash(atom, gap=0.2)
