"""The ASE VASP task, with a stand-in for ASE's VASP calculator."""

from pathlib import Path

import numpy as np
import pytest

from alframework.tools.molecules import MoleculesObject

#: Forces in eV/Å with a different value on every atom and axis.
FORCES = np.array([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, 0.8, -0.9]])


@pytest.mark.parametrize("matches", [0, 1, 2])
def test_vasp_labels_converge_only_on_one_ediff_message_and_use_the_molecule_s_kpoints(
        tmp_path, monkeypatch, h2_atoms, matches):
    import ase
    import ase.calculators.vasp

    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task

    calls = []

    class ControlledVasp:
        def __init__(self, directory, command, **options):
            self.directory = Path(directory)
            calls.append((command, options))

        def calculate(self, atoms, properties):
            assert properties == ["energy", "forces"]
            (self.directory / "OUTCAR").write_text("aborting loop because EDIFF is reached\n" * matches)
            self.results = {"energy": -7.25, "forces": FORCES[:len(atoms)].copy()}

    monkeypatch.setattr(ase.calculators.vasp, "Vasp", ControlledVasp)
    h2_atoms.set_cell([6, 6, 6])
    h2_atoms.pbc = True
    molecule = MoleculesObject(h2_atoms, "h2")
    molecule.update_metadata({"kpoints": [2, 2, 2]})
    config = {"QM_run_command": "controlled-vasp", "input": {"encut": 400, "kpts": [1, 1, 1]}}
    result = VASP_ase_calculator_task.func(molecule, config, str(tmp_path), {"energy": [], "forces": []})
    assert result is molecule and result.check_convergence() is (matches == 1)
    assert calls == [("controlled-vasp", {"encut": 400, "kpts": [2, 2, 2]})]
    assert config["input"]["kpts"] == [1, 1, 1], "the configuration is not changed"
    if matches == 1:
        assert result.get_results()["energy"] == -7.25  # ASE's VASP reader gives eV and eV/Å, stored as they are.
        np.testing.assert_array_equal(result.get_results()["forces"], FORCES[:2])
        # The source is the configuration, the same for every label, not the molecule's own k-points.
        assert result.get_metadata()["label_source"] == {
            "labeler": "VASP_ase_calculator_task", "calculator": "ase.calculators.vasp.Vasp",
            "ase_version": ase.__version__, "input": {"encut": 400, "kpts": [1, 1, 1]}}
    else:
        assert "label_source" not in result.get_metadata()


def test_slab_mesh_uses_reciprocal_lengths_and_keeps_one_point_through_vacuum(h2_atoms):
    from alframework.qm_interfaces.ase.vasp import _spacing_kpoints

    h2_atoms.pbc = True
    h2_atoms.set_cell([10, 10, 12, 90, 90, 60])
    assert _spacing_kpoints(h2_atoms, 'kpoint_spacing_A_inv', 0.18, ['c']) == [5, 5, 1]
    assert _spacing_kpoints(h2_atoms, 'kpoint_spacing_A_inv', 0.18, ['a', 'b']) == [1, 1, 3]
    h2_atoms.cell[2, 2] = 35
    assert _spacing_kpoints(h2_atoms, 'kpoint_spacing_A_inv', 0.18, ['c']) == [5, 5, 1]
    h2_atoms.cell[0] *= 2
    assert _spacing_kpoints(h2_atoms, 'kpoint_spacing_A_inv', 0.18, ['c']) == [3, 5, 1]


def test_chalcogenide_example_mesh_is_two_by_three_on_every_slab():
    import json
    from pathlib import Path

    from ase import Atoms

    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    config = json.loads((Path(__file__).parents[1] / 'examples' / 'surface_training'
                         / 'vasp_chalcogenide.json').read_text())
    # Four (110) slab cells and a 3% expansion of the second cell after relaxation.
    for a, b in ((17.11, 12.10), (18.33, 12.96), (18.27, 12.92), (17.23, 12.18), (18.88, 13.35)):
        slab = Atoms('Cu', positions=[[0, 0, 0]], cell=[a, b, 48.0], pbc=True)
        inputs = vasp_input_for_structure(slab, config, {'vacuum_axes': ['c']})
        assert inputs['kpts'] == [2, 3, 1] and inputs['gamma'] is True


def test_vasp_kpoint_spacing_refuses_a_second_mesh_setting():
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match='cannot be combined with'):
        validate_vasp_config({'kpoint_spacing_A_inv': 0.2, 'slab_kspacing_A_inv': 0.2, 'input': {}})


@pytest.mark.parametrize('setting', ['kpoint_spacing_A_inv', 'slab_kspacing_A_inv'])
@pytest.mark.parametrize('spacing, options', [
    (0, {}), (True, {}), (float('inf'), {}),
    (0.18, {'kpts': [4, 4, 1]}), (0.18, {'kspacing': 0.18}), (0.18, {'gamma': False}),
])
def test_spacing_rejects_invalid_or_conflicting_settings_at_startup(setting, spacing, options):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task
    from alframework.tools.capabilities import validate_task_config

    with pytest.raises(ValueError, match=setting):
        validate_task_config(VASP_ase_calculator_task, {setting: spacing, 'input': options}, {})


def test_vasp_spacing_options_are_mutually_exclusive():
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match='kpoint_spacing_A_inv cannot be combined with slab_kspacing_A_inv'):
        validate_vasp_config({'kpoint_spacing_A_inv': 0.18, 'slab_kspacing_A_inv': 0.18, 'input': {}})


@pytest.mark.parametrize('enabled, options', [
    ('true', {}), (True, {'idipol': 3}), (True, {'ldipol': False}),
    (True, {'dipol': [0.5, 0.5, 0.5]}), (True, {'nelect': 50}), (True, {'charge': -1}),
])
def test_automatic_slab_dipole_rejects_conflicting_settings(enabled, options):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match='slab_dipole_correction'):
        validate_vasp_config({'slab_dipole_correction': enabled, 'input': options})


@pytest.mark.parametrize('cell, pbc, metadata, match', [
    ([4, 4, 0], True, {}, 'full periodic cell'),
    ([4, 4, 4], [True, True, False], {}, 'full periodic cell'),
    ([4, 4, 4], True, {'vacuum_axes': 'c'}, 'vacuum_axes'),
    ([4, 4, 4], True, {'vacuum_axes': ['z']}, 'vacuum_axes'),
    ([4, 4, 4], True, {'vacuum_axes': ['c', 'c']}, 'vacuum_axes'),
    ([4, 4, 4], True, {'kpoints': [1, 1, 1]}, 'metadata kpoints'),
])
def test_adaptive_spacing_rejects_invalid_structure_inputs(h2_atoms, tmp_path, cell, pbc, metadata, match):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task

    h2_atoms.set_cell(cell)
    h2_atoms.pbc = pbc
    molecule = MoleculesObject(h2_atoms, 'h2')
    molecule.update_metadata(metadata)
    config = {'QM_run_command': 'controlled-vasp', 'kpoint_spacing_A_inv': 0.18, 'input': {}}
    with pytest.raises(ValueError, match=match):
        result = VASP_ase_calculator_task.func(molecule, config, str(tmp_path), {})
        result.reraise()


@pytest.mark.parametrize('pbc, mesh', [(False, [1, 1, 1]), (True, [5, 4, 3])])
def test_vasp_spacing_gives_a_molecule_in_a_box_one_kpoint_and_a_crystal_its_mesh(h2_atoms, pbc, mesh):
    """One run can label both: 2π / (0.18 Å⁻¹ × 7, 9 and 12 Å) is 4.99, 3.88 and 2.91."""
    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    h2_atoms.set_cell([7, 9, 12])
    h2_atoms.pbc = pbc
    inputs = vasp_input_for_structure(h2_atoms, {'input': {}, 'kpoint_spacing_A_inv': 0.18}, {})
    assert (inputs['kpts'], inputs['gamma']) == (mesh, True)


def _fake_vasp(monkeypatch, seen, neutral_electrons=2.0):
    """A stand-in for ASE's Vasp that records its options and atoms, and converges."""
    class FakeVasp:
        def __init__(self, directory, command, **options):
            self.directory = Path(directory)
            seen['options'] = options

        def default_nelect_from_ppp(self):
            return neutral_electrons

        def calculate(self, atoms, properties):
            from ase.calculators.vasp.vasp import check_atoms

            check_atoms(atoms)  # ASE's own check, which real VASP runs go through.
            seen['atoms'] = atoms.copy()
            (self.directory / 'OUTCAR').write_text('aborting loop because EDIFF is reached\n')
            self.results = {'energy': 0., 'forces': np.zeros((len(atoms), 3))}

    monkeypatch.setattr('ase.calculators.vasp.Vasp', FakeVasp)


def _label(tmp_path, atoms, metadata, **config):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task

    molecule = MoleculesObject(atoms, 'molecule')
    molecule.update_metadata(metadata)
    result = VASP_ase_calculator_task.func(molecule, dict({'QM_run_command': 'fake', 'input': {}}, **config),
                                           str(tmp_path), {})
    if hasattr(result, 'reraise'):
        result.reraise()
    return molecule


def test_a_structure_s_multiplicity_sets_vasp_spin(h2_atoms, tmp_path, monkeypatch):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell([8, 8, 8])
    _label(tmp_path / 'triplet', h2_atoms.copy(), {'mult': 3})
    assert seen['options']['ispin'] == 2 and seen['options']['nupdown'] == 2
    _label(tmp_path / 'singlet', h2_atoms.copy(), {'mult': 1}, input={'ispin': 2})
    assert seen['options']['ispin'] == 2 and 'nupdown' not in seen['options']  # Mult 1 leaves the spin alone.


@pytest.mark.parametrize('options', [{'ispin': 1}, {'nupdown': 0}])
def test_a_structure_s_multiplicity_refuses_conflicting_vasp_spin(h2_atoms, options):
    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    with pytest.raises(ValueError, match='multiplicity 3'):
        vasp_input_for_structure(h2_atoms, {'input': options}, {'mult': 3})


def test_molecule_dipole_correction_centers_a_molecule_in_its_box(h2_atoms, tmp_path, monkeypatch):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell([10, 10, 10])
    h2_atoms.positions += [1.0, 2.0, 3.0]
    molecule = _label(tmp_path, h2_atoms.copy(), {'charge': 1, 'mult': 2})  # On by default.
    assert molecule.check_convergence()
    options = seen['options']
    assert (options['ldipol'], options['idipol'], options['dipol']) == (True, 4, [0.5, 0.5, 0.5])
    assert options['charge'] == 1 and options['nupdown'] == 1
    np.testing.assert_allclose(seen['atoms'].get_center_of_mass(), [5, 5, 5])
    np.testing.assert_array_equal(molecule.get_atoms().positions, h2_atoms.positions)  # The stored geometry stays.
    assert molecule.get_metadata()['label_source']['molecule_dipole_correction'] is True


CUBE, TALL, SHEARED = [10, 10, 10], [10, 10, 12], [[10, 0, 0], [2, 9.8, 0], [0, 0, 10]]


@pytest.mark.parametrize('cell, metadata, config, refused', [
    (TALL, {'charge': 1, 'mult': 2}, {}, True), (SHEARED, {'charge': -1, 'mult': 2}, {}, True),
    (TALL, {}, {'input': {'charge': 1}}, True),
    (TALL, {'charge': 1}, {'input': {'ldipol': True, 'idipol': 4}}, True),
    (CUBE, {'charge': 1}, {}, False), (TALL, {'charge': 0}, {}, False), (TALL, {}, {}, False),
    (TALL, {'charge': 1}, {'molecule_dipole_correction': False}, False),
    (TALL, {'charge': 0}, {'input': {'charge': 1}}, False),  # A structure's own charge takes precedence.
], ids=['tall', 'sheared', 'configured_charge', 'own_tags', 'cube', 'neutral', 'no_charge', 'uncorrected',
        'own_neutral'])
def test_a_charged_molecule_in_a_box_vasp_cannot_correct_is_refused_before_launching(
        h2_atoms, tmp_path, monkeypatch, cell, metadata, config, refused):
    """VASP stops on LDIPOL for a charged cell that isn't cubic."""
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell(cell)
    if refused:
        with pytest.raises(ValueError, match='charge of [+-]1 .*cubic.*molecule_dipole_correction'):
            _label(tmp_path, h2_atoms.copy(), metadata, **config)
        assert 'atoms' not in seen
    else:
        assert _label(tmp_path, h2_atoms.copy(), metadata, **config).check_convergence()


def test_the_slab_dipole_correction_refuses_a_slab_with_its_own_charge():
    from ase import Atoms

    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    slab = Atoms('Cu', positions=[[0, 0, 5]], cell=[3, 3, 30], pbc=True)
    config = {'slab_dipole_correction': True, 'input': {}}
    metadata = {'surface_builder': {}, 'vacuum_axes': ['c']}
    assert vasp_input_for_structure(slab, config, {**metadata, 'charge': 0})['idipol'] == 3
    with pytest.raises(ValueError, match='slab_dipole_correction requires neutral slabs, but this one has charge -1'):
        vasp_input_for_structure(slab, config, {**metadata, 'charge': -1})


@pytest.mark.parametrize('options, refused', [
    ({'nsw': 20, 'ibrion': 2}, True), ({'nsw': 5}, True), ({'nsw': 10, 'ibrion': 5}, True),
    ({'nsw': 0}, False), ({'nsw': 0, 'ibrion': 0}, False), ({'nsw': 10, 'ibrion': -1}, False), ({}, False),
])
def test_vasp_labels_single_points_only(options, refused):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    if refused:
        with pytest.raises(ValueError, match='moves the ions'):
            validate_vasp_config({'input': options})
    else:
        validate_vasp_config({'input': options})


@pytest.mark.parametrize('options, message', [
    ({'isif': 2}, None), ({}, None), ({'isif': 3, 'lhfcalc': True}, None),
    ({'isif': 0}, 'isif=0 computes none'), ({'isif': 1}, 'isif=1 computes only its trace'),
    ({'lhfcalc': True}, 'lhfcalc makes isif default to 0'), ({'lhfcalc': '.TRUE.'}, 'lhfcalc makes isif default'),
    ({'nsw': 0, 'ibrion': 0}, 'ibrion=0 makes isif default to 0'),
], ids=['isif_2', 'default', 'hybrid_isif_3', 'isif_0', 'isif_1', 'hybrid', 'hybrid_string', 'ibrion_0'])
def test_vasp_labels_stress_only_with_the_full_stress_tensor(options, message):
    """VASP computes the full stress tensor for isif 2 or more; its default is 0 with lhfcalc or ibrion 0."""
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    properties = {'energy': ['energy', 'system', 1.0], 'stress': ['stress', 'system', 1.0]}
    validate_vasp_config({'input': dict(options)}, {'properties_list': {'energy': properties['energy']}})
    if message is None:
        validate_vasp_config({'input': dict(options)}, {'properties_list': properties})
    else:
        with pytest.raises(ValueError, match=f'properties_list asks for stress, but VASP input {message}'):
            validate_vasp_config({'input': dict(options)}, {'properties_list': properties})


def test_the_vasp_examples_label_single_points():
    import json

    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    root = Path(__file__).resolve().parents[1] / 'examples'
    checked = 0
    for master in sorted(root.glob('*/master*.json')):
        config = json.loads(master.read_text())
        if config.get('QM_task', '').endswith('VASP_ase_calculator_task'):
            validate_vasp_config(json.loads((master.parent / config['QM_config_path']).read_text()))
            checked += 1
    assert checked >= 5


@pytest.mark.parametrize('config', [{}, {'molecule_dipole_correction': False}])
def test_a_molecule_in_a_box_reaches_vasp_periodic_and_stays_nonperiodic(h2_atoms, tmp_path, monkeypatch, config):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell([10, 10, 10])
    h2_atoms.positions += 5.0
    molecule = _label(tmp_path, h2_atoms.copy(), {}, **config)
    assert molecule.check_convergence() and seen['atoms'].pbc.all()
    assert not molecule.get_atoms().pbc.any()


@pytest.mark.parametrize('pbc, cell, match', [([True, True, False], [10, 10, 10], 'all directions or in none'),
                                              (False, None, 'full cell')])
def test_vasp_refuses_structures_it_cannot_label_before_launching(h2_atoms, tmp_path, monkeypatch, pbc, cell, match):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.pbc = pbc
    if cell is not None:
        h2_atoms.set_cell(cell)
    with pytest.raises(ValueError, match=match):
        _label(tmp_path, h2_atoms.copy(), {}, molecule_dipole_correction=False)
    assert 'atoms' not in seen


def test_molecule_dipole_correction_leaves_periodic_cells_alone(h2_atoms, tmp_path, monkeypatch):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell([4, 4, 4])
    h2_atoms.pbc = True
    _label(tmp_path, h2_atoms.copy(), {})
    assert 'idipol' not in seen['options']
    np.testing.assert_array_equal(seen['atoms'].positions, h2_atoms.positions)


@pytest.mark.parametrize('config, match', [
    ({'molecule_dipole_correction': 'yes', 'input': {}}, 'must be Boolean'),
    ({'molecule_dipole_correction': True, 'input': {'idipol': 4}}, 'sets LDIPOL'),
])
def test_molecule_dipole_correction_rejects_conflicting_settings(config, match):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match=match):
        validate_vasp_config(config)


@pytest.mark.parametrize('config, applied', [
    ({'molecule_dipole_correction': False}, False),
    ({'input': {'idipol': 3, 'ldipol': True}}, False),  # The input's own dipole tags take precedence.
    ({}, True),
])
def test_molecule_dipole_correction_is_on_unless_turned_off_or_overridden(h2_atoms, tmp_path, monkeypatch,
                                                                          config, applied):
    seen = {}
    _fake_vasp(monkeypatch, seen)
    h2_atoms.set_cell([10, 10, 10])
    _label(tmp_path, h2_atoms.copy(), {}, **config)
    assert (seen['options'].get('idipol') == 4) is applied


def test_molecule_dipole_correction_needs_vacuum_around_the_molecule(tmp_path, monkeypatch):
    from ase import Atoms

    _fake_vasp(monkeypatch, {})
    long_chain = Atoms('H6', positions=[[0, 0, 1.5 * k] for k in range(6)], cell=[6, 6, 6])
    with pytest.raises(ValueError, match="doesn't fit"):
        _label(tmp_path, long_chain, {})


@pytest.mark.parametrize('options, state', [({'charge': 1}, {'charge': 1}), ({'nelect': 1}, {'charge': 1}),
                                            ({'ispin': 2, 'nupdown': 2}, {'mult': 3}), ({'ispin': 2}, {})])
def test_a_charge_and_spin_from_input_are_stored_with_the_label(h2_atoms, tmp_path, monkeypatch, options, state):
    """VASP runs the configured state when a structure has none of its own, so the shard must store that state."""
    _fake_vasp(monkeypatch, {})
    h2_atoms.set_cell([8, 8, 8])
    molecule = _label(tmp_path, h2_atoms, {}, input=options)
    assert molecule.check_convergence()
    assert {key: molecule.get_metadata()[key] for key in ('charge', 'mult') if key in molecule.get_metadata()} == state


def test_a_structure_s_own_state_is_stored_over_the_configured_one(h2_atoms, tmp_path, monkeypatch):
    _fake_vasp(monkeypatch, {})
    h2_atoms.set_cell([8, 8, 8])
    molecule = _label(tmp_path, h2_atoms, {'charge': 0, 'mult': 3}, input={'ispin': 2})
    assert (molecule.get_metadata()['charge'], molecule.get_metadata()['mult']) == (0, 3)


@pytest.mark.parametrize('metadata, options, match', [
    ({'mult': 1}, {'ispin': 2, 'nupdown': 2}, 'multiplicity 1 can.t use VASP nupdown 2'),
    ({'charge': 0.5}, {}, 'charge must be an integer'),
])
def test_a_structure_s_state_that_vasp_would_not_run_is_refused(h2_atoms, metadata, options, match):
    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    with pytest.raises(ValueError, match=match):
        vasp_input_for_structure(h2_atoms, {'input': options}, metadata)


@pytest.mark.parametrize('options, match', [({'charge': 0.5}, 'input.charge must be an integer'),
                                            ({'nupdown': 0.5}, 'nupdown 0.5 must be a nonnegative whole number')])
def test_a_configured_state_no_label_could_record_stops_at_startup(options, match):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match=match):
        validate_vasp_config({'input': options})


def test_the_slab_dipole_is_recorded_only_where_it_applied(h2_atoms, tmp_path, monkeypatch):
    _fake_vasp(monkeypatch, {})
    h2_atoms.set_cell([8, 8, 8])
    h2_atoms.pbc = True
    molecule = _label(tmp_path, h2_atoms, {}, slab_dipole_correction=True)
    assert 'slab_dipole_correction' not in molecule.get_metadata()['label_source']


def test_a_vasp_restart_keeps_its_spin_and_charge_tags(tmp_path):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config, vasp_label_settings
    from alframework.tools import label_settings

    master = {"h5_path": str(tmp_path / "h5" / "data-{:04d}.h5")}
    config = {'input': {'ispin': 2, 'nupdown': 2}, 'molecule_dipole_correction': False}
    label_settings.record(master, *vasp_label_settings(config))
    validate_vasp_config(config, master)
    with pytest.raises(ValueError, match='records vasp_electronic_state'):
        validate_vasp_config(dict(config, input={'ispin': 2, 'nupdown': 0}), master)
    # The record names initial moments only where they're set, so runs without them resume unchanged.
    assert vasp_label_settings(config)[0]['vasp_electronic_state'] == config['input']
    with pytest.raises(ValueError, match='records vasp_electronic_state'):
        validate_vasp_config(dict(config, initial_magnetic_moments={'Fe': 2.2}), master)


@pytest.mark.parametrize('moments, options, match', [
    ({'Fe': 'large'}, {}, 'moment for Fe must be a finite number'),
    ({'Fe': 2.2}, {'magmom': [2.2]}, 'not both'),
    ({'Fe': 2.2}, {'ispin': 1}, 'input.ispin is 1'),
], ids=['not_a_number', 'magmom', 'nonmagnetic'])
def test_vasp_initial_magnetic_moments_it_cannot_use_stop_at_startup(moments, options, match):
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    with pytest.raises(ValueError, match=match):
        validate_vasp_config({'input': options, 'initial_magnetic_moments': moments})


#: Stands in for the ``vasp`` executable: a converged run of whatever POSCAR and INCAR it finds, with the output
#: ASE's reader needs.
VASP_EXECUTABLE = '''
from pathlib import Path

lines = Path("POSCAR").read_text().splitlines()
symbols = [s for s, n in zip(lines[5].split(), lines[6].split()) for _ in range(int(n))]
spin = 2 if "ISPIN = 2" in Path("INCAR").read_text() else 1
def rows(name, value, n=3):
    return f'<varray name="{name}">' + f"<v>{value} 0.0 0.0</v>" * n + "</varray>"
def structure(name):
    return (f'<structure name="{name}"><crystal>{rows("basis", 1.0)}</crystal>'
            f'{rows("positions", 0.0, len(symbols))}</structure>')
energy = '<energy><i name="e_fr_energy">-7.5</i><i name="e_wo_entrp">-7.25</i><i name="e_0_energy">-7.25</i></energy>'
atoms = "".join(f"<rc><c>{s}</c><c>1</c></rc>" for s in symbols)
Path("vasprun.xml").write_text(
    '<?xml version="1.0"?><modeling><generator><i name="version" type="string">6.4.2</i></generator>'
    f'<kpoints>{rows("kpointlist", 0.0, 1)}<varray name="weights"><v>1.0</v></varray></kpoints>'
    f'<parameters><separator name="electronic"><i type="int" name="ISPIN">{spin}</i></separator></parameters>'
    f'<atominfo><atoms>{len(symbols)}</atoms><array name="atoms"><set>{atoms}</set></array></atominfo>'
    f'{structure("initialpos")}<calculation><scstep>{energy}</scstep>{structure("")}'
    f'{rows("forces", 0.5, len(symbols))}{rows("stress", 0.0)}{energy}</calculation>{structure("finalpos")}</modeling>')
Path("CONTCAR").write_text(Path("POSCAR").read_text())
Path("OUTCAR").write_text(" vasp.6.4.2\\n NBANDS=  8\\n number of electron   20.0 magnetization 0.0\\n"
                          "------ aborting loop because EDIFF is reached -----\\n")
'''


@pytest.fixture
def fe2o(tmp_path, monkeypatch):
    """An Fe2O cell with stand-in potentials: 8 valence electrons per Fe and 6 for O, 22 in all."""
    from ase import Atoms

    for symbol, valence in (('Fe', 8), ('O', 6)):
        potential = tmp_path / 'potentials' / 'potpaw_PBE' / symbol
        potential.mkdir(parents=True)
        (potential / 'POTCAR').write_text(f'  PAW_PBE {symbol} 01Jan2000\n {valence}.0\n'
                                          f'   TITEL  = PAW_PBE {symbol} 01Jan2000\n   LULTRA = F\n   IUNSCR = 1\n'
                                          f'   RPACOR = .0\n   POMASS = 1.0; ZVAL   = {valence}.0    mass and valenz\n'
                                          ' End of Dataset\n')
    monkeypatch.setenv('VASP_PP_PATH', str(tmp_path / 'potentials'))
    return Atoms('OFe2', positions=[[0, 0, 0], [1.8, 0, 0], [0, 1.8, 0]], cell=[5, 6, 7], pbc=True)


@pytest.mark.slow
@pytest.mark.parametrize('metadata, config, written, absent', [
    ({}, {'initial_magnetic_moments': {'Fe': 2.2}}, ['ISPIN = 2', 'MAGMOM = 1*0.0 2*2.2'], []),
    ({}, {'input': {'ispin': 2}}, ['ISPIN = 2'], ['MAGMOM']),
    ({'charge': 0}, {}, [], ['ISPIN', 'MAGMOM', 'NELECT']),
    ({'charge': 1}, {}, ['NELECT = 21'], []),
    ({'mult': 3}, {}, ['ISPIN = 2', 'NUPDOWN = 2'], ['MAGMOM']),
], ids=['moments', 'polarized', 'neutral', 'cation', 'triplet'])
def test_ase_writes_and_reads_vasp_files_for_each_electronic_state(tmp_path, fe2o, metadata, config, written, absent):
    """ASE's own VASP calculator, with only the executable replaced."""
    import re

    from tests.helpers.ase_qm import executable

    config = {'QM_run_command': executable(tmp_path, VASP_EXECUTABLE), **config}
    config['input'] = {'xc': 'PBE', **config.get('input', {})}
    molecule = _label(tmp_path / 'scratch', fe2o, metadata, **config)

    assert molecule.check_convergence() and molecule.get_results()['energy'] == -7.25
    incar = (tmp_path / 'scratch' / 'molecule' / 'INCAR').read_text()
    incar = re.sub(r'(\d\.\d)0+\b', r'\1', incar)
    assert [line for line in written if line not in incar] == [], incar
    assert [tag for tag in absent if tag in incar] == [], incar
    # The stored structure keeps its own moments, and the label says which ones VASP started from.
    assert not molecule.get_atoms().get_initial_magnetic_moments().any()
    assert (molecule.get_metadata()['label_source'].get('initial_magnetic_moments')
            == config.get('initial_magnetic_moments'))


def _staged(tmp_path, atoms, metadata, options):
    """One final stage after a neutral, spin-restricted one, both through ASE's own VASP calculator."""
    from alframework.qm_interfaces.ase.workflow import label_workflow
    from tests.helpers.ase_qm import executable

    stage = {'ASE_calculator': 'ase.calculators.vasp.Vasp', 'QM_run_command': executable(tmp_path, VASP_EXECUTABLE)}
    molecule = MoleculesObject(atoms, 'molecule')
    molecule.update_metadata(metadata)
    return label_workflow(molecule, {'stages': [dict(stage, name='density', input={'xc': 'PBE'}),
                                                dict(stage, name='final', input={'xc': 'PBE', **options})]},
                          str(tmp_path / 'scratch'), {'energy': ['energy', 'system', 1.0]})


@pytest.mark.slow
@pytest.mark.parametrize('metadata, options, state', [
    ({}, {'charge': 1, 'ispin': 2, 'nupdown': 3}, {'charge': 1, 'mult': 4}),
    ({}, {'nelect': 23}, {'charge': -1}),
    ({}, {'ispin': 2, 'nupdown': -1}, {}),
    ({'charge': 0, 'mult': 1}, {'ispin': 2}, {'charge': 0, 'mult': 1}),
], ids=['cation', 'nelect', 'free_spin', 'own_state'])
def test_a_staged_vasp_label_stores_the_charge_and_spin_its_input_runs(tmp_path, fe2o, metadata, options, state):
    molecule = _staged(tmp_path, fe2o, metadata, options)
    assert molecule.check_convergence(), molecule.metadata
    assert {key: molecule.metadata[key] for key in ('charge', 'mult') if key in molecule.metadata} == state


@pytest.mark.slow
@pytest.mark.parametrize('metadata, options, match', [
    ({'charge': 0}, {'charge': 1}, 'has charge 0, but the VASP input runs charge 1. Change charge'),
    ({'charge': 0}, {'nelect': 21}, 'has charge 0, but the VASP input runs charge 1'),
    ({'mult': 1}, {'ispin': 2, 'nupdown': 2}, 'has multiplicity 1, but the VASP input runs multiplicity 3'),
], ids=['charge', 'nelect', 'nupdown'])
def test_a_staged_vasp_stage_refuses_a_state_other_than_the_structure_s_before_launching(tmp_path, fe2o, metadata,
                                                                                         options, match):
    molecule = _staged(tmp_path, fe2o, metadata, options)
    assert not molecule.check_convergence() and match in molecule.metadata['qm_error']
    assert molecule.metadata['qm_failed_stage'] == 'final:construction'
    assert not list((tmp_path / 'scratch' / 'molecule' / 'final').iterdir())


@pytest.mark.parametrize('options, match', [({'charge': 0.5}, 'input.charge must be an integer'),
                                            ({'nupdown': 0.5}, 'nupdown 0.5 must be a nonnegative whole number')])
def test_a_staged_vasp_state_no_label_could_record_stops_at_startup(options, match):
    from alframework.qm_interfaces.ase.workflow import validate_ase_workflow_config

    with pytest.raises(ValueError, match=match):
        validate_ase_workflow_config({'stages': [{'name': 'final', 'ASE_calculator': 'ase.calculators.vasp.Vasp',
                                                  'QM_run_command': 'vasp', 'input': options}]})


@pytest.mark.slow
def test_a_vasp_run_that_writes_nothing_never_stores_an_earlier_attempt_s_label(tmp_path, fe2o):
    """A restarted bootstrap builds another structure under the same ID, and a launcher can hide VASP's failure."""
    from tests.helpers.ase_qm import executable

    config = {'QM_run_command': executable(tmp_path, VASP_EXECUTABLE), 'input': {'xc': 'PBE'}}
    assert _label(tmp_path / 'scratch', fe2o, {}, **config).check_convergence()
    moved = fe2o.copy()
    moved.positions[1, 0] += 0.2
    with pytest.raises(FileNotFoundError, match='OUTCAR'):
        _label(tmp_path / 'scratch', moved, {}, **dict(config, QM_run_command='true'))
    assert (tmp_path / 'scratch' / 'molecule.previous-0' / 'OUTCAR').is_file()
