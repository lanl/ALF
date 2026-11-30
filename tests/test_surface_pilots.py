"""Check the chalcogenide reference relaxations and UMA pilots without VASP or UMA weights."""

from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.geometry import get_layers
from ase.io import read, write

from examples.surface_training import relax
from examples.surface_training import uma_pilot as pilot

RUN = Path(relax.__file__).resolve().parent


def buckled(slab, rise):
    """``slab`` with each face's anions moved ``rise / 2`` outward and its cations as far inward."""
    layers, _ = get_layers(slab, (0, 0, 1), tolerance=0.3)
    moved = slab.copy()
    symbols = np.array(slab.get_chemical_symbols())
    for layer, outward in ((layers.max(), 1), (0, -1)):
        for index in np.flatnonzero(layers == layer):
            sign = 1 if symbols[index] in relax.ANIONS else -1
            moved.positions[index, 2] += outward * sign * rise / 2
    return moved


@pytest.mark.parametrize('material, lattice', [('HgTe', 6.46), ('CdSe', 6.05)])
def test_relax_reports_bond_rotation_about_the_surface_chain(material, lattice):
    _, config, entry = relax.materials(RUN)[material]
    slab, _ = relax.bare_slab(RUN, config, entry, RUN / entry['bulk_file'])
    assert relax.surface_relaxation(slab, slab)['top'] == {'anion_above_cation_A': 0.0, 'bond_rotation_deg': 0.0}
    faces = relax.surface_relaxation(slab, buckled(slab, 0.7))
    # Rotation about the [1-10] chain: tan(omega) = buckling / (a / 4).
    expected = np.degrees(np.arctan(0.7 / (lattice / 4)))
    for face in ('top', 'bottom'):
        assert faces[face]['anion_above_cation_A'] == pytest.approx(0.7)
        assert faces[face]['bond_rotation_deg'] == pytest.approx(expected, abs=0.05)


def test_relax_fixes_only_middle_layers():
    _, config, entry = relax.materials(RUN)['CdTe']
    slab, _ = relax.bare_slab(RUN, config, entry, RUN / entry['bulk_file'])
    constraint, n_layers = relax.middle_layers(slab, 3)
    layers, _ = get_layers(slab, (0, 0, 1), tolerance=0.3)
    assert n_layers == 9 and sorted(set(layers[constraint.index])) == [3, 4, 5]
    with pytest.raises(ValueError, match='leaves no free surface'):
        relax.middle_layers(slab, 8)


def test_relax_bulk_uses_the_bulk_settings_and_reads_the_relaxed_cell(tmp_path, monkeypatch):
    from ase.calculators import vasp

    seen = {}

    class ShrinkingVasp(Calculator):
        implemented_properties = ['energy', 'free_energy', 'forces']

        def __init__(self, *, directory, command, **options):
            super().__init__(directory=directory)
            seen.update(options, command=command)

        def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            relaxed = atoms.copy()
            relaxed.set_cell(atoms.cell * 0.99, scale_atoms=True)
            write(Path(self.directory) / 'CONTCAR', relaxed, format='vasp')
            self.results = {'energy': -1.0, 'free_energy': -1.0, 'forces': np.zeros((len(atoms), 3))}

    monkeypatch.setattr(vasp, 'Vasp', ShrinkingVasp)
    args = Namespace(output=tmp_path, materials=['HgTe'], uma=None, dry_run=False, bulk_encut=500.0,
                     bulk_kpts=(10, 10, 10), nsw=100)
    report = {}
    relax.bulk_step(args, RUN, report)
    assert (seen['isif'], seen['encut'], seen['ibrion'], seen['ediffg']) == (3, 500.0, 2, -0.02)
    assert seen['kpts'] == [10, 10, 10] and seen['gamma'] is True and seen['lasph'] is True
    assert seen['command'] == json.loads((RUN / relax.QM_CONFIG).read_text())['QM_run_command']
    initial = read(RUN / 'chalcogenide_bulks' / 'HgTe.extxyz').cell.lengths()
    np.testing.assert_allclose(report['bulk']['HgTe']['lattice_A'], initial * 0.99, rtol=1e-6)
    assert read(tmp_path / 'bulks' / 'HgTe.extxyz').cell.lengths()[0] == pytest.approx(initial[0] * 0.99)


def test_relax_builder_configs_read_the_relaxed_slabs(tmp_path):
    pytest.importorskip('rdkit')
    from alframework.builders.surface_builder import build_surface

    (tmp_path / 'slabs').mkdir()
    for identifier, (_, config, entry) in relax.materials(RUN).items():
        slab, _ = relax.bare_slab(RUN, config, entry, RUN / entry['bulk_file'])
        write(tmp_path / 'slabs' / f'{identifier}_110.extxyz', slab)
    report = {}
    relax.builder_config_step(Namespace(output=tmp_path), RUN, report)
    assert len(report['builder_config']) == len([name for name in relax.BUILDER_CONFIGS if (RUN / name).is_file()])
    for path in report['builder_config']:
        config = json.loads(Path(path).read_text())
        assert not set(relax.BULK_CUTTING) & set(config)
        assert all('slab_file' in material and 'bulk_file' not in material for material in config['materials'])
        atoms = build_surface('mol-boot-0000000001', config, RUN).get_atoms()
        assert np.bincount(atoms.get_tags(), minlength=3)[2] > 0


@pytest.mark.parametrize('mode', sorted(pilot.MODES))
def test_uma_pilot_fine_tunes_each_mode_with_one_schedule(tmp_path, monkeypatch, mode):
    import alframework.ml_interfaces.fine_tuning as fine_tuning

    captured = []
    monkeypatch.setattr(fine_tuning, 'fine_tune_member', lambda settings, *args: captured.append(settings) or True)
    checkpoint = tmp_path / 'uma.pt'
    checkpoint.write_bytes(b'weights')
    pilot.fine_tune_copy(RUN, tmp_path / 'model-00', ['shard.h5'], checkpoint, 'cpu', mode, epochs=30, seed=18)
    settings = captured[-1]
    assert (settings['freeze_backbone'], settings['lora']) == (mode == 'head', mode == 'lora')
    assert (settings['epochs'], settings['steps'], settings['seed'], settings['n_models']) == (30, None, 18, 1)
    if mode != 'full':
        pilot.fine_tune_copy(RUN, tmp_path / 'model-01', ['shard.h5'], checkpoint, 'cpu', mode, ntk=True, steps=5)
        assert (captured[-1]['steps'], captured[-1]['epochs']) == (5, None) and captured[-1]['ntk'] is not None
    else:
        with pytest.raises(ValueError, match='head-only or LoRA'):
            pilot.fine_tune_one_copy(RUN, tmp_path, ['shard.h5'], checkpoint, 5, 'cpu', 'full')


def test_random_control_differs_from_the_alf_arm_only_in_acquisition_and_run_paths():
    from alframework.samplers.acquisition import acquisition_settings

    def load(name):
        return json.loads((RUN / name).read_text())

    def without_run_paths(config):
        return {key: value for key, value in config.items()
                if not (isinstance(value, str) and 'chalcogenide_oc25' in value)}

    alf, control = load('master_chalcogenide_uma.json'), load('master_chalcogenide_uma_random.json')
    assert control.pop('sampler_config_path') == 'sampler_chalcogenide_uma_random.json'
    alf.pop('sampler_config_path')
    assert without_run_paths(alf) == without_run_paths(control)
    assert all('chalcogenide_oc25_random' in value for value in control.values()
               if isinstance(value, str) and 'chalcogenide_oc25' in value)
    alf_sampler, random_sampler = load('sampler_chalcogenide_uma.json'), load('sampler_chalcogenide_uma_random.json')
    random_acquisition = acquisition_settings(random_sampler)
    assert random_acquisition['strategy'] == 'random' and random_acquisition['eligibility'] == []
    assert random_acquisition['selection'] == acquisition_settings(alf_sampler)['selection']
    for sampler in (alf_sampler, random_sampler):
        sampler.pop('acquisition'), sampler.pop('meta_dir')
    assert alf_sampler == random_sampler
