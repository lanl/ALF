"""Relax the chalcogenide references at the labels' level of theory, before building adslabs.

``bulk`` relaxes each material's conventional cell (``ISIF 3``) at 500 eV to avoid Pulay stress, with a
dense Γ-centered mesh and ``EDIFFG -0.02``, as OC25 relaxed its bulks. ``slab`` cuts a bare (110) slab
from each relaxed cell with the example's builder settings, fixes its middle layers, and relaxes both
faces at fixed cell (``ISIF 2``) with the label settings; it reports each face's buckling and bond-rotation
angle. ``ligand`` relaxes each adsorbate SMILES in a box at Γ. ``builder-config`` writes builder configs
that read the relaxed slabs as ``slab_file``.

Every step uses ``vasp_chalcogenide.json``'s settings and command, can start from a UMA relaxation
(``--uma CHECKPOINT``) to save DFT ionic steps, and with ``--dry-run`` only writes the VASP inputs.
Results go under the output directory: ``bulks/``, ``slabs/``, ``ligands/``, the VASP directories under
``vasp/``, and ``report.json``.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from ase.io import read, write

HERE = Path(__file__).resolve().parent
QM_CONFIG = 'vasp_chalcogenide.json'
BUILDER_CONFIGS = ('builder_chalcogenide.json', 'builder_chalcogenide_holdout.json')
CATIONS, ANIONS = {'Cd', 'Hg', 'Zn'}, {'S', 'Se', 'Te'}
# A prepared slab sets its own lateral size and termination, so the builder refuses these with slab_file.
BULK_CUTTING = ('target_a_A', 'target_b_A', 'min_in_plane_A', 'min_a_A', 'min_b_A', 'max_a_A', 'max_b_A',
                'slab_symmetry', 'allow_independent_terminations', 'protected_bonds')
RELAX = dict(ibrion=2, ediffg=-0.02)


def read_json(path):
    return json.loads(Path(path).read_text())


def materials(run):
    """Every material in the example's training and holdout builder configs, by id."""
    found = {}
    for name in BUILDER_CONFIGS:
        path = run / name
        if path.is_file():
            config = read_json(path)
            for material in config['materials']:
                found[material['id']] = (name, config, material)
    return found


def label_settings(run):
    qm = read_json(run / QM_CONFIG)
    return qm, {key: value for key, value in qm['input'].items() if key not in ('nsw', 'ibrion')}


def run_vasp(atoms, directory, command, inputs, dry_run):
    """Relax ``atoms`` with VASP in ``directory``. Returns the relaxed structure and energy, or the input."""
    from ase.calculators.vasp import Vasp

    directory.mkdir(parents=True, exist_ok=True)
    calculator = Vasp(directory=str(directory), command=command, **inputs)
    if dry_run:
        calculator.write_input(atoms)
        return atoms, None
    atoms = atoms.copy()
    atoms.calc = calculator
    energy = atoms.get_potential_energy()
    relaxed = read(directory / 'CONTCAR', format='vasp')
    relaxed.set_constraint(atoms.constraints)
    return relaxed, float(energy)


def uma_prerelax(atoms, checkpoint, task, device, *, cell=False, fmax=0.05, steps=300):
    """A cheaper starting point for VASP; the final geometry is always DFT's."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    atoms = atoms.copy()
    atoms.calc = FAIRChemCalculator(load_predict_unit(str(checkpoint), device=device), task_name=task)
    BFGS(FrechetCellFilter(atoms) if cell else atoms, logfile=None).run(fmax=fmax, steps=steps)
    atoms.calc = None
    return atoms


def bulk_step(args, run, report):
    qm, settings = label_settings(run)
    for identifier, (_, _, material) in sorted(materials(run).items()):
        if args.materials and identifier not in args.materials:
            continue
        atoms = read(run / material['bulk_file'])
        if args.uma:
            atoms = uma_prerelax(atoms, args.uma, args.uma_task, args.device, cell=True)
        inputs = dict(settings, **RELAX, isif=3, encut=args.bulk_encut, ediff=1e-6, nsw=args.nsw,
                      kpts=list(args.bulk_kpts), gamma=True)
        relaxed, energy = run_vasp(atoms, args.output / 'vasp' / 'bulk' / identifier, qm['QM_run_command'], inputs,
                                   args.dry_run)
        (args.output / 'bulks').mkdir(parents=True, exist_ok=True)
        write(args.output / 'bulks' / f'{identifier}.extxyz', relaxed)
        lengths = relaxed.cell.lengths()
        report.setdefault('bulk', {})[identifier] = {
            'energy_eV': energy, 'lattice_A': [float(x) for x in lengths], 'cubic_a_A': float(np.mean(lengths)),
            'input_lattice_A': [float(x) for x in atoms.cell.lengths()], 'encut': args.bulk_encut,
            'kpts': list(args.bulk_kpts), 'dry_run': args.dry_run}


def bare_slab(run, config, material, bulk_file):
    """The example's (110) slab cut from ``bulk_file``, with no adsorbate and nothing frozen."""
    from alframework.builders.surface_builder import build_surface

    settings = copy.deepcopy(config)
    settings['fixed_bottom_depth_A'] = 0
    settings.pop('fixed_bottom_layers', None)
    settings['materials'] = [dict(material, bulk_file=str(bulk_file), adsorbates=[])]
    molecule = build_surface(f'relax-{material["id"]}', settings, run)
    atoms = molecule.get_atoms()
    atoms.set_constraint()
    return atoms, molecule.get_metadata()


def middle_layers(atoms, count):
    from ase.constraints import FixAtoms
    from ase.geometry import get_layers

    layers, heights = get_layers(atoms, (0, 0, 1), tolerance=0.3)
    if count >= len(heights) - 1:
        raise ValueError(f'Fixing {count} of {len(heights)} layers leaves no free surface on both faces.')
    first = (len(heights) - count) // 2
    fixed = np.flatnonzero((layers >= first) & (layers < first + count))
    return FixAtoms(indices=fixed), len(heights)


def surface_relaxation(initial, relaxed):
    """Buckling and bond rotation of each face, from the bare slab's outermost layer.

    On a zinc-blende (110) face, cations and anions form zigzag chains along [1-10]. The buckling is how far
    each anion sits outward of its nearest cation. The bond rotation is the tilt of that bond about the
    chain axis, tan(omega) = buckling / (the bond's in-plane component across the chain), which is a/4 on
    the bulk-cut face, as the (110) literature defines it.
    """
    from ase.geometry import find_mic, get_layers

    layers, _ = get_layers(initial, (0, 0, 1), tolerance=0.3)
    symbols = np.array(initial.get_chemical_symbols())
    faces = {}
    for face, layer, outward in (('top', layers.max(), 1.0), ('bottom', 0, -1.0)):
        members = np.flatnonzero(layers == layer)
        cations = [i for i in members if symbols[i] in CATIONS]
        anions = [i for i in members if symbols[i] in ANIONS]
        if len(cations) < 2 or not anions:
            continue
        # The chain runs along the shortest cation-cation vector within the surface layer.
        pairs, _ = find_mic(initial.positions[cations[1:]] - initial.positions[cations[0]], initial.cell, initial.pbc)
        chain = pairs[np.argmin(np.linalg.norm(pairs, axis=1))][:2]
        chain /= np.linalg.norm(chain)
        rows = []
        for cation in cations:
            vectors, _ = find_mic(relaxed.positions[anions] - relaxed.positions[cation], relaxed.cell, relaxed.pbc)
            bond = vectors[np.argmin(np.linalg.norm(vectors, axis=1))]
            across = bond[:2] - np.dot(bond[:2], chain) * chain
            rise = outward * bond[2]
            rows.append((rise, np.degrees(np.arctan2(rise, np.linalg.norm(across)))))
        rise, angle = np.mean(rows, axis=0)
        faces[face] = {'anion_above_cation_A': float(rise), 'bond_rotation_deg': float(angle)}
    return faces


def slab_step(args, run, report):
    from alframework.qm_interfaces.ase.vasp import vasp_input_for_structure

    qm, settings = label_settings(run)
    for identifier, (_, config, material) in sorted(materials(run).items()):
        if args.materials and identifier not in args.materials:
            continue
        bulk_file = args.output / 'bulks' / f'{identifier}.extxyz'
        if not bulk_file.is_file():
            raise FileNotFoundError(f'Relax the bulk first: {bulk_file} is missing.')
        initial, metadata = bare_slab(run, config, material, bulk_file)
        constraint, n_layers = middle_layers(initial, args.fixed_middle_layers)
        atoms = initial.copy()
        atoms.set_constraint(constraint)
        if args.uma:
            atoms = uma_prerelax(atoms, args.uma, args.uma_task, args.device)
            atoms.set_constraint(constraint)
        inputs = dict(vasp_input_for_structure(atoms, dict(qm, input=settings), metadata), **RELAX, isif=2,
                      nsw=args.nsw)
        relaxed, energy = run_vasp(atoms, args.output / 'vasp' / 'slab' / identifier, qm['QM_run_command'], inputs,
                                   args.dry_run)
        (args.output / 'slabs').mkdir(parents=True, exist_ok=True)
        saved = relaxed.copy()
        saved.set_constraint()
        write(args.output / 'slabs' / f'{identifier}_110.extxyz', saved)
        report.setdefault('slab', {})[identifier] = {
            'energy_eV': energy, 'atoms': len(saved), 'layers': n_layers, 'fixed_middle_layers': args.fixed_middle_layers,
            'kpts': [int(k) for k in inputs['kpts']], 'cell_A': [float(x) for x in saved.cell.lengths()],
            'faces': None if args.dry_run else surface_relaxation(initial, relaxed), 'dry_run': args.dry_run}


def ligand_step(args, run, report):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms

    qm, settings = label_settings(run)
    smiles = sorted({adsorbate['smiles'] for _, _, material in materials(run).values()
                     for adsorbate in material.get('adsorbates', [])})
    for text in smiles:
        molecule = Chem.AddHs(Chem.MolFromSmiles(text))
        AllChem.EmbedMolecule(molecule, randomSeed=17)
        AllChem.MMFFOptimizeMolecule(molecule)
        atoms = Atoms([atom.GetSymbol() for atom in molecule.GetAtoms()],
                      positions=molecule.GetConformer().GetPositions(), cell=[args.box] * 3, pbc=True)
        atoms.center()
        if args.uma:
            atoms = uma_prerelax(atoms, args.uma, args.uma_task, args.device)
        inputs = dict(settings, **RELAX, isif=2, nsw=args.nsw, kpts=[1, 1, 1], gamma=True)
        name = text.replace('/', '_')
        relaxed, energy = run_vasp(atoms, args.output / 'vasp' / 'ligand' / name, qm['QM_run_command'], inputs,
                                   args.dry_run)
        (args.output / 'ligands').mkdir(parents=True, exist_ok=True)
        write(args.output / 'ligands' / f'{name}.extxyz', relaxed)
        report.setdefault('ligand', {})[text] = {'energy_eV': energy, 'box_A': args.box, 'dry_run': args.dry_run}


def builder_config_step(args, run, report):
    """Builder configs that read the relaxed slabs, beside the originals."""
    for name in BUILDER_CONFIGS:
        path = run / name
        if not path.is_file():
            continue
        config = read_json(path)
        for key in BULK_CUTTING:
            config.pop(key, None)
        for material in config['materials']:
            slab = (args.output / 'slabs' / f'{material["id"]}_110.extxyz').resolve()
            if not slab.is_file():
                raise FileNotFoundError(f'Relax the slab first: {slab} is missing.')
            material.pop('bulk_file')
            material['slab_file'] = str(slab)
        output = args.output / name.replace('.json', '_relaxed.json')
        output.write_text(json.dumps(config, indent=2) + '\n')
        report.setdefault('builder_config', []).append(str(output))


STEPS = {'bulk': bulk_step, 'slab': slab_step, 'ligand': ligand_step, 'builder-config': builder_config_step}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=sorted(STEPS))
    parser.add_argument('output', type=Path, help='Directory for bulks/, slabs/, ligands/, vasp/, and report.json.')
    parser.add_argument('--run', type=Path, default=HERE, help="The surface_training example directory.")
    parser.add_argument('--materials', nargs='+', help='Only these material ids (default: every material).')
    parser.add_argument('--uma', type=Path, help='UMA checkpoint for a pre-relaxation before VASP.')
    parser.add_argument('--uma-task', default='oc25')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dry-run', action='store_true', help='Write the VASP inputs without running VASP.')
    parser.add_argument('--nsw', type=int, default=200, help='Maximum ionic steps per relaxation.')
    parser.add_argument('--bulk-encut', type=float, default=500.0)
    parser.add_argument('--bulk-kpts', type=int, nargs=3, default=(10, 10, 10))
    parser.add_argument('--fixed-middle-layers', type=int, default=3)
    parser.add_argument('--box', type=float, default=20.0, help='Cubic box edge for gas-phase ligands, in Å.')
    args = parser.parse_args()
    run = args.run.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / 'report.json'
    report = read_json(report_path) if report_path.is_file() else {}
    STEPS[args.step](args, run, report)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
