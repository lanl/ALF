"""Build nonperiodic coordination complexes from a weighted pool of Architector inputs.

ALF draws an entry and chooses a conformer using the builder seed and molecule ID. A separate interpreter
imports the optional Architector package, so its Open Babel and xTB bindings can use a different Python version.
"""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ase import Atoms
import numpy as np

from alframework.builders.rng import builder_seed, seeded_rng
from alframework.tools.config import finite_float, integer
from alframework.tools.label_validation import validate_geometry
from alframework.tools.molecules import MoleculesObject, checked_state
from alframework.tools.tasks import alf_task


def _ligand_name(ligand, where):
    """A native Architector ligand name or the SMILES whose atom indices specify the donors."""
    if isinstance(ligand, dict) and 'smiles' in ligand:
        indices = ligand.get('coordList')
        if not isinstance(indices, list) or not indices:
            raise ValueError(f'{where} needs smiles and a nonempty coordList. Received {ligand!r}.')
        pairs = isinstance(indices[0], list)
        for item in indices:
            if pairs:
                if not isinstance(item, list) or len(item) != 2:
                    raise ValueError(f'{where}.coordList needs pairs of atom and site indices. Received {indices!r}.')
                for index in item:
                    integer(index, f'{where}.coordList', minimum=0)
            else:
                integer(item, f'{where}.coordList', minimum=0)
        name = ligand['smiles']
    else:
        name = ligand.get('name') if isinstance(ligand, dict) else ligand
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'{where} needs a ligand name or smiles and coordList. Received {ligand!r}.')
    return name


def _settings(config):
    unknown = set(config) - {'complexes', 'conformer', 'vacuum_A', 'seed', 'architector_python'}
    if unknown:
        raise ValueError(f'Unknown metal complex builder settings {sorted(unknown)}. Put native options in parameters.')
    seed = builder_seed(config)
    choice = config.get('conformer', 'lowest')
    if choice not in ('lowest', 'random'):
        raise ValueError(f"conformer must be 'lowest' or 'random'. Received {choice!r}.")
    vacuum = finite_float(config.get('vacuum_A', 10.0), 'vacuum_A', minimum=0, unit='in Å')
    python = config.get('architector_python', sys.executable)
    if not isinstance(python, str) or not python.strip():
        raise ValueError(f'architector_python must name a Python executable. Received {python!r}.')
    if Path(python).name != python:
        python = str(Path(python).expanduser().absolute())
    entries = config.get('complexes')
    if not isinstance(entries, list) or not entries:
        raise ValueError(f'complexes must list at least one Architector input. Received {entries!r}.')
    weights, ligand_names = [], []
    for index, entry in enumerate(entries):
        where = f'complexes[{index}]'
        if not isinstance(entry, dict) or set(entry) - {'name', 'weight', 'core', 'ligands', 'parameters'}:
            raise ValueError(f'{where} takes core, ligands, parameters, name and weight. Received {entry!r}.')
        core = entry.get('core')
        metal = core.get('metal', core.get('smiles')) if isinstance(core, dict) else None
        if not isinstance(metal, str) or not metal.strip():
            raise ValueError(f'{where} needs core.metal or core.smiles. Received {core!r}.')
        if 'name' in entry and (not isinstance(entry['name'], str) or not entry['name'].strip()):
            raise ValueError(f"{where}.name must be a nonempty string. Received {entry['name']!r}.")
        ligands = entry.get('ligands', [])
        if not isinstance(ligands, list):
            raise ValueError(f'{where}.ligands must be a list of Architector ligands. Received {ligands!r}.')
        ligand_names.append([_ligand_name(ligand, f'{where}.ligands[{i}]') for i, ligand in enumerate(ligands)])
        parameters = entry.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ValueError(f'{where}.parameters must be a dictionary. Received {parameters!r}.')
        for key, minimum in (('full_charge', None), ('full_spin', 0)):
            if parameters.get(key) is not None:
                integer(parameters[key], f'{where}.parameters.{key}', minimum=minimum)
        if parameters.get('seed') is not None:
            integer(parameters['seed'], f'{where}.parameters.seed', minimum=0, maximum=2**32 - 1)
        # CREST replaces the energy and MOL2 string but leaves ase_atoms at the pre-CREST geometry.
        crest_sampling = parameters.get('crest_sampling', False)
        if crest_sampling is not False:
            raise ValueError(f'{where}.parameters.crest_sampling must be false or omitted to keep ASE geometries '
                             f'and energies consistent. Received {crest_sampling!r}.')
        weights.append(finite_float(entry.get('weight', 1), f'{where}.weight', positive=True))
    weights = np.asarray(weights) / max(weights)
    return seed, choice, vacuum, python, weights / weights.sum(), ligand_names


def validate_metal_complex_config(config, master_config=None):
    """Check all pool entries at startup, including the ones a first trial draw would miss."""
    _settings(config)


def _run_architector(python, request, draw):
    """Run one build in a private directory. Only the builder worker needs the selected interpreter."""
    script = Path(__file__).with_name('_architector.py')
    # Keep the ALF environment's PYTHONPATH out of a separately configured interpreter.
    command = [python, str(script)] if python == sys.executable else [python, '-E', str(script)]
    with TemporaryDirectory() as directory:
        try:
            process = subprocess.run(command, cwd=directory, input=json.dumps([request, draw]),
                                     text=True, stderr=subprocess.PIPE)
        except OSError as error:
            raise ValueError(f'Cannot start architector_python {python!r} on the worker. {error}') from error
        result = Path(directory, 'result.json')
        if process.returncode or not result.is_file():
            raise RuntimeError(f'Architector produced no result with {python!r} (exit {process.returncode}). '
                               f'{process.stderr.strip()}')
        if process.stderr:
            sys.stderr.write(process.stderr)
        data = json.loads(result.read_text())
    if 'import_error' in data:
        raise ImportError(f"Architector could not load in {python!r}. {data['import_error']}. "
                          "Set architector_python to an environment with Architector, Open Babel and xTB.")
    return data


def build_metal_complex(moleculeid, builder_config):
    """Draw an input and return a fresh molecule with the complex's total charge and spin multiplicity."""
    seed, choice, vacuum, python, weights, ligand_names = _settings(builder_config)
    rng = seeded_rng(seed, moleculeid)
    index = int(rng.choice(len(weights), p=weights))
    entry = builder_config['complexes'][index]
    core, ligands = entry['core'], entry.get('ligands', [])
    parameters = dict(entry.get('parameters', {}))
    parameters.setdefault('seed', int(rng.integers(2**32)))
    request = {'core': core, 'ligands': ligands, 'parameters': parameters}
    result = _run_architector(python, request, rng.random() if choice == 'random' else None)
    atoms = Atoms(numbers=result['numbers'], positions=result['positions'])
    validate_geometry(atoms)
    if vacuum:
        atoms.center(vacuum=vacuum / 2)
    unpaired = integer(result['unpaired'], 'Architector calc_n_unpaired_electrons', minimum=0)
    charge, mult = checked_state(atoms.numbers, result['charge'], unpaired + 1)
    # Architector can adjust the requested spin to fit the number of electrons.
    for key, value in (('full_charge', charge), ('full_spin', unpaired)):
        requested = parameters.get(key)
        if requested is not None and requested != value:
            raise ValueError(f'complexes[{index}].parameters.{key} requested {requested}, but Architector returned '
                             f'{value}. Check the charge and number of unpaired electrons.')
    report = {'complex': entry.get('name', core.get('metal', core.get('smiles'))), 'index': index,
              'conformer': result['conformer'], 'conformers': result['conformers'], 'metal_ox': result['metal_ox'],
              'seed': parameters['seed'], 'ligands': ligand_names[index]}
    molecule = MoleculesObject(atoms, moleculeid)
    molecule.update_metadata({'metal_complex_builder': report, 'charge': charge, 'mult': mult,
                              'vacuum_axes': ['a', 'b', 'c']})
    return molecule


@alf_task('builder', validate_config=validate_metal_complex_config)
def metal_complex_builder_task(moleculeid, builder_config):
    """Build one coordination complex with Architector."""
    return build_metal_complex(moleculeid, builder_config)
