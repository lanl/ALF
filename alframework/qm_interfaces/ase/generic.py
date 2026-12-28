"""Label one structure with any ASE calculator, and the checks shared by the ASE tasks.

A QM configuration names the calculator class in ``ASE_calculator`` and gives its constructor options either in
``input`` or, as older configurations do, beside the ALF settings. ALF checks the configuration once at startup,
then gives every label a fresh calculator, a fresh scratch directory and a copy of the molecule's geometry.

Profile-based calculators (ASE's ``GenericFileIOCalculator`` subclasses, such as Quantum ESPRESSO, ABINIT and
FHI-aims) get a profile built from ``QM_run_command`` and the options in ``profile``, such as ``pseudo_dir``.
"""
from copy import deepcopy
import glob
import inspect
import os
from pathlib import Path
import shutil
import stat

import ase
import numpy as np
from ase.calculators.calculator import BaseCalculator, all_changes
from ase.data import chemical_symbols

from alframework.tools.label_sources import LABEL_SOURCE
from alframework.tools.label_validation import validate_geometry, validate_label
from alframework.tools.molecules import MoleculesObject, checked_state
from alframework.tools.config import finite_float, load_module_from_config
from alframework.tools.tasks import alf_task
from .kpoints import CELL_SPACING

# QM_config keys that are ALF settings, never calculator options.
ALF_SETTINGS = {'ASE_calculator', 'QM_run_command', 'batching', 'input', 'initial_magnetic_moments',
                'remove_scratch_on_success', 'profile', 'kpoint_spacing_A_inv'}
# Calculator options ALF sets itself for every label.
RESERVED_OPTIONS = ALF_SETTINGS | {'atoms', 'directory', 'command', 'profile'}
PROPERTY_SCOPES = ('system', 'atomic', 'pair_atomic')
# What a molecule's metadata can say about its electronic state.
STATE_KEYS = ('charge', 'mult')
ERROR_KEYS = ('qm_error', 'qm_error_type', 'qm_failed_stage')
#: The exact PLAMS calculator whose settings ALF manages.
AMS_CALCULATOR = 'scm.plams.interfaces.adfsuite.ase_calculator.AMSCalculator'


def _state(atoms, charge, mult):
    """The charge and multiplicity for a molecular calculation: the atoms' own, else the configured ones."""
    if atoms.pbc.any():
        raise ValueError('The ORCA and Q-Chem tasks label nonperiodic molecules only.')
    return checked_state(atoms.numbers, atoms.info.get('charge', charge), atoms.info.get('mult', mult))


def _check_state_reaches(calculator_class, backend, atoms):
    """Refuse a charged or open-shell structure for one of ASE's own calculators, which ignore ``atoms.info``.

    ALF's backends apply the structure's state (ORCA, Q-Chem, AMS, Quantum ESPRESSO) or compare it with the one ``input``
    runs (VASP); other packages' calculators get it in ``atoms.info`` and may read it there.
    """
    if backend is not None or not calculator_class.__module__.startswith('ase.calculators.'):
        return
    charge, mult = atoms.info.get('charge', 0), atoms.info.get('mult', 1)
    if charge != 0 or mult != 1:
        raise ValueError(f'The structure has charge {charge} and multiplicity {mult}, which ALF cannot pass to '
                         f'{calculator_class.__name__}. Label it with ORCA, Q-Chem, AMS or Quantum ESPRESSO, with '
                         'VASP through VASP_ase_calculator_task, or with a calculator that reads atoms.info.')


def _backend(calculator_class):
    """ALF's settings module for a supported calculator class, or None.

    Only those exact classes get ALF's settings; a subclass is someone's own calculator and is left alone.
    """
    if calculator_class.__module__ == 'scm.plams.interfaces.adfsuite.ase_calculator':
        from scm.plams.interfaces.adfsuite.ase_calculator import AMSCalculator
        if calculator_class is AMSCalculator:
            from . import ams
            return ams
    if calculator_class.__module__ == 'ase.calculators.orca':
        from ase.calculators.orca import ORCA
        if calculator_class is ORCA:
            from . import orca
            return orca
    if calculator_class.__module__ == 'ase.calculators.qchem':
        from ase.calculators.qchem import QChem
        if calculator_class is QChem:
            from . import qchem
            return qchem
    if calculator_class.__module__ == 'ase.calculators.espresso':
        from ase.calculators.espresso import Espresso
        if calculator_class is Espresso:
            from . import espresso
            return espresso
    if calculator_class.__module__ == 'ase.calculators.vasp.vasp':
        from ase.calculators.vasp import Vasp
        if calculator_class is Vasp:
            from . import vasp
            return vasp
    return None


def _is_profile_based(calculator_class):
    try:
        from ase.calculators.genericfileio import GenericFileIOCalculator
    except ImportError:
        return False
    return issubclass(calculator_class, GenericFileIOCalculator)


def _profile_class(calculator_class):
    """The one ``BaseProfile`` subclass defined beside a profile-based calculator, such as ``EspressoProfile``."""
    import sys
    from ase.calculators.genericfileio import BaseProfile
    module = sys.modules[calculator_class.__module__]
    found = [value for value in vars(module).values()
             if isinstance(value, type) and issubclass(value, BaseProfile) and value.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError(f'Found no single profile class for {calculator_class.__name__}; '
                         'write a calculator that takes QM_run_command instead.')
    return found[0]


def _profile_options(config, calculator_class, command):
    """``profile``: options for a profile-based calculator's profile, besides its command, such as ``pseudo_dir``."""
    options = config.get('profile')
    if not _is_profile_based(calculator_class):
        if options is not None:
            raise ValueError(f'profile applies only to profile-based calculators, not {calculator_class.__name__}.')
        return None
    options = {} if options is None else options
    if not isinstance(options, dict) or any(not isinstance(key, str) for key in options):
        raise ValueError('profile must map option names to values.')
    if command is None:
        raise ValueError(f'{calculator_class.__name__} needs QM_run_command naming the program or a wrapper.')
    profile_class = _profile_class(calculator_class)
    parameters = inspect.signature(profile_class).parameters
    if 'command' in options:
        raise ValueError('Give the command in QM_run_command, not in profile.')
    takes_any = any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())
    unknown = set() if takes_any else set(options) - set(parameters)
    if unknown:
        raise ValueError(f'Unknown {profile_class.__name__} options: {sorted(unknown)}.')
    required = {name for name, parameter in parameters.items()
                if parameter.default is parameter.empty and name not in ('self', 'command')
                and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)}
    missing = required - set(options)
    if missing:
        raise ValueError(f'{profile_class.__name__} needs profile options {sorted(missing)}.')
    return options


def _calculator_options(config):
    """The calculator's constructor options: ``input``, or every key that isn't an ALF setting."""
    flat = set(config) - ALF_SETTINGS
    if 'input' not in config:
        options = {key: config[key] for key in flat}
    elif not isinstance(config['input'], dict):
        raise TypeError('QM_config input must be a dictionary.')
    elif flat:
        raise ValueError(f'Do not mix input with flat calculator options: {sorted(flat)}.')
    else:
        options = config['input']
    reserved = RESERVED_OPTIONS.intersection(options)
    if reserved:
        raise ValueError(f'Reserved calculator options: {sorted(reserved)}.')
    label = options.get('label')
    if label is not None and (not isinstance(label, str) or not label or Path(label).name != label):
        raise ValueError('Calculator label must be a filename without a directory.')
    return options


def _run_command(config):
    """``QM_run_command``: a nonempty string, or None for calculators that run in this process."""
    command = config.get('QM_run_command')
    if command is not None and (not isinstance(command, str) or not command.strip()):
        raise ValueError('QM_run_command must be a nonempty string or null.')
    return command


def configured_moments(config, options):
    """``initial_magnetic_moments``: a starting moment in Bohr magnetons for each listed element, or None.

    ASE calculators take initial moments per atom, so a fixed list only fits one structure size. ALF sets each
    atom's moment from its element instead, and elements left out start at zero. ``options`` are the calculator's,
    which can't give moments too.
    """
    moments = config.get('initial_magnetic_moments')
    if moments is None:
        return None
    if not isinstance(moments, dict) or not moments:
        raise ValueError('initial_magnetic_moments must map element symbols to moments.')
    for symbol, moment in moments.items():
        if symbol not in chemical_symbols[1:]:
            raise ValueError(f'initial_magnetic_moments has an unknown element: {symbol!r}.')
        if isinstance(moment, bool) or not isinstance(moment, (int, float)) or not np.isfinite(moment):
            raise ValueError(f'The initial magnetic moment for {symbol} must be a finite number.')
    if options.get('magmom') is not None:
        raise ValueError('Give initial magnetic moments per element in initial_magnetic_moments, '
                         'or per atom in input magmom, not both.')
    return {symbol: float(moment) for symbol, moment in moments.items()}


def _remove_scratch(config):
    """``remove_scratch_on_success``: delete a molecule's scratch directory once its label is good."""
    remove = config.get('remove_scratch_on_success', False)
    if not isinstance(remove, bool):
        raise ValueError('remove_scratch_on_success must be true or false.')
    return remove


def _check_properties(properties, calculator_class):
    """Each property needs ``[dataset, scope, multiplier]``, and the calculator must say it computes it."""
    if not isinstance(properties, dict) or not properties:
        raise ValueError('properties_list must be a nonempty dictionary.')
    for key, schema in properties.items():
        if not isinstance(key, str) or not key or not isinstance(schema, (list, tuple)) or len(schema) != 3:
            raise ValueError('Each property needs a name and [dataset, scope, multiplier].')
        dataset, scope, multiplier = schema
        if (not isinstance(dataset, str) or not dataset or not isinstance(scope, str)
                or scope.lower() not in PROPERTY_SCOPES or not np.isfinite(float(multiplier))):
            raise ValueError(f'Invalid property schema for {key!r}.')
    advertised = getattr(calculator_class, 'implemented_properties', None)
    if isinstance(advertised, (list, tuple, set, frozenset)):
        missing = set(properties) - set(advertised)
        if missing:
            raise ValueError(f'{calculator_class.__name__} does not implement {sorted(missing)}.')


def _configuration(QM_config, properties=None):
    """Check a QM configuration and return ``(calculator class, options, command, moments)``; nothing runs."""
    if not isinstance(QM_config, dict):
        raise TypeError('QM_config must be a dictionary.')
    config = deepcopy(QM_config)
    if not isinstance(config.get('ASE_calculator'), str) or not config['ASE_calculator'].strip():
        raise ValueError('ASE_calculator must name a calculator class.')
    options = _calculator_options(config)
    command = _run_command(config)
    moments = configured_moments(config, options)
    _remove_scratch(config)
    try:
        calculator_class = load_module_from_config(config, 'ASE_calculator')
    except ImportError as error:
        if config['ASE_calculator'] == AMS_CALCULATOR:
            from . import ams
            raise ImportError(ams.INSTALL) from error
        raise
    if not isinstance(calculator_class, type) or not issubclass(calculator_class, BaseCalculator):
        raise TypeError('ASE_calculator must be an ASE BaseCalculator subclass.')
    if properties is not None:
        _check_properties(properties, calculator_class)
    # A class ALF has a backend for gets ALF's checks; any other class may provide its own.
    backend = _backend(calculator_class)
    if getattr(backend, 'SPIN_FROM_MULTIPLICITY', False) and moments is not None:
        raise ValueError(f'{calculator_class.__name__} takes the spin state from the multiplicity. '
                         f'Remove initial_magnetic_moments = {config["initial_magnetic_moments"]!r}.')
    validate = backend.validate_config if backend else getattr(calculator_class, 'validate_alf_config', None)
    if validate is not None:
        validate(options, command, properties)
    _profile_options(config, calculator_class, command)
    if config.get(CELL_SPACING) is not None:
        if not getattr(backend, 'KPOINT_SPACING', False):
            raise ValueError(f'{CELL_SPACING} applies to Quantum ESPRESSO here, and to VASP through '
                             'VASP_ase_calculator_task; give other calculators their k-points in input.')
        finite_float(config[CELL_SPACING], CELL_SPACING, positive=True, unit='in 1/Å')
        if any(options.get(key) is not None for key in ('kpts', 'kspacing')):
            raise ValueError(f'{CELL_SPACING} cannot be combined with kpts or kspacing.')
    return calculator_class, options, command, moments


def ase_label_source(labeler, calculator, options, moments=None):
    """The label source an ASE task records: the task, the calculator and its method settings.

    Only settings that are the same for every label go in, so a shard records one source per configuration;
    the command, which names a machine's paths, is left out.
    """
    source = {'labeler': labeler, 'calculator': calculator, 'ase_version': ase.__version__,
              'input': deepcopy(options)}
    if moments is not None:
        source['initial_magnetic_moments'] = deepcopy(moments)
    return source


def method_record(config):
    """The calculator and the settings that set what its labels mean, as JSON: the configured ``ASE_calculator``,
    its options without those that only set how it runs (a backend's ``method_options``, such as Q-Chem's ``np``),
    ``initial_magnetic_moments`` and ``kpoint_spacing_A_inv``. ``QM_run_command``, ``profile`` and ALF's own
    settings name machines and files, so they're left out."""
    import json

    calculator_class, options, _, moments = _configuration(config)
    backend = _backend(calculator_class)
    method = backend.method_options(deepcopy(options)) if hasattr(backend, 'method_options') else options
    record = {'calculator': config['ASE_calculator'].strip(), 'input': method}
    if moments is not None:
        record['initial_magnetic_moments'] = moments
    if config.get(CELL_SPACING) is not None:
        record[CELL_SPACING] = config[CELL_SPACING]
    return json.loads(json.dumps(record, sort_keys=True, default=str))


def normalize_stored_method(method):
    """Read earlier ASE records that kept the original capitalization of PLAMS keywords."""
    if not isinstance(method, dict):
        return method
    result = deepcopy(method)
    for stage in result.get('stages', [result]):
        if stage.get('calculator') == AMS_CALCULATOR:
            from . import ams
            settings = stage.get('input', {}).get('settings', {})
            if 'input' in settings:
                settings['input'] = ams.method_keys(settings['input'])
    return result


def ase_label_settings(QM_config):
    """What sets an ``ase_calculator_task`` label's meaning, for :mod:`alframework.tools.label_settings`: its
    :func:`method_record`, as ``ase_method``. It comes from the configuration itself, so it counts as explicit."""
    return {'ase_method': method_record(QM_config)}, {'ase_method'}


def validate_ase_config(QM_config, master_config=None):
    """Check generic ASE configuration at coordinator startup, without executing QM."""
    _configuration(QM_config, (master_config or {}).get('properties_list'))


def _calculator(calculator_class, atoms, directory, options, command, profile_options=None):
    """A fresh calculator writing into ``directory``."""
    backend = _backend(calculator_class)
    if hasattr(backend, 'create_calculator'):
        return backend.create_calculator(atoms, directory, options, command)
    if _is_profile_based(calculator_class):
        profile = _profile_class(calculator_class)(command=command, **(profile_options or {}))
        return calculator_class(profile=profile, directory=directory, **options)
    kwargs = dict(options, directory=directory)
    # Newer profile-based calculators don't take atoms in their constructor.
    if 'atoms' in inspect.signature(calculator_class).parameters:
        kwargs['atoms'] = atoms
    if command is not None:
        kwargs['command'] = command
    return calculator_class(**kwargs)


def fresh_scratch_directory(directory):
    """Create an empty scratch directory, moving aside one left by an earlier attempt at this structure.

    A restarted finite bootstrap rebuilds the IDs it didn't finish, and a crashed run may have
    started their calculations. Their files are kept, beside the new directory.
    """
    if os.path.isdir(directory):
        attempt = 0
        while os.path.exists(f'{directory}.previous-{attempt}'):
            attempt += 1
        os.rename(directory, f'{directory}.previous-{attempt}')
        print(f'Warning: {directory} already existed, from an earlier attempt at this structure; '
              f'moved it to {directory}.previous-{attempt}.', flush=True)
    os.makedirs(directory)


def molecule_directory(molecule_object, scratch):
    """Resolve a molecule's scratch directory without allowing path traversal."""
    moleculeid = molecule_object.get_moleculeid()
    if not moleculeid or moleculeid in ('.', '..') or Path(moleculeid).name != moleculeid:
        raise ValueError('Molecule ID must be a filename without a directory.')
    return str(Path(scratch) / moleculeid)


def set_element_moments(atoms, moments):
    """Start each atom at its element's moment in Bohr magnetons, or at zero where ``moments`` doesn't list it."""
    atoms.set_initial_magnetic_moments([moments.get(symbol, 0.0) for symbol in atoms.get_chemical_symbols()])


def _working_atoms(molecule_object, moments=None):
    """A copy of the geometry to calculate on, carrying the molecule's charge, multiplicity and initial moments.

    The copy has no constraints. A builder's ``FixAtoms`` belongs to sampling; a label is a single point that needs
    the forces on every atom, and Quantum ESPRESSO, for one, would zero fixed atoms' forces through ``if_pos``.
    """
    atoms = molecule_object.get_atoms().copy()
    atoms.set_constraint()
    atoms.info = deepcopy(atoms.info)
    for key in STATE_KEYS:
        if key in molecule_object.metadata:
            atoms.info[key] = deepcopy(molecule_object.metadata[key])
    if moments is not None:
        set_element_moments(atoms, moments)
    return atoms


def _place_input_files(input_files, directory):
    """Put earlier stages' files in this stage's directory: moved on their last use, copied before that."""
    for source, destination, move in input_files:
        info = source.lstat()
        if source.parent.is_symlink() or not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError(f'Expected a nonempty regular stage input file at {source}.')
        target = Path(directory) / destination
        if move:
            # Stages share the molecule's directory, so this is a rename on one file system, not a copy.
            os.replace(source, target)
        else:
            shutil.copyfile(source, target)


def remove_scratch_directory(directory):
    """Delete a finished label's scratch directory, and the earlier attempts at it that
    :func:`fresh_scratch_directory` moved aside; a failure to delete leaves the label as it is."""
    earlier = sorted(glob.glob(f'{glob.escape(str(directory))}.previous-*'))
    for path in [directory, *earlier]:
        try:
            shutil.rmtree(path)
        except OSError as error:
            print(f'Warning: could not remove scratch directory {path}: {error}', flush=True)


def _check_converged(calc):
    """A calculator that reports convergence must report exactly True."""
    if hasattr(calc, 'converged'):
        flag = calc.converged
        if not isinstance(flag, (bool, np.bool_)) or not bool(flag):
            raise ValueError(f'Calculator did not report convergence: {flag!r}.')


def _check_same_geometry(atoms, original):
    """The label belongs to the sampled geometry, so the calculator must not have moved it."""
    if (not np.array_equal(atoms.numbers, original.numbers)
            or not np.array_equal(atoms.pbc, original.pbc)
            or not np.array_equal(atoms.positions, original.positions)
            or not np.array_equal(atoms.cell.array, original.cell.array)):
        raise ValueError('Calculator changed the labeling geometry.')


def _checked_results(calc, atoms, molecule_object, properties_list):
    """This calculation's results, as a label ALF can store; earlier results never fill a gap."""
    candidate = MoleculesObject(atoms, molecule_object.get_moleculeid())
    candidate.store_results(deepcopy(dict(calc.results)))
    for key in properties_list:
        if key in calc.results and np.asarray(calc.results[key]).dtype.kind not in 'iuf':
            raise ValueError(f'ASE property {key!r} must be real numeric data.')
    if 'dipole' in properties_list and 'dipole' in calc.results and np.shape(calc.results['dipole']) != (3,):
        raise ValueError('dipole must have shape (3,).')
    validate_label(candidate, properties_list)
    return candidate.get_results()


def record_failure(molecule_object, error, stage, **metadata):
    """Leave ``molecule_object`` unconverged, with ``error`` and the ``stage`` it happened at in ``qm_error``,
    ``qm_error_type`` and ``qm_failed_stage``, and any further ``metadata``."""
    molecule_object.update_metadata({'qm_error': f'{type(error).__name__}: {error}',
                                     'qm_error_type': type(error).__name__, 'qm_failed_stage': stage, **metadata})
    return molecule_object


def finish_label(molecule_object, results, metadata, QM_config, directory, clear=()):
    """Store a good label: its ``results`` and ``metadata``, the converged flag, and no error from an earlier attempt
    (``ERROR_KEYS`` and the ``clear`` keys). Remove the scratch ``directory`` when the configuration asks."""
    molecule_object.store_results(results)
    molecule_object.update_metadata(metadata)
    molecule_object.set_converged_flag(True)
    for key in (*ERROR_KEYS, *clear):
        molecule_object.metadata.pop(key, None)
    if _remove_scratch(QM_config):
        remove_scratch_directory(directory)
    return molecule_object


def label_one(molecule_object, QM_config, QM_scratch_dir, properties_list, *, directory=None, input_files=()):
    """Run one fresh ASE calculation in this process; the workflow task calls it once per stage.

    A failure at any stage leaves the molecule unconverged, with the error and the stage it happened at in
    ``qm_error``, ``qm_error_type`` and ``qm_failed_stage``.

    The workflow task supplies ``input_files`` as ``(source path, destination filename, move)``.
    """
    if not isinstance(molecule_object, MoleculesObject):
        raise TypeError('molecule_object must be a MoleculesObject.')
    molecule_object.set_converged_flag(False)
    stage = 'configuration'
    try:
        calc_class, options, command, moments = _configuration(QM_config, properties_list)
        atoms = _working_atoms(molecule_object, moments)
        validate_geometry(atoms)
        default_directory = molecule_directory(molecule_object, QM_scratch_dir)  # Also checks the molecule ID.
        directory = default_directory if directory is None else directory
        stage = 'scratch'
        fresh_scratch_directory(directory)
        stage = 'input_files'
        _place_input_files(input_files, directory)
        stage = 'construction'
        backend = _backend(calc_class)
        _check_state_reaches(calc_class, backend, atoms)
        structure_options = options
        if hasattr(backend, 'options_for_structure'):
            structure_options = backend.options_for_structure(options, atoms, molecule_object.metadata, QM_config,
                                                              properties_list)
        # A backend whose configuration can set the electronic state says which one it labels with.
        state = backend.labeled_state(structure_options, atoms) if hasattr(backend, 'labeled_state') else {}
        calc = _calculator(calc_class, atoms, directory, structure_options, command,
                           _profile_options(QM_config, calc_class, command))
        missing = set(properties_list) - set(calc.implemented_properties)
        if missing:
            raise ValueError(f'Calculator does not implement {sorted(missing)}.')
        stage = 'calculation'
        calc.calculate(atoms=atoms, properties=list(properties_list), system_changes=all_changes)
        if hasattr(backend, 'check_completed'):
            backend.check_completed(calc, atoms)
        stage = 'validation'
        _check_converged(calc)
        _check_same_geometry(atoms, molecule_object.get_atoms())
        results = _checked_results(calc, atoms, molecule_object, properties_list)
    except Exception as error:
        return record_failure(molecule_object, error, stage)
    # Record the electronic state the calculator used so the shard stores the same state.
    metadata = getattr(calc, 'metadata', None)
    metadata = deepcopy(metadata) if isinstance(metadata, dict) else {}
    # The configured settings, the same for every label; per-structure settings follow from them.
    source = ase_label_source('ase_calculator_task', QM_config['ASE_calculator'], options, moments)
    if QM_config.get(CELL_SPACING) is not None:
        source[CELL_SPACING] = QM_config[CELL_SPACING]
    return finish_label(molecule_object, results, {**metadata, **state, LABEL_SOURCE: source}, QM_config, directory)


@alf_task('QM', validate_config=validate_ase_config, label_settings=ase_label_settings)
def ase_calculator_task(molecule_object, QM_config, QM_scratch_dir, properties_list):
    """Label one molecule through upstream ASE and ALF's shared validation."""
    return label_one(molecule_object, QM_config, QM_scratch_dir, properties_list)
