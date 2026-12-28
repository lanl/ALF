"""Single-point AMS labels through PLAMS's ASE calculator.

PLAMS handles the input format and unit conversions. ALF supplies each structure's geometry and electronic
state and gives each job its own scratch directory. Only AMS configurations import the optional PLAMS package.
"""
from copy import deepcopy

from alframework.tools.config import integer
from alframework.tools.molecules import checked_state

#: Worker and coordinator dependency for the PLAMS calculator.
INSTALL = 'AMS requires PLAMS 2025.101 or later. Install it with python -m pip install -e ".[ams]".'

#: ADF and BAND use different keywords for the excess of alpha over beta electrons.
POLARIZATION = {'adf': 'SpinPolarization', 'band': 'EnforcedSpinPolarization'}
#: ALF sets the spin from the multiplicity, without per-atom starting moments.
SPIN_FROM_MULTIPLICITY = True


def _block(value, name):
    """Check a block ALF reads or augments. PLAMS treats keys as case insensitive and can omit unordered additions."""
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a PLAMS settings block. Received {value!r}.')
    seen = set()
    for key in value:
        if not isinstance(key, str) or not key.strip() or key.startswith('_') or key != key.strip():
            raise ValueError(f'{name} has key {key!r}. Use named settings without PLAMS ordering directives.')
        if key.lower() in seen:
            raise ValueError(f'{name} gives {key!r} twice in different letter case. Keep one.')
        seen.add(key.lower())
    return value


def _settings(options):
    try:
        # ConfigSettings marks the first version that provides defaults without a global plams.init().
        from scm.plams import ConfigSettings, Settings
    except ImportError as error:
        raise ImportError(INSTALL) from error
    return Settings(deepcopy(options['settings']))


def _engine(settings):
    return next(key for key in settings.input if key.lower() != 'ams')


def validate_config(options, command, properties=None):
    """Check the PLAMS job and label requests at startup, without running AMS."""
    if command is not None:
        raise ValueError(f'Leave QM_run_command unset for AMS. Set AMSBIN on the workers instead of {command!r}.')
    unknown = set(options) - {'settings', 'charge', 'mult'}
    if unknown:
        raise ValueError(f'Unknown AMSCalculator options {sorted(unknown)}. Put the AMS input in settings.input.')
    integer(options.get('charge', 0), 'charge')
    mult = integer(options.get('mult', 1), 'mult', minimum=1)
    _block(options.get('settings'), 'settings')
    settings = _settings(options)
    unknown = {key for key in settings if key.lower() not in ('input', 'runscript')}
    if unknown:
        raise ValueError(f'Unsupported PLAMS settings {sorted(unknown)}. Give input and optional runscript.nproc.')
    script = _block(settings.get('runscript', {}), 'settings.runscript')
    if any(key.lower() != 'nproc' for key in script):
        raise ValueError(f'Only nproc is supported in settings.runscript. Received {list(script)}.')
    if 'nproc' in script:
        integer(script['nproc'], 'settings.runscript.nproc', minimum=1)
    job = _block(settings.get('input'), 'settings.input')
    driver = _block(job.get('ams'), 'settings.input.ams')
    if len(job) != 2:
        raise ValueError(f'settings.input needs ams and exactly one engine block. Received {list(job)}.')
    task = driver.get('Task', 'SinglePoint')
    if str(task).lower() != 'singlepoint':
        raise ValueError(f'AMS Task must be SinglePoint for ALF labels. Received {task!r}.')
    if 'System' in driver or 'Engine' in driver:
        raise ValueError('Remove System and Engine from settings.input.ams. ALF supplies the system and the '
                         'engine block belongs beside ams.')
    requested = _block(driver.get('Properties', {}), 'ams.Properties')
    for key in requested:
        if key.lower() in ('gradients', 'stresstensor'):
            raise ValueError(f'Remove ams.Properties.{key}. Select forces and stress in properties_list.')
    engine = _engine(settings)
    block = _block(job[engine], f'settings.input.{engine}')
    for key in block:
        if key.lower() in ('spinpolarization', 'enforcedspinpolarization', 'unrestricted',
                           'occupations', 'irrepoccupations', 'unpairedelectrons'):
            raise ValueError(f'Remove {engine}.{key}. ALF sets the spin from mult for each structure.')
    if engine.lower() not in POLARIZATION and mult != 1:
        raise ValueError(f'{engine} cannot use mult={mult} through ALF. Use ADF or BAND for open shells.')
    supported = {'energy', 'forces'}
    if engine.lower() != 'adf':
        supported.add('stress')
    missing = set(properties or ()) - supported
    if missing:
        raise ValueError(f'AMS {engine} cannot label {sorted(missing)} through ASE. Select from {sorted(supported)}.')


def method_options(options):
    """Keep the electronic-state defaults and native method, excluding the run script's process count."""
    settings = _settings(options)
    settings.input.ams.Task = 'SinglePoint'
    return {'settings': {'input': settings.input.as_dict()}, 'charge': options.get('charge', 0),
            'mult': options.get('mult', 1)}


def options_for_structure(options, atoms, metadata, QM_config, properties):
    """Prepare the working ASE copy and one single-point job without changing the shared configuration."""
    settings = _settings(options)
    settings.input.ams.Task = 'SinglePoint'
    engine = _engine(settings)
    if atoms.pbc.any() and (engine.lower() == 'adf' or not atoms.pbc.all()):
        raise ValueError(f'AMS {engine} received pbc={atoms.pbc.tolist()}. ADF requires a nonperiodic molecule '
                         'and ALF stores only nonperiodic or fully periodic structures.')
    if 'stress' in properties and not atoms.pbc.all():
        raise ValueError(f'AMS stress requires a fully periodic cell. Received pbc={atoms.pbc.tolist()}.')
    charge, mult = checked_state(atoms.numbers, atoms.info.get('charge', options.get('charge', 0)),
                                 atoms.info.get('mult', options.get('mult', 1)))
    # PLAMS adds the initial atomic charges to atoms.info['charge']. ALF already has the total.
    atoms.set_initial_charges(None)
    atoms.info.update(charge=charge, mult=mult)
    if mult != 1:
        if engine.lower() not in POLARIZATION:
            raise ValueError(f'AMS {engine} cannot label multiplicity {mult} through ALF. Use ADF or BAND.')
        block = settings.input[engine]
        block.Unrestricted = 'Yes'
        block[POLARIZATION[engine.lower()]] = mult - 1
    return {'settings': settings, 'properties': list(properties)}


def create_calculator(atoms, directory, options, command):
    """Use a private job manager so concurrent labels never share a PLAMS work directory."""
    import scm.plams as plams
    from scm.plams.interfaces.adfsuite.ase_calculator import AMSJobCalculator

    class ScratchAMSCalculator(AMSJobCalculator):
        def _get_ams_results(self, molecule, properties):
            # PLAMS 2025 exposes config directly. Later versions provide a context-specific accessor.
            config = plams.get_config() if hasattr(plams, 'get_config') else plams.config
            manager = plams.JobManager(config.jobmanager, path=str(directory), folder='plams')
            self.alf_job = plams.AMSJob(name='ams', molecule=molecule, settings=self._get_job_settings(properties))
            return self.alf_job.run(jobmanager=manager)

    calc = ScratchAMSCalculator(settings=options['settings'], name='ams', restart=False)
    # PLAMS always extracts energy. Its 2025 energy extractor returns no settings from ensure_property.
    calc.ensure_property([name for name in options['properties'] if name != 'energy'])
    calc.metadata = {'qm_backend': 'ams', 'charge': atoms.info['charge'], 'mult': atoms.info['mult']}
    return calc


def check_completed(calc, atoms):
    """PLAMS returns empty results on failure. Keep the job's diagnostic and scratch location."""
    if not calc.results:
        job = calc.alf_job
        message = job.get_errormsg() or 'AMS gave no error message'
        raise ValueError(f'The AMS job failed in {job.path}. {message}')

    # AMS can terminate normally with a warning when ADF only meets its secondary SCF threshold.
    engine = _engine(calc.settings).lower()
    if engine == 'adf':
        status = calc.amsresults.readrkf('General', 'scfmod', file='engine')
        if str(status).strip().upper() != 'CONVERGED':
            raise ValueError(f'ADF did not confirm SCF convergence (General%scfmod = {status!r}). Check SCF settings.')
    elif engine in ('band', 'dftb'):
        try:
            converged = calc.amsresults.readrkf('SCCLogger', 'Converged', file='engine')
        except KeyError:
            return  # A non-self-consistent method can omit the SCC log.
        if converged is not None and not converged:
            raise ValueError(f'AMS {engine} reported failed electronic convergence. Check the SCC settings.')
