"""The single-structure sampler: Langevin dynamics with an ensemble of models, one trajectory per task.

:func:`simple_mlmd_sampling_task` draws the trajectory's temperature and density schedules from the sampler
configuration's ranges, loads the ensemble through ``ase_calculator``, and runs :func:`mlmd_sampling`. That integrates
Langevin dynamics with :class:`~alframework.samplers.ASE_ensemble_constructor.MLMD_calculator`, checks the ensemble's
energy and force spread every ``Ncheck`` steps, and returns the frame that acquisition selects for labeling, by
default the first past the cutoffs (``Escut``, ``Fscut``). A frame with atoms closer than ``distcut`` ends the
trajectory. The multi-trajectory sampler, :mod:`alframework.samplers.batched_mlmd`, runs many trajectories per task
on several engines; see the samplers guide.
"""

import numpy as np
from ase.constraints import FixCom
from ase.md.langevin import Langevin
from ase import units
from ase.io.trajectory import Trajectory
import time
import pickle as pkl

from alframework.tools.annealing import annealing_schedule, check_step as md_check_step, md_steps
from alframework.tools.config import load_module_from_config
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator
from alframework.samplers.engines.biases import configured_udd
from alframework.tools.velocities import has_fixed_atoms

# A density schedule scales every coordinate. A cluster with no periodic axis has no box to fill, so the scaling would
# stretch or compress its bonds.
#: ASE Langevin friction, in ASE's inverse time units, when ``friction_per_fs`` isn't set: about 0.002 per fs.
DEFAULT_FRICTION = 0.02


def langevin_friction(friction_per_fs=None):
    """ASE's Langevin friction for ``friction_per_fs`` [1/fs], or :data:`DEFAULT_FRICTION` without one, which both
    samplers and every engine share."""
    if friction_per_fs is None:
        return DEFAULT_FRICTION
    if isinstance(friction_per_fs, bool) or not np.isfinite(float(friction_per_fs)) or float(friction_per_fs) < 0:
        raise ValueError(f'friction_per_fs must be finite and nonnegative; received {friction_per_fs!r}.')
    return float(friction_per_fs) / units.fs


NONPERIODIC_DENSITY = ('A density schedule (end_dens) scales every coordinate, so on a structure with no periodic '
                       'axis it would compress or stretch its bonds. Set end_dens to null for clusters.')
from alframework.ml_interfaces.ensemble_inference import atomic_uncertainty_arrays, merge_own_uncertainty
from alframework.tools.geometry import minimum_distance
from alframework.tools.config import build_input_dict
from alframework.tools.molecules import MoleculesObject
from alframework.tools.gpu import sampling_device, neurochem_device, use_device
from alframework.tools.tasks import alf_task
from alframework.tools.velocities import initialize_velocities, kinetic_temperature, velocity_initialization_settings
    

#For now I will take a dictionary with all sample parameters.
#We may want to make this explicit. Ying Wai, what do you think? 
# Everything after maxt is keyword-only: main took Escut and Fscut fifth and sixth, so an old positional call
# would otherwise bind its values to the wrong settings without an error.
def mlmd_sampling(molecule_object, ase_calculator, dt, maxt, *, Ncheck, Tamp, Tper, Tsrt, Tend, Ramp, Rper,
                  Rend, meta_dir=None, use_potential_specific_code=None, trajectory_interval=None, distcut=1.2, min_time=0,
                  velocity_initialization='preserve', random_seed=None, initial_velocity_temperature_K=None,
                  Escut=None, Fscut=None, acquisition=None, friction_per_fs=None):
    """Uncertainty based MD sampling.

    The idea is that if the MD fails because the NNPs didn't agree on the energies and forces, then this function
    returns an ase.Atoms object containing the failed configuration in order to properly evaluate its energy
    and forces using the QM code. The disagreement between the NNPs are quantified by the standard deviation of
    the energy and forces output by all NNs in the ensemble.

    Args:
        molecule_object (MoleculesObject): An object from the class MoleculesObject.
        ase_calculator: An ase calculator.
        dt (float): Time step [fs].
        maxt (float): Total simulation time [ps].
        Escut (float): Maximum tolerated energy standard deviation before calling QM evaluation.
        Fscut (float): Maximum tolerated mean standard deviation of the forces before calling QM evaluation.
        Ncheck (int): Uncertainty evaluation is performed at each 'Ncheck' MD steps.
        Tamp (float): Amplitude of the temperature fluctuation [K].
        Tper (float): Period of the temperature fluctuation [ps].
        Tsrt (float): Initial temperature [K].
        Tend (float): Final temperature [K].
        Ramp (float): Amplitude of the density fluctuation [g/cm³].
        Rper (float): Period of the density fluctuation [ps].
        Rend (float): Final density [g/cm³].
        meta_dir (str): Path of the directory containing the metadata.
        use_potential_specific_code (str): Determines whether to use a specific interatomic potential code.
        trajectory_interval (int): Write the trajectory at every 'trajectory_interval' steps.
        distcut (float): Minimum allowed distance between two atoms in [Angstrom]
        min_time (float): Minimum simulation time before checking for uncertainties in [ps]
        velocity_initialization (str): Preserve momenta (default), or draw thermal momenta only when missing.
        random_seed: Optional seed for the independent initial-velocity draw; scalar Langevin keeps its legacy RNG.
        initial_velocity_temperature_K (float): Optional temperature for drawing momenta. Defaults to the
                                               initial thermostat target.

    Returns:
        (MoleculesObject): A MoleculesObject containing the results of the QM calculations. If the std deviation of
                           the energy or forces are above the established threshold, molecule_object.atoms will store
                           the failed configuration, otherwise it will store None.
    """
    assert isinstance(molecule_object, MoleculesObject), 'molecule_object must be an instance of MoleculesObject'
    # The same frame decision as the multi-trajectory sampler: the ensemble's spread against Escut and Fscut, and any
    # terms of the run's own on the uncertainty its calculators report (acquisition.terms).
    from alframework.samplers.acquisition import (acquisition_settings, assess_frame, custom_terms,
                                                  resolve_force_atom_indices, selected_force_diagnostics)
    criteria = {key: value for key, value in dict(Escut=Escut, Fscut=Fscut, distcut=distcut, min_time=min_time,
                                                  acquisition=acquisition).items() if value is not None}
    settings = acquisition_settings(criteria)
    if (use_potential_specific_code or '').lower() == 'neurochem':
        _check_neurochem_acquisition(criteria, settings)
    spread_properties = ['energy_stdev', 'forces_stdev_mean', 'forces_stdev_max']
    if 'forces_stdev_rms' in getattr(ase_calculator, 'implemented_properties', ()):
        spread_properties.append('forces_stdev_rms')
    if settings['selection']['mode'] == 'final_frame':
        raise ValueError("acquisition.selection.mode 'final_frame' requires the batched sampler "
                         "(mlmd_trajectories_task).")
    own_uncertainty = sorted({term['uncertainty'] for term in custom_terms(criteria).values()})
    max_uncertainty = {}

    ase_atoms = molecule_object.get_atoms()
    metadata = molecule_object.get_metadata()
    if Rend is not None and ('surface_builder' in metadata or 'quantum_dot_builder' in metadata
                             or metadata.get('vacuum_axes') or has_fixed_atoms(ase_atoms)):
        raise ValueError('Sampling slabs, nanotubes, quantum dots or structures with fixed atoms (FixAtoms or FixCartesian) requires a fixed cell. '
                         'Set end_dens to null.')
    if Rend is not None and not ase_atoms.pbc.any():
        raise ValueError(NONPERIODIC_DENSITY)
    selected_sources = settings.get("selected_force_signals", ())
    force_atom_indices = resolve_force_atom_indices(settings.get("force_atoms"), ase_atoms,
                                                    molecule_object.get_moleculeid())
    force_diagnostics = {}
    T = annealing_schedule(0.0, maxt, Tamp, Tper, Tsrt, Tend)
    molecule_object.update_metadata(initialize_velocities(ase_atoms, T, velocity_initialization,
                                                        molecule_id=molecule_object.get_moleculeid(),
                                                        random_seed=random_seed,
                                                        initial_velocity_temperature_K=initial_velocity_temperature_K))

    # Setup Rho
    if Rend is None:
        str_Rvalue = None
    else:
        str_Rvalue = (1.66054e-24/1.0e-24) * (np.sum(ase_atoms.get_masses())/ase_atoms.get_volume())

    # Set the ASE Calculator
    ase_atoms.calc = ase_calculator

    # Compute energies
    # ase_atoms.calc.get_potential_energy()

    # Fixed atoms (FixAtoms or FixCartesian) already anchor the substrate. Adding FixCom would translate the fixed positions.
    constraints = list(ase_atoms.constraints)
    if not has_fixed_atoms(ase_atoms) and not any(isinstance(constraint, FixCom) for constraint in constraints):
        ase_atoms.set_constraint(constraints + [FixCom()])
    dyn = Langevin(ase_atoms, dt * units.fs, friction=langevin_friction(friction_per_fs), temperature_K=T,
                   fixcm=False)
    if trajectory_interval is not None:
        trajob = Trajectory(meta_dir + "/metadata-" + molecule_object.get_moleculeid() + '.traj', mode='w', atoms=ase_atoms)
        dyn.attach(trajob.write, interval=trajectory_interval)

    # Iterate MD
    failed = False

    sim_start_time = time.time()

    temps = []
    denss = []
    
    dyn.run(1)

    final_step, n_checks = md_steps(dt, maxt, Ncheck)
    for i in range(n_checks):
        step = md_check_step(i, Ncheck, final_step)

        # Check if MD should be ran
        if use_potential_specific_code is None:
            ase_atoms.calc.calculate(ase_atoms, properties=spread_properties)
            Es = ase_atoms.calc.results['energy_stdev']
            Fs = ase_atoms.calc.results['forces_stdev_mean']
            Fsmax = ase_atoms.calc.results['forces_stdev_max']
        	
        elif use_potential_specific_code.lower() == 'neurochem':
            Es = ase_atoms.calc.Estddev * 1000
            Fs, Fsmax = ase_atoms.calc.get_Fstddev()

        results = getattr(ase_atoms.calc, 'results', {})
        own_scores = results.get('alf_uncertainty') or {}
        # The batched sampler's rule: a model's own value can't replace a committee signal.
        signals = merge_own_uncertainty({'Es': Es, 'Fs': Fs, 'Fsmax': Fsmax}, own_scores)
        if 'forces_stdev_rms' in results:
            signals['Fsrms'] = results['forces_stdev_rms']
        if selected_sources:
            member_forces = results.get('forces_contributions')
            if member_forces is not None:
                member_forces = member_forces[:getattr(ase_atoms.calc, 'N_models', None)]
            force_diagnostics = selected_force_diagnostics(
                signals, selected_sources, force_atom_indices, member_forces=member_forces,
                atomic=results.get('alf_atomic_uncertainty'))
        for name in own_uncertainty:
            if name in signals:
                max_uncertainty[name] = max(signals[name], max_uncertainty.get(name, signals[name]))
        dist_min = minimum_distance(ase_atoms)
        # After the first step and i checks of Ncheck steps, the frame is at step 1 + i * Ncheck, or the final step.
        time_ps = step * dt / 1000
        # Ecrit, Fcrit and Fmcrit: the energy, mean-force and max-force spreads above Escut, Fscut and 3 Fscut.
        decision = assess_frame(signals, dist_min, time_ps, criteria, settings,
                                trajectory_id=molecule_object.get_moleculeid(), step=step)
        Ecrit, Fcrit, Fmcrit, distcrit = (decision[key] for key in ('Ecrit', 'Fcrit', 'Fmcrit', 'distcrit'))
        if decision['outcome'] != 'continue':  # rejected for distcut, or a frame to label, once min_time has passed
            # (with acquisition.distcut_frames "label", a distcut violation is a frame to label)
            failed = True
            break

        # Set the temperature
        set_temp = annealing_schedule(time_ps, maxt, Tamp, Tper, Tsrt, Tend)
        dyn.set_temperature(temperature_K=set_temp)

        # Set the density
        if str_Rvalue is None:
            pass
        else:
            set_dens = (1.0e-24 / 1.66054e-24) * annealing_schedule(time_ps, maxt, Ramp, Rper, str_Rvalue, Rend)
            scalar = np.power(np.sum(ase_atoms.get_masses()) / (ase_atoms.get_volume() * set_dens), 1. / 3.)
            ase_atoms.set_cell(scalar * ase_atoms.get_cell(), scale_atoms=True)
            denss.append(set_dens)

        temps.append(set_temp)

        # Run MD, up to the final step: the trajectory ends on its last checked frame.
        if step < final_step:
            dyn.run(min(Ncheck, final_step - step))

    meta_dict = {"realtime_simulation" : time.time() - sim_start_time,
                    "Es"    : signals["Es"],
                    "Fs"    : signals["Fs"],
                    "Fsmax" : signals["Fsmax"],
                    "distmin": dist_min,
                    "simulationtime" : time_ps,
                    "temps" : temps,
                    "denss" : denss,
                    "system_comp": np.unique(ase_atoms.get_chemical_symbols(), return_counts=True),
                    "Tamp" : Tamp,
                    "Tper" : Tper,
                    "Tsrt" : Tsrt,
                    "Tend" : Tend,
                    "Ramp" : Ramp,
                    "Rper" : Rper,
                    "Rsrt" : str_Rvalue,
                    "Rend" : Rend,
                    "Ecrit" : Ecrit,
                    "Fcrit" : Fcrit,
                    "Fmcrit" : Fmcrit,
                    "distcrit": distcrit,
                    "chemical_symbols" : ase_atoms.get_chemical_symbols(),
                    "positions" : ase_atoms.get_positions(wrap=True),
                    "cell" : ase_atoms.get_cell()
                }
    if 'Fsrms' in signals:
        meta_dict['Fsrms'] = signals['Fsrms']
    if max_uncertainty:
        meta_dict['max_uncertainty'] = max_uncertainty

    meta_dict.update(molecule_object.get_metadata())
    meta_dict.update(kinetic_temperature_K=kinetic_temperature(ase_atoms),
                     thermostat_temperature_K=temps[-1] if temps else T)
    if failed and decision['outcome'] == 'eligible':
        atomic = atomic_uncertainty_arrays(results.get('alf_atomic_uncertainty', {}), len(ase_atoms))
        if atomic:
            meta_dict['atomic_uncertainty'] = {name: values.copy() for name, values in atomic.items()}
        if atomic or own_scores or force_diagnostics:
            meta_dict.update(force_diagnostics)
            meta_dict['uncertainty'] = {**own_scores, **{name: signals[name] for name in selected_sources}}
        if acquisition or atomic or own_scores or force_diagnostics:
            for key in ('acquisition_trigger_flags', 'acquisition_cutoffs', 'acquisition_score_terms'):
                meta_dict[key] = decision[key]

    if meta_dir is not None:
        with open(meta_dir + "/metadata-" + molecule_object.get_moleculeid() + '.p', "wb") as handle:
            pkl.dump(meta_dict, handle)
    
    ase_atoms.calc = None  # replace calculator for return
    # A FixCom left on would remove the net force from any labels read through these Atoms.
    ase_atoms.set_constraint(constraints)

    molecule_object.update_metadata(meta_dict)

    if failed and decision['outcome'] == 'eligible':
        molecule_object.update_atoms(ase_atoms)
        return molecule_object
    else:
        # print('MD SUCCESS', self.counter)
        molecule_object.update_atoms(None)
        return molecule_object


def _check_neurochem_acquisition(config, settings):
    from alframework.samplers.acquisition import used_signals

    if 'Fsrms' in used_signals(settings, config):
        raise ValueError("NeuroChem does not report force_rms (Fsrms). Use force_mean or force_max instead.")


def _validate_mlmd_config(config, master_config):
    """Check the calculator settings before loading a model on a worker."""
    neurochem = (config.get('use_potential_specific_code') or '').lower() == 'neurochem'
    weight, _ = configured_udd(config.get('MLMD_calculator_options'),
                               legacy_weight=config.get('udd_bias_weight') if neurochem else None)
    if neurochem:
        if weight:
            raise ValueError(f"NeuroChem bypasses the UDD calculator. Disable udd_bias_weight={weight} "
                             "or use an ASE ensemble.")
        if config.get('acquisition'):
            from alframework.samplers.acquisition import acquisition_settings
            _check_neurochem_acquisition(config, acquisition_settings(config))


@alf_task('sampler', validate_config=_validate_mlmd_config)
def simple_mlmd_sampling_task(molecule_object, sampler_config, model_path, current_model_id, gpus_per_node):
    """ A simple implementation of uncertainty based MD sampling.

    Args:
        molecule_object (MoleculesObject): An object from the class MoleculesObject.
        sampler_config (dict): A dictionary containing the following quantities specified in sampler_config.json:
                               dt (float): MD time step in [fs]
                               maxt (int): Total MD simulation time in [ps]
                               Escut (float): Energy standard deviation threshold for capturing frame
                               Fscut (float): Force standard deviation threshold for capturing frame
                               Ncheck (int): Every 'N' steps perform uncertainty checking
                               srt_temp (list): [min, max] for starting temperature in [K]
                               end_temp (list): [min, max] for ending temperature in [K]
                               amp_temp (list): [min, max] for temperature fluctuation amplitude in [K]
                               per_temp (list): [min, max] for temperature fluctuation period in [ps]
                               end_dens (list): [min, max] for ending density in [g/cm³], or None for a fixed cell
                               amp_dens (list): [min, max] for density fluctuation amplitude in [g/cm³], or None
                               per_dens (list): [min, max] for density fluctuation period in [ps], or None
                               meta_dir (list): path to store sampling statistics.
                               trajectory_frequency (float): Frequency of creating trajectory files of the MD simulation.
                               trajectory_interval (int): Writes trajectory file each 'trajectory_interval' steps.
        model_path (str): Path to current ML model as specified in the master_config.json file.
        current_model_id (int): An integer that identifies the current ML model in 'model_path'.
        gpus_per_node (int): Number of GPUs per node set by the master_config.json file.

    Returns:
        (MoleculesObject): A MoleculesObject containing the results of the QM calculations. If the std deviation of
                           the energy or forces are above the established threshold, molecule_object.atoms will store
                           the failed configuration, otherwise it will store None.
    
    """
    assert isinstance(molecule_object, MoleculesObject), 'molecule_object must be an instance of MoleculesObject'

    _validate_mlmd_config(sampler_config, None)
    velocity_initialization_settings(sampler_config)
    feed_parameters = {}

    # Setup T
    feed_parameters['Tamp'] = np.random.uniform(sampler_config['amp_temp'][0], sampler_config['amp_temp'][1])
    feed_parameters['Tper'] = np.random.uniform(sampler_config['per_temp'][0], sampler_config['per_temp'][1])
    feed_parameters['Tsrt'] = np.random.uniform(sampler_config['srt_temp'][0], sampler_config['srt_temp'][1])
    feed_parameters['Tend'] = np.random.uniform(sampler_config['end_temp'][0], sampler_config['end_temp'][1])
    
    if sampler_config['amp_dens'] is None:
        feed_parameters['Ramp'] = None
    else: 
        feed_parameters['Ramp'] = np.random.uniform(sampler_config['amp_dens'][0], sampler_config['amp_dens'][1])

    if sampler_config['per_dens'] is None:
        feed_parameters['Rper'] = None
    else:
        feed_parameters['Rper'] = np.random.uniform(sampler_config['per_dens'][0], sampler_config['per_dens'][1])

    if sampler_config['end_dens'] is None:
        feed_parameters['Rend'] = None
    else:
        feed_parameters['Rend'] = np.random.uniform(sampler_config['end_dens'][0], sampler_config['end_dens'][1])
        
    calc_class = load_module_from_config(sampler_config, 'ase_calculator')
    
    if (sampler_config.get('use_potential_specific_code') or '').lower() == 'neurochem':
        device = neurochem_device(sampler_config, gpus_per_node)
        model_info = {'model_path': model_path.format(current_model_id) + '/',
                      'Nn': 8,
                      'gpu': device.split(':')[1]}

        # os.environ.get('PARSL_WORKER_RANK') now using cuda visible devices
        ase_calculator = calc_class(model_info)
            
    else:
        # Preserve this task's GPU default; explicit CPU execution is opt-in.
        device = use_device(sampling_device(dict(sampler_config, device=sampler_config.get('device') or 'cuda'),
                                            gpus_per_node))
        calculator_list = calc_class(model_path.format(current_model_id) + '/', device=device)
        from alframework.samplers.acquisition import require_members
        require_members(calculator_list, sampler_config)
        ase_calculator = MLMD_calculator(calculator_list, **sampler_config['MLMD_calculator_options'])
        
    if sampler_config.get('translate_to_center', False):
        if has_fixed_atoms(molecule_object.atoms):
            raise ValueError('Sampling with fixed atoms (FixAtoms or FixCartesian) requires translate_to_center=false.')
        molecule_object.atoms.set_positions(molecule_object.atoms.get_positions() - molecule_object.atoms.get_center_of_mass())
    
    # build_input_dict reads feed_parameters first, so this task's draw stays out of the shared sampler_config.
    if np.random.rand() > sampler_config.get('trajectory_frequency', 0):
        feed_parameters['trajectory_interval'] = None
    
    feed_parameters['molecule_object'] = molecule_object
    feed_parameters['ase_calculator'] = ase_calculator
    function_input = build_input_dict(mlmd_sampling, [feed_parameters, sampler_config])
    
    molecule_output = mlmd_sampling(**function_input)

    return molecule_output
