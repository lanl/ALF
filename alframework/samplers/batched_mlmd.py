"""Multi-trajectory MLMD sampling with first-trigger returns.

``mlmd_trajectories_task`` runs one or more independent Langevin trajectories
in a single sampler task. It follows ``mlmd_sampling`` step for step:

- one initial MD step, then a check every ``Ncheck`` steps;
- the temperature and optional density follow ``annealing_schedule``;
- a trajectory stops at its first eligible (uncertain) frame and returns it
  for labeling, or stops with ``atoms=None`` on a ``distcut`` violation;
- trajectories that never trigger return ``atoms=None`` after ``maxt``.

Each trajectory stops independently; stopped trajectories are not stepped
again while their batch-mates continue. The task returns once, when its last
trajectory finishes, with one ``MoleculesObject`` per input in input order.

Eligibility and ranking come from :mod:`alframework.samplers.acquisition` and
use unbiased physical ensemble predictions, never UDD or well-potential terms.

Sampler configuration additions (all other keys are those of
``simple_mlmd_sampling_task``)::

    "driver": {"strategy": "batched", "engine": "ase"},
    "batching": {"batch_size": 8, "partial_policy": "timeout", "max_wait_seconds": 5.0},
    "acquisition": {"strategy": "uncertainty"},
    "random_seed": 1234,
    "device": "cpu"

``driver.engine`` ``torchsim`` or ``alchemi`` packs a task's trajectories into
one engine state. Either may use a batched
ensemble loader, ``"batched_calculator":
"alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"``
(with optional ``batched_calculator_options``), in place of ``ase_calculator``.

With ``random_seed``, each trajectory's random stream (schedule draws,
trajectory-file selection, Langevin noise) is derived from the seed and its
molecule ID, so results do not depend on how trajectories are grouped. UDD is
selected with ``MLMD_calculator_options.udd_bias_weight``.
"""

import copy
import hashlib
import os
import pickle as pkl
import threading
import time

import numpy as np
from ase import units

from alframework.ml_interfaces.ensemble_inference import atomic_uncertainty_batch, ensemble_statistics, SelectedStateEvaluator
from alframework.samplers.acquisition import (acquisition_settings, assess_frame, custom_terms, frame_id,
                                              require_members, resolve_force_atom_indices,
                                              selected_force_diagnostics, top_k, worker_retention_limit)
# Keep the old paths importable, including for previously pickled calculators.
from alframework.samplers.engines.ase import (ASEEngine, OBSERVED_PROPERTIES, _PredictedMember,
                                             _StateMeanCalculator, has_fixed_atoms)
from alframework.samplers.engines.biases import sampler_udd
from alframework.samplers.engines.factory import BUILT_IN_ENGINES, engine_class as named_engine_class, make_engine
from alframework.samplers.mlmd_sampling import NONPERIODIC_DENSITY, langevin_friction
from alframework.tools.gap_seeking import adjacent_pairs, gap_seeking_settings, select_trigger
from alframework.tools.geometry import minimum_distance
from alframework.tools.molecules import MoleculesObject
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.sampler_coordinator import (apply_driver_threads, driver_settings, state_settings,
                                                  resolve_selected_state)
from alframework.tools.annealing import annealing_schedule, check_step as md_check_step, md_steps
from alframework.tools.config import finite_float, load_module_from_config
from alframework.tools.tasks import alf_task
from alframework.tools.velocities import initialize_velocities, kinetic_temperature, seeded_rng


def trajectory_seed(molecule_id, random_seed=None):
    """Return a hex seed for one trajectory.

    With ``random_seed`` the seed depends only on it and the molecule ID;
    otherwise it is drawn from OS entropy (and recorded in metadata).
    """
    material = os.urandom(32) if random_seed is None else repr((random_seed, str(molecule_id))).encode()
    return hashlib.sha256(material).hexdigest()


def _draw(rng, value_range):
    return None if value_range is None else rng.uniform(value_range[0], value_range[1])


def draw_schedule(sampler_config, rng):
    """Draw one trajectory's schedule parameters, as ``simple_mlmd_sampling_task`` does."""
    return {'Tamp': _draw(rng, sampler_config['amp_temp']), 'Tper': _draw(rng, sampler_config['per_temp']),
            'Tsrt': _draw(rng, sampler_config['srt_temp']), 'Tend': _draw(rng, sampler_config['end_temp']),
            'Ramp': _draw(rng, sampler_config['amp_dens']), 'Rper': _draw(rng, sampler_config['per_dens']),
            'Rend': _draw(rng, sampler_config['end_dens'])}


def run_mlmd_trajectories(molecule_objects, engine, schedules, sampler_config, seeds=None, *, topology=None,
                          surface_checks=None, screen_audit=None, bundle_dir=None):
    """Run trajectories in lockstep with first-trigger or final-frame selection.

    With ``acquisition.distcut_frames`` "label", a ``distcut`` violation is a frame to label: under first-trigger
    selection the trajectory stops there, and under final-frame selection it runs to its duration as usual but
    labels its first such frame.

    Args:
        molecule_objects (list): Inputs, whose atoms are those driven by ``engine``.
        engine: An engine implementing the :class:`~alframework.samplers.engines.ase.ASEEngine` contract.
        schedules (list): Per-trajectory ``Tamp``, ``Tper``, ``Tsrt``, ``Tend``,
            ``Ramp``, ``Rper``, ``Rend``.
        sampler_config (dict): ``dt``, ``maxt``, ``Ncheck``, ``Escut``,
            ``Fscut`` and optional ``distcut``, ``min_time``, ``meta_dir``,
            ``metadata_files``, ``acquisition``.
        seeds (list): Optional per-trajectory seeds to record.
        surface_checks (list): Optional per-trajectory adsorbate screens prepared at step zero.
        bundle_dir (str): Where ``metadata_files`` "per_task" writes its one file (default ``meta_dir``).

    Returns:
        (list): The input ``MoleculesObject`` instances, updated in place.
    """
    settings = acquisition_settings(sampler_config)
    # The model's own uncertainty the run's acquisition terms read, whose largest values each trajectory records.
    own_uncertainty = tuple(sorted({term['uncertainty'] for term in custom_terms(sampler_config).values()}))
    cohort = settings['selection']['mode'] == 'cohort_top_k'
    adaptive_ntk = settings['selection'].get('selector') == 'adaptive_ntk'
    final_frame = settings['selection']['mode'] == 'final_frame'
    # final_frame with distcut_frames "label": the first close contact, not the final frame, goes to QM.
    contact_frames = final_frame and settings['distcut_frames'] == 'label'
    if contact_frames and not callable(getattr(engine, 'snapshot', None)):
        raise ValueError("acquisition.distcut_frames 'label' with selection.mode 'final_frame' needs an engine "
                         "with snapshot(i).")
    keep_running = settings['trajectory_policy'] == 'continue'
    dt, maxt, Ncheck = sampler_config['dt'], sampler_config['maxt'], sampler_config['Ncheck']
    meta_dir = sampler_config.get('meta_dir')
    final_step, n_checks = md_steps(dt, maxt, Ncheck)
    count = len(molecule_objects)
    force_atoms = settings.get("force_atoms")
    selected_sources = settings.get("selected_force_signals", ())
    force_atom_indices = None if force_atoms is None else [
        resolve_force_atom_indices(force_atoms, molecule.get_atoms(), molecule.get_moleculeid())
        for molecule in molecule_objects]
    set_force_atoms = getattr(engine, "set_force_atom_indices", None)
    if callable(set_force_atoms):
        set_force_atoms(force_atom_indices)
    force_atom_array = None if force_atoms is None else force_atoms.get("array")
    started = time.time()
    state = []
    for index, schedule in enumerate(schedules):
        atoms = engine.atoms(index)
        rho0 = None if schedule['Rend'] is None else \
            (1.66054e-24 / 1.0e-24) * (np.sum(atoms.get_masses()) / atoms.get_volume())
        state.append({'temps': [], 'denss': [], 'rho0': rho0, 'decision': None, 'signals': None,
                      'min_distance': None, 'check': 0, 'outcome': None, 'error': None,
                      'candidates': [], 'candidates_pruned': 0, 'peaks': {}, 'finished_at': None,
                      'step_times': {}})

    def finish(index, outcome, error=None):
        state[index]['outcome'] = outcome
        # Keep the message, not the exception: its traceback holds the failed evaluation's frames and their
        # tensors, which would stay allocated for the rest of the task.
        state[index]['error'] = None if error is None else "{}: {}".format(type(error).__name__, error)
        state[index]['finished_atoms'] = engine.atoms(index)
        # While the engine still holds the center of mass fixed, so it counts the same degrees of freedom.
        state[index]['finished_kinetic_temperature_K'] = kinetic_temperature(state[index]['finished_atoms'])
        state[index]['finished_at'] = time.time()
        engine.finish(index)
        active.remove(index)

    last_step_mark = None

    def advance(n):
        """Step to timing boundaries without adding uncertainty or acquisition checks."""
        nonlocal last_step_mark
        synchronize = getattr(engine, 'synchronize', None)
        if last_step_mark is None:
            if synchronize is not None:
                synchronize()
            last_step_mark = time.perf_counter()
        while active and n > 0:
            completed = engine.steps[active[0]]
            chunk = min(n, STEP_TIMING_INTERVAL - completed % STEP_TIMING_INTERVAL)
            for index, exc in engine.step(list(active), chunk).items():
                finish(index, 'failed', exc)
            n -= chunk
            if active and engine.steps[active[0]] % STEP_TIMING_INTERVAL == 0:
                if synchronize is not None:
                    synchronize()
                now = time.perf_counter()
                elapsed = now - last_step_mark
                # Every surviving trajectory has completed the same batch steps.
                for index in active:
                    state[index]['step_times'][engine.steps[index]] = elapsed
                last_step_mark = now

    if 'sampling_window' in sampler_config:
        for molecule in molecule_objects:
            molecule.update_metadata(dict(sampling_window=sampler_config['sampling_window']))
    seeking = gap_seeking_settings(sampler_config)
    if seeking is not None:
        for molecule in molecule_objects:
            molecule.update_metadata(dict(gap_seeking_enabled=True, gap_seeking_current_mode='selected_state',
                                          gap_seeking_switched=False))

    def seek_gap(index, prediction, time_ps):
        """Switch a running trajectory to the gap-seeking surface once its gap is small enough."""
        molecule = molecule_objects[index]
        if molecule.get_metadata()['gap_seeking_switched']:
            return
        state_energies = np.asarray(prediction['state_energies'], dtype=float)
        pairs = adjacent_pairs(prediction['selected_state'], state_energies.shape[1])
        trigger = select_trigger(state_energies[:, :, 0].mean(0), pairs, seeking['trigger_gap_threshold_eV'])
        if trigger is None:
            return
        engine.set_gap_seeking(index, trigger['pair'], seeking['sigma'], seeking['alpha_eV'])
        molecule.update_metadata(dict(gap_seeking_current_mode='gap_seeking', gap_seeking_switched=True,
                                      gap_seeking_pair=list(trigger['pair']), gap_seeking_trigger_gap_eV=trigger['gap_eV'],
                                      gap_seeking_trigger_step=int(engine.steps[index]),
                                      gap_seeking_trigger_time_ps=float(time_ps)))

    cutoff = sampler_config.get('max_force_cutoff')
    screening = topology is not None or surface_checks is not None or cutoff is not None
    if cutoff is not None:
        cutoff = finite_float(cutoff, 'max_force_cutoff', positive=True, unit='in eV/Å')

    def inspect_frame(index, observe):
        from alframework.tools.molecular_topology import validate_fixed_topology, topology_metadata
        from alframework.tools.force_screen import physical_force_diagnostics, physical_force_exceeds, force_screen_metadata
        molecule = molecule_objects[index]
        atoms = engine.atoms(index)
        reference = topology[index] if isinstance(topology, list) else topology
        report = topology_metadata(validate_fixed_topology(atoms, reference)) if reference is not None else {}
        step = engine.steps[index]
        time_ps = step * dt / 1000
        surface_check = surface_checks[index] if surface_checks is not None else None
        if surface_check is not None:
            report.update(surface_check.inspect(atoms, step, time_ps))
        observation = None if report.get('surface_reject_reason') else observe(index)
        force = physical_force_diagnostics(observation['prediction']) if cutoff is not None and observation else None
        if force is not None:
            report.update(force_screen_metadata(force))
            report['physical_force_valid'] = not physical_force_exceeds(force, cutoff)
            report['max_force_cutoff'] = cutoff
        reason = report.get('topology_reject_reason') or report.get('surface_reject_reason')
        if reason is None and force is not None and not report['physical_force_valid']:
            reason = 'physical_force'
        report['screen_reject_reason'] = reason
        molecule.update_metadata(report)
        if screen_audit is not None:
            diagnostics = dict(report, **({'physical_forces': force['physical_forces']} if force is not None else {}))
            if step == 0:
                screen_audit.record(molecule, 'initial', atoms, 0, 0., diagnostics)
            screen_audit.record(molecule, 'rejected' if reason else 'last_valid', atoms, step, time_ps, diagnostics)
        return report, reason, observation

    active = list(range(count))
    if topology is not None or cutoff is not None:
        observe_physical = getattr(engine, "observe_physical", engine.observe)
        for index in list(active):
            try:
                report, reason, _ = inspect_frame(index, observe_physical)
                if reason:
                    state[index].update(decision=dict(outcome='rejected'),
                                        signals={k:v for k,v in report.items() if k == 'Fmeanmax' or k.startswith('physical_F')})
                    finish(index, 'rejected')
            except Exception as exc:
                finish(index, 'failed', exc)
    for molecule in molecule_objects:
        molecule.update_metadata(dict(sampling_entered_dynamics_width=len(active)))
    advance(1)
    for check in range(n_checks):
        # The step the trajectories are at: one first step, then Ncheck between checks. Eligibility (min_time), the
        # schedules and the recorded time all describe this frame.
        check_step = md_check_step(check, Ncheck, final_step)
        time_ps = check_step * dt / 1000
        for index in list(active):
            entry, schedule = state[index], schedules[index]
            try:
                if screening:
                    report, reason, observation = inspect_frame(index, engine.observe)
                    if reason:
                        # Keep the last valid uncertainty, since this frame's is physically suspect.
                        entry.update(decision=dict(outcome='rejected'), check=check, time_ps=time_ps,
                                     signals={**(entry['signals'] or {}),
                                              **{k:v for k,v in report.items() if k == 'Fmeanmax' or k.startswith('physical_F')}})
                        finish(index, 'rejected')
                        continue
                else:
                    observation = engine.observe(index)
                prediction = observation['prediction']
                signals = ensemble_statistics(prediction)[0]
                diagnostics = {}
                if selected_sources:
                    diagnostics = selected_force_diagnostics(
                        signals, selected_sources, force_atom_indices[index], member_forces=prediction["forces"][0],
                        atomic=(prediction.get("atomic_uncertainty") or [None])[0],
                        selected=(prediction.get("selected_force_uncertainty") or [None])[0])
                if screening:
                    signals.update({k:v for k,v in report.items() if k == 'Fmeanmax' or k.startswith('physical_F')})
                decision = assess_frame(
                    signals, observation['min_distance'], time_ps, sampler_config, settings,
                    trajectory_id=molecule_objects[index].get_moleculeid(), step=engine.steps[index])
                entry.update(signals=signals, decision=decision, min_distance=observation['min_distance'],
                             check=check, time_ps=time_ps)
                for key in (*PEAK_SIGNALS, *own_uncertainty):
                    if key in signals:  # gap_std only with a gap_uncertainty pair.
                        entry['peaks'][key] = max(signals[key], entry['peaks'].get(key, signals[key]))
                returning_frame = decision['outcome'] == 'eligible' or (final_frame and check_step == final_step)
                if returning_frame and prediction.get('atomic_uncertainty') is not None:
                    [atomic] = atomic_uncertainty_batch(prediction['atomic_uncertainty'],
                                                        [len(engine.atoms(index))])
                    if atomic:
                        diagnostics['atomic_uncertainty'] = {name: values.copy() for name, values in atomic.items()}
                if final_frame:
                    threshold_violation = decision['outcome'] != 'continue' and (
                        decision['uncertain'] or decision['distcrit'])
                    if threshold_violation and 'first_threshold_violation' not in entry:
                        atoms = engine.atoms(index)
                        entry['first_threshold_violation'] = {
                            'step': check_step, 'simulationtime': time_ps, 'distmin': observation['min_distance'],
                            **{key: decision[key] for key in ('distcrit', 'Ecrit', 'Fcrit', 'Fmcrit')},
                            'acquisition_trigger_flags': decision['acquisition_trigger_flags'],
                            'positions': atoms.get_positions(wrap=True),
                            'chemical_symbols': atoms.get_chemical_symbols(), 'cell': atoms.get_cell(),
                        }
                    if contact_frames and decision['distcrit'] and threshold_violation \
                            and 'contact_frame' not in entry:
                        entry['contact_frame'] = {'atoms': engine.snapshot(index), 'step': check_step,
                                                  'signals': signals, 'decision': decision, 'diagnostics': diagnostics,
                                                  'min_distance': observation['min_distance']}
                    if check_step == final_step:
                        entry.update(diagnostics)
                        finish(index, 'eligible')
                        continue
                    decision = dict(decision, outcome='continue')
                if decision['outcome'] == 'eligible':
                    if cohort:
                        candidate = _candidate(
                            molecule_objects[index], engine, index, signals, decision, time_ps,
                            entry['temps'][-1] if entry['temps'] else schedule['Tsrt'], diagnostics=diagnostics,
                            force_atom_array=force_atom_array)
                        if adaptive_ntk:
                            from alframework.samplers.adaptive_ntk import PAYLOAD, ntk_rows
                            payload = prediction.get(PAYLOAD, [None])[0]
                            ntk_rows(payload)
                            candidate[PAYLOAD] = copy.deepcopy(payload)
                        entry['candidates'].append(candidate)
                        before = len(entry['candidates'])
                        entry['candidates'] = _prune(entry['candidates'], settings['selection'])
                        entry['candidates_pruned'] += before - len(entry['candidates'])
                        if keep_running:
                            # Keep sampling; the cohort selects among this trajectory's frames later.
                            decision = dict(decision, outcome='continue')
                    else:
                        entry.update(diagnostics)
                if decision['outcome'] != 'continue':
                    finish(index, decision['outcome'])
                    continue
                if seeking is not None:
                    seek_gap(index, observation['prediction'], time_ps)
                set_temp = annealing_schedule(time_ps, maxt, schedule['Tamp'], schedule['Tper'],
                                              schedule['Tsrt'], schedule['Tend'])
                engine.set_temperature(index, set_temp)
                if entry['rho0'] is not None:
                    set_dens = (1.0e-24 / 1.66054e-24) * annealing_schedule(
                        time_ps, maxt, schedule['Ramp'], schedule['Rper'], entry['rho0'], schedule['Rend'])
                    atoms = engine.atoms(index)
                    engine.scale_cell(index, np.power(np.sum(atoms.get_masses()) /
                                                      (atoms.get_volume() * set_dens), 1. / 3.))
                    entry['denss'].append(set_dens)
                entry['temps'].append(set_temp)
            except Exception as exc:
                finish(index, 'failed', exc)
        if not active:
            break
        if check_step < final_step:  # The last check is at the final step, so the trajectory ends on it.
            advance(min(Ncheck, final_step - check_step))
    for index in list(active):
        finish(index, 'completed')
    if cohort:
        for entry in state:
            if entry['outcome'] in ('completed', 'eligible') and entry['candidates']:
                entry['outcome'] = 'eligible'
            entry['candidates'] = _prune(entry['candidates'], settings['selection'])

    files, _ = metadata_settings(sampler_config)
    compact = returned_metadata(sampler_config) == 'compact'
    momenta = returned_momenta(sampler_config)
    records = []
    for index, molecule in enumerate(molecule_objects):
        records.append(_record(molecule, state[index], schedules[index], sampler_config, settings, engine, index,
                               started, None if seeds is None else seeds[index],
                               meta_dir if files == 'per_trajectory' else None, compact=compact,
                               momenta=momenta))
    bundle_dir = meta_dir if bundle_dir is None else bundle_dir
    if files == 'per_task' and bundle_dir is not None and molecule_objects:
        # One file for the whole task: the same dicts as the per-trajectory files, each with its molecule id.
        name = 'metadata-task-' + molecule_objects[0].get_moleculeid() + '.p'
        with open(os.path.join(bundle_dir, name), 'wb') as handle:
            pkl.dump([dict(record, moleculeid=molecule.get_moleculeid())
                      for record, molecule in zip(records, molecule_objects)], handle)
    return list(molecule_objects)


PEAK_SIGNALS = ('Es', 'Fs', 'Fsmax', 'gap_std')

# Each ``delta_realtime_step_<n>`` is the wall time of the STEP_TIMING_INTERVAL steps that end at step n, for
# analyses that extrapolate MD cost from step times. This includes checks between those steps, but excludes initial
# screening.
# In a batch all trajectories step together, so it is the batch wall time, shared by its active trajectories.
STEP_TIMING_INTERVAL = 100


def _record(molecule, entry, schedule, sampler_config, settings, engine, index, started, seed, meta_dir,
            compact=False, momenta=True):
    # With distcut_frames "label", a final-frame trajectory's labeled frame is its first close contact; the
    # frame fields describe that frame, and the trajectory-wide ones (timings, temperatures, peaks) the whole run.
    contact = entry.get('contact_frame') if entry['outcome'] == 'eligible' else None
    frame = contact or {'atoms': entry['finished_atoms'], 'signals': entry['signals'], 'decision': entry['decision'],
                        'min_distance': entry['min_distance'], 'step': engine.steps[index]}
    atoms, step = frame['atoms'], frame['step']
    signals = frame['signals'] or {}
    decision = frame['decision'] or {}
    dt, Ncheck = sampler_config['dt'], sampler_config['Ncheck']
    meta_dict = {"realtime_simulation": entry['finished_at'] - started,
                 "Es": signals.get('Es'), "Fs": signals.get('Fs'), "Fsmax": signals.get('Fsmax'),
                 "Fsrms": signals.get('Fsrms'),
                 **{f"peak_{key}": entry['peaks'].get(key) for key in PEAK_SIGNALS},
                 "distmin": frame['min_distance'],
                 "simulationtime": entry.get('time_ps', 0.0),
                 "temps": entry['temps'], "denss": entry['denss'],
                 "system_comp": np.unique(atoms.get_chemical_symbols(), return_counts=True),
                 "Tamp": schedule['Tamp'], "Tper": schedule['Tper'], "Tsrt": schedule['Tsrt'],
                 "Tend": schedule['Tend'], "Ramp": schedule['Ramp'], "Rper": schedule['Rper'],
                 "Rsrt": entry['rho0'], "Rend": schedule['Rend'],
                 "Ecrit": decision.get('Ecrit'), "Fcrit": decision.get('Fcrit'),
                 "Fmcrit": decision.get('Fmcrit'), "distcrit": decision.get('distcrit'),
                 "chemical_symbols": atoms.get_chemical_symbols(),
                 "positions": atoms.get_positions(wrap=True),
                 "cell": atoms.get_cell(),
                 "trajectory_outcome": entry['outcome'],
                 "acquisition_strategy": settings['strategy'],
                 "step": step,
                 "frame_id": frame_id(molecule.get_moleculeid(), step),
                 "random_seed": seed,
                 **{f"delta_realtime_step_{steps}": seconds for steps, seconds in entry['step_times'].items()}}
    cohort = settings['selection']['mode'] == 'cohort_top_k'
    if settings['selection']['mode'] == 'final_frame':
        meta_dict['simulationtime'] = step * dt / 1000
        if contact is not None:
            meta_dict['trajectory_final_step'] = engine.steps[index]
        if 'first_threshold_violation' in entry:
            meta_dict['first_threshold_violation'] = entry['first_threshold_violation']
    if entry['outcome'] == 'eligible' and not cohort and 'ranking_score' in decision:
        meta_dict['ranking_score'] = decision['ranking_score']
    if cohort:
        meta_dict['acquisition_candidates'] = entry['candidates']
        if settings['selection'].get('selector') == 'adaptive_ntk':
            meta_dict['acquisition_candidates_pruned'] = entry['candidates_pruned']
    if entry['error'] is not None:
        meta_dict['sampling_error'] = entry['error']
    meta_dict.update(molecule.get_metadata())
    meta_dict.update(kinetic_temperature_K=entry.get('finished_kinetic_temperature_K'),
                     thermostat_temperature_K=entry['temps'][-1] if entry['temps'] else schedule['Tsrt'])
    meta_dict.update(signals)
    if entry['outcome'] == 'eligible':
        diagnostics = contact['diagnostics'] if contact is not None else entry
        for key in ('atomic_uncertainty', 'force_atom_indices', 'selected_force_uncertainty'):
            if key in diagnostics:
                meta_dict[key] = diagnostics[key]
    own = {name: peak for name, peak in entry['peaks'].items() if name not in PEAK_SIGNALS}
    if own:
        meta_dict['max_uncertainty'] = own
    for key in ('acquisition_trigger_flags', 'acquisition_cutoffs', 'acquisition_score_terms'):
        if key in decision:
            meta_dict[key] = decision[key]
    if sampler_config.get('gap_uncertainty') is not None:
        gap = sampler_config['gap_uncertainty']
        meta_dict['gap_pair'] = gap['pair'] if 'pair' in gap else gap['pairs']
    if meta_dir is not None:
        with open(meta_dir + "/metadata-" + molecule.get_moleculeid() + '.p', "wb") as handle:
            pkl.dump(meta_dict, handle)
    molecule.update_metadata({k: v for k, v in meta_dict.items() if k not in COMPACT_DROPPED} if compact else meta_dict)
    # In cohort mode frames travel as candidates; nothing is labeled until the cohort selects.
    if entry['outcome'] == 'eligible' and not cohort and not momenta and atoms.has('momenta'):
        atoms = atoms.copy()  # the engine keeps its own
        del atoms.arrays['momenta']
    molecule.update_atoms(atoms if entry['outcome'] == 'eligible' and not cohort else None)
    return meta_dict


def _candidate(molecule, engine, index, signals, decision, time_ps, thermostat_temperature_K=None, *,
               diagnostics=None, force_atom_array=None):
    atoms = engine.atoms(index)
    step = engine.steps[index]
    candidate = {"trajectory_id": molecule.get_moleculeid(), "step": int(step),
            "frame_id": frame_id(molecule.get_moleculeid(), step),
            "time_ps": float(time_ps), "ranking_score": float(decision['ranking_score']),
            "signals": {key: float(value) for key, value in signals.items()},
            "flags": {key: decision[key] for key in ('Ecrit', 'Fcrit', 'Fmcrit')},
            "numbers": atoms.get_atomic_numbers().copy(), "positions": atoms.get_positions().copy(),
            "cell": np.array(atoms.get_cell()), "pbc": atoms.get_pbc().copy(),
            "metadata": {**copy.deepcopy(molecule.get_metadata()),
                         **(diagnostics or {}),
                         "kinetic_temperature_K": kinetic_temperature(atoms),
                         "thermostat_temperature_K": thermostat_temperature_K,
                         **{key: decision[key] for key in ('acquisition_trigger_flags', 'acquisition_cutoffs',
                                                          'acquisition_score_terms') if key in decision}},
            "topology_atom_ids": None if 'topology_atom_ids' not in atoms.arrays else
                atoms.arrays['topology_atom_ids'].copy(),
            # Builder tags mark substrate, exposed and ligand atoms; the anomaly check needs them again.
            "tags": atoms.get_tags().copy() if atoms.has('tags') else None}
    if force_atom_array is not None:
        candidate["force_atom_mask"] = (force_atom_array, atoms.arrays[force_atom_array].copy())
    # The rest of the structure's own per-atom data, such as initial magnetic moments, its ``info``, where labelers
    # look for a charge and multiplicity, and its own constraints, without those MD adds: a frame a cohort selects
    # reaches QM as a first-trigger frame would.
    snapshot = getattr(engine, 'snapshot', None)
    own = snapshot(index) if callable(snapshot) else atoms
    carried = {'numbers', 'positions', 'momenta', 'tags', 'topology_atom_ids', force_atom_array}
    candidate["arrays"] = {name: values.copy() for name, values in own.arrays.items() if name not in carried}
    candidate["info"] = copy.deepcopy(own.info)
    candidate["constraints"] = [_constraint_record(constraint, molecule.get_moleculeid())
                                for constraint in own.constraints]
    return candidate


def _constraint_record(constraint, trajectory_id):
    """A constraint as ASE's dictionary form, from which :func:`ase.constraints.dict2constraint` rebuilds it."""
    try:
        return constraint.todict()
    except (AttributeError, NotImplementedError):
        raise ValueError(f"{trajectory_id}: cohort selection can't carry the constraint {type(constraint).__name__} "
                         "to the frame it selects, since ASE can't write it as a dictionary. Use an ASE "
                         "constraint, or first-trigger selection.") from None


def _prune(candidates, selection):
    """Keep a trajectory's best frames within the selector's retention limit."""
    limit = worker_retention_limit(selection)
    if selection.get('selector') == 'adaptive_ntk':
        from alframework.samplers.adaptive_ntk import initial_score
        score = selection.get('ntk_score', 'energy')
        return sorted(candidates, key=lambda c: (-initial_score(c, score), c['trajectory_id'], c['step']))[:limit]
    return top_k(candidates, limit)


METADATA_FILES = ('per_trajectory', 'per_task', 'none')
META_DIR_LAYOUTS = ('per_task', 'flat')


def _write_rejected_metadata(rejected, sampler_config, bundle_dir):
    """Write the metadata files of trajectories a screen rejected before dynamics, as ``_record`` writes the others,
    so trajectory summaries count them. ``"per_task"`` puts them in a bundle of their own."""
    if not rejected:
        return
    files, _ = metadata_settings(sampler_config)
    meta_dir = sampler_config.get('meta_dir')
    if files == 'per_trajectory' and meta_dir is not None:
        for molecule in rejected:
            with open(meta_dir + "/metadata-" + molecule.get_moleculeid() + '.p', "wb") as handle:
                pkl.dump(molecule.get_metadata(), handle)
    bundle_dir = meta_dir if bundle_dir is None else bundle_dir
    if files == 'per_task' and bundle_dir is not None:
        name = 'metadata-task-' + rejected[0].get_moleculeid() + '.p'
        with open(os.path.join(bundle_dir, name), 'wb') as handle:
            pkl.dump([dict(molecule.get_metadata(), moleculeid=molecule.get_moleculeid()) for molecule in rejected],
                     handle)


def metadata_settings(sampler_config):
    """``(metadata_files, meta_dir_layout)``, checked: what a task writes to ``meta_dir``, and where.

    ``metadata_files``: ``"per_trajectory"`` (default) writes ``metadata-<id>.p`` per trajectory;
    ``"per_task"`` writes one ``metadata-task-<first id>.p`` per task, a list of the same dicts with a
    ``moleculeid`` key; ``"none"`` writes no metadata file (it still returns with each structure).
    ``meta_dir_layout``: ``"per_task"`` (default) puts a task's per-trajectory files (metadata and trajectories)
    in ``task-<first id>/``; ``"flat"`` puts them in ``meta_dir`` itself, for readers that expect one directory.
    """
    files = sampler_config.get('metadata_files', 'per_trajectory')
    layout = sampler_config.get('meta_dir_layout', 'per_task')
    if files not in METADATA_FILES:
        raise ValueError(f"metadata_files must be one of {METADATA_FILES}, not {files!r}")
    if layout not in META_DIR_LAYOUTS:
        raise ValueError(f"meta_dir_layout must be one of {META_DIR_LAYOUTS}, not {layout!r}")
    return files, layout


RETURNED_METADATA = ('full', 'compact')
# Per-trajectory arrays and lists the metadata file keeps but the coordinator doesn't read: with
# returned_metadata "compact" the returned molecule carries everything else.
COMPACT_DROPPED = ('positions', 'chemical_symbols', 'temps', 'denss', 'system_comp', 'first_threshold_violation')


def returned_metadata(sampler_config):
    """Validate the metadata mode for returned molecules, either ``"full"`` (default) or ``"compact"``.

    The coordinator holds each returned molecule until its labels are stored. To reduce memory use,
    ``"compact"`` omits the fields in ``COMPACT_DROPPED``, including duplicate final positions and symbols,
    the per-check temperature and density series, and the composition. The full record stays on disk, so
    this mode requires ``meta_dir`` and ``metadata_files`` set to ``"per_trajectory"`` or ``"per_task"``.
    """
    mode = sampler_config.get('returned_metadata', 'full')
    if mode not in RETURNED_METADATA:
        raise ValueError(f"returned_metadata must be one of {RETURNED_METADATA}, not {mode!r}")
    if mode == 'compact':
        files, _ = metadata_settings(sampler_config)
        if files == 'none' or sampler_config.get('meta_dir') is None:
            raise ValueError('returned_metadata "compact" leaves fields out of the returned molecules, so the '
                             'metadata files must keep them: set meta_dir and metadata_files "per_trajectory" or '
                             '"per_task".')
    return mode


def returned_momenta(sampler_config):
    """Check whether returned structures keep their MD momenta (default ``True``).

    Labeling and storage do not use momenta. Setting ``returned_momenta`` to ``False`` reduces the data
    Parsl transfers and the memory the coordinator holds until labels are stored. The returned structure
    keeps its final positions and cell. The engine's own atoms retain their momenta.
    """
    keep = sampler_config.get('returned_momenta', True)
    if not isinstance(keep, bool):
        raise ValueError(f'returned_momenta must be true or false, not {keep!r}')
    return keep


def task_meta_dir(sampler_config, molecule_objects):
    """Resolve the directory for this task's metadata and trajectory files.

    With ``meta_dir_layout`` set to ``"per_task"``, each task writes its per-trajectory files to a
    ``task-<first molecule id>`` subdirectory of ``meta_dir``. Separate directories reduce contention when
    many tasks create files at once on a parallel filesystem. A task creates its directory only when it
    may write files there.
    """
    meta_dir = sampler_config.get('meta_dir')
    files, layout = metadata_settings(sampler_config)
    trajectories = bool(sampler_config.get('trajectory_frequency')) and sampler_config.get('trajectory_interval') is not None
    if meta_dir is None or layout == 'flat' or not molecule_objects or not (files == 'per_trajectory' or trajectories):
        return meta_dir
    path = os.path.join(meta_dir, 'task-' + molecule_objects[0].get_moleculeid())
    os.makedirs(path, exist_ok=True)
    return path


def check_evaluator_state(molecule, models):
    """Refuse a seed whose metadata ``charge`` or ``mult`` differs from the evaluator's fixed state.

    An evaluator with ``charge`` and ``spin`` attributes (UMA ``omol`` copies, where ``spin`` is the
    spin multiplicity) applies them to every structure, because the engines don't pass a state per
    structure. A seed recording another state would be sampled on one potential energy surface and
    labeled on another. Seeds without the keys are not checked.
    """
    expected = {'charge': getattr(models, 'charge', None), 'mult': getattr(models, 'spin', None)}
    metadata = molecule.get_metadata()
    differing = {key: metadata[key] for key, value in expected.items()
                 if value is not None and key in metadata and metadata[key] != value}
    if differing:
        raise ValueError(f"{molecule.get_moleculeid()} records charge {metadata.get('charge')!r} and multiplicity "
                         f"{metadata.get('mult')!r}, but the evaluator applies charge {expected['charge']!r} and "
                         f"spin multiplicity {expected['mult']!r} to every structure. Set charge and spin in "
                         f"batched_calculator_options to the seeds' state, and sample structures of different "
                         f"states in separate sampler runs.")


def sample_trajectories(molecule_objects, models, sampler_config, engine_class=None, device=None):
    """Seed, schedule, and run MLMD for a group of molecules with a loaded ensemble.

    ``engine_class`` overrides the configured ``driver.engine`` (for tests).
    """
    bundle_dir = sampler_config.get('meta_dir')
    original_molecules = list(molecule_objects)
    molecule_objects = original_molecules
    sampler_config = dict(sampler_config, meta_dir=task_meta_dir(sampler_config, original_molecules))
    driver = driver_settings(sampler_config)
    states = state_settings(sampler_config)
    selection = acquisition_settings(sampler_config)['selection']
    if selection.get('selector') == 'adaptive_ntk':
        has_observations = any(callable(getattr(models, hook, None))
                               for hook in ('observe_uncertainty_batch', 'observe_uncertainty'))
        if not has_observations or states is not None or (driver['engine'] == 'ase' and engine_class is None):
            raise ValueError("Adaptive NTK needs a ground-state packed evaluator that reports ntk_rows.")
        if not getattr(models, 'reports_ntk_rows', True):
            raise ValueError("Adaptive NTK needs a one-state basis of energy rows, or energy and force rows. This "
                             "evaluator's basis has several states or Hessian rows; see Adaptive NTK Selection in "
                             "the acquisition guide.")
        kinds = getattr(models, 'ntk_payload_kinds', None)
        score = selection.get('ntk_score')
        if score == 'forces' and kinds is not None and 'forces' not in kinds:
            raise ValueError('acquisition.selection.ntk_score "forces" needs a basis fitted on forces; set '
                             'fine_tune.ntk.rows to ["energy", "forces"].')
        enable = getattr(models, 'enable_ntk_rows', None)
        if callable(enable):
            enable()
    require_members(models, sampler_config)
    from alframework.tools.molecular_topology import load_reference_topologies, validate_fixed_topology, topology_metadata
    from alframework.tools.molecules import MOLECULE_ID
    from alframework.tools.screen_audit import RuntimeScreenAudit
    from alframework.tools.surface_screen import (
        DECORATING_BUILDERS, anomaly_check_settings, prepare_surface_anomaly_check,
    )
    references = load_reference_topologies(
        sampler_config, [molecule.get_metadata().get(MOLECULE_ID) for molecule in original_molecules])
    topology = references if any(reference is not None for reference in references) else None
    surface_settings = anomaly_check_settings(sampler_config)
    check_surfaces = surface_settings is not None and any(
        set(DECORATING_BUILDERS).intersection(molecule.get_metadata())
        for molecule in original_molecules)
    if sampler_config.get('max_force_cutoff') is not None:
        finite_float(sampler_config['max_force_cutoff'], 'max_force_cutoff', positive=True, unit='in eV/Å')
    screening = topology is not None or check_surfaces or sampler_config.get('max_force_cutoff') is not None
    audit = RuntimeScreenAudit(original_molecules, sampler_config) if screening else None
    if states is not None:
        resolved = {resolve_selected_state(m, states) for m in original_molecules}
        if len(resolved) != 1:
            raise ValueError('A sampler task must share one selected state')
    surface_checks = None
    if topology is not None or check_surfaces:
        valid = []
        valid_references = []
        valid_surface_checks = []
        for molecule, reference in zip(original_molecules, references):
            atoms = molecule.get_atoms()
            # With topology checks on, every structure gets topology metadata, as before surface checks.
            report = topology_metadata(validate_fixed_topology(atoms, reference)) if topology is not None else {}
            try:
                surface_check = prepare_surface_anomaly_check(molecule, surface_settings)
            except ValueError as exc:
                surface_check = None
                report.update(surface_reject_reason='adsorbate_identity', anomaly_check_error=str(exc))
            if surface_check is not None:
                report.update(surface_check.inspect(atoms, 0, 0.))
            reason = report.get('topology_reject_reason') or report.get('surface_reject_reason')
            if report:
                report['screen_reject_reason'] = reason
                audit.record(molecule, 'initial', atoms, diagnostics=report)
                molecule.update_metadata(report)
                if surface_check is not None and reason is None:
                    audit.record(molecule, 'last_valid', atoms, diagnostics=report)
            if reason:
                molecule.update_metadata(dict(trajectory_outcome='rejected', step=0, simulationtime=0.,
                                              acquisition_candidates=[]))
                audit.record(molecule, 'rejected', atoms, diagnostics=report)
                molecule.update_atoms(None)
            else:
                valid.append(molecule)
                valid_references.append(reference)
                valid_surface_checks.append(surface_check)
        molecule_objects = valid
        topology = valid_references if topology is not None else None
        surface_checks = valid_surface_checks if any(check is not None for check in valid_surface_checks) else None
    for molecule in original_molecules:
        molecule.update_metadata(dict(sampling_initial_active_width=len(molecule_objects)))
    _write_rejected_metadata([molecule for molecule in original_molecules
                              if not any(molecule is kept for kept in molecule_objects)],
                             sampler_config, bundle_dir)
    if not molecule_objects:
        if audit is not None:audit.write()
        for molecule in original_molecules:
            molecule.update_metadata(dict(sampling_entered_dynamics_width=0))
        return original_molecules
    if states is not None:
        from alframework.tools.atom_order import TOPOLOGY_ATOM_IDS, validated_atom_ids
        selected = {resolve_selected_state(m, states) for m in molecule_objects}
        if len(selected) != 1:
            raise ValueError('A sampler task must share one selected state')
        if not hasattr(models, 'evaluate_states'):
            raise ValueError('Excited-state sampling requires a multi-state evaluator')
        policy = states['policy']
        configured = [] if policy is None else ([policy['state']] if policy['mode'] == 'fixed' else policy['states'])
        if any(s >= models.n_states for s in configured):
            raise ValueError('Configured state is absent from ensemble')
        for molecule in molecule_objects:
            atoms = molecule.get_atoms()
            if states['gap_pair'] is not None:
                gap_pair = states['gap_pair']
                molecule.update_metadata(dict(gap_pair=gap_pair if isinstance(gap_pair, str) else list(gap_pair)))
            if atoms.pbc.any():
                raise ValueError('Excited-state sampling supports nonperiodic molecules only')
            if TOPOLOGY_ATOM_IDS in atoms.arrays:
                validated_atom_ids(atoms.arrays[TOPOLOGY_ATOM_IDS], len(atoms))
        models = SelectedStateEvaluator(models, selected.pop(), states['gap_pair'])
        if states['gap_seeking'] is not None:
            adjacent_pairs(models.selected_state, models.evaluator.n_states)
    seeds, rngs, schedules, trajectory_files = [], [], [], []
    for molecule in molecule_objects:
        assert isinstance(molecule, MoleculesObject), 'molecule_objects must contain MoleculesObject instances'
        atoms = molecule.get_atoms()
        fixed = has_fixed_atoms(atoms)
        metadata = molecule.get_metadata()
        if sampler_config.get('end_dens') is not None and (
                'surface_builder' in metadata or 'quantum_dot_builder' in metadata or metadata.get('vacuum_axes')
                or fixed):
            raise ValueError('Sampling slabs, nanotubes, quantum dots or structures with fixed atoms (FixAtoms or '
                             'FixCartesian) requires a fixed cell. Set end_dens to null.')
        if sampler_config.get('end_dens') is not None and not atoms.pbc.any():
            raise ValueError(NONPERIODIC_DENSITY)
        if fixed and sampler_config.get('translate_to_center', False):
            raise ValueError('Sampling with fixed atoms (FixAtoms or FixCartesian) requires translate_to_center=false.')
        check_evaluator_state(molecule, models)
        seed = trajectory_seed(molecule.get_moleculeid(), sampler_config.get('random_seed'))
        rng = seeded_rng(seed)
        schedules.append(draw_schedule(sampler_config, rng))
        trajectory_files.append(rng.rand() <= sampler_config.get('trajectory_frequency', 0))
        seeds.append(seed)
        rngs.append(rng)
        if sampler_config.get('translate_to_center', False):
            atoms.set_positions(atoms.get_positions() - atoms.get_center_of_mass())

    maxt = sampler_config['maxt']
    temperatures = [annealing_schedule(0.0, maxt, s['Tamp'], s['Tper'], s['Tsrt'], s['Tend']) for s in schedules]
    for molecule, temperature in zip(molecule_objects, temperatures):
        molecule.update_metadata(initialize_velocities(
            molecule.get_atoms(), temperature, sampler_config.get('velocity_initialization', 'preserve'),
            molecule_id=molecule.get_moleculeid(), random_seed=sampler_config.get('random_seed'),
            initial_velocity_temperature_K=sampler_config.get('initial_velocity_temperature_K')))
    engine_args = ([molecule.get_atoms() for molecule in molecule_objects], models, sampler_config['dt'],
                   temperatures, rngs, sampler_config.get('MLMD_calculator_options'))
    friction_options = {}
    if 'friction_per_fs' in sampler_config:
        friction_options['friction'] = langevin_friction(sampler_config['friction_per_fs'])
    apply_driver_threads(sampler_config)
    if engine_class is None:
        engine = make_engine(driver['engine'], *engine_args, device=device, **friction_options)
    else:
        engine = engine_class(*engine_args, **friction_options)
    interval = sampler_config.get('trajectory_interval')
    meta_dir = sampler_config.get('meta_dir')
    try:
        attach_directory = getattr(engine, 'attach_directory', None)
        for index, molecule in enumerate(molecule_objects):
            if callable(attach_directory) and meta_dir is not None:
                attach_directory(index, os.path.join(meta_dir, 'dynamics-' + molecule.get_moleculeid()))
            if trajectory_files[index] and interval is not None and meta_dir is not None:
                engine.attach_trajectory(index, meta_dir + "/metadata-" + molecule.get_moleculeid() + '.traj', interval)
        run_mlmd_trajectories(molecule_objects, engine, schedules, sampler_config, seeds,
                              topology=topology, surface_checks=surface_checks, screen_audit=audit, bundle_dir=bundle_dir)
        entered = molecule_objects[0].get_metadata()['sampling_entered_dynamics_width']
        for molecule in original_molecules:
            molecule.update_metadata(dict(sampling_entered_dynamics_width=entered))
        return original_molecules
    finally:
        close = getattr(engine, 'close', None)
        if callable(close):
            close()
        if audit is not None:audit.write()


# These modules expose their loader signatures without importing the worker's ML stack.
_LOADER_MODULES = (
    'alframework.ml_interfaces.hippynn',
    'alframework.ml_interfaces.hippynn.interface',
    'alframework.ml_interfaces.hippynn_interface',
    'alframework.ml_interfaces.hippynn.ntk_basis',
    'alframework.ml_interfaces.fine_tuning.mace',
    'alframework.ml_interfaces.fine_tuning.uma',
)
# These loaders import PyTorch at module scope. Check only the required arguments and
# misplaced options we can diagnose on a coordinator without PyTorch.
_LOCAL_NOVELTY = 'alframework.samplers.local_novelty.load_local_novelty_batched'
_WORKER_LOADER_REQUIRED = {
    _LOCAL_NOVELTY: ('base_loader', 'reference_path'),
    'alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk': ('properties_list',),
    'alframework.ml_interfaces.ntk.mace.load_mace_ntk': (),
    'alframework.ml_interfaces.ntk.uma.load_uma_ntk': (),
}


def _validate_loader_options(path, options):
    """Check ALF's loaders before submission. External loaders may exist only on workers."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("batched_calculator_options must be a mapping.")
    if not isinstance(path, str):
        return
    # The worker passes device by keyword even for loaders installed only on the worker.
    if 'device' in options:
        raise ValueError(f"{path} receives device from the worker. Set device at the top level of the sampler "
                         "configuration, outside batched_calculator_options and base_options.")
    if path not in _WORKER_LOADER_REQUIRED and path.rpartition('.')[0] not in _LOADER_MODULES:
        return
    if 'model_directory' in options:
        raise ValueError(f"{path} receives model_directory from the worker. Remove it from the loader options.")
    if path in _WORKER_LOADER_REQUIRED:
        for key in _WORKER_LOADER_REQUIRED[path]:
            if key not in options:
                raise ValueError(f"{path} requires {key} in batched_calculator_options.")
        for key in ('compile_networks', 'warn_low_distances', 'ntk_batch_size'):
            if key in options:
                hint = "Remove the option or choose a loader that supports it."
                if path == _LOCAL_NOVELTY and key != 'ntk_batch_size':
                    hint = "Put options for the wrapped loader in base_options."
                raise ValueError(f"{path} cannot take batched_calculator_options.{key}={options[key]!r}. {hint}")
        if path == _LOCAL_NOVELTY:
            _validate_loader_options(options['base_loader'], options.get('base_options'))
        return

    import inspect
    from alframework.tools.config import load_module_from_string

    loader = load_module_from_string(path)
    try:
        # Mirror worker_ensemble's positional model directory and keyword device.
        inspect.signature(loader).bind(None, device=None, **options)
    except TypeError as error:
        raise ValueError(f"Invalid batched_calculator_options for {path} ({error}).") from error
    validate = getattr(loader, 'validate_settings', None)
    if validate is not None:
        validate(options)


def _batched_calculator_options(config):
    """Check that the worker will pass ntk_batch_size to a loader. The loader owns its value."""
    if 'ntk_batch_size' in config:
        raise ValueError(f"This sampler does not read top-level ntk_batch_size={config['ntk_batch_size']!r}. "
                         "Set batched_calculator_options.ntk_batch_size instead.")
    options = config.get('batched_calculator_options')
    if config.get('batched_calculator') is None and isinstance(options, dict) and 'ntk_batch_size' in options:
        raise ValueError(f"batched_calculator_options.ntk_batch_size={options['ntk_batch_size']!r} "
                         "requires batched_calculator. Supply a batched loader or remove the option.")
    return options


def _validate_batched_calculator(config, master_config):
    from alframework.tools.molecular_topology import check_topology_settings
    from alframework.tools.surface_screen import anomaly_check_settings
    sampler_udd(config)
    # A mistake in either screen would otherwise fail every sampler task, or leave the screen off.
    check_topology_settings(config)
    anomaly_check_settings(config)
    _validate_loader_options(config.get('batched_calculator'), _batched_calculator_options(config))


@alf_task('sampler', declares=('returned_metadata', 'returned_momenta', 'metadata_files', 'frame_spool',
                               'MLMD_calculator_options'),
          validate_config=_validate_batched_calculator)
def mlmd_trajectories_task(molecule_objects, sampler_config, model_path, current_model_id, gpus_per_node=None,
                           frame_spool=None):
    """Run MLMD for several trajectories in one task.

    Args:
        molecule_objects (list): MoleculesObject instances to sample.
        sampler_config (dict): ``simple_mlmd_sampling_task`` settings plus the
            optional ``driver``, ``batching``, ``acquisition``,
            ``random_seed``, and ``device`` keys described in this module.
        model_path (str): Model path pattern from the master configuration.
        current_model_id (int): Model generation to sample with.
        gpus_per_node (int): GPU assignment cap when worker visibility is unmasked.

    Returns:
        (list): One MoleculesObject per input. ``atoms`` is the selected frame
        for eligible trajectories and ``None`` otherwise.
    """
    sampler_udd(sampler_config)
    if sampler_config.get('use_potential_specific_code') is not None:
        raise ValueError("mlmd_trajectories_task does not support use_potential_specific_code; "
                         "use simple_mlmd_sampling_task.")
    device = sampling_device(sampler_config, gpus_per_node)
    # sample_trajectories validates the driver settings; only the engine's optional model loader is needed here.
    engine = (sampler_config.get('driver') or {}).get('engine', 'ase')
    named = isinstance(engine, str) and (engine in BUILT_IN_ENGINES or '.' in engine)
    load_models = getattr(named_engine_class(engine), 'load_models', None) if named else None
    if load_models is not None:
        # The engine loads its own models, such as in a subprocess; this process keeps its device untouched.
        models = load_models(model_path.format(current_model_id), device, sampler_config)
    else:
        use_device(device)
    if state_settings(sampler_config) is not None:
        for molecule in molecule_objects:
            molecule.update_metadata(dict(sampling_task_width=len(molecule_objects),
                                           sampling_engine=driver_settings(sampler_config)['engine']))
    if load_models is None:
        models = worker_ensemble(sampler_config, model_path.format(current_model_id) + '/', device)
    results = sample_trajectories(list(molecule_objects), models, sampler_config, device=device)
    if frame_spool is not None:
        from alframework.tools.sampled_frames import stage_sampled_frames

        return stage_sampled_frames(results, *frame_spool)
    return results


class _LoadedEnsemble(threading.local):
    """The ensemble this thread loaded last, by its settings. A promoted model directory never changes, so later
    tasks with the same model, loader, and device reuse it instead of reading every checkpoint again.

    Threads don't share one: a calculator keeps its latest structure and results, so tasks running side by side in
    one process would read each other's energies, forces and uncertainties.
    """

    def __init__(self):
        self.models = {}


_WORKER_ENSEMBLE = _LoadedEnsemble()


def worker_ensemble(sampler_config, model_directory, device):
    """Load the sampler's ensemble, or return the one this worker thread already loaded for the same model."""
    import json
    batched = sampler_config.get('batched_calculator') is not None
    options = _batched_calculator_options(sampler_config) or {}
    key = (sampler_config.get('batched_calculator') if batched else sampler_config.get('ase_calculator'),
           str(model_directory), str(device), json.dumps(options, sort_keys=True, default=str))
    models = _WORKER_ENSEMBLE.models
    if key not in models:
        models.clear()  # Free the previous model's memory before loading the new one.
        if batched:
            loader = load_module_from_config(sampler_config, 'batched_calculator')
            models[key] = loader(model_directory, device=device, **options)
        else:
            calc_class = load_module_from_config(sampler_config, 'ase_calculator')
            models[key] = calc_class(model_directory, device=device)
    return models[key]
