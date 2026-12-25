"""Sampler task submission for the ALF coordinator.

Single-structure sampler tasks (``molecule_object``) are submitted one task
per structure. Multi-trajectory sampler tasks
(``molecule_objects``, e.g. ``batched_mlmd.mlmd_trajectories_task``) select
their grouping with the sampler configuration's ``driver`` block:

``"driver": {"strategy": "single"}`` (default)
    One trajectory per task, submitted immediately.

``"driver": {"strategy": "batched"}``
    Trajectories wait in a buffer configured by the ``batching`` block and
    are submitted in groups of up to ``batch_size``.

In both cases the sampler queue counts structures, so ``parallel_samplers``
keeps its per-structure meaning. Settings are read once at startup; waiting
structures are held in memory only.

With ``acquisition.selection.mode`` ``cohort_top_k``, every structure is first
admitted to a :class:`~alframework.tools.cohorts.CohortPool` and sampled with
its cohort's pinned model; :meth:`SamplerCoordinator.harvest` releases each
cohort's selected frames for labeling once the whole cohort has finished.
"""

import inspect
import shutil
from pathlib import Path
from tempfile import mkdtemp

from alframework.samplers.acquisition import cohort_selection
from alframework.samplers.engines.biases import sampler_udd
from alframework.tools.batching import (
    BatchedSubmitter, SampledFrameQueue, StartupSettings, batching_settings, check_full_only, default_batch_key,
)
from alframework.tools.config import integer, stored_label_budget
from alframework.tools.sampled_frames import FrameRetirement, data_by_reference_settings
from alframework.tools.capabilities import require, supports
from alframework.tools.cohorts import CohortPool
from alframework.ml_interfaces.ensemble_inference import ADJACENT_GAPS
from alframework.tools.gap_seeking import gap_seeking_settings
from alframework.tools.sampling_windows import validated_windows, window_number, windowed_config
from alframework.tools.trajectory_summary import TrajectorySummary
from alframework.tools.velocities import velocity_initialization_settings

STRATEGIES = ("single", "batched")
ENGINES = ("ase", "torchsim", "alchemi", "lammps")
BATCHED_ENGINES = ("torchsim", "alchemi")
# Read once at startup. Cutoffs set what a cohort's scores mean, so they stay fixed only in cohort mode.
FIXED_SETTINGS = ("driver", "batching", "acquisition", "model_mode", "state_selection", "gap_uncertainty",
                  "gap_seeking", "sampling_windows", "velocity_initialization", "initial_velocity_temperature_K")
FIXED_COHORT_SETTINGS = ("Escut", "Fscut", "gap_std_cut")


def state_settings(config):
    """Validate opt-in molecular state selection without importing model libraries."""
    mode = config.get('model_mode', 'ground_state')
    if mode not in ('ground_state', 'excited_state'):
        raise ValueError('model_mode must be ground_state or excited_state')
    seeking = gap_seeking_settings(config)
    if mode == 'ground_state':
        if 'state_selection' in config or 'gap_uncertainty' in config:
            raise ValueError('State selection/gap uncertainty requires model_mode excited_state')
        return None
    policy = config.get('state_selection')
    if policy is not None:
        if not isinstance(policy, dict) or policy.get('mode') not in ('fixed', 'batch_cycle'):
            raise ValueError('state_selection requires fixed or batch_cycle mode')
        states = [policy.get('state')] if policy['mode'] == 'fixed' else policy.get('states')
        if not isinstance(states, (list, tuple)) or not states:
            raise ValueError('State selection requires a nonempty state list')
        for state in states:
            integer(state, 'state_selection state', minimum=0)
        if len(set(states)) != len(states):
            raise ValueError('State cycling cannot contain duplicate states')
        unknown = set(policy) - {'mode', 'state', 'states', 'block_size'}
        if unknown:
            raise ValueError(f'Unknown state_selection settings: {sorted(unknown)}')
        if 'block_size' in policy:
            block = policy['block_size']
            if policy['mode'] != 'batch_cycle':
                raise ValueError('state_selection.block_size requires batch_cycle mode')
            integer(block, 'state_selection.block_size', minimum=1)
    pair = None
    if 'gap_uncertainty' in config:
        gap = config['gap_uncertainty']
        if isinstance(gap, dict) and 'pairs' in gap:
            # The largest spread among S0-S1, S1-S2, ... on each frame, under one gap_std_cut.
            if 'pair' in gap or gap['pairs'] != ADJACENT_GAPS:
                raise ValueError('gap_uncertainty takes either a pair or "pairs": "adjacent"')
            return dict(policy=policy, gap_pair=ADJACENT_GAPS, gap_seeking=seeking)
        pair = gap.get('pair') if isinstance(gap, dict) else None
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('gap_uncertainty requires a pair of ordered states')
        for state in pair:
            integer(state, 'gap_uncertainty pair state', minimum=0)
        if pair[0] >= pair[1]:
            raise ValueError('Gap pair must be lower state followed by upper state')
    return dict(policy=policy, gap_pair=pair, gap_seeking=seeking)


def resolve_selected_state(molecule, settings, ordinal=None):
    metadata = molecule.get_metadata()
    policy = settings['policy']
    if 'selected_state' in metadata:
        state = integer(metadata['selected_state'], 'Selected state', minimum=0)
        source = metadata.get('selected_state_source', 'metadata')
    elif policy is None:
        raise ValueError('Excited-state sampling requires selected_state metadata or state_selection')
    elif policy['mode'] == 'fixed':
        state, source = policy['state'], 'state_selection.fixed'
    else:
        if ordinal is None:
            raise ValueError('Unresolved state cycling requires coordinator admission')
        # Each state holds for block_size admissions in a row, so a refill of that many fills one batch.
        block = policy.get('block_size', 1)
        state, source = policy['states'][(ordinal // block) % len(policy['states'])], 'state_selection.batch_cycle'
    molecule.update_metadata(dict(selected_state=state, selected_state_source=source))
    if ordinal is not None:
        molecule.update_metadata(dict(sampling_admission_ordinal=ordinal))
    return state


def driver_threads(sampler_config):
    """``driver.threads``: the CPU threads each trajectory's model evaluation uses, or None (default) for the threads
    the sampler worker has, which is torch's own default and follows ``OMP_NUM_THREADS``, such as Parsl's
    ``cpu_affinity`` sets. Every engine reads it the same way."""
    threads = (sampler_config.get("driver") or {}).get("threads")
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError(f"driver.threads must be a positive integer; received {threads!r}.")
    return threads


def apply_driver_threads(sampler_config):
    """Set torch's threads in this process to ``driver.threads``, when it is set and torch is installed."""
    threads = driver_threads(sampler_config)
    if threads is None:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(threads)


def driver_settings(sampler_config):
    """Return validated ``driver`` settings for a multi-trajectory sampler.

    Without ``driver.strategy``, a ``batching`` block means ``"batched"``, and no block ``"single"``.
    """
    velocity_initialization_settings(sampler_config)
    block = sampler_config.get("driver") or {}
    if not isinstance(block, dict):
        raise ValueError("driver must be a dictionary.")
    unknown = set(block) - {"strategy", "engine", "threads"}
    if unknown:
        raise ValueError(f"Unknown driver settings: {sorted(unknown)}.")
    strategy = block.get("strategy", "batched" if sampler_config.get("batching") is not None else "single")
    engine = block.get("engine", "ase")
    if strategy not in STRATEGIES:
        raise ValueError(f"driver.strategy must be one of {STRATEGIES}; received {strategy!r}.")
    if engine not in ENGINES and not (isinstance(engine, str) and "." in engine):
        raise ValueError(f"driver.engine must be one of {ENGINES} or the import path of an engine class; "
                         f"received {engine!r}.")
    if sampler_config.get("lammps") is not None and engine != "lammps":
        raise ValueError(f"The sampler's lammps settings need driver.engine 'lammps'; received {engine!r}.")
    # A built-in engine or one of your own, by import path; see alframework.samplers.engines.factory.
    from alframework.samplers.engines.factory import engine_class
    found = engine_class(engine)
    accepts_batched = engine in BATCHED_ENGINES or getattr(found, "accepts_batched_calculator", False)
    validate = getattr(found, "validate_settings", None)
    if validate is not None:
        validate(sampler_config, strategy)
    states = state_settings(sampler_config)
    if sampler_config.get("batched_calculator") is not None and not accepts_batched and states is None:
        raise ValueError(f"batched_calculator needs an engine that evaluates batches ('torchsim', 'alchemi', or a "
                         f"class with accepts_batched_calculator = True); engine {engine!r} uses ase_calculator.")
    batching = batching_settings(sampler_config)
    if strategy == "batched" and batching is None:
        raise ValueError("driver.strategy 'batched' requires a sampler 'batching' block.")
    if strategy == "single" and batching is not None:
        raise ValueError("A sampler 'batching' block requires driver.strategy 'batched'.")
    return {"strategy": strategy, "engine": engine, "batching": batching, "threads": driver_threads(sampler_config)}


def check_md_duration(sampler_config):
    """Refuse a ``dt``, ``maxt`` or ``Ncheck`` no trajectory could run with, before any sampler task does. A sampler
    task of your own that doesn't use them needn't set them."""
    if all(key in sampler_config for key in ('dt', 'maxt', 'Ncheck')):
        from alframework.tools.annealing import md_steps
        md_steps(sampler_config['dt'], sampler_config['maxt'], sampler_config['Ncheck'])


def check_sampler_udd(task, config, *, n_models=None):
    """Validate each active window for samplers that use ALF's calculator options."""
    if supports(task, 'MLMD_calculator_options'):
        legacy = supports(task, 'udd_bias_weight')
        for window in config.get('sampling_windows') or [{}]:
            sampler_udd({**config, **window}, allow_legacy=legacy, n_models=n_models)


def check_trained_models(sampler_config, ML_config):
    """Ask a multi-trajectory sampler's engine whether it can run the models ``ML_config`` trains, before any are."""
    from alframework.samplers.engines.factory import engine_class
    engine = driver_settings(sampler_config)['engine']
    validate = getattr(engine_class(engine), 'validate_training', None)
    if validate is not None:
        validate(sampler_config, ML_config)


class SamplerCoordinator(BatchedSubmitter):
    """Submit sampler work; ``queue`` replaces ``sampler_task_queue``.

    Args:
        sampler_task: The loaded ``sampler_task`` Parsl app.
        sampler_task_path (str): Its import string.
        sampler_config (dict): Sampler configuration.
        master_config (dict): Used to check that ``full_only`` batches can fill, and for
            ``trajectory_summary_path``, which is read once, here.
    """

    def __init__(self, sampler_task, sampler_task_path, sampler_config, master_config=None, *, start_spool=True):
        velocity_initialization_settings(sampler_config)
        check_md_duration(sampler_config)
        parameters = inspect.signature(sampler_task.func).parameters
        for setting, default in (('returned_metadata', 'full'), ('returned_momenta', True)):
            if sampler_config.get(setting, default) == default:
                continue
            # Checked here, before any task runs, rather than as failed sampler tasks.
            require(sampler_task, sampler_task_path, setting)
            from alframework.samplers import batched_mlmd
            getattr(batched_mlmd, setting)(sampler_config)
        self._states = state_settings(sampler_config)
        self._admission_ordinal = 0
        self.multi_trajectory = "molecule_objects" in parameters
        self.frame_directory = None
        self.frame_retirement = None
        self._frame_batch = 0
        reference = data_by_reference_settings(master_config)
        spool = reference['directory'] if reference is not None and reference['sampler_frames'] else None
        self.spool_root = Path(spool) if spool is not None else None
        self._keep_sampler_frames = spool is not None and reference['keep_files']
        if spool is not None:
            require(sampler_task, sampler_task_path, 'frame_spool', 'data_by_reference sampler_frames')
            if 'frame_spool' not in parameters or not self.multi_trajectory:
                raise ValueError(f'data_by_reference sampler_frames needs {sampler_task_path} to take molecule_objects '
                                 'and frame_spool, as the batched MLMD sampler does.')
            if stored_label_budget(master_config) is None:
                raise ValueError('data_by_reference sampler_frames requires a finite workflow with '
                                 'maximum_stored_labels.')
        self.pool = None
        self._without_label = 0  # see take_without_label
        summary_path = (master_config or {}).get("trajectory_summary_path")
        self._summary = None if summary_path is None else TrajectorySummary(summary_path)
        self._windows = validated_windows(sampler_config)
        check_sampler_udd(sampler_task, sampler_config)
        self._window = None
        if not self.multi_trajectory:
            if self._windows is not None:
                raise ValueError("sampling_windows requires a sampler_task that accepts molecule_objects.")
            if self._states is not None:
                raise ValueError('Excited-state sampling requires a multi-trajectory sampler task')
            if "driver" in sampler_config or "batching" in sampler_config or \
                    "selection" in (sampler_config.get("acquisition") or {}):
                raise ValueError("Sampler driver, batching, and acquisition.selection settings require a "
                                 "sampler_task that accepts molecule_objects; {} accepts a single "
                                 "molecule_object.".format(sampler_task_path))
            screens = enabled_screens(sampler_config)
            if screens:
                raise ValueError("{} run only in alframework.samplers.batched_mlmd.mlmd_trajectories_task; {} "
                                 "would skip them. For ASE dynamics, use that task with "
                                 "driver {{\"strategy\": \"single\", \"engine\": \"ase\"}}.".format(
                                     ", ".join(screens), sampler_task_path))
            super().__init__(sampler_task, None)
            self.driver = None
            return
        for number in range(len(self._windows or ())):
            # A window that would fail later, such as gap-seeking with UDD, should stop the run now.
            driver_settings(windowed_config(sampler_config, self._windows, number))
            check_md_duration(windowed_config(sampler_config, self._windows, number))
        self.driver = driver_settings(sampler_config)
        settings = self.driver["batching"] or {"batch_size": 1, "partial_policy": "timeout",
                                               "max_wait_seconds": 0.0}
        check_full_only(settings, (master_config or {}).get("parallel_samplers"), "parallel_samplers", "Sampler")
        selection = cohort_selection(sampler_config)
        if selection is not None:
            if spool is not None:
                raise ValueError('data_by_reference sampler_frames requires immediate selection without cohorts.')
            self.pool = CohortPool(selection)
        super().__init__(sampler_task, settings, key_function=lambda molecule:
                         _model_batch_key(molecule, excited=self._states is not None))
        if start_spool:
            self.start_frame_spool()
        fixed = FIXED_SETTINGS + (FIXED_COHORT_SETTINGS if self.pool is not None else ())
        self._startup_settings = StartupSettings(sampler_config, fixed, "sampler")

    def check_reloaded(self, master_config):
        """Refuse a reloaded master configuration this coordinator's batches couldn't run with."""
        check_full_only(self.settings, master_config.get("parallel_samplers"), "parallel_samplers", "Sampler")

    def start_frame_spool(self):
        """Create the spool after workflow validation succeeds and the coordinator owns the run."""
        if self.spool_root is None or self.frame_directory is not None:
            return
        self.spool_root.mkdir(parents=True, exist_ok=True)
        self.frame_directory = mkdtemp(dir=self.spool_root.resolve(), prefix='run-')
        if not self._keep_sampler_frames:
            self.frame_retirement = FrameRetirement()
        self.queue = SampledFrameQueue(self.buffer)

    def apply_window(self, sampler_config, stored_labels):
        """Return the configuration new sampler tasks should use at this count of stored labels."""
        if self._windows is None:
            return sampler_config
        number = window_number(self._windows, stored_labels)
        if number != self._window:
            print(f"Sampling window {number} of {len(self._windows) - 1} applies at {stored_labels} stored labels.")
            self._window = number
        return windowed_config(sampler_config, self._windows, number)

    def submit(self, molecule_object, input_dicts):
        """Submit (or buffer) one structure; in cohort mode, admit it to a cohort first."""
        if self._states is not None:
            resolve_selected_state(molecule_object, self._states, self._admission_ordinal)
            self._admission_ordinal += 1
        if self.pool is not None:
            model_id = _lookup("current_model_id", input_dicts)
            molecule_object.update_metadata({"sampling_model_id": self.pool.admit(molecule_object, model_id)})
        elif self.multi_trajectory:
            molecule_object.update_metadata({"sampling_model_id": _lookup("current_model_id", input_dicts)})
        super().submit(molecule_object, input_dicts)

    def submit_ready(self, input_dicts, flush=False):
        """Submit every ready batch. A partial batch pinned to a model older than the current one is submitted
        too: structures sampled from now on are pinned to a newer model, so it could never fill."""
        if self.batched and not flush:
            current = _lookup("current_model_id", input_dicts)
            position = -2 if self._states is not None else -1
            flush = lambda key: key[position] is not None and key[position] < current
        return super().submit_ready(input_dicts, flush)

    def _group_task(self, group, input_dicts):
        # Every member of a group shares one model generation (see _model_batch_key).
        model_id = group[0].get_metadata()["sampling_model_id"]
        inputs = {"current_model_id": model_id}
        if self.frame_directory is not None:
            inputs['frame_spool'] = (self.frame_directory, self._frame_batch)
            self._frame_batch += 1
        return super()._group_task(group, [inputs, *input_dicts])

    def collect_frames(self):
        if self.frame_directory is not None:
            self.queue.collect()

    def cleanup_frames(self):
        """Finish the spool after all Parsl allocations have closed."""
        if self.frame_directory is None:
            return
        try:
            if self._keep_sampler_frames:
                files = list(Path(self.frame_directory).glob('batch-*.pkl'))
                size = sum(path.stat().st_size for path in files)
                print(f'Sampler spool: retained {len(files)} batch files ({size:,} bytes) at {self.frame_directory}',
                      flush=True)
            else:
                shutil.rmtree(self.frame_directory)
        except OSError as exc:
            print(f'Could not finalize sampler frame spool {self.frame_directory}: {exc}', flush=True)

    def harvest(self, sampler_results):
        """Return the frames to label from harvested sampler results.

        Without cohorts these are the results whose ``atoms`` is set.
        With cohorts, results (and members of failed tasks) are recorded in the
        pool and the selected frames of every completed cohort are returned.
        """
        failed = list(getattr(self.queue, "failed_inputs", []))
        if failed:
            self.queue.failed_inputs.clear()
        if self.frame_directory is not None:
            if self.frame_retirement is not None:
                self.frame_retirement.register(sampler_results)
            if self._summary is not None:
                self._summary.append_rows((frame.summary for frame in sampler_results), failed)
            frames = [frame for frame in sampler_results if frame.path is not None]
            self._without_label += len(sampler_results) - len(frames)
            return frames
        if self._summary is not None:
            self._summary.append(sampler_results, failed)
        if self.pool is None:
            frames = [structure for structure in sampler_results if structure.get_atoms() is not None]
            self._without_label += len(sampler_results) - len(frames)
            return frames
        for structure in sampler_results:
            self.pool.record(structure)
        self.pool.record_failed(failed)
        frames = self.pool.ready()
        self._without_label += self.pool.take_unselected()
        return frames

    def take_without_label(self, failed_structures=0):
        """Sampled structures whose sampling ended without a frame to label since the last call, for retraining
        that counts sampled structures (:mod:`alframework.tools.retraining`).

        These are the harvested results that hold no frame, and members of finished cohorts that weren't selected.
        ``failed_structures`` (from :meth:`take_failed_structures`) adds the members of failed sampler tasks; a cohort
        already counts its own, when it finishes.
        """
        count = self._without_label + (failed_structures if self.pool is None else 0)
        self._without_label = 0
        return count

    def status(self):
        return None if self.pool is None else self.pool.status()

    def describe(self):
        if not self.multi_trajectory:
            return "one structure per sampler task"
        if self.driver["strategy"] == "single":
            return "one trajectory per task ({} engine)".format(self.driver["engine"])
        return "{} engine, ".format(self.driver["engine"]) + super().describe()


def enabled_screens(sampler_config):
    """The runtime structure screens a sampler config turns on, which only the trajectory sampler runs."""
    from alframework.tools.molecular_topology import topology_enabled
    from alframework.tools.surface_screen import anomaly_check_settings

    screens = []
    if topology_enabled(sampler_config):
        screens.append("topology_check")
    if anomaly_check_settings(sampler_config) is not None:
        screens.append("anomaly_check")
    if sampler_config.get("max_force_cutoff") is not None:
        screens.append("max_force_cutoff")
    return screens


def _lookup(name, input_dicts):
    for values in input_dicts:
        if name in values:
            return values[name]
    raise ValueError(f"Sampler submission requires {name!r}.")


def _model_batch_key(molecule, excited=False):
    """Group by PBC and pinned model generation, so a batch never mixes models."""
    key = default_batch_key(molecule) + (molecule.get_metadata().get("sampling_model_id"),)
    return key + (molecule.get_metadata().get('selected_state'),) if excited else key
