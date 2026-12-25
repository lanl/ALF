Configuration
=============

ALF runs are configured with a small set of JSON files plus a Python Parsl
resource file. The master configuration is the entry point: it names the task
functions, points to the stage-specific config files, and defines the output
paths ALF uses while the active-learning loop runs.

The master configuration gives the name of each stage file, so you can name them as
you like. The examples often use backend names, such as ``mlmd_config.json``,
``hippynn_config.json``, and ``orca_config.json``. The roles are:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Purpose
   * - ``master_config.json``
     - Connects all workflow stages, output paths, queue thresholds, and Parsl
       resource configurations.
   * - ``builder_config.json``
     - Defines how initial structures are loaded or constructed.
   * - ``sampler_config.json``
     - Defines ML-driven sampling behavior and uncertainty thresholds.
   * - ``ml_config.json``
     - Defines model training, model loading, architecture, and data keys.
   * - ``qm_config.json``
     - Defines the external electronic-structure calculation.
   * - ``parsl_configs.py``
     - Defines local or cluster executors used by ALF tasks.

How ALF Uses These Files
------------------------

When you run ALF, pass the master configuration explicitly:

.. code-block:: bash

   python -m alframework --master master_config.json

ALF loads the master config first, then loads the builder, sampler, ML, and QM
configs named by ``*_config_path`` fields. The combined settings are used to
initialize Parsl tasks, queues, restart state, and output locations.

In practice, this means most workflow changes can be made by editing config
files rather than Python source code. Python changes are needed only when you
add a new task implementation, parser, builder, sampler, or model backend.

During the active-learning loop, ALF re-reads the master and stage configs on every
iteration, so most edits apply to tasks submitted afterward without a restart. Each
reload is read as the run started: the ``scaling`` and ``sizing`` values from startup
apply to it. An edit the run can't work with is refused, such as a
``parallel_samplers`` or ``target_queued_QM`` below a ``full_only`` batch size, which
would leave a batch that never fills, a limit that isn't a number, a stage config its
task rejects, or one that lacks a setting its task requires. If a config fails to load
or is refused, ALF reports it on every pass and keeps using all the previous configs
until the files are fixed.

These are read once at startup, so changing them requires a restart:

* In the master config: the Parsl configuration, the task and ``plotting_utility`` import
  strings, ``status_path``, ``h5_path``, ``model_path``, ``held_labels_dir``,
  ``maximum_stored_labels``, ``run_report``, ``trajectory_summary_path``, the
  ``coordinator_*`` settings, ``sizing``, ``scaling``, and the :ref:`large-run settings <configuration-large-runs>`.
* ``batching`` in the sampler and QM configs.
* In the sampler config: ``driver``, ``acquisition``, ``model_mode``, ``state_selection``,
  ``gap_uncertainty``, ``gap_seeking``, and ``sampling_windows``.
* With cohort selection, also ``Escut``, ``Fscut``, and ``gap_std_cut``.

If you change one of the config settings during a run, ALF warns once and keeps the value it
started with. An edit to ``master_directory`` is refused, because the other relative paths
are read from it. So is one that changes what the labels mean, such as a
``properties_list`` factor. To change sampling partway through a run on purpose, use
:ref:`sampling windows <samplers-sampling-windows>`.

Master Configuration
--------------------

The master config controls the workflow wiring. Its fields, by purpose:

Workflow Wiring
~~~~~~~~~~~~~~~

The tasks, files and outputs of the run.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``master_directory``
     - Base directory for relative paths. ``"pwd"`` means the directory where
       ALF is launched.
   * - ``builder_config_path``, ``sampler_config_path``, ``ML_config_path``,
       ``QM_config_path``
     - Stage-specific config files loaded after the master config.
   * - ``builder_task``, ``sampler_task``, ``ML_task``, ``QM_task``
     - Import strings for the Parsl task functions ALF will submit.
   * - ``h5_path``
     - Output pattern for HDF5 training batches, commonly
       ``h5store/data-{:04d}.h5``.
   * - ``model_path``
     - Output pattern for model directories, commonly
       ``models/model-{:04d}``.
   * - ``status_path``
     - Restart/progress state file, commonly ``status.txt``.
   * - ``QM_scratch_dir``
     - Directory where QM tasks write per-structure input, output, and scratch
       files.
   * - ``properties_list``
     - Mapping from ALF property names to HDF5 dataset names, property scope,
       and unit conversion factors. See :ref:`configuration-property-names`, and
       :doc:`units` for the conversion direction and common factors.
   * - ``parsl_configuration``
     - Parsl resource configuration used for normal runs.
   * - ``parsl_debug_configuration``
     - Optional smaller Parsl configuration used by stage-test commands.
   * - ``sampler_resource_specification``
     - Optional. The Parsl resource specification of every builder and sampler task, such as
       ``{"num_nodes": 1, "num_ranks": 32}``, for a sampler executor in Parsl's MPI mode. See
       :ref:`parsl-sampler-cores`.

Loop Control
~~~~~~~~~~~~

How much work the loop keeps in flight, when it retrains, and when it stops.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``gpus_per_node``
     - Number of GPUs on each ML or sampler node. The two share this value, and a GPU
       mask on the worker takes precedence over it. See :doc:`parsl`.
   * - ``target_queued_QM``, ``parallel_samplers``, ``minimum_QM``, ``bootstrap_set``
     - Queue-depth controls for the active-learning loop. These count structures,
       including when tasks are batched. Finished sampler tasks are collected once
       more than ``minimum_QM`` have finished, or once every running one has. See
       :doc:`batching`. ``target_queued_QM`` and ``parallel_samplers`` must be above 0
       at startup. Setting either to 0 during active learning pauses the run: work
       already running finishes, and no new structures are built. A bootstrap stops
       with an error once ``bootstrap_set`` structures have failed and none has a label.
   * - ``retraining``
     - When to retrain: ``{"after": N}`` once N new converged labels are held, or with
       ``"counts": "sampled"``, once N sampled structures are resolved, whether or not
       they yielded a label. The older ``save_h5_threshold`` N - 1 still works in its
       place. See :ref:`batching-retraining`.
   * - ``finite_bootstrap``
     - Optional. ``true`` is for a builder reading a fixed list of seeds: the bootstrap
       labels seeds in order until ``bootstrap_set`` labels have converged. The default
       is ``false``, which keeps building until ``bootstrap_set`` labeling tasks have
       finished, converged or not.
   * - ``bootstrap_spares``
     - Optional, with ``finite_bootstrap``. The number of extra seeds after the first
       ``bootstrap_set``, default ``0``. Each failed label, unconverged or lost with its
       worker, and each seed whose builder task was lost, lets the bootstrap label one
       spare, so a clean bootstrap labels none. Once every seed is built, a partly filled
       QM batch is submitted even with ``"partial_policy": "full_only"``. If
       labels still fail once the spares are used, ALF trains on the labels that
       converged, and stops with an error only if none did. The seed list needs
       ``bootstrap_set + bootstrap_spares`` structures.
   * - ``maximum_stored_labels``
     - Optional. ALF stops after storing at least this many converged labels. It
       starts no new work, lets any running training finish and be promoted, reports
       what it dropped, releases its allocations, and exits. Labels that finished
       but weren't stored yet are stored in one last shard, which no model trained
       on. If the last training fails, ALF exits with code 1 and names the newest
       model it has. If that training failed, or the run was stopped during it,
       starting the run again repeats it on every stored label. Sampler and QM
       work still running isn't stored. Labels are counted when a batch is stored,
       so a run overshoots by up to one batch, plus that last shard. A batch holds
       the labels of at least one round (``retraining``), and more still when
       labels converged while a training ran. ALF reads this once, at startup.
       The count is kept in ``status_path``. By default, a run continues until you
       stop it.
   * - ``maximum_builder_structures``
     - Optional number of structures one builder task returns, for a builder that
       takes ``moleculeids``. Each of its tasks gets that many IDs. A builder that
       takes one ``moleculeid`` gets one ID per task whatever this says, and ALF
       warns at startup that the setting has no effect. The default is ``1``. See
       :doc:`builders`.
   * - ``maximum_completed_QM``
     - Optional limit on structures in the QM queue plus finished labels waiting to
       be stored, converged or not. Failed calculations don't count. ALF stops
       starting builders at this limit until results are stored. By default, there
       is no limit. Labels are stored when a retraining starts, so with the default
       ``"counts": "labels"`` the limit must be at least ``retraining.after``, which
       ALF checks at startup and on reload. Unconverged labels count toward the
       limit but not toward a retraining; if enough of them hold the builders back,
       ALF prints which settings to change.
   * - ``member_retries``
     - Optional, for the multi-node training tasks. How many more times to run a failed
       ensemble member. The default is ``1``. See :ref:`ml-multinode-training`.
   * - ``poll_interval``
     - Optional positive finite number of seconds between coordinator checks, default
       ``60``. Set it to ``1`` for short workflow benchmarks to avoid minute-long waits
       between completed tasks and the next stage. Partial-batch deadlines can shorten
       this interval. ALF applies it to bootstrap and active learning, and reloads it
       with the master configuration during active learning. It is independent of
       the sampler's MD observation interval, ``Ncheck``.
   * - ``sizing``
     - Optional. Size the run by ``trajectories_per_sampler_task``, ``structures_per_qm_task``
       and ``labels_per_round``, with optional ``sampler_tasks_at_once`` and
       ``qm_tasks_at_once``; ALF derives the batch sizes, ``maximum_builder_structures``,
       ``parallel_samplers``, ``target_queued_QM`` and ``retraining``. ``labels_per_member_gpu``,
       with optional ``max_nodes_per_member``, sets the ML configuration's ``gpus_per_member`` and
       ``member_nodes``. Read once, at startup. See :ref:`batching-sizing`.

Records And Monitoring
~~~~~~~~~~~~~~~~~~~~~~

What the run writes about itself; see :doc:`monitoring`.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``label_units``
     - Optional. The units of the stored HDF5 datasets after conversion, keyed by
       dataset name, for example ``{"energy": "eV", "forces": "eV/Å"}``. New shards
       record them, and training refuses shards that declare different units for
       the same target. It does not change any conversion. See :doc:`units`.
   * - ``label_references``
     - Optional. Maps stored dataset names to the methods that produced them.
       See :ref:`configuration-label-references`.
   * - ``plotting_utility``, ``plot_dir``, ``update_plots_every``
     - Optional progress plots. ``plotting_utility`` is an import string such as
       ``alframework.tools.plotting.analysis_plot``, and ``plot_dir`` is where it
       writes. ``update_plots_every`` is how many loop iterations separate plot
       updates. Its default of ``1000`` can mean many hours, because each loop waits up
       to ``poll_interval`` seconds. See :ref:`samplers-progress-plots`.
   * - ``trajectory_summary_path``
     - Optional file where ALF appends one row per trajectory, for progress plots.
       See :ref:`samplers-progress-plots`.
   * - ``coordinator_memory_sample``, ``coordinator_memory_path``
     - Optional. Seconds between samples of the coordinator's memory and that of its child
       processes, such as Parsl's interchanges; off when unset or ``0``. A separate process
       appends one row per process per sample (time, PID, parent PID, command, RSS and PSS in
       KiB) to ``coordinator_memory_path``, default ``coordinator_memory.csv``, and stops when
       the coordinator exits. It reads ``/proc``, so it needs Linux. See :ref:`running-at-scale-coordinator-memory`.
   * - ``coordinator_loop_path``
     - Optional CSV file where the coordinator appends one row per pass of its loop: how long
       each phase of the pass took, its sleep, and the work in flight. Off when unset. See
       :ref:`monitoring-coordinator-loop`.
   * - ``run_report``, ``run_report_dir``, ``task_timeline_dir``
     - Optional. With ``run_report`` true, each progress-plot update also remakes the run report in
       ``run_report_dir`` (default ``run_report``), in its own process. ``task_timeline_dir`` is where the
       report reads the task timeline, if not ``ALF_TASK_TIMELINE_DIR`` or ``task_timeline``. See
       :ref:`monitoring-run-report`.

.. _configuration-large-runs:

Large Runs
~~~~~~~~~~

Settings that change how a large run gets its work done, not what it computes; see :doc:`running_at_scale`.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``parsl_data_serializer``
     - Optional. How the coordinator serializes task data for Parsl: ``"dill"`` (default,
       Parsl's own) or ``"pickle"``, which tries plain pickle first and falls back to dill for
       anything pickle can't serialize or that refers to the coordinator's ``__main__``.
       Workers need no setup. Read once at startup. See
       :ref:`running-at-scale-coordinator-cpu`.
   * - ``held_labels_dir``
     - Optional. Where finished labels wait until they're stored; see
       :ref:`configuration-restarts`. The default is ``h5_dir`` with ``_held``
       added, such as ``h5store_held/``. It must be outside ``h5_dir``.
   * - ``label_storage_batch_size``
     - Optional positive integer. Hold finished QM results in HDF5 parts with
       at most this many structures per part. A single completed task can exceed
       the harvest limit and is then written to several parts. At each training
       boundary ALF publishes one virtual HDF5 shard under the usual name. Keep
       its sources in ``.alf-label-parts/`` alongside it when copying or moving the
       dataset. Keep the storage mode fixed until the current generation is
       published. Omitting this setting uses the pickle-based held store.
   * - ``label_h5_layout``
     - Optional. How stored label datasets are compressed and chunked, as a dictionary
       with ``compression`` (``"gzip"``, ``"lzf"`` or ``null``), ``level`` (gzip's,
       0 to 9), ``shuffle`` (HDF5's byte-shuffle filter) and ``frame_chunk`` (frames
       per chunk). For example ``{"compression": "lzf", "shuffle": true,
       "frame_chunk": 1024}``. Every choice is lossless: the shards stay HDF5 with the
       same datasets, dtypes and values, and trainers read them unchanged. The default is gzip level 6
       with h5py's chunks. ``group_by`` chooses the groups: ``"formula"`` (the default,
       one group per sorted species list) or ``"atom_count"`` (one group per atom count,
       with ``species`` stored for each frame), for data with many compositions. The
       NeuroChem interface reads only ``"formula"``. See
       :ref:`running-at-scale-storing-labels` and :ref:`running-at-scale-label-groups`.
   * - ``coordinator_trim_after_snapshot``
     - Optional boolean, default ``false``. After publishing a nonempty label snapshot,
       collect Python garbage and release free coordinator heap pages on Linux with glibc.
       The coordinator logs elapsed time and its PSS before and after when available.
   * - ``write_status_on_change``
     - Optional boolean, default ``false``. Rewrite the status file (``status_path``) only on the loop passes
       where it changed, instead of on every pass. Each change is still written in the pass that made it, so a
       restart finds the same status.
   * - ``disable_transparent_huge_pages``
     - Optional boolean, default ``false``. On Linux, turn off transparent huge pages for the
       coordinator and the processes it starts, such as Parsl's interchanges, before Parsl
       starts. Workers have their own setting, ``ALF_THP_DISABLE``. See
       :ref:`running-at-scale-huge-pages`.
   * - ``data_by_reference``
     - Optional. Hand sampled frames to QM, and labels back, through files on a shared filesystem
       instead of through the coordinator: ``{"directory": ..., "sampler_frames": true, "labels": true}``,
       with ``"merge_workers"`` (default 16) for merging the QM workers' label parts and
       ``"keep_files": true`` to keep the files for debugging. Off unless set. See
       :ref:`handing frames to QM by reference <running-at-scale-data-by-reference>` and
       :ref:`labels by reference <running-at-scale-labels-by-reference>`.
   * - ``scaling``
     - Optional. One place for the settings that change how ALF runs at scale, by their usual
       names, including the sampler's and ML configuration's: each is passed to the
       configuration that uses it. Read once, at startup. See :ref:`running-at-scale-settings`.

.. _configuration-property-names:

Property Names
~~~~~~~~~~~~~~

Each ``properties_list`` entry is ``"key": [dataset, scope, factor]``. The key is what the
labeler computes, and ``dataset`` is the name it gets in the HDF5 shards, which trainers and
fine-tuning read. The scope is ``system``, ``atomic`` or ``pair_atomic``, and the factor is a
finite number. ALF checks the list when it starts: energies and gaps (``energy``, ``E0``,
``dE01``) are ``system`` scalars, and forces (``forces``, ``F0``) are ``atomic``, since shards
sort a frame's atoms and only atomic properties are sorted with them. Only the listed
properties are checked in each label; other results a labeler returns are left alone.

Each entry needs its own dataset name, and no entry can use a name the shard writer fills
itself: ``species``, ``coordinates``, ``cell``, ``_id``, ``molecule_id``, ``topology_atom_ids``,
``nac_pairs``, ``total_charge`` or ``spin_multiplicity``, in any letter case. ALF refuses such
a list at startup, and the shard writer refuses it too.

The list and ``label_units`` fix how stored labels were converted, so a run records them in
``alf_label_settings.json`` beside its shards, with the labeler that made them (see
:doc:`qm_interfaces`). A restart whose list or units differ from the
record stops before writing labels, and so does one whose list differs from the one a shard
records, for runs started before the record held it. An edit during a run that would change
them is refused at reload, and the run keeps its previous configuration. To store labels
another way, start a separate label directory.

* **Ground-state labelers,** such as ORCA, Q-Chem, VASP through ASE, the teacher, and
  ``pyseqm_task``, use ``energy`` and ``forces``, and ground-state trainers and fine-tuning read
  those dataset names.
* **State-aware labelers,** ``pyscf_task``, ``gpu4pyscf_excited_state_task``, and PySEQM's excited-state tasks,
  name states ``E0``, ``E1``, … and their forces ``F0``, ``F1``, …, with gaps ``dE01``, and so
  on. State 0 is the ground state. See :doc:`excited_states`.

A state-aware labeler can also run the ground state alone, for example GPU4PySCF with
``nroots: 0``. To make its labels readable by ground-state trainers and fine-tuning, give the
states those dataset names:

.. code-block:: json

   "properties_list": {
     "E0": ["energy", "system", 1.0],
     "F0": ["forces", "atomic", 1.0]
   }

.. _configuration-label-references:

Training With Multiple Reference Levels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For transfer learning, keep each method's labels in its own directory or give each method its
own columns. With separate columns, the labeler must supply every listed property for every
frame. For example, a custom labeler that returns two sets of energies and forces in eV and
eV/Å can use this part of the master configuration.

.. code-block:: json

   {
     "properties_list": {
       "energy": ["energy_dft", "system", 1.0],
       "forces": ["forces_dft", "atomic", 1.0],
       "cc_energy": ["energy_cc", "system", 1.0],
       "cc_forces": ["forces_cc", "atomic", 1.0]
     },
     "label_references": {
       "energy_dft": "DFT", "forces_dft": "DFT",
       "energy_cc": "CC", "forces_cc": "CC"
     }
   }

Choose one method for all training targets. For example, set ``energy_key`` to ``energy_cc``
and ``force_key`` to ``forces_cc`` in HIPPYNN's ``fine_tune`` block. MACE and UMA use
``energy_dataset`` and ``forces_dataset``. With ``label_references``, ``--check_config``
warns when the directory holds multiple methods and reports which columns the trainer reads.
Selecting energy and forces from different methods stops the run.

ALF records the mapping in ``alf_label_settings.json``. It does not fill missing labels or
allow a restart to switch the method writing an existing column. The teacher's explicit
``allow_mixed_labels`` override permits mixing in the same columns and issues a warning.
Once mixed there, the trainer cannot select the methods separately.

Path Conventions
----------------

Relative paths in config files are resolved from ``master_directory``. In most
examples, ``"master_directory": "pwd"`` means ALF treats the current working
directory as the run directory. This is why examples should usually be launched
from inside their own directory.

Fields ending in ``_path`` usually name a file or file pattern. ALF also derives
the matching directory from those paths when it needs to create output
directories. Fields ending in ``_dir`` are treated as directories and are
created if needed.

Output And Restart Files
------------------------

During a run, ALF writes a standard set of outputs:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Purpose
   * - ``status.txt``
     - Restart and progress state: the current HDF5, model, and molecule ids, the
       number of labels stored (``lifetime_stored_labels``), and counts of failed tasks
       and failed structures (for example, ``lifetime_failed_QM_structures``).
   * - ``status.txt.lock``
     - Held by the running coordinator, so a second one can't start on the same run.
   * - ``h5store/data-*.h5``
     - Labeled data batches written from converged QM results. When any structure's metadata has
       ``charge`` or ``mult``, the shard also stores ``total_charge`` and ``spin_multiplicity`` for every
       structure, defaulting to 0 and 1; UMA fine-tuning reads them, and HIPPYNN training ignores them.
   * - ``h5store_held/held-*.pkl``
     - Finished labels waiting for the next store, at most 1,000 per file. They're
       removed once stored.
   * - ``models/model-*``
     - Model ensembles trained or fine-tuned during the ALF loop.
   * - ``sampling/metadata-*.p``
     - Sampler metadata, uncertainty diagnostics, and selected-structure
       records.
   * - QM scratch directory
     - Engine-specific input, output, and scratch files for selected
       structures.
   * - ``status_plots/``
     - Optional progress plots when a plotting utility is configured.
   * - ``run_report/``
     - Optional run report, with ``run_report`` true or from ``python -m alframework.tools.run_report``.
   * - ``coordinator_memory.csv``
     - Optional samples of the coordinator's memory, with ``coordinator_memory_sample``.
   * - ``alf_versions.jsonl``
     - One line each time the coordinator starts the run: the time, ALF's version and, when ALF
       runs from a git checkout, its commit and whether tracked files had uncommitted changes.
       The coordinator also prints the version when it starts, and the run report lists every start.

If ``status.txt`` exists, ALF restarts from it. If no status file exists, ALF
checks existing model and HDF5 paths to decide whether to bootstrap, start from
provided HDF5 data, or use an existing seed model.

.. _configuration-storable-labels:

Labels ALF Stores
~~~~~~~~~~~~~~~~~

A converged label is checked before it's held: finite positions and cell, every
requested property present, numeric and finite after its multiplier, scalar energies
and ``(atoms, 3)`` forces. A label that fails is held unconverged, with the reason in
``qm_error``, so it never counts toward a label threshold and its batch keeps the
rest. A shard stores fully periodic or nonperiodic frames, and the frames of one group in
it share a layout: all periodic or all nonperiodic, all with topology atom IDs or all
without, and one ``nac_pairs`` ordering for ``pair_atomic`` properties. A partly periodic
label, or one whose layout differs from the held labels of its group, is held unconverged
the same way. After a store, the next shard can take the other layout. Grouped by atom
count, periodic and nonperiodic frames, and frames with and without topology atom IDs,
go to groups of their own, so they never conflict. A restart applies the same check to
the labels it finds held, under the grouping it now uses. Storing a label that bypassed
these checks fails and writes nothing.

.. _configuration-restarts:

Restarting After A Crash
~~~~~~~~~~~~~~~~~~~~~~~~

To continue a run that stopped, run the same command again. No files need
editing.

* **Finished labels are kept.** ALF publishes a new shard in ``h5_dir`` only between
  trainings, so that every ensemble member trains on the same data. Until then,
  finished labels are held in ``held_labels_dir`` or private HDF5 parts, depending
  on the storage mode. A restart includes those labels in the next shard.
  ALF collects finished labels at each poll (``poll_interval``). When it's
  stopped by Ctrl-C or ``SIGTERM``, or ends with an error, it also keeps the
  labels and the training that finished since the last poll, writing for about
  10 seconds at most before it releases its nodes.
* **Status catches up with disk.** A shard stored just before the crash is
  counted and kept, a model ID that started training is never reused, and
  molecule IDs skip ahead past any used after status was last saved. ALF prints
  each change it makes, starting with ``Restart:``.
* **A finite bootstrap rebuilds only what it lacks.** It labels exactly the
  bootstrap IDs it doesn't hold, so the bootstrap holds the same structures as a
  run that never stopped. The ASE calculator task moves an old scratch directory
  for such an ID to ``<directory>.previous-N`` instead of reusing it.
* **A bootstrap that failed is labeled again.** If none of its labels converge, ALF
  stops with an error and stores nothing. Fix the cause, and the restart discards
  those results and labels the bootstrap again.
* **Nothing is half-written.** ALF writes the status file, each shard, and each
  held label to a temporary file, such as ``status.txt.tmp`` or
  ``data-0003.h5.partial``, and renames it when it's complete. Readers ignore a
  leftover ``.partial`` file, and the next store overwrites it.
* **One coordinator per run.** The running coordinator holds a lock on
  ``status.txt.lock``, in every mode, including the stage tests. A second one
  stops at startup and names the holder. The lock is released when the
  coordinator exits or is killed, so it never needs removing by hand.

What a crash still costs: a training that was running is lost, and a later
training replaces it. Once ``maximum_stored_labels`` is met there is no later one, so
the restart runs it again. Work on builders and samplers, and QM calculations that
hadn't finished, start again. ``SIGKILL`` or a lost node also costs the labels that
finished since the last poll. ALF can't release its allocations itself then; the
scheduler ends them, or cancel them with ``scancel``. A ``SIGTERM`` lets ALF
release them before it exits.

Common Run Lifecycle
--------------------

A typical ALF run follows this lifecycle:

1. Build or load initial structures with the configured builder task.
2. Bootstrap with QM labels, or start from seeded data/model files already in
   the run directory.
3. Train or load an initial ML model ensemble.
4. Sample configurations with the current ML model.
5. Send selected high-uncertainty structures to QM.
6. Store converged QM labels in a new HDF5 batch.
7. Retrain or fine-tune the model ensemble and update the current model id.
8. Repeat sampling, QM labeling, and retraining until the run is stopped, either by
   ``maximum_stored_labels`` or by you. ALF releases its allocations when it stops;
   see :ref:`parsl-releasing-allocations`.

Stage Config Files
------------------

Builder config
   Controls initial structure generation or loading. Examples include molecule
   libraries, fragment choices, cell ranges, minimum distances, seed structure
   directories, and coordinate perturbation settings.

Sampler config
   Controls configuration-space exploration. MLMD examples define time step,
   maximum time, temperature and density schedules, uncertainty cutoffs,
   metadata output, and the ASE model-loader function. The multi-trajectory sampler
   adds ``driver``, ``batching``, and ``acquisition`` blocks. See :doc:`samplers`,
   :doc:`batching`, and :doc:`acquisition`.

ML config
   Controls model training and model loading. HIPPYNN examples define ensemble
   size, species, data keys, architecture settings, loss weights, learning rate,
   scheduler options, controller options, and device behavior. See
   :doc:`ml_interfaces` for ML-backend details.

QM config
   Controls electronic-structure labeling. QM config files usually define the
   executable or launch command, CPU count, method keywords, input blocks, and
   engine-specific calculator options. An optional ``batching`` block labels several
   structures in one task. See :doc:`qm_interfaces` for supported QM interfaces and
   :doc:`batching` for batching.

Parsl resource config
   Controls where tasks run. The master config selects ``parsl_configuration``
   for normal runs and optionally ``parsl_debug_configuration`` for stage
   checks. See :doc:`parsl` for executor labels and cluster templates.

.. _configuration-check:

Checking A Configuration
------------------------

``python -m alframework --master master_config.json --check_config`` loads every
configuration and task, binds the tasks to the Parsl executors, applies the
``scaling`` and ``sizing`` blocks and prints the capacity report, then exits. It
starts no Parsl executors and writes no run files, so it can run on a login node
before a job is submitted. A run checks the same things when it starts.

Settings reach tasks by name, and an optional setting that no key names keeps its
default, so a misspelled key would be ignored without notice. The check therefore
warns about top-level keys in the master, builder, sampler, QM, and ML configs
that neither ALF nor the configured tasks read, and names the closest setting:

.. code-block:: text

   Warning: Nothing in ALF or the configured tasks reads these keys in mlmd_config.json
   (sampler configuration), so they have no effect: 'min_tme' (did you mean 'min_time'?).

A key counts as read when ALF's source, a configured task's module, or a Python
file beside that module names it. Nested blocks, such as a calculator's ``input``,
aren't checked. The warning never stops a run.

.. _stage-test-commands:

Stage Test Commands
-------------------

The ``--test_*`` flags run selected workflow stages through the normal ALF entry
point. They are useful during bring-up and for deliberate one-stage work.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Command
     - What it runs
     - Common use
   * - ``--test_builder``
     - Runs the configured builder locally and exports its structures.
     - Preview geometry and check build-time limits before campaign startup.
   * - ``--test_sampler``
     - Runs the builder once, then runs the configured sampler task once using
       the current model ID. A trained model must already exist.
     - Check ML model loading and sampler behavior, or run one sampler job
       without entering the full loop.
   * - ``--test_qm``
     - Runs the builder once, then runs the configured QM task once and writes
       ``qm_test.h5`` separately from the training shards.
     - Check QM execution, parsing, unit conversion, and HDF5 property names on
       one structure.
   * - ``--test_ml``
     - Runs the configured ML task once using existing labeled HDF5 shards.
     - Train or fine-tune one model ensemble job, or check ML data/model
       settings before a full run.

Standalone ``--test_builder`` starts from the first bootstrap ID and requests
one structure by default. Use ``--builder_count N`` to request more IDs and
``--builder_output_dir PATH`` to name a new output directory. The default is
a fresh ``builder_preview-*`` directory inside ``master_directory``. The
builder's normal batch width and finite bootstrap seed limit apply. The preview
writes ``report.json`` and exports successful structures to ``structures.extxyz``
before exiting. The exported frames keep the builder's tags and fixed atoms,
which extended XYZ stores as a ``move_mask`` column. The report identifies requested IDs that returned no structure
and gives the reason on a build failure. For builders that take frames from files, it
also counts the structures that repeat a frame. A failed build or a preview with zero
valid structures exits with a nonzero status. The preview runs before ALF opens
the campaign's status, model, or label stores, so you can inspect builder
output before setting up a training checkpoint or labeler.

Sampler, QM, and ML stage tests, including when combined with
``--test_builder``, create or update ``status.txt``. ``--test_ml`` can also
create a model directory and advance the training and model IDs when training succeeds.
When ``parsl_debug_configuration`` is present in ``master_config.json``, these
commands use it instead of the normal ``parsl_configuration``. ALF releases its
allocations when these commands finish; see :ref:`parsl-releasing-allocations`.

Practical Tips
--------------

* Keep all config files for a run in one directory for reproducibility.
* Launch examples from their own directory unless ``master_directory`` points
  somewhere else intentionally.
* On a clean run, check construction and labeling first:

  .. code-block:: bash

     python -m alframework --master master_config.json --test_builder
     python -m alframework --master master_config.json --test_qm

  Use ``--test_ml`` once labeled training shards exist and ``--test_sampler``
  once a model has been trained. See `Stage Test Commands`_ for side effects.

* Archive or remove old ``status.txt``, ``h5store/``, ``models/``, sampler
  metadata, and QM scratch directories before starting a new independent run.

Related Examples
----------------

Start with :doc:`../examples/simple_water` for a complete first workflow. Use
:doc:`../examples/seeded_active_learning` when starting from existing
structures or HDF5 data, and :doc:`../examples/fine_tuning` when starting from
existing model weights. For several electronic states, see :doc:`excited_states`.
