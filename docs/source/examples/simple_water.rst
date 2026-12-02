Simple Water
============

Start with ``master_config_cpu.json`` in ``examples/simple_water``. It labels
16 water dimers with PySCF, trains two small HIPPYNN models, and supports a
short sampler check. The :doc:`CPU quickstart <../getting_started/quickstart>`
walks through the commands. Run it on a workstation or inside an existing
single-node allocation. The ``config_local_cpu`` Parsl configuration runs the
tasks as local threads on the machine that starts ALF.

The same directory includes Slurm profiles for larger, iterative runs with
ORCA or PySCF. Copy the example into a fresh run directory when switching
profiles. Each run then has its own stage-test output and campaign files.

.. figure:: ../_static/water.png
   :alt: A cluster of randomly placed water molecules created by the Builder.
   :align: center
   :width: 85%

   A cluster of randomly placed water molecules created by the Builder.

.. _water-builder-preview:

Preview And Adjust The Builder
------------------------------

The builder decides which structures start the dataset, so it's worth seeing
what a configuration produces before anything is labeled. ``--test_builder``
runs the builder on the machine that starts ALF, without Parsl, QM, or a
model, so you can try builder settings on a workstation even for a profile
meant for Slurm. Compare the quickstart's dimers with the solvent-filled
clusters of the Slurm profiles:

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview_cpu
   python -m alframework --master master_config.json --test_builder --builder_count 4 --builder_output_dir preview_slurm

Each directory holds ``structures.extxyz`` to open in a viewer and
``report.json``, which records each structure's formula, atom count, cell, and
target and actual density. ``builder_config_cpu.json`` places one fixed pair
of waters in a 5 Å cell and caps the size at 6 atoms. ``builder_config.json``
draws a 6–8 Å cell and fills it with water up to the sampled density, which
gives 30–40 atoms.

To see what a setting does, change it in a copy of the builder configuration
and preview again. ``solute_molecule_options`` sets which molecules are always
placed, ``solvent_molecules`` and ``Rrange`` set how the rest of the cell is
filled, ``max_atoms`` caps the size, and ``min_dist`` sets the closest allowed
contact. For example, a ``solute_molecule_options`` of
``[["water.xyz", "water.xyz", "water.xyz"]]`` with ``max_atoms`` 9 gives water
trimers. A build that can't satisfy its settings is reported in
``report.json`` with the reason. See :doc:`../user_guide/builders` for every
builder field.

.. _water-slurm:

Deploy On Slurm
---------------

Choose ``master_config.json`` for ORCA or ``master_config_pyscf.json`` for
:ref:`water-pyscf-slurm`. Both select ``parsl_configs.config_1node``, which
uses Slurm allocations. Adapt the executor settings to the resources at
your site before submitting work.

* ``orca_config.json`` contains an ORCA executable path. Replace
  ``QM_run_command`` with the ORCA command available on your machine.
* Edit ``parsl_configs.py`` to set partitions, accounts, QoS, walltimes,
  worker environments, launchers, and worker counts. You can also point
  ``parsl_configuration`` to another resource config.
* CPU-only resources and GPU ML/sampling resources should usually be
  configured separately. In the template, ORCA/QM tasks use
  ``alf_QM_executor`` while HIPPYNN training and MLMD sampling use
  ``alf_ML_executor`` and ``alf_sampler_executor``.
* HIPPYNN and its ML dependencies must be installed if you run ML training or
  sampling. See :ref:`ml-interface-common-configuration` for the ML task and
  sampler calculator settings. The builder and QM test modes can be used
  separately while bringing up the environment.
* Paths such as ``h5store/``, ``models/``, ``sampling/``, and
  ``orca_scratch/`` are run outputs. Use a clean working directory or
  archive old output before starting a new production run.

See :doc:`../getting_started/first_cluster_run` for a step-by-step first
cluster run, and :doc:`../user_guide/parsl` for details on how Parsl resource
configuration maps ALF tasks onto local or HPC resources.

Workflow Pattern
----------------

Builder stage
   ``simple_condensed_phase_builder_task`` reads ``builder_config.json`` and
   creates clusters of water molecules using the fragment library. In this example,
   the only fragment is ``fragment_library/water.xyz``.

Sampler stage
   ``simple_mlmd_sampling_task`` reads ``mlmd_config.json`` and drives
   MLMD using a HIPPYNN ensemble. Configurations are selected
   for QM if energy or force uncertainty exceeds the configured cutoffs.

QM stage
   ``ase_calculator_task`` reads ``orca_config.json`` and labels each
   structure with ASE's ORCA calculator, which writes the input, runs ORCA and
   reads the output.

ML stage
   ``train_HIPPYNN_ensemble_task`` reads ``hippynn_config.json`` and trains a
   HIPPYNN model ensemble from the HDF5 data written by ALF. See
   :doc:`../user_guide/ml_interfaces` for the general ML interface pattern.

Check The Cluster Setup
-----------------------

From the run directory, validate the workflow, preview the builder, and check
the QM output. These commands select the ORCA profile. Use
``master_config_pyscf.json`` in their place for a PySCF run.

.. code-block:: bash

   python -m alframework --master master_config.json --check_config
   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm

Standalone builder preview runs locally. The QM, ML, and sampler checks use
``parsl_debug_configuration`` when it is set. The QM check saves its result in
``qm_test.h5``, separately from the training data.

Start the active-learning loop to label the bootstrap and train the first
ensemble:

.. code-block:: bash

   python -m alframework --master master_config.json

ALF writes ``status.txt`` and then continues running the active-learning loop,
periodically printing queue status for builder, sampler, QM, and ML tasks.
Once training shards exist, ``--test_ml`` can check training on its own. Once
the first ensemble has trained, ``--test_sampler`` can load it and test one
trajectory. Stop the active run before testing against its state, or use a
separate run directory. See :ref:`stage-test-commands`.

.. _water-pyscf-slurm:

Labeling With PySCF On Slurm
----------------------------

``master_config_pyscf.json`` uses ``pyscf_task`` and the Slurm executors.
Install the ``full`` extra for PySCF and HIPPYNN in the worker environments.
``qm_config_pyscf.json`` uses the ORCA profile's ωB97X/def2-TZVP method on the
CPU. Keep the quickstart's B3LYP/STO-3G training labels separate from these
cluster labels.

.. code-block:: json

   {"backend": "cpu", "xc": "wb97x", "basis": "def2-tzvp", "density_fit": true, "num_threads": 8,
    "batching": {"mode": "sequential", "batch_size": 4, "max_wait_seconds": 30.0}}

For shorter setup checks, consider ``"basis": "def2-svp"``. Use the chosen
reference settings consistently when building the training dataset. For GPU
labeling, install GPU4PySCF and set ``"backend": "gpu"``. PySCF reports eV and eV/Å, so the
properties have factors of 1.0, and the ground state is stored as ``energy`` and ``forces``:

.. code-block:: json

   "properties_list": {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}

The run writes to ``h5store_pyscf/``, ``models_pyscf/``, and
``status_pyscf.txt``. See :ref:`qm-interfaces-pyscf`.

.. _water-batched-dynamics:

Batched Building And Dynamics
-----------------------------

Once simple water runs, ``examples/simple_water_multi_builder`` introduces
batching. Each ``simple_multi_condensed_phase_builder_task`` builds five water
structures. ALF buffers them and submits up to five trajectories to each
``mlmd_trajectories_task``, and TorchSim advances them together. A partial
batch can launch after five seconds.

Try it on CPU first. ``master_config_cpu.json`` uses the quickstart's PySCF
labels, small HIPPYNN models, and local threads, and adds TorchSim on the CPU.
Unlike the quickstart, it keeps going after the initial fit, so you can watch
batched sampling select frames for labeling. Install the ``torchsim`` extra as
well as ``full``, then from a fresh copy of the example:

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"
   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 5
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

``--check_config`` reports the batch width and that one builder task fills a
sampler batch. The run labels 15 bootstrap dimers and trains, samples batches
of five trajectories with that model, labels the frames they select, retrains
after 10 new labels, and stops at 25, in a few minutes on one core. Each
sampler task writes one metadata file per trajectory under
``sampling_cpu/task-*/``.

Models trained on so few labels can differ widely in how much they disagree,
so ``mlmd_config_cpu.json`` sets ``Fscut`` below that range and every
trajectory selects a frame. That keeps the demonstration reliable, but it
isn't a cutoff to use for real models. See :doc:`../user_guide/acquisition`
for choosing cutoffs.

For GPUs, ``master_config.json`` keeps the Slurm profile, with ORCA labels and
TorchSim on the sampler GPUs. Install the ``torchsim`` extra in the sampler
worker environment with the PyTorch build for your GPU. The Slurm template
requests four GPUs per sampler node and runs up to one worker per GPU. Adapt
scheduler requests, worker counts, and ``gpus_per_node`` together for your
hardware, then follow `Check The Cluster Setup`_ from a fresh copy of the
example. ``mlmd_config_alchemi.json`` holds the same settings with the ALCHEMI
engine; set ``sampler_config_path`` to it and install the ``alchemi`` extra
to use it. See :ref:`samplers-multi-trajectory` for the engines and
:doc:`../user_guide/batching` for sizing.

Expected Outputs
----------------

During staged checks and full runs, expect these files and directories:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Purpose
   * - ``status.txt``
     - Restart and progress state, including current model/data ids and failed
       task counters.
   * - ``h5store/data-*.h5``
     - Stored labeled data batches from converged QM results.
   * - ``models/model-*``
     - Directories containing trained HIPPYNN ensembles.
   * - ``sampling/metadata-*.p``
     - Per-trajectory metadata, including uncertainty, temperature, density,
       and final structure information.
   * - ``orca_scratch/``
     - QM scratch directory containing per-molecule ORCA run directories.
   * - ``status_plots/``
     - Optional plots created by the configured plotting utility.

Master Configuration
--------------------

``master_config.json`` connects the stages and controls the active-learning
loop.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Field
     - Meaning
   * - ``master_directory``
     - Base directory for relative paths. ``"pwd"`` means the directory where
       ALF is launched.
   * - ``*_config_path``
     - Paths to the builder, sampler, QM, and ML JSON files.
   * - ``builder_task``, ``sampler_task``, ``QM_task``, ``ML_task``
     - Import strings for the Python task functions ALF will submit through
       Parsl.
   * - ``properties_list``
     - Maps ALF result names to HDF5 dataset names, property scope, and unit
       conversion factor. See :doc:`../user_guide/units` for how these
       multipliers are applied.
   * - ``h5_path``
     - Output pattern for stored training data, such as
       ``h5store/data-0000.h5``.
   * - ``model_path``
     - Output pattern for trained models, such as ``models/model-0000``.
   * - ``target_queued_QM``, ``minimum_QM``, ``retraining``
     - Queue thresholds controlling when ALF launches QM tasks, and when it stores new
       labeled data and retrains.
   * - ``parallel_samplers``
     - Target number of builder/sampler candidates ALF tries to keep active.
       This is a queue-depth target, not the number of GPUs or nodes requested.
   * - ``bootstrap_set``
     - Number of initial QM labels to collect before the first model training.
   * - ``parsl_configuration``
     - Import string for the production Parsl config.
   * - ``parsl_debug_configuration``
     - Import string for the smaller config used by stage test modes.
   * - ``QM_scratch_dir``
     - Directory for QM input, output, and scratch subdirectories.

Queue Depth And Resource Concurrency
------------------------------------

``target_queued_QM`` controls how much QM work ALF tries to keep queued, but
it does not by itself request more CPU nodes. During bootstrap, ALF first has
to generate structures with the builder; ``parallel_samplers`` controls how
many builder/sampler candidates ALF tries to keep active. The QM executor in
``parsl_configs.py`` then controls how many queued QM tasks can actually run,
through settings such as ``max_blocks``, ``nodes_per_block``, and
``max_workers_per_node``.

For example, if the QM executor uses ``nodes_per_block=1``,
``max_blocks=10``, and ``max_workers_per_node=1``, Parsl may request up to ten
one-node QM allocations. ALF will only fill those allocations if enough
structures have been generated and enough QM tasks are queued. Likewise,
``gpus_per_node`` tells ALF how sampler workers map onto GPUs, while the
sampler executor's worker and block settings determine how many sampler tasks
can run at once.

Builder Configuration
---------------------

``builder_config.json`` controls initial structure construction.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Field
     - Meaning
   * - ``molecule_library_path``
     - Directory containing fragment files, relative to the example directory.
   * - ``solute_molecule_options``
     - Fragment combinations that may be placed as solutes. The water example
       uses one water molecule.
   * - ``solvent_molecules``
     - Solvent fragment names and sampling weights.
   * - ``cell_range``
     - Minimum and maximum box lengths for each cell direction.
   * - ``Rrange``
     - Range of target densities in g/cm³. Each structure draws one uniformly.
   * - ``min_dist``
     - Closest distance allowed between atoms of different molecules when placing them.
   * - ``max_patience``
     - Number of placement attempts before the builder gives up.
   * - ``center_first_molecule``
     - Whether to center the first molecule, useful for solute-centered systems.
   * - ``shake``
     - Each atom of a placed molecule moves by a uniform random amount of up to this many Å
       along each axis.
   * - ``periodic``
     - ``false``: each structure is a cluster, not a periodic box. ORCA and the HIPPYNN student
       (``cell_key: null``) treat it as a cluster anyway, and this makes a teacher do the same.

Sampler Configuration
---------------------

``mlmd_config.json`` controls the ML-driven MD sampling.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Field
     - Meaning
   * - ``dt``, ``maxt``
     - MD timestep in femtoseconds and maximum simulation time in picoseconds.
   * - ``Escut``, ``Fscut``
     - Energy and force uncertainty thresholds for selecting configurations for
       QM labeling.
   * - ``Ncheck``
     - Number of MD steps between uncertainty checks.
   * - ``srt_temp``, ``end_temp``
     - Ranges for starting and ending temperatures.
   * - ``amp_temp``, ``per_temp``
     - Ranges for temperature fluctuation amplitude and period.
   * - ``end_dens``, ``amp_dens``, ``per_dens``
     - Density target and fluctuation controls. ``null`` disables density
       changes in this example.
   * - ``meta_dir``
     - Directory for sampler metadata files.
   * - ``ase_calculator``
     - Import string for the ML ensemble calculator loader.
   * - ``MLMD_calculator_options``
     - Extra calculator options, such as the soft wall potential.
   * - ``trajectory_frequency``, ``trajectory_interval``
     - Controls optional trajectory writing during sampling.

ORCA Configuration
------------------

``orca_config.json`` selects ASE's ``ase.calculators.orca.ORCA``.
``QM_run_command`` names the ORCA executable or a wrapper; ``input.orcasimpleinput``
sets the method, basis and ``EnGrad``; ``input.orcablocks`` sets memory and SCF
options. ``input.charge`` and ``input.mult`` apply to molecules whose metadata
gives no charge or multiplicity.

ASE adds the input file name to ``QM_run_command`` and captures ORCA's output.
When ORCA needs its environment loaded, point ``QM_run_command`` at a wrapper:

.. code-block:: bash

   #!/bin/bash
   set -e
   source /path/to/orca-environment.sh
   exec /path/to/orca "$@"

The template runs ORCA on one core. To use more, add ``%pal nprocs N end`` to
``orcablocks`` with ``N`` matching the cores each QM worker has. Keep the
energy and force multipliers in ``master_config.json`` at ``1.0``: ASE gives
eV and eV/Angstrom. Label one structure with ``--test_qm`` before a full run.
See :ref:`qm-ase-orca-qchem` for the checks ALF applies, and
:ref:`qm-ase-workflows` for several calculations on one geometry.

HIPPYNN Configuration
---------------------

``hippynn_config.json`` controls model architecture, training, and data
filtering. The broader HIPPYNN and new-backend configuration pattern is
described in :doc:`../user_guide/ml_interfaces`.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Field
     - Meaning
   * - ``n_models``
     - Number of models in the ensemble.
   * - ``energy_key``, ``force_key``, ``coordinates_key``, ``species_key``
     - HDF5 dataset names used for training.
   * - ``network_params``
     - HIPPYNN architecture settings, including species, feature counts,
       distance cutoffs, and layer counts.
   * - ``*_loss_weight``
     - Relative weights for energy, force, and regularization losses.
   * - ``valid_size``, ``test_size``
     - Fractions of all the data reserved for validation and test splits; training gets the rest.
   * - ``learning_rate``
     - Initial optimizer learning rate.
   * - ``scheduler_options``
     - Learning-rate scheduler behavior, such as patience and decay factor.
   * - ``controller_options``
     - Training loop options, including batch size, maximum epochs, and early
       termination patience.
   * - ``device_string``
     - Device selection behavior for training tasks.
   * - ``remove_high_*``
     - Optional data filtering thresholds before training.

Teacher Labels (Distillation)
-----------------------------

The example has a teacher configuration beside its ORCA one: ``master_config_teacher.json`` with
``qm_config_teacher_mace.json``, and ``qm_config_teacher_uma.json`` for UMA.
:doc:`../user_guide/teacher_student` describes the settings and how to download the checkpoints. Put
MACE's small MP model at ``teachers/mace-mp-0-small.model`` and UMA's at
``teachers/checkpoints/uma-s-1p2p1.pt``, where the configurations look for them. Run each step from
this directory. The outputs shown came from running these steps on a CPU.

Use ``qm_config_teacher_uma.json`` as ``QM_config_path`` in ``master_config_teacher.json`` to label
with UMA. Its ``task`` is ``omol``, for molecules and clusters, and it reads each structure's
``charge`` and ``mult`` metadata. ``omol`` would refuse the structures if they were periodic, but
the example builds clusters. Keep a UMA run's shards apart from a MACE run's, since ALF refuses to mix labels
from two teachers.

Check The Teacher's Labels
~~~~~~~~~~~~~~~~~~~~~~~~~~

Build one structure and label it, without starting the loop:

.. code-block:: bash

   python -m alframework --master master_config_teacher.json --test_qm

ALF prints the structure, the teacher's results, and the same values read back from ``qm_test.h5``.
For a cluster of 12 water molecules, abridged:

.. code-block:: text

   QM labeling: native batches of up to 32 structures (timeout, 30 s)
   Job Failed: 0
   Atomic Numbers: [8 1 1 8 1 1 8 1 1 ...]
   PBCs: [False False False]
   energy: -146.4834530769415
   ...
   Data written to qm_test.h5:
   Species: H H H H H H H H H H H H H H H H H H H H H H H H O O O O O O O O O O O O
   energy:
   [-146.4835]

The stored species are sorted by atomic number, and the energy is in eV, unchanged by the factor of
1.0 in ``properties_list``. The structure isn't periodic, because the example's builder sets
``"periodic": false``: ORCA and the student both treat each structure as a cluster, so the teacher
must too.

See What Was Recorded
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from alframework.tools.label_sources import read_label_sources
   read_label_sources("qm_test.h5")

.. code-block:: text

   [{'adapter': 'TorchSimTeacher', 'teacher': 'mace-mp-0-small',
     'checkpoint': '.../teachers/mace-mp-0-small.model',
     'checkpoint_sha256': '2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736',
     'package': 'mace-torch', 'package_version': '0.3.17', 'dtype': 'float64', 'task': None,
     'units': {'energy': 'eV', 'forces': 'eV/Å'}, ...}]

Every shard of the run carries the same record.

Run The Loop
~~~~~~~~~~~~

Set the machine settings in ``parsl_configs.py``. The teacher runs on ``alf_QM_executor``, so give
that executor GPUs if you have them. Then start ALF:

.. code-block:: bash

   python -m alframework --master master_config_teacher.json

The run writes to its own paths, so it can share the directory with the ORCA configuration:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Path
     - Contents
   * - ``h5store_teacher/data-*.h5``
     - Teacher labels, each shard with its ``label_sources``.
   * - ``h5store_teacher_held/``
     - Labels waiting for the next store; see :ref:`configuration-restarts`.
   * - ``models_teacher/model-*/``
     - The student ensembles, each with ``label_sources.json``.
   * - ``status_teacher.txt``
     - Progress and restart state.

Check The Student Against QM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For QM-labeled test shards, run the ORCA configuration, ``master_config.json``, or the PySCF one,
``master_config_pyscf.json``, which needs no separate QM program, briefly into their own directory.
Both give eV and eV/Å. Then set ``h5_test_dir`` as :ref:`teacher-student-check-qm` describes.

Adapting The Example
--------------------

For a new system, follow :doc:`../getting_started/your_own_system`: replace
the fragment library and builder configuration, then the QM method and
command, the model's species and size, the sampler's conditions and cutoffs,
and finally the Parsl resources, checking each stage before the next.

ASE Labeling Configuration
--------------------------

``orca_config.json`` labels with ASE's ORCA calculator, ``ase.calculators.orca.ORCA``,
through ``ase_calculator_task``, with the calculator's settings under ``input``. ASE gives
eV and eV/Angstrom, so the energy and force multipliers are ``1.0``. It doesn't read
Hirshfeld charges or quadrupoles, so the example doesn't request them. Keep its labels
apart from any made with the legacy ORCA task, which uses other units.
The builder makes nonperiodic clusters, since ORCA labels molecules.

ORCA runs on one core unless ``orcablocks`` sets ``%pal nprocs N end``; match it to the
QM executor's CPUs. ``QM_run_command`` names the ORCA executable, or a wrapper script that
loads its environment. See :ref:`qm-ase-orca-qchem`.
