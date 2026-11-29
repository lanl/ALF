Excited-State Cycloparaphenylene With GPU4PySCF
===============================================

This example runs active learning over the S0-S3 states of a cycloparaphenylene
(CPP) ring with TDDFT labels, in the gas phase or in implicit dichloromethane (DCM).
The defaults match the CPP9 DCM production recipe: 1,000 bootstrap labels plus
50 spares, HIP-HOP64 with Triton, and a 50,000-label stopping threshold.
It includes minimized references for CPP6 through CPP12 (60 to 120 atoms), and can
prepare other para-linked ring sizes. For a smaller first run, see
:doc:`acac_excited_pyseqm`. The pieces are explained in
:doc:`../user_guide/excited_states`.

The files needed to run the example are located in
``examples/CPP_excited_gpu4pyscf``.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Stage
     - What this example uses
   * - Initial geometries
     - ``custom_modules.ring_molecule_builder_task``, replaying phenyl rotations,
       rattles, and collective ring deformations of the minimized reference.
   * - QM labels
     - ``custom_modules.gpu4pyscf_label_task``: CAM-B3LYP/6-31G with TDA, forces for
       every state, coupling vectors, and equilibrium DCM by default. It wraps
       ``gpu4pyscf_excited_state_task``.
   * - Training
     - ``train_excited_state_HIPPYNN_ensemble_task``: a four-member HIP-HOP64 ensemble
       (``hiphop64``, ``l_max=3``, ``n_max=4``) with one head per state. Training and
       evaluation use batch 200, the scheduler cannot exceed 200, and training stops
       after at most 200 epochs. The HIPPYNN kernel is explicitly ``triton``.
       Couplings and optical data are stored but not trained on.
   * - Sampling
     - ``mlmd_trajectories_task`` on the ALCHEMI engine in batches of 16, cycling through
       S0-S3 one batch at a time.
   * - Acquisition
     - First trigger: each trajectory stops at its first uncertain frame, which is
       labeled. Energy, force, and adjacent-gap uncertainty can each trigger it.

Before You Run
--------------

* Install HIPPYNN, RDKit, and ALCHEMI (``.[full,topology,alchemi]``) for training and
  sampling, and GPU4PySCF, PySCF, and CuPy for labeling; see
  :doc:`../getting_started/installation`. Preparation only needs ALF and ASE.
* Training uses HIPPYNN's Triton message-passing backend on a compatible NVIDIA GPU.
  Install Triton compatible with the worker's PyTorch/CUDA stack. The network, loss,
  and PyTorch optimizer are unchanged by the kernel selection; dense ``pytorch``
  can need more memory for this HIP-HOP configuration. See `Size the run`_
  before changing the kernel or batch size.
* **QM workers need native cuTENSOR.** Install a wheel matching your CUDA runtime, and
  put the wheel's ``cutensor/lib`` directory on ``LD_LIBRARY_PATH`` through
  ``ALF_QM_WORKER_INIT``. ``gpu4pyscf_label_task`` checks for cuTENSOR before
  calculating. It reduces the memory needed for GPU contractions.
* Check how much GPU memory one label needs before launching a run. See
  `Size the run`_.

Prepare A Run
-------------

``prepare.py`` copies the example into a new directory, so the tracked files stay
unchanged. It runs on a CPU and submits nothing.

.. code-block:: bash

   cd examples/CPP_excited_gpu4pyscf
   python prepare.py --ring-size 9 --solvent dcm --output-dir "$PWD/cpp9_run" --generate-seeds

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Option
     - Default
     - Meaning
   * - ``--output-dir``
     - Required
     - The new run directory. An existing directory is never overwritten.
   * - ``--ring-size``
     - ``9``
     - Number of phenylene rings. Sizes 6 through 12 use the included references.
   * - ``--solvent``
     - ``dcm``
     - ``gas`` or ``dcm``. ``dcm`` selects ``QM_config_dcm.json`` and adds the
       ``vertical_*`` properties to ``properties_list``. ``gas`` disables PCM and
       removes those separate vertical-spectrum outputs.
   * - ``--count``
     - ``1000``
     - Number of seed geometries for the bootstrap. Sets ``bootstrap_set``.
   * - ``--spares``
     - 5% of ``--count``
     - Extra seeds, each labeled only in place of one whose label failed. Sets
       ``bootstrap_spares``.
   * - ``--generate-seeds``
     - Off
     - Prepare the seeds now. Otherwise, prepare them yourself with
       ``python initial_sampling.py --config seed_config.json --output-dir seeds``.
   * - ``--model``
     - ``hiphop64``
     - Network: ``hiphop64``, ``hiphop100``, ``hiphop145``, ``hipnn64``, or
       ``hipnn100``. Measure memory for the selected network and ring size
       before choosing batch sizes.
   * - ``--reference``, ``--energy-offset-ev``
     - None
     - For another ring size, a minimized S0 XYZ file and its energy offset. Don't reuse
       the offset from another size. The method only supports para-linked CPP rings.

The included references are gas-phase minima, and ``--solvent dcm`` uses them too.
All are CAM-B3LYP/6-31G, density-fitted S0 optimizations with the theory in
``QM_config.json``. Each ``references/cppN_s0.json`` records the reference method, energy,
residual gradient and the ``energy_offset_eV`` that ``prepare.py`` writes into
``QM_config.json``. To add a size, optimize its S0 geometry with the same theory, then
bundle it with ``python references/import_s0_reference.py /path/to/campaign/cppN``. The
script checks convergence, theory and topology, and refuses to overwrite a reference.
Seed preparation applies phenyl rotations and small rattles to the reference, in three
tiers. It runs no QM or optimization. Edit ``seed_config.json`` to change them.

* ``narrow`` (35%): rotations up to 15 degrees and rattles up to 0.015 Angstrom RMS.
* ``broad`` (35%): rotations up to 30 degrees and rattles up to 0.03 Angstrom RMS.
* ``ring_modes`` (30%): the narrow tier plus smooth deformations of the whole ring, such
  as squashing it into an ellipse or bending it out of its plane. These are slow motions
  that short trajectories barely move. For each order ``k`` in ``ring_mode_orders``,
  the ring is displaced by ``cos(k*phi)`` in and out of its plane, where ``phi`` is the
  angle around the ring, with amplitudes drawn up to
  ``ring_mode_amplitude_range_angstrom`` and random phases. Each phenyl moves as a rigid
  unit, so only the bonds between phenyls stretch. The 0.3 Angstrom limit is an estimate
  of about twice the thermal amplitude of these modes at 300 K, not a computed value.

Configure Parsl
---------------

``parsl_configs.py`` is a Slurm template that reads its settings from the environment,
with the variables listed in :doc:`acac_excited_pyseqm`. Importing it submits no jobs.
It adds ``ALF_QM_MAX_BLOCKS``, ``ALF_ML_MAX_BLOCKS``, and ``ALF_SAMPLER_MAX_BLOCKS``.
Unlike that template, every role's allocation lasts 16 hours by default, because labels
and trainings still running at the time limit are lost. If your partition's limit is
shorter, set ``ALF_QM_WALLTIME``, ``ALF_ML_WALLTIME``, and ``ALF_SAMPLER_WALLTIME`` to it.

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Role
     - Most nodes
     - Layout on each node
   * - QM
     - 8
     - Four workers, each with one GPU and eight CPU threads.
   * - Training
     - 1
     - One task that trains four members on four local GPUs.
   * - Sampling
     - 1
     - Four workers, one GPU each. Each task runs 16 trajectories on one state.

All three start with no nodes. Parsl requests nodes as work arrives, and releases them
when they are idle, so a smaller run can lower the limits instead of reserving nodes.
Training stays on one node here. For a larger ensemble, see :ref:`ml-multinode-training`.

**GPU binding.** GPU4PySCF needs each QM worker to see one GPU as its local device 0;
see :ref:`parsl-gpu4pyscf-workers`. ``parsl_configs.py`` handles this by launching QM
workers through ``qm_worker_pool.py``, which looks up the GPUs the scheduler allocated
and has Parsl bind one to each worker. It finds them with ``nvidia-smi``, so it needs NVIDIA GPUs
and ``nvidia-smi`` on the QM workers' ``PATH``.
Training and sampling assign their devices as usual. To use this binding at another site, keep that launch command and copy
``qm_worker_pool.py`` along with it.

Run The Example
---------------

From the prepared directory:

.. code-block:: bash

   python -m alframework --master master_config.json

ALF labels all the seeds in order, then trains the first ensemble. After that, it
samples from each state, labels the selected frames, and retrains. New sampler starting
geometries come from the stored label files. Labels take minutes each at this size, so
run the coordinator somewhere that survives disconnecting, such as ``tmux``.

The bootstrap goes on until ``--count`` labels have converged. A seed whose label fails,
for example by running out of GPU memory or by losing its worker at the end of an
allocation, is replaced by the next spare seed. If the spares run out too, the first
ensemble trains on the labels that converged. Each bootstrap status report gives the
converged and failed counts and the spares used; look for the failed labels in the logs
and metadata.

Labels still running when a QM allocation reaches its time limit are lost, so keep
``ALF_QM_WALLTIME`` long; see `Configure Parsl`_.

If ALF Stops
~~~~~~~~~~~~

If the coordinator dies, for example because the login node rebooted, ``tmux`` was closed, or the
process was killed, restart it with the same command, from the same prepared directory:

1. **Cancel the run's old Slurm jobs first.** A coordinator killed outright can't release its
   allocations, and with 16-hour allocations they would sit idle for hours; the new coordinator can't
   use them. Parsl names each job ``parsl.alf_<role>_executor.block-<n>.<time>``:

   .. code-block:: bash

      squeue --me --format="%.12i %.50j %.10M"
      scancel JOBID [JOBID ...]   # this run's parsl.alf_ jobs

   If several ALF runs share your account, take this run's job IDs from the
   ``Launched block ... with job ID ...`` lines in its ``runinfo/*/parsl.log``. A coordinator stopped
   with ``SIGTERM``, or with Ctrl-C, releases its jobs itself.

2. **Start it again,** inside ``tmux``:

   .. code-block:: bash

      python -m alframework --master master_config.json

   The new coordinator prints a ``Restart:`` line for each thing it reconciles. Finished labels are
   kept, and a bootstrap labels only the seeds it doesn't hold yet. A seed whose label was running at
   the crash is labeled again, and isn't counted as a failure. A training that was running starts over.
   If the old coordinator is somehow still running, the new one refuses to start and names its host
   and process.

See :ref:`configuration-restarts` for what a restart keeps and what it costs.

Sampling Settings
-----------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - In this example
   * - ``dt``, ``maxt``, ``min_time``
     - 0.5 fs steps for up to 1 ps. Uncertainty acquisition starts at
       0.005 ps (5 fs), allowing early frames to improve a small bootstrap model
       before its trajectories reach the topology limits. Physical screens apply
       from the start, including before ``min_time``.
   * - ``srt_temp``, ``end_temp``
     - Each trajectory draws a start and an end temperature between 300 and 500 K and
       changes the thermostat target linearly between them. These are bath targets,
       not measured kinetic temperatures. With the default velocity preservation,
       positions-only replay starts at rest and a 5 fs selection can occur before
       the molecule heats appreciably. Set ``velocity_initialization`` to
       ``"maxwell_boltzmann_if_missing"`` for thermal starts; see
       :ref:`samplers-initial-velocities`.
   * - ``friction_per_fs``
     - 0.01 per fs, corresponding to a 100 fs momentum damping time. This does not
       guarantee equilibration before an early selection. Weaker coupling perturbs
       slow phenyl twists and ring deformations less strongly than a larger friction;
       heating still depends on the starting momenta and trajectory length.
   * - ``retraining``
     - ``{"after": 500}``: write a new HDF5 batch and retrain once 500 new converged
       labels are held. Failed and unconverged QM results do not count.
   * - ``maximum_stored_labels``
     - 50,000, including bootstrap labels. The stopping check allows batch overshoot;
       results already finished at shutdown are retained. This is a label budget,
       not an exact dataset size.
   * - ``Escut``, ``Fscut``
     - 0.10 eV on the ensemble spread of the selected state's total energy, about 1.1 meV
       per atom for CPP9, and 0.05 eV/Angstrom on the mean force spread. The largest force
       spread of any atom also triggers above 0.15 eV/Angstrom, and on a 90-atom ring it
       usually fires before the mean does.
       ``Escut`` applies to the whole molecule, so it is stricter per atom on larger
       rings. Consider scaling it with ring size.
   * - ``gap_uncertainty``, ``gap_std_cut``
     - The S0-S1, S1-S2, and S2-S3 gaps, with one cutoff of 0.05 eV on the largest of
       their spreads. In CPP rings, S2 and S3 are the bright states and S1 is dark, and
       excitation relaxes from S2 and S3 into S1. S2 and S3 are nearly degenerate near
       the minimum, so their gap's spread can dominate; if ``gap_lower_state`` in the
       trajectory summary is mostly 2, use ``"pair": [1, 2]`` instead.
   * - ``state_selection``
     - ``batch_cycle`` over S0-S3 with ``block_size`` 16. Each state is given to 16
       structures in a row, so each builder task (``maximum_builder_structures`` 16)
       fills one sampler batch.
   * - ``parallel_samplers``
     - 64: one batch of 16 for each of the four sampler GPUs.
   * - ``topology_check``
     - Ends trajectories whose bonds stretch below 0.85 or above 1.25 times the
       reference, or that form new bonds. See :ref:`samplers-runtime-screens`.

The cutoffs are starting values. Without cohorts, ALF rereads them while it runs, so
you can tune them in ``sampler_config.json`` without a restart. The master config
writes one row per trajectory to ``status_plots/trajectories.jsonl``, with the peak
``Es``, ``Fs``, ``Fsmax``, and ``gap_std`` of each; see the progress plots in
:doc:`../user_guide/samplers`. If almost every trajectory triggers at 0.005 ps,
inspect the uncertainties and model errors before raising the cutoffs or minimum
time. A weak bootstrap model may need these early labels to improve. If many run
to 1 ps without triggering, lower the cutoffs, or the QM workers run short of work.

Solvent
-------

``--solvent dcm`` turns on C-PCM with the settings in ``QM_config_dcm.json``:
dielectrics of 9.02 and 2.03, Lebedev order 29, and a radius scale of 1.2. See
:ref:`excited-states-solvent` for what each field does.

The tracked ``QM_config.json`` also enables DCM, and ``master_config.json`` includes
the separate ``vertical_*`` outputs. For gas-phase labels, prepare a new directory
with ``--solvent gas``: preparation disables PCM and removes the vertical outputs
together. Keep gas and DCM labels in separate datasets.

In DCM, state energies, forces, couplings, and the ordinary optical properties use
equilibrium linear-response PCM. The ``vertical_*`` properties come from a separate
nonequilibrium solve and are meant for vertical spectra. Each DCM label takes longer
than a gas-phase one, because of the solvent and the extra solve.

Size the run
------------

Start with ``--test_qm`` on a representative geometry using the production
solvent and coupling settings. Observe peak GPU memory and check that all
requested states and properties are present. Repeat this check if you increase
the ring size or number of coupled states.

Use ``benchmark_training.py`` or ``python -m alframework.benchmark --run-dir``
on a prepared run to compare training and evaluation batch sizes. See
:doc:`../user_guide/gpu_sizing`. Use the same network, kernel, precision, and
force settings planned for training. Confirm the chosen sizes with a short fit,
evaluation, and checkpoint reload on real labels. Check validation errors when
changing the batch size or learning rate.

The model's distance cutoffs control the number of interacting pairs and the
size of the intermediates. Choose the cutoffs before the first training and
check that they cover the contacts you want the model to describe. GPU memory
also depends on the geometries in a batch. A larger dataset primarily increases
host memory use and time per epoch.

Set the worker count for each role and verify that workers can connect to
the coordinator and use their allocated devices. See :doc:`../user_guide/parsl`.

Expected Outputs
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Purpose
   * - ``status.json``
     - Restart state, including current HDF5 and model ids.
   * - ``seeds/``
     - Selected seeds, reference, and seed manifest.
   * - ``preparation.json``
     - The ring size, solvent, model, and energy offset used to prepare this run.
   * - ``h5store/data-*.h5``
     - Labeled batches, including coupling vectors and optical data.
   * - ``models/model-*``
     - Trained four-member ensembles.
   * - ``sampling/screen_audit/``
     - Initial, last valid, and rejected frames from the runtime screens.

The example's settings are a starting point. A run shows that the workflow operates on
your machine, not that the trained potential is accurate or stable over long dynamics,
so check the model against reference data before relying on it.
