Troubleshooting
===============

Common problems when setting up and running ALF, grouped by stage. Most of them show up first in
one of the stage checks, which is why :doc:`your_own_system` runs those checks one stage at a time.

Where To Look
-------------

* **The coordinator's output.** Each pass prints every stage's task counts. A task that fails on a
  worker is counted as failed, and the coordinator prints ``Task failed`` with the worker's
  traceback.
* **The status file.** ``lifetime_failed_QM_structures``, ``lifetime_failed_sampler_tasks`` and the
  other ``lifetime_failed_*`` counters show which stage is failing. See
  :doc:`../user_guide/monitoring`.
* **Parsl's logs**, under ``runinfo/`` in the run directory, for jobs that don't start or workers
  that don't connect.
* **The stage checks**, which run one task in the foreground and stop with its error. See
  :ref:`stage-test-commands`.

Configuration
-------------

``... requires unconfigured Parsl executors [...]``
   The Parsl configuration has no executor with a label a task needs, such as
   ``alf_QM_executor``. Add it, or check that ``parsl_configuration`` names the configuration you
   edited. See :doc:`../user_guide/parsl`.

``The master configuration's ... does not name a file.``
   A ``*_config_path`` setting points to a missing file. Relative paths are resolved from
   ``master_directory``, which in the examples is the directory you run in; see
   :doc:`../user_guide/configuration`.

``Required input parameter ... not defined in any space.``
   A task needs a setting that none of the configuration files gives. Add it to the stage's
   configuration file.

``Nothing in ALF or the configured tasks reads these keys ...``
   A warning from ``--check_config``: the setting has no effect, often because of a typo. The
   message suggests the closest known name.

Jobs And Workers
----------------

Jobs never start
   Check ``squeue`` for the blocks Parsl submitted and the reason they're pending. A wrong
   partition, account or ``#SBATCH`` line is rejected at submission; Parsl's log under
   ``runinfo/`` shows the scheduler's message.

Jobs start, but tasks never run
   The workers can't start or can't reach the coordinator. Check that ``worker_init`` activates an
   environment with ALF installed on the compute nodes, and look at the worker logs under
   ``runinfo/``. If the compute nodes reach the login node through a particular network interface,
   set the executor's address accordingly (see :doc:`../user_guide/parsl`).

``Parsl permanently stopped <executor>, so ALF is stopping.``
   Parsl gave up on an executor, usually after its jobs failed to start several times. Fix the
   cause that Parsl reports with the message, then restart.

``Another ALF coordinator is using this run: ...``
   A coordinator, or a stage check, is already running in this directory. The message names the
   process. Stop it, or use another directory.

Labeling
--------

Labels fail
   ``lifetime_failed_QM_structures`` grows. Run ``--test_qm``, which prints the stage where
   labeling failed and the reason. With the ASE calculator task, each structure's scratch
   directory keeps the program's input and output for inspection.

Many structures fail to converge
   The starting structures are probably strained, with atoms too close together. Look at them
   with ``--test_builder``, then raise the builder's minimum distance or lower its density before
   changing the QM settings.

``Bootstrap: none of its N labels converged ...``
   Every bootstrap structure failed, and nothing was stored. Fix labeling with ``--test_qm``, then
   run the same command again to label the bootstrap again. If the fix changes how labels are made,
   such as the functional, the restart stops at the settings recorded for the failed labels. Delete
   ``alf_label_settings.json`` from the label directory if no shards are stored there.

``ORCA needs QM_run_command naming the ORCA executable or a wrapper.``
   Set ``QM_run_command`` in the QM configuration. The command must work on the compute nodes.

``The ORCA and Q-Chem tasks label nonperiodic molecules only.``
   The builder made periodic structures. Use a nonperiodic builder setting, or a periodic QM code.

Energies or forces have the wrong scale
   Check the multipliers in ``properties_list``: ALF's models and samplers expect eV and eV/Å.
   See :doc:`../user_guide/units`.

Training
--------

``Bootstrap network failed to train``
   The first training failed. The traceback above the message, and the ``training_log.txt`` files
   in the model directory, give the reason. Run ``--test_ml`` to retry training on its own.

``possible_species is missing atomic numbers present in HDF5``
   The labels contain an element the model doesn't list. Add its atomic number to
   ``possible_species``.

``... is periodic, but cell_key is not set ...``
   The shards store a cell, and the HIPPYNN model would ignore it. Set ``cell_key`` to ``"cell"``. If the labels
   describe isolated clusters, because the labeler ignored the box, keep ``cell_key: null`` and mark the frames as
   nonperiodic. Work on copies of the shards:

   .. code-block:: python

      import sys
      import h5py
      import numpy as np

      for path in sys.argv[1:]:
          with h5py.File(path, "a") as shard:
              for group in shard.values():
                  if "cell" in group and "pbc" not in group:
                      group["pbc"] = np.zeros((len(group["coordinates"]), 3), dtype=bool)

Training runs out of memory
   Lower the batch size or the network size, or train on a GPU with more memory. See
   :doc:`../user_guide/gpu_sizing`.

Sampling
--------

``Need to train model before testing sampling``
   ``--test_sampler`` needs a trained model. Run the bootstrap first.

No frames are selected
   Trajectories finish without passing a cutoff. The models are confident everywhere the sampler
   goes, or the cutoffs are too high. Compare the recorded uncertainty with the cutoffs (see
   :doc:`how_active_learning_works`), lengthen trajectories with ``maxt``, or raise the
   temperature range.

Every trajectory is selected at once
   The cutoffs are low compared with the models' uncertainty, which is common in the first rounds.
   If it continues after several rounds, raise them.

Many trajectories are rejected
   Atoms came closer than ``distcut``, or a runtime screen stopped the trajectory. Lower the
   temperature or the time step, or check the starting structures. See
   :ref:`samplers-runtime-screens`.

``Molecule contains elements absent from training``
   A starting structure has an element the model wasn't trained on. Add it to the bootstrap.

``Sampling slabs, nanotubes, quantum dots or structures with FixAtoms requires a fixed cell.``
   Set ``end_dens`` to ``null`` in the sampler configuration, so the cell isn't rescaled.

Restarts
--------

The run restarts from an unexpected point
   ALF prints each correction it makes to the status file, starting with ``Restart:``. To start
   over instead, use a new directory, or archive the status file and the output directories. See
   :ref:`configuration-restarts`.
