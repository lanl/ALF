Your First Cluster Run
======================

This page takes a run from a workstation to a Slurm cluster. It uses ``examples/simple_water`` as
the template; the same steps apply to any example. :doc:`../user_guide/parsl` covers the
executor patterns in detail.

How A Cluster Run Is Laid Out
-----------------------------

A run has two parts:

* **The coordinator** is the ``python -m alframework`` process. It decides what to build, sample,
  label and train, keeps the status file, and stores labels and models. It does little computing
  itself, but it runs for the whole campaign, often days.
* **Workers** do the computing. When the coordinator starts, it loads the Parsl configuration named
  by ``parsl_configuration``, and Parsl submits Slurm jobs, called blocks, that start workers on
  compute nodes. Each stage's tasks go to the executor with that stage's label, such as
  ``alf_QM_executor`` or ``alf_ML_executor``, so each stage can use its own partition and resources.

You don't submit ALF with ``sbatch``. Start the coordinator on a login node, and it requests and
releases compute nodes as the work needs them. When the coordinator exits, including through
Ctrl-C, it cancels the blocks it started; if it is killed outright, they stay until their walltime
(see :ref:`parsl-releasing-allocations`).

Steps
-----

1. **Install ALF where the compute nodes can see it.** Workers import ALF and the ML and QM
   packages, so use an environment on a shared filesystem. See :doc:`installation`.

2. **Copy the example into a run directory** on a shared filesystem that both the login node and
   the compute nodes can write.

3. **Describe the machine in** ``parsl_configs.py``. In the simple water template, set:

   * the partitions, accounts and QoS (``CPU_PARTITION``, ``GPU_ACCOUNT``, and so on);
   * the ``#SBATCH`` lines your site needs for nodes, cores and GPUs (``*_RESOURCE_OPTIONS``);
   * ``CPU_WORKER_INIT`` and ``GPU_WORKER_INIT``: the shell lines a worker runs before starting,
     such as ``module load`` lines and activating the Python environment;
   * each provider's ``walltime`` and ``max_blocks``, which caps how many jobs an executor holds
     at once.

4. **Set the labeler's command** in the QM configuration, such as ``QM_run_command`` for an
   external QM program.

5. **Check the configuration and the starting structures** on the login node:

   .. code-block:: bash

      python -m alframework --master master_config.json --check_config
      python -m alframework --master master_config.json --test_builder

   ``--check_config`` loads every task and configuration file and confirms that the Parsl
   configuration has the executors each task needs, without submitting anything.
   ``--test_builder`` runs locally and writes the structures for you to look at.

6. **Label one structure on a compute node:**

   .. code-block:: bash

      python -m alframework --master master_config.json --test_qm

   The test modes use ``parsl_debug_configuration`` when it's set, so point it at a configuration
   for a short debug queue. This is the first step that submits a job, and the one that catches
   most environment problems: a module missing from ``worker_init``, a QM program not on the path,
   or a Python environment the nodes can't see. The result goes to ``qm_test.h5``; check its
   energies and forces.

7. **Start the run inside a terminal multiplexer**, such as ``tmux`` or ``screen``, so it keeps
   running after you log out:

   .. code-block:: bash

      tmux new -s alf
      python -m alframework --master master_config.json

   Detach with ``Ctrl-b d`` and reattach later with ``tmux attach -t alf``.

8. **Watch it.** The coordinator prints the state of each stage's queue every pass. ``squeue -u
   $USER`` shows the blocks Parsl submitted, and Parsl writes its own logs under ``runinfo/`` in
   the run directory. See :doc:`../user_guide/monitoring` for the status file, plots and run report.

Stopping And Restarting
-----------------------

Stop the coordinator with Ctrl-C. To continue, run the same command again from the same directory.
ALF reads the status file, keeps finished labels, and prints each correction it makes, starting
with ``Restart:``. Tasks that were running on workers when the coordinator stopped aren't resumed;
ALF builds and samples new structures in their place. A training that was running is lost and
starts again. See :ref:`configuration-restarts`.

Blocks end at their walltime even while the coordinator runs; Parsl submits new ones as work
arrives. To keep a task from being cut off by walltime, see :doc:`../user_guide/parsl`, "Allocation
Rollover".

Only one coordinator can run in a directory at a time. A second one, including a stage test,
stops at startup and names the process holding the lock.

If Your Site Limits Login-Node Processes
----------------------------------------

Some sites stop long-running processes on login nodes. In that case, run the coordinator inside an
allocation, with a Parsl configuration whose executors use that allocation's own node, as
``config_local_cpu`` in ``examples/simple_water/parsl_configs.py`` does on a workstation. The run
then ends with the allocation; start it again in a new allocation with the same command to continue.
