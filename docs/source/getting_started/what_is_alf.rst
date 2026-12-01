What Is ALF
===========

The **Active Learning Framework (ALF)** builds training datasets for machine-learned interatomic
potentials (MLIPs). It runs an active-learning loop: the current models drive sampling, frames
where their uncertainty is high are labeled with quantum chemistry, and the models are retrained on
the growing dataset, without a person in the loop. Uncertainty comes from an ensemble's disagreement
or from one model's own estimate.

ALF coordinates four kinds of task:

* **Builders** make starting structures.
* **Samplers** run ML-driven dynamics and pick frames to label.
* **QM interfaces** compute reference energies, forces, and other properties.
* **ML interfaces** train or fine-tune one model or an ensemble.

**A run goes like this:**

1. Build starting structures (the bootstrap) and label them with the QM code of your choice.
2. Train an initial model or ensemble on those labels.
3. Sample new structures with molecular dynamics driven by the current model or ensemble.
4. Send frames whose uncertainty passes the acquisition criteria to QM for labeling.
5. Store converged labels in HDF5 shards.
6. Retrain once enough new converged labels have arrived (``retraining``), then sample with
   the updated models. Sampling and labeling continue during training.
7. Repeat until ``maximum_stored_labels`` is reached, or until you stop the run. The final models
   are used for production simulations outside ALF.

What ALF Can Do
---------------

Beyond the basic loop:

* **Build starting structures:** molecules from SMILES, condensed phases, crystals with defects,
  surface slabs with adsorbates, and ligand-capped quantum dots; preview them with
  ``--test_builder`` before a run; see :doc:`../user_guide/builders`.
* **Choose what to label:** uncertainty thresholds, ranking, per-trajectory policies, and
  selection across groups of trajectories, from ensemble disagreement or from one model's NTK
  or local-environment scores; see :doc:`../user_guide/acquisition` and
  :doc:`../user_guide/uncertainty_sources`.
* **Steer sampling:** uncertainty-driven dynamics, confining potentials, gap-seeking for excited
  states, and sampling windows that switch methods as the dataset grows; see
  :doc:`../user_guide/samplers`.
* **Excited states:** multi-state models with energy gaps, trained on TDDFT or semi-empirical
  labels, which can also store nonadiabatic coupling vectors; see :doc:`../user_guide/excited_states`.
* **Start from existing models:** fine-tune HIPPYNN ensembles or foundation models such as MACE and
  UMA, or label with a foundation model as a teacher; see :doc:`../user_guide/fine_tuning` and
  :doc:`../user_guide/teacher_student`.
* **Run on GPUs in bulk:** batched dynamics engines that advance many trajectories per GPU, and
  batched QM labeling; see :doc:`../user_guide/batching`.
* **Run at HPC scale:** Parsl executors on Slurm or Globus Compute, ensembles spread across nodes,
  members trained on several GPUs, restarts after a crash, and node-local environments; see
  :doc:`../user_guide/parsl` and :doc:`../user_guide/running_at_scale`.

.. figure:: ../_static/alf.png
   :alt: Core ALF workflow from initial sampling (bootstrapping) to production-ready MLIP.
   :align: center
   :width: 85%

   Core ALF workflow from initial sampling (bootstrapping) to production-ready MLIP.



Overview Of The Workflow
------------------------

ALF uses a master process to orchestrate tasks and data flow between the core
stages. The process is typically launched with:

.. code-block:: bash

   python -m alframework --master master_config.json

The ``master_config.json`` file points to the other configuration files and task
definitions needed for each stage, so you can choose their names. In practice,
ALF uses five JSON files. The examples name them like this:

1. Master configuration --- ``master_config.json``
2. Builder configuration --- ``builder_config.json``
3. Sampler configuration --- ``mlmd_config.json``
4. ML configuration --- ``hippynn_config.json``
5. QM configuration --- ``orca_config.json``

.. figure:: ../_static/alf_architecture.png
   :alt: Overview of ALF's code structure.
   :align: center
   :width: 85%

   Overview of ALF's code structure.



Execution Model
---------------

ALF is integrated with Parsl for task execution, so jobs can be launched on
local resources or queued cluster resources depending on your Parsl config.
The master configuration names the Parsl config to use. Each example includes a
``parsl_configs.py`` template to edit for your system; start from one of these.

By default each task handles one structure. When a dynamics engine or QM code
can process many structures together, :doc:`../user_guide/batching` groups them
into wider tasks.

Testing Individual Stages
-------------------------

Before a run, validate the configuration, preview structures, and check a
single reference calculation:

.. code-block:: bash

   python -m alframework --master master_config.json --check_config
   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm

Use ``--test_ml`` once labeled training shards exist and ``--test_sampler``
once a model has been trained. See :ref:`stage-test-commands`.
