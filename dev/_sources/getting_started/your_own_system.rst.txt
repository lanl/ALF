Adapting ALF To Your System
===========================

Every ALF run starts from one of the examples. This page lists the changes to make, in the order
that lets you check each one before the next. Make them in a copy of the example, and check each
stage with its test command before moving on.

1. Pick The Nearest Example
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Your system
     - Start from
   * - Molecules or clusters
     - :doc:`../examples/simple_water`, or :doc:`../examples/il` for mixtures of several molecules
   * - Periodic liquids
     - :doc:`../examples/periodic_water`
   * - Ionic melts built from atoms
     - :doc:`../examples/molten_salt`
   * - Crystals from your own structures
     - :doc:`../examples/uo2`, or :doc:`../examples/seeded_active_learning` for any structures or
       labels you already have
   * - Surfaces and adsorbates
     - :doc:`../examples/surface_training`
   * - Reactions
     - :doc:`../examples/reactive_sampling`
   * - Excited states
     - :doc:`../examples/acac_excited_pyseqm`
   * - Fine-tuning an existing model
     - :doc:`../examples/fine_tuning`, :doc:`../examples/mace_fine_tuning`, or
       :doc:`../examples/uma_fine_tuning`
   * - Many nodes
     - :doc:`../examples/large_scale`

2. Starting Structures
----------------------

Choose a builder for your kind of structure and set its configuration: fragments, compositions,
cell sizes, densities. Check the result:

.. code-block:: bash

   python -m alframework --master master_config.json --test_builder

Open the structures it writes and check that atoms aren't too close, densities are sensible, and
periodic cells are what you expect. See :doc:`../user_guide/builders`.

3. Reference Labels
-------------------

Set the QM task, method and program command in the QM configuration, and the stored properties in
``properties_list`` in the master configuration, with the multipliers that convert them to eV and
eV/Å (see :doc:`../user_guide/units`). Then label one structure:

.. code-block:: bash

   python -m alframework --master master_config.json --test_qm

Check the energies and forces in ``qm_test.h5``, and that the calculation converged with the
settings you intend to use in production. See :doc:`../user_guide/qm_interfaces`.

4. The Model
------------

In the ML configuration, list every element that can appear. For HIPPYNN, that is
``possible_species``, the atomic numbers plus ``0``; a missing element stops training. For
periodic structures, set ``cell_key`` so the model sees the cell. Size the network and the training
settings for the data you expect. See :doc:`../user_guide/ml_interfaces`, or
:doc:`../user_guide/fine_tuning` to start from an existing model.

5. Sampling
-----------

Set the temperatures, densities and trajectory length (``maxt``) to cover the conditions where the
model will be used, and the uncertainty cutoffs for the accuracy you need. Start the cutoffs from
the example's values, and adjust them once you see the uncertainty your models report (see
:doc:`how_active_learning_works`). See :doc:`../user_guide/samplers` and
:doc:`../user_guide/acquisition`.

6. The Loop
-----------

In the master configuration:

* ``bootstrap_set``: how many structures to label before the first training.
* ``retraining``: how many new labels start the next training.
* ``maximum_stored_labels``: when to stop.
* ``parallel_samplers`` and ``target_queued_QM``: how much sampling and labeling run at once.

Keep these small for a first run. See :doc:`../user_guide/configuration`, which also describes
``--check_config``:

.. code-block:: bash

   python -m alframework --master master_config.json --check_config

7. Resources
------------

Set each stage's executor in ``parsl_configs.py`` for your machine. See :doc:`first_cluster_run`
and :doc:`../user_guide/parsl`.

8. A Pilot, Then Scale
----------------------

Run a short campaign first, with a small label budget. Check that labels converge, the models
train, and trajectories select frames at a sensible rate (see :doc:`../user_guide/monitoring`).
Then raise the budget and the resources. Continuing a run only needs a higher
``maximum_stored_labels`` and the same command. For large runs, see
:doc:`../user_guide/running_at_scale`.
