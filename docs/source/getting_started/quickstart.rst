Quickstart
==========

Run ALF on a pair of water molecules with PySCF for reference labels and
HIPPYNN for training. The example uses local CPU threads and stops after the
initial fit. Run it on a workstation or inside an existing single-node
allocation. This profile needs no scheduler, GPU, or external QM executable.

Install and copy the example
----------------------------

Activate a Python environment and install the ``full`` extra from the
development branch. It includes PySCF and HIPPYNN. If you already have a
development checkout, start with the install command from its root. Copy the
example into a fresh run directory.

.. code-block:: bash

   git clone --branch development https://github.com/lanl/ALF.git
   cd ALF
   python -m pip install -e ".[full]"
   run_dir=$(mktemp -d)
   cp -R examples/simple_water/. "$run_dir/"
   cd "$run_dir"
   pwd

Check the configuration and geometries
--------------------------------------

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 4

The configuration check validates the task and executor settings before Parsl
starts. The builder preview runs locally and prints a new directory containing
``structures.extxyz`` and ``report.json``. Open the XYZ file in an atomistic
viewer to inspect the four water dimers. The report lists their sizes, cells,
and any builder errors. Neither check initializes a campaign. To see how
builder settings change the structures, see :ref:`water-builder-preview`.

As an optional check, label one structure with PySCF through the configured
Parsl executor:

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --test_qm

This writes ``qm_test.h5`` and initializes run state. The HDF5 file lets you
inspect the stored energies and forces after unit conversion. The bootstrap
writes the labeled structures used for training to a separate store.

Build the bootstrap and train
-----------------------------

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

ALF builds and labels 16 water dimers, writes ``h5store_cpu/data-0000.h5``, and
trains two small HIPPYNN models in ``models_cpu/model-0000/``. ``status_cpu.txt``
records the current model and label count. The label budget equals the
bootstrap size, so the run stops after the initial fit. The small dataset and
short fit are for checking the workflow.

Sample with the trained model
-----------------------------

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

ALF loads the current model and runs one short trajectory. Look for sampler
metadata in ``sampling_cpu/``. A trajectory can finish without selecting a frame
for labeling. Once labeled training shards exist, ``--test_ml`` can also run
the configured training task on demand. See :ref:`stage-test-commands` for
prerequisites and output files for each check.

Choose a workflow to adapt
--------------------------

* :ref:`water-slurm` to deploy the same workflow stages on Slurm using another
  profile in ``examples/simple_water``. Use :ref:`water-batched-dynamics` to
  try batched building and dynamics, on this CPU first and then on GPUs.
* :doc:`../examples/seeded_active_learning` for starting with existing
  structures or labeled HDF5 data.
* :doc:`../user_guide/fine_tuning` for adapting existing model weights.
* :doc:`../examples/periodic_water` and :doc:`../examples/molten_salt` for
  periodic systems.
* :doc:`../examples/surface_training` for slabs and adsorbates.
* :doc:`../examples/reactive_sampling` for reaction paths.
* :doc:`../user_guide/excited_states` for workflows with several electronic
  states.
