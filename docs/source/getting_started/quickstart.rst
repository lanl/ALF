Quickstart
==========

Run ALF on a pair of water molecules with PySCF for reference labels and
HIPPYNN for training. The example uses local CPU threads, stops after the
initial fit, and then continues through a few rounds of active learning. Run
it on a workstation or inside an existing single-node allocation. This profile
needs no scheduler, GPU, or external QM executable.

Install And Copy The Example
----------------------------

Activate a Python 3.14 environment and install the ``full`` extra from the
development branch. It includes PySCF and the pinned HIPPYNN development revision. If you already have a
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

Check The Configuration And Geometries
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

Build The Bootstrap And Train
-----------------------------

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

ALF builds and labels 16 water dimers, writes ``h5store_cpu/data-0000.h5``, and
trains two small HIPPYNN models in ``models_cpu/model-0000/``. ``status_cpu.txt``
records the current model and label count. The label budget equals the
bootstrap size, so the run stops after the initial fit. The small dataset and
short fit are for checking the workflow.

Sample With The Trained Model
-----------------------------

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

ALF loads the current model and runs one short trajectory. Look for sampler
metadata in ``sampling_cpu/``. A trajectory can finish without selecting a frame
for labeling. Once labeled training shards exist, ``--test_ml`` can also run
the configured training task on demand. See :ref:`stage-test-commands` for
prerequisites and output files for each check.

Continue The Loop
-----------------

So far ALF has trained on the bootstrap only. To watch it select, label and retrain, raise the
label budget and run the same command again. First, compare the sampler's force cutoff with the
largest force spread recorded by the ``--test_sampler`` trajectory, in eV/Å:

.. code-block:: bash

   python -c "import glob, pickle, numpy as np; print(max(np.max(pickle.load(open(f, 'rb'))['Fs']) for f in glob.glob('sampling_cpu/*.p')))"

Two small models trained on the same 16 dimers agree closely, so their force spread on these
short trajectories stays far below the example's ``Fscut`` of 0.3 eV/Å, and no frame would be
selected. For this demonstration, lower ``Fscut`` to 0.005 eV/Å, raise ``maximum_stored_labels`` to
28, and continue:

.. code-block:: bash

   python -c "import json; c = json.load(open('mlmd_config_cpu.json')); c['Fscut'] = 0.005; json.dump(c, open('mlmd_config_cpu.json', 'w'), indent=2)"
   python -c "import json; c = json.load(open('master_config_cpu.json')); c['maximum_stored_labels'] = 28; json.dump(c, open('master_config_cpu.json', 'w'), indent=2)"
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

ALF reads ``status_cpu.txt`` and continues where the first run stopped. With the lower cutoff,
trajectories driven by ``model-0000`` pass it, their selected frames are labeled with PySCF, and every 4 new
labels (``"retraining": {"after": 4}``) start a training on all labels so far. The output shows,
abridged:

.. code-block:: text

   Restart: molecule IDs skip ahead by 2, past any used after status was saved
   ...
   New Model: 0001
   ...
   New Model: 0002
   Stopping: stored 29 labels (maximum_stored_labels is 28), ...

Each round adds a shard to ``h5store_cpu/`` and a model to ``models_cpu/``, and later
trajectories use the newest model. The exact counts vary from run to run. In a real campaign the
cutoff comes from the accuracy you need, not from making a demonstration select frames; see
:doc:`how_active_learning_works`.

Choose A Workflow To Adapt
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
