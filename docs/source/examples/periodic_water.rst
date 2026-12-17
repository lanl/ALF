Periodic Water With PySCF
=========================

This example learns liquid water in periodic boxes, labeled with periodic DFT from PySCF on the CPU or
GPU4PySCF on a GPU, and trains a periodic HIPPYNN ensemble. Both QM packages are free and
pip-installable, with ALF's ``pyscf`` or ``gpu4pyscf`` extra. The files are in ``examples/periodic_water``.

How It Runs
-----------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Stage
     - Task and settings
   * - Builder
     - ``simple_condensed_phase_builder_task`` with ``"periodic": true``: boxes of 7–8 Å at 0.9–1.0 g/cm³,
       with ``min_dist: 1.6`` and ``shake: 0.02``, so the starting structures are realistic enough for
       periodic DFT to converge.
   * - Sampler
     - ``simple_mlmd_sampling_task`` with the HIPPYNN ensemble, in each box's fixed cell.
   * - QM
     - ``pyscf_task``: PBE, GTH-DZVP with GTH pseudopotentials, at the Γ point.
   * - ML
     - ``train_HIPPYNN_ensemble_task`` with ``cell_key: "cell"``, so the model is periodic.

Two QM configurations are provided:

``qm_config.json``
   ``"backend": "gpu"`` with ``"df": "gdf"``, for production. It needs GPU4PySCF; see
   :ref:`qm-interfaces-pyscf`. ``parsl_configs.config_1node`` runs four QM workers per GPU node, each
   pinned to one GPU, as GPU4PySCF requires.
``qm_config_cpu.json``
   ``"backend": "cpu"`` with ``"df": "multigrid"``, for bring-up without a GPU. Set it as
   ``QM_config_path`` in ``master_config.json``, with ``parsl_configs.config_1node_cpu_qm`` and
   ``parsl_configs.config_debug_cpu_qm`` as the Parsl configurations, which run QM on CPU nodes.

Both store the ground state as ``energy`` and ``forces``, which the trainer reads, and the shards record
each box's ``cell``.

To label with Quantum ESPRESSO instead, run with ``master_config_espresso.json``, which uses
``qm_config_espresso.json`` and the CPU QM Parsl configurations, and keeps its own output directories, so the two labelers' data never mix. Set
``pseudo_dir`` and the pseudopotential files for your library. See :ref:`qm-quantum-espresso`.

For either labeler, add ``"stress": ["stress", "system", 1.0]`` to ``properties_list`` to store
the stress. For CPU PySCF, also change ``df`` under ``periodic`` to ``"fftdf"``.

To train on the stress as well, set ``"stress_key": "stress"`` in ``hippynn_config.json``, beside
``cell_key``; see ``stress_key`` in :doc:`../user_guide/ml_interfaces`. Start a new
``h5_dir`` when adding the stress to a run, since ALF refuses to mix labels with and without it.

Running
-------

From ``examples/periodic_water``, after setting the machine in ``parsl_configs.py``:

.. code-block:: bash

   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm
   python -m alframework --master master_config.json

With ``qm_config_cpu.json``, ``--test_qm`` labels one box and prints, abridged:

.. code-block:: text

   System: H30O15, Cell: Cell([7.975659559937997, 7.562146839600099, 7.656165091839759])
   PBCs: [ True  True  True]
   E0: -7018.955660661688
   ...
   Data written to qm_test.h5:
   energy:
   [-7018.9557]

If many structures fail with ``qm_failed_stage: "scf"``, the builder's boxes are probably too strained:
raise ``min_dist`` or lower the density range before turning to ``"smearing_eV"``.
