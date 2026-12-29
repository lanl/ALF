Reactive Sampling
=================

The reactive sampling example demonstrates an ALF workflow for reaction-pathway
sampling. It is intended for systems where reactant, transition-state, and
product structures are used to guide sampling toward chemically relevant
configurations.

The files needed to run the example are located in
``examples/reactive_sampling``.

Before You Run
--------------

This example is more specialized than the water and molten-salt examples. It
assumes you already have reactant, transition-state, and product structures for
the reaction family you want to explore.

* Edit ``parsl_configs.py`` for the target cluster. Reactive sampling and ML
  model loading should run on ``alf_sampler_executor``; ORCA labeling should
  run on ``alf_QM_executor``.
* Edit ``orca_config.json`` so ``QM_run_command`` points to the local ORCA
  executable and the requested output includes the properties in
  ``properties_list``.
* Edit ``builder_config.json`` if you replace the included ``r.xyz``,
  ``ts.xyz``, and ``p.xyz`` structures with a larger reaction library.
* Edit ``react_sampler_config.json`` to choose the reactive search method,
  number of NEB images, optimization limits, and uncertainty thresholds.

Workflow Pattern
----------------

This example uses:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Stage
     - Task
   * - Builder
     - ``alframework.builders.reactive_builder.load_reactive_task``
   * - Sampler
     - ``alframework.samplers.reactive_sampler.reactive_sampling``
   * - QM
     - ``alframework.qm_interfaces.ase.generic.ase_calculator_task``
   * - ML
     - ``alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task``

The builder reads ``builder_config.json`` and loads reaction metadata from the
fragment library. The provided example contains one reactant file, one
transition-state file, and one product file.

The sampler reads ``react_sampler_config.json``. The provided configuration
uses ``NEB_DIMER``, builds 20 NEB images, allows 20 outer iterations, and uses
energy and force uncertainty thresholds to decide which structures should be
sent to QM.

The QM and ML stages follow the same ORCA + HIPPYNN pattern as the simple water
example. See :doc:`../user_guide/qm_interfaces` and
:doc:`../user_guide/ml_interfaces` for the general interface details.

Recommended Bring-Up Commands
-----------------------------

From ``examples/reactive_sampling``:

.. code-block:: bash

   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm
   python -m alframework --master master_config.json

The first two commands help diagnose malformed reaction structures and ORCA
setup. Once the bootstrap has produced training data and a model, see
:ref:`stage-test-commands` to check the HIPPYNN environment or sampler
separately.

Expected Outputs
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Purpose
   * - ``status.txt``
     - Restart and progress state.
   * - ``h5store/data-*.h5``
     - ORCA-labeled reaction-pathway structures.
   * - ``models/model-*``
     - HIPPYNN model ensemble directories.
   * - ``react-test-running/``
     - ORCA scratch directories for selected structures.
   * - ``status_plots/``
     - Optional progress plots.

Configuration Files
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Purpose
   * - ``master_config.json``
     - Connects reactive builder, reactive sampler, ORCA labeling, HIPPYNN
       training, output paths, and Parsl configs.
   * - ``builder_config.json``
     - Lists reaction-library files with reactant, transition-state, and
       product structures.
   * - ``react_sampler_config.json``
     - Defines the reactive sampling method, NEB image count, iteration limits,
       and uncertainty thresholds.
   * - ``orca_config.json``
     - Defines the ORCA command and input blocks.
   * - ``hippynn_config.json``
     - Defines HIPPYNN ensemble and training settings.
   * - ``master_config_uccsdt.json``
     - The coupled cluster stage: the same builder and sampler, coupled cluster labels, and fine-tuning from
       the DFT ensemble. See `Coupled Cluster Labels`_.
   * - ``qm_config_uccsdt.json``
     - The UCCSD(T)/QZ\* composite and its filters.
   * - ``hippynn_finetune_config.json``
     - Fine-tunes the DFT ensemble in ``dft_ensemble`` on the coupled cluster labels, refitting the atomic
       energies for the new level of theory.
   * - ``parsl_configs.py``
     - Generic CPU/GPU Slurm template copied from the water example.

Use this example when the active-learning target is a reaction coordinate or a
set of related reaction pathways rather than broad molecular dynamics sampling.
For broader sampling around a stable phase, start with
:doc:`simple_water` or :doc:`molten_salt` instead.

ASE Labeling Configuration
--------------------------

``orca_config.json`` labels with ASE's ORCA calculator, ``ase.calculators.orca.ORCA``,
through ``ase_calculator_task``, with the calculator's settings under ``input``. ASE gives
eV and eV/Angstrom, so the energy and force multipliers are ``1.0``. It doesn't read
Hirshfeld charges or quadrupoles, so the example doesn't request them. Keep its labels
apart from any made with the legacy ORCA task, which uses other units.

ORCA runs on one core unless ``orcablocks`` sets ``%pal nprocs N end``; match it to the
QM executor's CPUs. ``QM_run_command`` names the ORCA executable, or a wrapper script that
loads its environment. See :ref:`qm-ase-orca-qchem`.

Coupled Cluster Labels
----------------------

This example's sampler built the DFT data of Allen et al.,
`J. Chem. Theory Comput. 2026, 22, 7286 <https://doi.org/10.1021/acs.jctc.6c00247>`__. That work then labeled a
few thousand selected structures with unrestricted CCSD(T) energies and forces, and fine-tuned the DFT model on
them. The example runs that second stage too:

1. Run the DFT campaign with ``master_config.json`` until its ensemble is good enough to sample with. The paper
   labeled its DFT data with ωB97X/6-31G(d); set ``orcasimpleinput`` to match.
2. Copy or link the DFT ensemble you want to start from, such as the last ``models/model-*`` directory, to
   ``dft_ensemble``, or point ``foundation_model`` in ``hippynn_finetune_config.json`` at it.
3. Set ``num_threads`` and ``max_memory_mb`` in ``qm_config_uccsdt.json`` for the QM nodes, and give each
   label a whole node in ``parsl_configs.py``. The QM workers need PySCF (the ``pyscf`` extra).
4. Check one label, then run the stage:

   .. code-block:: bash

      python -m alframework --master master_config_uccsdt.json --test_qm
      python -m alframework --master master_config_uccsdt.json

The stage writes ``h5store-uccsdt/``, ``models-uccsdt/`` and ``uccsdt-scratch/``, so the DFT stage's files stay
as they were. Its labels hold ``energy`` and ``forces`` only.

``qm_config_uccsdt.json`` applies the paper's filters, which refuse structures near the Coulson–Fischer point;
see :ref:`qm-coupled-cluster`. The paper applies the 5 eV/Å limit on the CCSD correction only to structures from
the dimer, NEB and growing-string searches, while this configuration applies it everywhere. The paper doesn't
say whether core orbitals were frozen, or which triple- and quadruple-zeta basis sets were used. The
configuration freezes core orbitals and uses cc-pVTZ and cc-pVQZ.

The Paper's Training In ALF
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper trained by transfer learning: fit to DFT, then fine-tune on the coupled cluster data. Each step
maps onto ALF settings:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Paper
     - ALF
   * - Exploratory DFT ensemble: four HIP-NN-TS models
     - Stage 1 with ``hippynn_config.json``: ``"hipnn_order": "vector"`` and ``"n_models": 4``.
   * - Exploratory coupled cluster ensemble, retrained on the coupled cluster data as it grows
     - Stage 2: ``fine_tune_ensemble_task`` with ``HippynnFineTuner``. Each round, copy *i* starts again from
       DFT member *i* and trains on every coupled cluster label so far, with ``"E0s": "average"`` refitting the
       atomic energies; the copies' disagreement guides the sampler. See
       :doc:`../user_guide/fine_tuning_hippynn`.
   * - Final model: eight HIP-HOP-NN models, fit to DFT, then fine-tuned on the 3,119 coupled cluster
       structures
     - ``"hipnn_order": "hiphop"`` and ``"n_models": 8`` in stage 1, and ``"n_models": 8`` in stage 2. Layers
       to keep fixed during fine-tuning go in ``freeze``; the paper doesn't say whether it fixed any.
   * - MACE-MP (medium) fine-tuned on the coupled cluster data
     - ``MaceFineTuner`` on the finished coupled cluster shards, trained once with ``--test_ml``; see below.

For the MACE comparison, point a master configuration's ``ML_task`` at
``alframework.ml_interfaces.fine_tuning.fine_tune_ensemble_task`` and its ``h5_path`` at the coupled cluster
shards, and use the paper's settings:

.. code-block:: json

   {
     "fine_tune": {
       "adapter": "alframework.ml_interfaces.fine_tuning.mace.MaceFineTuner",
       "foundation_model": "mace-mp-medium.model",
       "n_models": 1,
       "E0s": "estimated",
       "learning_rate": 1e-3,
       "batch_size": 10,
       "max_num_epochs": 150,
       "dtype": "float64",
       "mace_options": {"energy_weight": 10, "forces_weight": 1000, "loss": "weighted",
                        "swa": true, "start_swa": 100, "swa_lr": 1e-6}
     }
   }

The paper doesn't give its MACE atomic energies; ``estimated`` fits them to the labels, as MACE recommends for
a new level of theory. ALF adds MACE's fine-tuning guidance defaults, such as ``ema``, under these; set them in
``mace_options`` to change them. See :doc:`../user_guide/fine_tuning_mace`.
