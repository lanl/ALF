S₀ And S₁ Surfaces From A SMILES Panel
======================================

``examples/molecular_excited_states`` trains HIPPYNN from scratch on gas-phase CAM-B3LYP/6-31G* TDA energies and
forces for the ground state and the first excited state of a panel of carbonyl molecules. ``prepare.py`` writes one
run directory per acquisition mode (ensemble, NTK, or random), with the same panel, bootstrap and seed, so the modes
can be compared on equal terms.

Before You Run
--------------

Install ALF with its ``topology`` and ``alchemi`` extras, HIPPYNN, and GPU4PySCF in the worker environments. The
labels need an NVIDIA GPU. By default the run directories use a Slurm configuration: set ``ALF_PARTITION`` and adapt
the worker resources, or pass ``--local`` to use one workstation GPU.

The Panel
---------

``panel.json`` holds 24 training molecules and six whole-molecule holdouts across five carbonyl families, from 4 to
28 atoms. Each holdout's ``transfer_test`` field records what it tests: branching, carbonyl position, ring size,
substitution, or a larger, more flexible ketone. The example's ``README.md`` describes the panel and its references.

To use your own molecules, pass ``--panel`` with a JSON list of SMILES, or of named records with ``family`` and
``split`` fields. Each must be a distinct neutral, connected, closed-shell molecule of at most ``--max-atoms`` atoms
(30 by default), counting hydrogens.

Workflow Pattern
----------------

The run directory ``prepare.py`` writes starts from the
:doc:`acetylacetone example's <acac_excited_pyseqm>` configurations and sets:

* the builder to ``rdkit_collection_builder_task``, which cycles through the training molecules' seed files and
  draws one geometry per molecule on each pass (see :doc:`../user_guide/builders`);
* the labeler to ``gpu4pyscf_excited_state_task``;
* HIPPYNN training of one model for both states, as an ensemble of four in ensemble mode and a single model
  otherwise;
* the multi-trajectory sampler on the ALCHEMI engine, propagating short S₀ or S₁ trajectories from seeds or
  completed labels.

Run It
------

From the repository root, prepare one run per acquisition mode:

.. code-block:: bash

   python examples/molecular_excited_states/prepare.py runs/ensemble --mode ensemble
   python examples/molecular_excited_states/prepare.py runs/ntk --mode ntk
   python examples/molecular_excited_states/prepare.py runs/random --mode random

Then, from each run directory:

.. code-block:: bash

   python -m alframework --master master_config.json --check_config
   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm
   python -m alframework --master master_config.json

``prepare.py`` also takes ``--basis``, ``--nroots``, ``--extra-labels`` (the post-bootstrap label budget per
training molecule), ``--gap-seeking-after``, ``--bootstrap-per-molecule``, ``--seed-size``, ``--pool-size``,
``--model`` and ``--seed``; ``python examples/molecular_excited_states/prepare.py --help`` lists them.

Comparing Acquisition Modes
---------------------------

The modes rank frames that pass the physical screens by the ensemble's gap spread, a single model's NTK gap
uncertainty, or a seeded random choice. All use the same bootstrap, label caps and cohort sizes, so compare them at
equal numbers of accepted QM labels. Calibrate the ensemble and NTK cutoffs on a short pilot run, so each mode
yields enough candidates, and record how many trajectories and QM calculations each mode needed. To record task
timings, set ``ALF_TASK_TIMELINE_DIR`` to a run-specific shared directory in each worker environment; see
:doc:`../user_guide/monitoring`.

See :doc:`../user_guide/excited_states` for the state-aware settings these runs use.
