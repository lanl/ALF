Fine-Tuning UMA
===============

Use ALF's ``teacher-uma`` extra in the ML and sampler workers' environment. It installs
``fairchem-core`` and TorchSim. Keep this environment separate from HIPPYNN and MACE.
See :ref:`the installation guide <model-environments>` for the commands. The source is a UMA checkpoint file. See
:ref:`Pretrained Models And Licenses <fine-tuning-licenses>`. Compute nodes read the local file and never download.

ALF runs fairchem's own fine-tuning for each copy, writing fairchem's training configuration itself,
so you don't need fairchem's git repository. UMA fine-tunes one task at a time, and the task is the
level of theory: labels must match it. A fine-tuned copy must be used with the task it was
fine-tuned on.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Task
     - What it was trained on
   * - ``omol``
     - Non-periodic molecules and clusters, at ωB97M-V/def2-TZVPD. Uses each structure's total
       charge and spin multiplicity.
   * - ``omat``
     - Inorganic materials, at a PBE-level of theory.
   * - ``oc20``, ``oc25``
     - Open Catalyst datasets, for catalysis.
   * - ``odac``
     - Metal-organic frameworks.
   * - ``omc``
     - Molecular crystals.

.. code-block:: json

   {
     "fine_tune": {
       "adapter": "alframework.ml_interfaces.fine_tuning.uma.UmaFineTuner",
       "foundation_model": "foundation/checkpoints/uma-s-1p2p1.pt",
       "task": "omol",
       "n_models": 4,
       "E0s": "average",
       "epochs": 10
     }
   }

The sampler loads the copies for batched MD, with ``mlmd_trajectories_task`` as the
``sampler_task``. Its ``task`` must be the one the copies were fine-tuned on:

.. code-block:: json

   "batched_calculator": "alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble",
   "batched_calculator_options": {"task": "omol", "dtype": "float32", "charge": 0, "spin": 1},
   "driver": {"strategy": "batched", "engine": "torchsim"}

As for the UMA teacher, fairchem-core's TorchSim interface computes predictions in float32. ``dtype`` controls the
copies' input and output tensor precision; selecting ``float64`` does not increase prediction precision
(see :doc:`teacher_student`).

Each copy keeps the checkpoint's backbone and starts a new output head from random weights, as fairchem's
fine-tuning recipe does. The first step's predictions are therefore poor even where the checkpoint is accurate,
and a round with few steps can leave the copy worse than the checkpoint. Compare the errors in ``train.log``
with the cutoffs before you rely on the first rounds, and train longer with ``steps`` when they are large.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Meaning
   * - ``task``
     - Required: one of the tasks above.
   * - ``E0s``
     - ``average`` or ``foundation``. See below.
   * - ``epochs``, ``steps``
     - How long each copy trains. Set exactly one and leave the other ``null``. The default is
       1 epoch. Early rounds may have so few labels that an epoch takes only a few steps.
       Set ``steps`` for a fixed number of updates per round.
   * - ``batch_size``, ``lr``, ``weight_decay``, ``max_neighbors``
     - Defaults, from fairchem's template: 2, 4e-4, 1e-3, and 300. fairchem suggests the largest batch
       that fits, as long as a round still takes many steps, and notes that ``max_neighbors`` 100 is
       usually enough when memory is short.
   * - ``ema_decay``
     - Decay per step of the running average of the weights, which is the model fairchem exports and the
       sampler and NTK load. fairchem gives each copy a new output head, and the average starts from the
       model after the first step. The default, ``null``, sets the decay to 1 - 10 / steps, at most
       fairchem's 0.999, so the average covers about the last tenth of training. A larger value averages
       over more steps; in a short run it leaves much of the untrained head in the copy.
   * - ``valid_fraction``
     - The fraction of labels each copy keeps aside for validation, split with its own seed, so
       copies see different data. The default is 0.1, rounded to the nearest structure, as in
       :doc:`ml_interfaces`; each copy keeps at least one structure aside and trains on every element,
       and a round needs at least 2 labels.
   * - ``energy_dataset``, ``forces_dataset``
     - The HDF5 datasets read from each shard. Defaults: ``energy`` and ``forces``, which must match
       ``properties_list``.
   * - ``stress_dataset``, ``stress_coefficient``
     - Optional. The HDF5 dataset of reference stress, in eV/Å³, which adds a stress task, as in fairchem's
       energy, force and stress template, and turns on ``regress_stress``; the default, ``null``, leaves it
       off. ``stress_coefficient`` scales the task's mean absolute error, in eV/Å³, in the loss. Its
       default, 1, is the template's. ``omol`` was trained on nonperiodic structures, which have no
       stress, so ALF refuses ``stress_dataset`` with it at startup.
   * - ``keep_training_checkpoints``
     - ``false`` by default: after training, fairchem's resume checkpoints, which hold optimizer state
       and several copies of the weights, are removed, keeping the copy itself.
   * - ``freeze_backbone``
     - Train the energy and force head on a frozen backbone. The default is ``false``.
   * - ``lora``, ``lora_rank``, ``lora_alpha``
     - Train the head and low-rank updates to the first two linear layers in each interaction block's
       radial MLP. Defaults are ``false``, ``4``, and ``1.0``. The original backbone weights are held fixed.
   * - ``ntk``
     - Fit an NTK basis after fine-tuning with ``freeze_backbone`` or ``lora``. ``null`` is the default.
       A supplied block can set ``rows``, ``energy_scale`` (eV), ``force_scale`` (eV/Å), ``sketch_dim``,
       ``seed``, and ``ridge_factor``. Defaults in the block are ``["energy", "forces"]``, ``0.05``,
       ``0.1``, ``64``, ``0``, and ``0.001``. ``rows`` chooses what each training frame adds to the basis:
       ``["energy", "forces"]`` (default) or ``["energy"]``, whose ``force_scale`` is unused; see
       :ref:`adaptive-ntk-selection`.

Single-Model NTK Acquisition
----------------------------

Use a conservative UMA-S checkpoint with any of its tasks. Set ``fine_tune.n_models`` to ``1``, enable
``freeze_backbone`` or ``lora``, and supply an ``ntk`` block. Choose the two observation scales from
reference errors on validation data. With a frozen backbone, the basis covers the trainable head.
With LoRA, it covers the factors and head used by the exported model's EMA snapshot. The fit uses
the same assigned device as training and only the frames in the recorded training split.

Configure TorchSim with the prepared UMA loader and a named acquisition term. This fragment scores
the exposed substrate and adsorbates of slabs from the surface builder, which tags them ``1`` and
``2``, with an illustrative cutoff. ``force_atoms`` also takes zero-based ``indices``.

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 4},
     "batched_calculator": "alframework.ml_interfaces.ntk.uma.load_uma_ntk",
     "batched_calculator_options": {"force_score": "selected", "energy_score": true},
     "acquisition": {
       "force_atoms": {"tags": [1, 2]},
       "terms": {"site": {"uncertainty": "ntk_force_selected_max", "cutoff": 0.15}},
       "eligibility": ["site"], "strategy": "largest"
     }
   }

The sampler uses one resident model for batched energies and forces. It scores uncertainty at
acquisition checks. For projected whole-frame uncertainty, use ``force_score: "projected"`` and
``ntk_force_rms``. With ``energy_score`` enabled, ``ntk_energy`` is available as a second named term.
See :doc:`acquisition` for calibration and combining terms.

The member's task decides which structures it scores. An ``omol`` member scores nonperiodic
molecules with at least two atoms, and its training frames must share one charge and spin
multiplicity. The sampler inherits them from the basis unless you supply matching ``charge`` and
``spin`` values. Members of the other tasks score periodic cells as well as molecules, at charge 0
and spin 0, and refuse ``charge`` and ``spin`` settings.

Keep ``training_split.json``, ``ntk_basis.npz``, and the LoRA artifact, when present, with the
checkpoint. For offline replay call ``load_uma_ntk_estimator`` with the individual member directory.

Reference Energies
------------------

UMA computes each energy as a per-element reference energy for each atom, plus what the network
learns on top.

* ``average`` refits the references to your labels by least squares, as fairchem's own dataset
  script does. Use it when your labels come from a different level of theory than the task, such as
  ORCA labels on ``omol``: absolute energies then differ by large per-element amounts, which the
  refit absorbs. It also refits the normalization scale that energy and force targets are divided
  by: the root-mean-square force of the training frames. Frames whose forces are all zero, such as
  isolated-atom references alone, give no scale, and ALF refuses them before training; train once
  labels with nonzero forces are stored, or use ``foundation``.
* ``foundation`` keeps the checkpoint's own references for the task, and its energy scale. Use it
  when your labels share the task's level of theory, or when they cover too few compositions for a
  refit to separate the elements. If two elements always occur in a fixed ratio, the labels
  determine only their combined contribution.

Charge And Spin
---------------

``omol`` needs each structure's total charge and spin multiplicity. When a structure's metadata has
``charge`` or ``mult``, as the teacher and some builders set them, ALF stores them in the shard as
``total_charge`` and ``spin_multiplicity``, and fine-tuning reads them; structures without them are
neutral singlets. The multi-trajectory sampler doesn't pass charge or spin per structure, so the sampler's
``charge`` and ``spin`` apply to every structure sampled in a run. They default to 0 and 1. The
sampler stops before dynamics when a seed's metadata records a ``charge`` or ``mult`` other than
these, since that structure would be sampled at one state and labeled at another; sample each state
in its own sampler run. Seeds without ``charge`` or ``mult`` in their metadata aren't checked.

The other tasks were pretrained at charge 0 and spin 0, and ALF samples them that way. Fine-tuning
uses the same values for them, whatever the shard records, because UMA's charge and spin embeddings
feed every task.

What A UMA Round Writes
-----------------------

Each ``models/model-NNNN/model-NN`` holds ``uma.pt``, the fine-tuned checkpoint, which sampling
loads; ``fine_tune.yaml``, the training configuration ALF wrote; ``data/``, the copy's training and
validation sets; ``train.log``; and fairchem's logs under ``runs/``.

Each copy holds a full UMA model while sampling, so several copies of a large checkpoint need GPU
memory to match.

LoRA rounds export a standard merged ``uma.pt`` for Fairchem and ``uma_lora.pt`` containing the
EMA factors and their base matrices. If resume checkpoints are kept, their unmerged training
configuration also needs ALF. ``ntk_fit.log`` records the device, timing, and basis identity.

Example
-------

:doc:`../examples/uma_fine_tuning` fine-tunes the ``omol`` task of ``uma-s-1p2p1`` on ORCA labels, with
``E0s: "average"`` and nonperiodic clusters; it explains both choices.

See :doc:`fine_tuning` for what fine-tuning means in ALF, the common setup, and the lineage record.
