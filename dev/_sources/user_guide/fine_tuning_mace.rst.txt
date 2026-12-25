Fine-Tuning MACE
================

Install ``mace-torch`` in the ML workers' environment, and ``mace-torch`` with ALF's ``torchsim``
extra in the sampler workers' environment. The source is a MACE checkpoint file; see
:ref:`Pretrained Models And Licenses <fine-tuning-licenses>`. ALF runs MACE's own ``mace_run_train`` for each copy, with
defaults from MACE's fine-tuning guidance, and any of them can be changed.

.. code-block:: json

   {
     "fine_tune": {
       "adapter": "alframework.ml_interfaces.fine_tuning.mace.MaceFineTuner",
       "foundation_model": "foundation/mace-mp-0-small.model",
       "n_models": 4,
       "E0s": "estimated"
     }
   }

The sampler loads the copies for batched MD, with ``mlmd_trajectories_task`` as the
``sampler_task``:

.. code-block:: json

   "batched_calculator": "alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble",
   "batched_calculator_options": {"dtype": "float32"},
   "driver": {"strategy": "batched", "engine": "torchsim"},
   "batching": {"batch_size": 16, "partial_policy": "timeout", "max_wait_seconds": 5.0}

``batched_calculator_options`` can also set ``neighbor_backend``, the search MACE runs at every evaluation:
``"auto"`` (default) uses ALF's choice, ALCHEMI's cell list on NVIDIA GPUs or else TorchSim's linked cell on the
device; ``"torch_linked_cell"``, ``"torch_n2"`` or ``"alchemiops"`` name one; ``"torchsim"`` leaves the choice
to TorchSim, which prefers ALCHEMI's all-pairs search on NVIDIA GPUs and otherwise Vesin, one system at a time on
the CPU, when it is installed. ``"auto"`` is faster for many small systems; ``"torchsim"`` can be faster for a
few large ones when Vesin is installed.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Meaning
   * - ``E0s``
     - As MACE recommends, in order: isolated-atom energies at your labels' level of theory, as a
       dictionary from atomic number to energy or a ``.json`` file; else ``estimated``, which fits
       them with the foundation model's help. ``foundation`` keeps the foundation model's, only for
       labels at its level of theory. MACE advises against ``average`` for fine-tuning, and ALF warns
       at startup if you choose it.
   * - ``learning_rate``, ``max_num_epochs``
     - MACE's ``lr`` and ``max_num_epochs``. Defaults, from MACE's recipe: 1e-3 and 6 for plain
       fine-tuning; 1e-4 and 20 with a ``replay_file``.
   * - ``batch_size``
     - MACE's ``batch_size``. The default is 2.
   * - ``valid_fraction``
     - The fraction of labels each copy keeps aside for validation, 0.1 by default. ALF splits the
       labels with the copy's seed, rounding to the nearest structure with at least one and keeping
       every element in training, as in :doc:`ml_interfaces`, and passes MACE a training and a
       validation file.
   * - ``dtype``
     - Training precision, ``float64`` (the default) or ``float32``.
   * - ``freeze``
     - Optional. Freezes layers, as MACE's ``--freeze``.
   * - ``lora``, ``lora_rank``, ``lora_alpha``
     - Optional low-rank adaptation, through MACE's ``--lora``: the foundation model is frozen and
       low-rank adapters in it are trained (defaults ``false``, 4, 1). MACE merges them into the weights when
       training ends, so the copy loads like any other.
   * - ``replay_file``
     - Optional. A local file with a sample of the foundation model's training data, for MACE's
       multihead fine-tuning; see :ref:`Forgetting And Checking A Fine-Tuned Model <fine-tuning-forgetting>`
       and `Replay Files`_.
   * - ``energy_dataset``, ``forces_dataset``
     - The HDF5 datasets read from each shard. Defaults: ``energy`` and ``forces``, which must match
       ``properties_list``.
   * - ``stress_dataset``
     - Optional. The HDF5 dataset of reference stress, in eV/Å³, which turns on training on it through
       MACE's ``stress_key``; the default, ``null``, leaves it off. ``mace_options.loss`` then defaults to
       ``stress``, and may be ``huber`` or ``universal``, MACE's other losses that include the stress; ALF
       refuses any other. With a ``replay_file`` it is always ``universal``. ``mace_options.stress_weight`` sets
       its weight, MACE's own default otherwise.
   * - ``ntk``
     - Fit an NTK basis on each copy after training, for single-model acquisition. ``null`` is the
       default. A supplied block can set ``rows``, ``energy_scale`` (eV), ``force_scale`` (eV/Å),
       ``sketch_dim``, ``seed``, ``ridge_factor``, and ``parameters``. Defaults in the block are
       ``["energy", "forces"]``, ``0.05``, ``0.1``, ``64``, ``0``, ``0.001``, and ``"readouts"``.
       ``rows`` chooses what each training frame adds to the basis: ``["energy", "forces"]`` (default) or
       ``["energy"]``, whose ``force_scale`` is unused; see :ref:`adaptive-ntk-selection`.
   * - ``mace_options``
     - Other ``mace_run_train`` arguments. By default, MACE's recommended ``ema`` (decay 0.999, or
       0.9999 with replay), ``amsgrad``, ``clip_grad`` 1.0, ``weight_decay`` 0.0, ``energy_weight`` and
       ``forces_weight`` 10, and ``scaling`` ``rms_forces_scaling``. Values you give replace these. Write
       true-or-false arguments as JSON ``true`` and ``false``. MACE can't turn ``amsgrad`` off, so ALF refuses
       ``false`` for it. Settings ALF manages, such as ``lr`` or ``seed``, are refused here too. Where MACE is
       installed, its own parser checks the arguments at startup.
       With ``swa``, MACE's second training stage, ALF samples the second stage's model. ``start_swa``, its
       first epoch, must be below ``max_num_epochs``.

MACE's guidance on E0s also notes that a high initial error, hundreds of meV per atom, usually
means the reference energies don't match the labels. For a foundation model with several heads,
such as MACE-MH, ALF passes no head choice to ``mace_run_train``, so MACE's own default applies.

**Elements.** A copy knows only the elements in its labels, and in its replay file, even when the foundation
model knows more. Sampling a structure with any other element stops with an error. If the builder can produce
elements that early labels may lack, set ``"mace_options": {"foundation_model_elements": true}`` to keep all of the
foundation model's elements. MACE then gives an element that ``E0s`` doesn't cover a reference energy of zero, which
shifts the total energies of structures that contain it but not their forces.

**Charge and spin.** Most MACE foundation models take neither, so ions and open-shell structures look
like neutral singlets to them. Give such a model labels of one state. For a foundation model that reads
total charge and spin, ALF passes on each label's ``total_charge`` and ``spin_multiplicity``, and labels
without them count as neutral singlets. The multi-trajectory sampler applies one state to every
structure, 0 and 1 unless ``batched_calculator_options`` sets ``charge`` and ``spin`` (the multiplicity),
and refuses a seed whose metadata records another. Sample different states in separate runs. With
``driver.engine: lammps`` and with ``ntk``, these models support neutral singlets only.

Each ``models/model-NNNN/model-NN`` holds ``mace.model``, which sampling loads, or with ``swa``,
``mace_stagetwo.model``, which it loads instead; ``train.xyz``, the
round's labels as extended XYZ; ``train_split.xyz`` and ``valid_split.xyz``, the split MACE trained and
validated on; and MACE's own ``train.log``, ``logs/``, ``results/``, and ``checkpoints/``.

Replay Files
------------

``replay_file`` is a local extended XYZ file. MACE reads its energies (eV) as ``REF_energy`` and its forces
(eV/Å) as ``REF_forces``. ALF refuses a file with neither at startup. If yours names them ``energy`` and
``forces``, as MACE's replay data for its MP models does, rename them:

.. code-block:: python

   from ase.io import iread, write

   frames = []
   for atoms in iread("replay.xyz", index=":"):
       atoms.info["REF_energy"] = atoms.get_potential_energy()
       atoms.arrays["REF_forces"] = atoms.get_forces()
       atoms.calc = None
       frames.append(atoms)
   write("replay_ref.xyz", frames, format="extxyz")

With ``"pseudolabel_replay": true`` in ``mace_options``, MACE labels the replay structures with the foundation
model, so the file needs no labels.

With replay, MACE always trains on its ``universal`` loss, so ALF refuses another ``loss``, and ``E0s`` can't be
``average``. ALF passes ``force_mh_ft_lr``, so that MACE uses your ``learning_rate`` and ``ema_decay`` in place of
its fixed 1e-4 and 0.99999.

Single-Model NTK Acquisition
----------------------------

Set ``fine_tune.n_models`` to ``1`` and supply an ``ntk`` block. ALF then writes the copy's split as
``ntk_train.xyz`` and ``ntk_valid.xyz``, records which frames each holds in ``training_split.json``,
and fits ``ntk_basis.npz`` on the training frames once training ends. Choose the two observation scales from reference errors on validation data.

``parameters`` sets what the posterior covers. ``"readouts"`` linearizes the model in its readout
layers, which is cheap even for a foundation model. After ordinary fine-tuning, where every weight
changed, it approximates the posterior as if only the readouts had been trained. ``"trainable"``
covers the parameters that ``freeze`` left trainable, which can be most of the model. MACE merges LoRA
into the weights, so ``lora`` allows only ``"readouts"``. With a ``replay_file``, the basis uses the
head fine-tuned on ALF's labels, not the replay ``pt_head``.

Configure TorchSim with the prepared MACE loader and a named acquisition term. This fragment scores
the exposed substrate and adsorbates of slabs from the surface builder, with an illustrative cutoff:

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batched_calculator": "alframework.ml_interfaces.ntk.mace.load_mace_ntk",
     "batched_calculator_options": {"force_score": "selected", "energy_score": true},
     "acquisition": {
       "force_atoms": {"tags": [1, 2]},
       "terms": {"site": {"uncertainty": "ntk_force_selected_max", "cutoff": 0.15}},
       "eligibility": ["site"], "strategy": "largest"
     }
   }

The copy scores molecules and periodic cells. The NTK sampler evaluates energies and forces with its
own resident copy, so it doesn't need MACE's TorchSim interface. For projected whole-frame
uncertainty, use ``force_score: "projected"`` and ``ntk_force_rms``. Keep ``training_split.json``,
``ntk_train.xyz``, and ``ntk_basis.npz`` with the copy's model. For offline replay, call
``load_mace_ntk_estimator`` with the individual copy's directory.

Example
-------

:doc:`../examples/mace_fine_tuning` fine-tunes MACE-MP small on ORCA labels, starting from a bootstrap.

See :doc:`fine_tuning` for what fine-tuning means in ALF, the common setup, and the lineage record.
