Fine-Tuning HIPPYNN
===================

The source is a HIPPYNN model directory, holding ``experiment_structure.pt`` and
``best_checkpoint.pt`` as HIPPYNN writes them, or an ensemble directory of such ``model-*``
members. From an ensemble, copy ``i`` starts from member ``i``, cycling if there are fewer members
than copies. Each copy keeps the pretrained network and its weights, gets a fresh Adam optimizer,
and trains on the shards in place, without copying them. This recipe is ALF's own; see
:ref:`Whose recipe ALF runs <fine-tuning-recipes>`.

.. code-block:: json

   {
     "fine_tune": {
       "adapter": "alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner",
       "foundation_model": "models/model-0000",
       "n_models": 4,
       "E0s": "foundation",
       "learning_rate": 1e-4,
       "freeze": []
     }
   }

The copies are written in HIPPYNN's usual layout, so the sampler loads them as it loads any trained
HIPPYNN ensemble, with ``"ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble"``
or the batched ``load_hippynn_batched_ensemble``; see :doc:`ml_interfaces`.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Meaning
   * - ``E0s``
     - ``foundation`` keeps the energy head's atomic energies, for labels at the pretrained model's
       level of theory. ``average`` shifts them, before fine-tuning, by a least-squares fit of the
       training labels' offset from the pretrained model's energies, for labels at another level of
       theory; the rest of the energy head keeps its pretrained weights. A model without atomic energies,
       such as an excited-state head trained with ``first_is_interacting``, takes ``foundation`` only. See
       `Another Level Of Theory`_.
   * - ``learning_rate``
     - Adam's learning rate. The default, 1e-4, is low, to adapt rather than retrain.
   * - ``scheduler_options``
     - For HIPPYNN's ``RaiseBatchSizeOnPlateau``. Defaults: ``max_batch_size`` 64, ``patience`` 20,
       ``factor`` 0.5.
   * - ``controller_options``
     - For HIPPYNN's ``PatienceController``. Defaults: ``batch_size`` 32, ``eval_batch_size`` 64,
       ``max_epochs`` 200, ``termination_patience`` 51. As in :doc:`ml_interfaces`, a round stops with
       an error when ``fraction_train_eval`` (default 0.1) would score none of its training frames,
       which is the case for fewer than 10 at the default. Set it to 1.0 to fine-tune on smaller rounds.
   * - ``stopping_key``
     - The validation loss that decides the best model. By default, the one the pretrained model was
       trained with.
   * - ``freeze``
     - Graph nodes, or parameter-name prefixes, whose weights stay fixed. See below.
   * - ``lora``, ``lora_rank``, ``lora_alpha``, ``lora_targets``
     - Optional low-rank adaptation (defaults ``false``, 4, 1, and every network node). Each matrix-shaped
       weight W of the targeted nodes becomes W₀ + (α/r)·B·A. W₀ is frozen, and only A and B train; B
       starts at zero, so training starts from the pretrained model. The energy heads train fully. The copy
       keeps this form, which ALF's loaders read, and NTK uncertainty on it covers exactly what LoRA trained.
       ``alframework.ml_interfaces.hippynn.lora.merge_lora`` folds the update into plain weights, for use
       outside ALF.
   * - ``valid_size``, ``test_size``
     - Fractions of all the labels for validation and testing, 0.1 each, as in
       :doc:`ml_interfaces`, with at least one structure each. A round needs at least 3 labels, or 2
       with ``h5_test_dir``. Every element stays in training.
   * - ``h5_test_dir``
     - Optional. A directory of shards to test on instead of a random test split, such as a fixed
       QM-labeled set. It must hold data training never reads: ALF refuses the training directory,
       a directory inside it or containing it, links to training shards, and shards holding
       training frames, such as copies.
   * - ``remove_high_energy_cut``, ``remove_high_energy_std``, ``remove_high_forces_cut``,
       ``remove_high_forces_std``
     - Leave out structures with extreme energies or forces, as ALF's HIPPYNN trainer does; see
       :doc:`ml_interfaces`.
   * - ``energy_key``, ``force_key``, ``species_key``, ``coordinates_key``, ``quadrupole_key``
     - Dataset names in the shards. Defaults: ``energy``, ``forces``, ``species``, ``coordinates``, and
       none. A quadrupole has the form :doc:`ml_interfaces` describes. Fine-tune on periodic structures only from a
       model trained with ``cell_key``; from any other, the round stops at the first periodic frame.
   * - ``stress_key``
     - The dataset holding the stress, in eV/Å³, for a model trained on it with ``stress_key`` in
       :doc:`ml_interfaces`; the default is none. A copy trains on what its source was trained on, so ALF
       loads each source at startup and refuses a ``stress_key`` for a model trained without stress, and a
       model trained on stress without its ``stress_key``.
   * - ``structure_file``, ``checkpoint_file``
     - The source files' names inside the model directory, or inside each ``model-*`` member. Defaults:
       ``experiment_structure.pt`` and ``best_checkpoint.pt``. ALF loads both for each source at startup,
       and stops if they don't load, naming the source.
   * - ``ntk``
     - Optional post-training basis fit for one-member acquisition. Its settings are ``rows``,
       ``energy_scale`` (eV), ``force_scale`` (eV/Å), ``sketch_dim``, ``seed``, and ``ridge_factor``. Use
       validation errors for the scales. Defaults in a supplied block are ``["energy", "forces"]``, 0.05,
       0.10, 64, 0, and 0.001. ``null`` is the default. ``rows`` chooses what each training frame adds to
       the basis: ``["energy", "forces"]`` or ``["energy"]``, whose ``force_scale`` is unused; see
       :ref:`adaptive-ntk-selection`.
   * - ``record_ntk_training_split``
     - Save the training rows after filtering and splitting for a later basis fit. ``ntk`` enables this
       automatically. The default is ``false``.

Single-Model NTK Acquisition
----------------------------

Set ``n_models`` to ``1`` and supply an ``ntk`` block to fit the basis after each round. The fit uses
the same assigned device as training. Keep ``ntk_training_split.json`` and ``ntk_basis.npz`` with the
checkpoint. ``ntk_fit.log`` records the device and fitted basis ID. In the sampler, use the
:ref:`prepared HIPPYNN NTK loader <prepared-ground-state-hippynn-force-ntk>` with a named NTK
acquisition term. That loader also accepts fine-tuned LoRA models.

Freezing
--------

``freeze`` takes the names of graph nodes, such as the interaction network or the energy head, or
the start of parameter names. To see a model's node names, load it and list the nodes that have
parameters:

.. code-block:: python

   from alframework.ml_interfaces.hippynn.compat import load_checkpoint

   model = load_checkpoint("model-00/experiment_structure.pt", "model-00/best_checkpoint.pt",
                           restart_db=False, map_location="cpu")["training_modules"].model
   names = [name for name, _ in model.named_parameters()]
   print([node.name for node, key in model.names_dict.items()
          if any(name.startswith(f"moddict.{key}.") for name in names)])

For a typical model this prints names such as ``hipnn`` and ``henergy``. ``"freeze": ["hipnn"]``
then fine-tunes only the energy head. A name that matches nothing stops the round with a list of
the names that would. ``training_log.txt`` reports how many parameters were frozen.

To freeze part of the interaction network, give a parameter-name prefix. HIP-NN's interaction blocks are
``moddict.<key>.blocks.0``, ``moddict.<key>.blocks.1``, and so on, where ``<key>`` is the network's key in
``model.names_dict``, such as ``node16``; ``names`` above lists them. ``"freeze": ["moddict.node16.blocks.0"]``
keeps the first interaction block fixed and trains the rest.

Another Level Of Theory
-----------------------

To move a model trained on DFT to a higher level of theory, such as coupled cluster, fine-tune the DFT ensemble
on labels at the new level only, with ``"E0s": "average"``. Keep those labels in their own
``h5_path`` or select their columns as in :ref:`configuration-label-references`. For a single
ground-state ALF checkpoint, ``energy_key`` and ``force_key`` select the new training targets even
when the original columns are still present. The saved copy uses the selected names.

Each level of
theory has its own atomic energies, so they are shifted by the new labels' offset from the DFT model's energies,
while the network and the rest of its energy head start from what the DFT model learned. This is transfer learning as in ANI-1ccx (Smith et al.,
`Nat. Commun. 2019, 10, 2903 <https://doi.org/10.1038/s41467-019-10827-4>`__), which retrained each of
eight DFT models on CCSD(T) data with half of their hidden layers fixed; ``freeze`` does the same here. Each
round starts again from the DFT ensemble and trains on every new-level label so far, so the copies'
disagreement guides which structures get the expensive labels next.
:doc:`../examples/reactive_sampling` runs this from DFT to UCCSD(T).

What A HIPPYNN Round Writes
---------------------------

Each ``models/model-NNNN/model-NN`` holds HIPPYNN's usual output: ``experiment_structure.pt``,
``best_checkpoint.pt``, ``best_model.pt``, ``training_log.txt``, and its metrics and plots. ALF adds
``fine_tune_args.json``, recording the copy's source, seed, shards, and settings, and
``fine_tune.log``, the copy's own output before HIPPYNN's log starts.

Example
-------

:doc:`../examples/fine_tuning` fine-tunes a pretrained HIPPYNN ensemble, starting from model slot 0.

See :doc:`fine_tuning` for what fine-tuning means in ALF, the common setup, and the lineage record.
