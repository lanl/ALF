ML Interfaces
=============

ML interfaces connect ALF's active-learning loop to machine-learned interatomic
potential (MLIP) packages. They train or fine-tune models on ALF's HDF5 labels, and
load the trained models for sampling, as ASE calculators or as batched evaluators
for the TorchSim and ALCHEMI engines.

Supported MLIP Packages
-----------------------

HIPPYNN models can be trained from scratch or fine-tuned. MACE and UMA models are
fine-tuned from pretrained checkpoints.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Package
     - Associated training task
   * - HIPPYNN
     - ``alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task``
   * - HIPPYNN, several electronic states
     - ``alframework.ml_interfaces.hippynn.train_excited_state_HIPPYNN_ensemble_task``.
       See :doc:`excited_states`.
   * - HIPPYNN, across several nodes
     - ``train_HIPPYNN_ensemble_multinode_task`` and
       ``train_excited_state_HIPPYNN_ensemble_multinode_task``, in the same module. See
       :ref:`ml-multinode-training`.
   * - NeuroChem/ANI
     - ``alframework.ml_interfaces.neurochem_interface.train_ANI_model_task``
   * - Fine-tuning a pretrained HIPPYNN, MACE, or UMA model
     - ``alframework.ml_interfaces.fine_tuning.fine_tune_ensemble_task``, or
       ``fine_tune_ensemble_multinode_task`` across nodes. See :doc:`fine_tuning`.

The sampler loads the trained models with one of these loaders:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Model
     - ``ase_calculator``
     - ``batched_calculator``
   * - HIPPYNN
     - ``alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble``
     - ``alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble``
   * - HIPPYNN, several electronic states
     - —
     - ``alframework.ml_interfaces.hippynn.load_hippynn_excited_state_ensemble``; see
       :doc:`excited_states`.
   * - MACE fine-tuned by ALF
     - —
     - ``alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble``
   * - UMA fine-tuned by ALF
     - —
     - ``alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble``
   * - NeuroChem/ANI
     - ``alframework.ml_interfaces.neurochem_interface.NeuroChemCalculator``
     - —

Loaders that score one model's uncertainty with a neural tangent kernel are listed in
:doc:`uncertainty_sources`.

.. note::

   NeuroChem is a legacy path. ALF's automated tests run it against a stand-in for
   its backend, and ``mlmd_trajectories_task`` doesn't support it.

Training tasks run on ``alf_ML_executor``. The number of GPUs available to the
task is passed from the master configuration through ``gpus_per_node``. The
actual cluster resources are controlled by the Parsl configuration; see
:doc:`parsl`.

.. _ml-interface-extension-points:

How ALF Uses ML Interfaces
--------------------------

ALF uses ML code through three configuration hooks.

Training task
   The ``ML_task`` field in ``master_config.json`` is an import string for a
   Python function that trains or updates a model ensemble. ALF submits this
   task through Parsl on the ``alf_ML_executor`` executor. The multi-node tasks
   instead run one app per ensemble member on it; see :ref:`ml-multinode-training`.

Sampler calculator
   The ``ase_calculator`` field in sampler configuration files is an import
   string for a function or class that loads trained models for ML-driven
   sampling. For the default MLMD sampler, the loader usually returns a list of
   ASE calculators that ALF wraps with
   ``alframework.samplers.ASE_ensemble_constructor.MLMD_calculator``.

Batched evaluator
   The ``batched_calculator`` field in sampler configuration files is an import
   string for a loader that evaluates every member on a whole batch of structures
   at once, for the ``torchsim`` and ``alchemi`` engines. See :ref:`extending-models`
   for what it returns.

These hooks are separate. A new ML architecture can use ALF's standard training
loop, its samplers, or both, as long as it follows the expected function signatures
and calculator or evaluator behavior.

.. _ml-interface-common-configuration:

Common Configuration Fields
---------------------------

Master configuration
   These fields connect ALF's active-learning loop to the ML task.

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Field
        - Meaning
      * - ``ML_task``
        - Import string for the model-training task.
      * - ``ML_config_path``
        - JSON file containing backend-specific training options.
      * - ``model_path``
        - Output pattern for model directories, commonly
          ``models/model-{:04d}``.
      * - ``h5_path``
        - Output pattern for ALF HDF5 training data, commonly
          ``h5store/data-{:04d}.h5``.
      * - ``gpus_per_node``
        - Number of GPUs on each ML or sampler node. The two share this value, and a
          GPU mask on the worker takes precedence over it.
      * - ``retraining``
        - ALF writes a new HDF5 batch and starts another ML training cycle once
          ``after`` new converged labels are held, for example ``{"after": 500}``.
          Failed and unconverged QM results do not count. See :ref:`batching-retraining`.

Data and property expectations
   The ML task reads ALF's HDF5 data. Dataset names in the ML configuration
   must match the names written by ``properties_list`` and ALF's HDF5 storage.
   Common keys are ``energy``, ``forces``, ``species``, and ``coordinates``.
   Periodic, electrostatic, or multipole training may also require keys such as
   ``cell``, ``charges``, ``dipole``, or ``quadrupole`` depending on the ML
   backend. See :doc:`units` for how QM results are converted before they reach
   the HDF5 training data.

Electrostatics
   With ``electrostatics_flag``, a HIPPYNN model predicts atomic charges and
   adds their screened Coulomb energy, summed over pairs within
   ``aca_params.r_coulomb_cut``. For periodic data (``cell_key`` set), the pairs
   include periodic images, as they do when HIPPYNN's ASE and LAMMPS interfaces
   run the model. The sum is in real space only, with no reciprocal-space
   (Ewald) part, so use ``screening_type: "Wolf"`` for periodic cells and keep
   ``r_coulomb_cut`` well below the shortest periodic repeat.

   ``screening_type: null`` adds the full Coulomb energy of each pair up to
   ``r_coulomb_cut`` and nothing beyond, so the energy jumps when a pair crosses that
   distance, and MD doesn't conserve energy there. Use it only for molecules and clusters
   that stay smaller than ``r_coulomb_cut``. With ``"Wolf"``, the energy goes to zero at
   the cutoff.

   ``charges_key``, ``dipole_key`` and ``quadrupole_key`` name the HDF5 datasets the charges are fitted to, in e,
   e·Å and e·Å². HIPPYNN computes both moments about the coordinate origin, so labels need the same origin. Store
   the quadrupole as ``(frames, 3, 3)`` or as those nine components in a row. The model fits its traceless part,
   the sum of ``q (r r - r²/3)`` over the atoms, so a tensor stored with its trace, the sum of ``q r r``, gives the
   same training. A tensor in the Buckingham convention is 3/2 as large; give it a multiplier of 2/3 in
   ``properties_list``, along with any change of units.

Waiting for shards
   Before training, the HIPPYNN tasks wait until every shard ALF has stored
   appears in ``h5_dir`` on the ML node. Those are the ``h5_path`` names
   numbered below ``current_h5_id``. On shared filesystems, another node can
   briefly see an out-of-date directory listing, and training would otherwise
   leave out the newest shard without an error. After 120 s, training stops with
   an error naming the missing shard. Other files in ``h5_dir``, such as seed
   shards, are still used. Deleting a stored shard therefore stops
   training rather than leaving it out.

Training inventory
   Once the shards are visible, the round fixes its list of ``.h5`` and ``.hdf5``
   files in ``h5_dir``, in name order. Every member, every retry and the
   ``training_shards`` entry of the ensemble's ``label_sources.json`` use that list,
   so a shard that appears during the round is left for the next one. Fine-tuning
   does the same.

HIPPYNN Interface
-----------------

Use the HIPPYNN interface when the workflow should train HIPPYNN model
ensembles during the ALF loop. A typical master configuration uses:

.. code-block:: json

   {
     "ML_task": "alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task",
     "ML_config_path": "hippynn_config.json"
   }

``train_HIPPYNN_ensemble_task`` trains each ground-state member in its own new process,
one member at a time on each visible GPU (one at a time in all on CPU). A member whose
process raises an error or dies is reported failed, and ALF doesn't promote an ensemble
with a failed member. So is a member whose trained parameters aren't all finite: HIPPYNN
keeps a first epoch whose loss is NaN as the best one and still reports training complete. A ``device_string`` listing GPUs numbers them within the devices the
scheduler made visible to the worker; ALF doesn't change those masks. The task's
``h5_test_dir`` reaches every member, and an ``h5_test_dir`` in ``ML_config`` that differs
from it is an error, as is an ``h5_test_dir`` that doesn't exist when ALF starts. The test set must hold
data training never reads: ALF refuses, at startup and
again before training, an ``h5_test_dir`` that is, contains or lies inside ``h5_dir``, or that holds
a link to a training shard or a training frame, one with a training frame's ``_id`` and coordinates,
as a copied shard does. Comparing frames reads every shard's ``_id`` column, so its cost grows with
the number of frames. A structure built from a test shard and labeled again gets a new ``_id``,
so don't list test shards among a builder's ``sources``. ``remove_existing=True`` isn't supported for ensemble training: give
each training a new model directory.

The sampler usually loads the trained ensemble with:

.. code-block:: json

   {
     "ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble",
     "MLMD_calculator_options": {"well_params": null}
   }

Important HIPPYNN configuration fields include:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``n_models``
     - Number of HIPPYNN models in the ensemble.
   * - ``hipnn_order``
     - The network: ``"scalar"`` (HIP-NN, the default), ``"vector"`` (HIP-NN-TS), ``"quadradic"``
       (HIP-NN-TS with second-order tensors), or ``"hiphop"`` (HIP-HOP-NN, which also takes ``l_max``,
       ``n_max`` and ``group_norm`` in ``network_params``; HIPPYNN marks it beta).
   * - ``energy_key``, ``force_key``, ``coordinates_key``, ``species_key``
     - HDF5 dataset names used for training.
   * - ``network_params``
     - HIPPYNN architecture settings, including ``possible_species``, feature
       counts, distance cutoffs, layer counts, sensitivity type, and residual
       options.
   * - ``cell_key``
     - HDF5 cell key for periodic training. Use ``null`` for nonperiodic data. With ``null``, training stops if a
       frame is periodic, since the model would fit its labels to an isolated cluster of the same atoms. ALF's shards
       mark a periodic frame by its ``cell``; a ``pbc`` dataset, where a shard has one, decides instead.
   * - ``stress_key``
     - Optional. The HDF5 dataset holding the stress (see :ref:`qm-stress-labels`), which turns on stress
       training; the default, ``null``, trains on energies and forces only. It needs ``cell_key``, every
       training frame must be a fully periodic cell with a stress, and ALF checks at startup that
       ``properties_list`` stores the stress under this name. The model predicts the stress as the strain
       derivative of its energy divided by the cell volume. Forces are the negative energy gradient
       with respect to atomic positions. Every cell must be
       right-handed (positive determinant) and periodic in all three directions, which ALF checks when it
       reads the shards, naming the shard, group and frame of a stress whose ``pbc`` says otherwise. A member
       trained on stress loads in every ALF loader, and HIPPYNN's ASE calculator reports its stress. The excited-state
       trainer takes only nonperiodic data, and refuses ``stress_key``.
   * - ``stress_mae_loss_weight``, ``stress_rmse_loss_weight``
     - Weights of the stress's mean absolute and root-mean-square errors in the loss, which are in eV/Å³.
       The default for both, ``100``, matches the per-atom energy weights, so a stress error of 1 GPa
       (about 0.0062 eV/Å³) costs as much as a per-atom energy error of 6.2 meV. Used only with
       ``stress_key``.
   * - ``first_is_interacting``
     - The energy head always has a per-species reference energy, in eV, fitted by linear regression on
       the training split and then frozen, so the network learns only what the references leave and
       every loader predicts total energies. HIPPYNN shrinks the interacting layers' readouts at
       initialization; ``true`` keeps them at their initial scale. The default is ``false``. A member
       that an older ALF trained with ``true`` predicts energies without its references; loading one
       warns, and retraining fixes it.
   * - ``*_loss_weight``
     - Relative weights for energy, force, regularization, and optional
       physics terms.
   * - ``valid_size``, ``test_size``
     - Fractions of all the frames left after cleaning, held out for validation and testing;
       training gets the rest, so ``0.1`` and ``0.1`` train on 80%. Each count is rounded to the
       nearest frame, halves up, with at least one. With ``h5_test_dir``, ``test_size`` is unused.
       If an element is only in held-out frames, one of them moves to training, since a model has no
       atomic energy for an element it wasn't trained on.
   * - ``learning_rate``
     - Initial optimizer learning rate.
   * - ``scheduler_options``
     - Learning-rate scheduler settings such as maximum batch size, patience,
       and decay factor.
   * - ``controller_options``
     - Training loop settings such as batch size, evaluation batch size,
       maximum epochs, and termination patience. ``fraction_train_eval``, by default
       0.1, is the share of the training split scored each epoch. Training on one GPU
       or the CPU stops with an error when that share is no frames, as it is for fewer
       than 10 training frames at the default; label more frames, or raise it.
   * - ``device_string``
     - Where members train. ``from_multiprocessing``, as in the examples, spreads them
       over the visible GPUs. A comma-separated list of GPU numbers uses those GPUs,
       counted within any mask the scheduler set, which ALF doesn't change. ``cpu``
       trains on the CPU. Multi-node training accepts only ``from_multiprocessing``,
       ``cuda``, or ``cpu``; see :ref:`ml-multinode-training`.
   * - ``gpus_per_member``
     - Optional, for the multi-node training tasks. How many GPUs each ensemble member
       trains on. The default is ``1``. See :ref:`ml-multigpu-members`.
   * - ``member_nodes``, ``member_launcher``
     - Optional. Train each member on ``member_nodes`` nodes, sharing ``gpus_per_member``
       evenly. ``member_launcher`` is the command, as a list of words, that starts one
       process on each of them. See :ref:`ml-multigpu-members`.
   * - ``remove_high_energy_*``, ``remove_high_forces_*``
     - Optional filters that leave structures with outlying energies (eV) or forces (eV/Å) out of the
       split, in either direction. ``_cut`` is the largest distance from the reference, and ``_std``
       the largest number of standard deviations; the cut comes first. A force component is compared
       with the mean of them all. An energy is compared with what the structure's elements give, from
       a fit of one energy per element, so structures of different sizes and compositions share one
       limit. For a single composition that is the mean energy.
   * - ``build_lammps_pickle``
     - Optional. ``true`` saves each member as ``lammps_model.pt`` in its directory, for your own LAMMPS inputs:
       ``pair_style mliap unified lammps_model.pt 0`` with ``units metal`` and
       ``pair_coeff * *`` followed by the element of each atom type. LAMMPS's Python ML-IAP package must be installed
       where the members train. In a periodic cell or on several MPI ranks, a model with more than one interaction
       layer needs ``1`` instead of ``0``, a ``comm_modify cutoff`` of the number of layers times ``dist_hard_max``
       plus the neighbor skin, and a HIPPYNN that includes
       `pull request 216 <https://github.com/lanl/hippynn/pull/216>`__: with earlier ones, such as the revision the
       ``full`` extra installs, some LAMMPS versions leave part of its forces out. ALF's own LAMMPS sampler doesn't
       need the file and applies those forces itself; see :doc:`samplers_lammps`.
   * - ``record_ntk_training_split``
     - Optional. ``true`` records each member's training rows, so that an NTK basis
       can be prepared after training; see :ref:`prepared-ground-state-hippynn-force-ntk`.

``HIPNN_ASE_load_ensemble(model_dir, device="cuda:0")`` loads each
``model-*`` subdirectory under the current model directory and returns a list
of ASE calculators. The generic MLMD sampler wraps that list with
``MLMD_calculator`` to compute mean predictions and ensemble uncertainties.

For the ``torchsim`` and ``alchemi`` dynamics engines, set ``batched_calculator`` in
the sampler config instead:

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"
   }

``load_hippynn_batched_ensemble(model_directory, device="cuda:0", energy_key=None,
force_key="forces")`` evaluates each ensemble member on a whole batch of structures
at once. It needs two or more ``model-*`` members for a run that chooses frames by their spread, and one is
enough for a run that uses only the model's own uncertainty (see :ref:`acquisition-own-uncertainty`). A
checkpoint trained with a cell requires fully periodic systems.

For the standard force calculation, ALF takes the negative energy gradient with respect to the input
positions. Sampling saves memory by skipping the graph needed to differentiate the forces themselves.
ALF preserves custom force outputs and gradient modules with forward hooks or forward pre-hooks.

The sampler accepts the following ``batched_calculator_options``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Meaning
   * - ``energy_key``, ``force_key``
     - The energy key defaults to each member's training key. The force key defaults to ``"forces"``.
       If that output is absent, ALF differentiates the energy with respect to positions.
   * - ``hippynn_kernel``
     - HIPPYNN's custom kernels, for the whole process. The default, ``"auto"``, is HIPPYNN's own
       choice of the fastest one installed. On AMD GPUs that is Triton, which also needs far less
       memory for large batches than ``"pytorch"``. Set ``"sparse"`` to use PyTorch with sparse
       message passing for ``envsum``, ``sensesum`` and ``featsum``.
   * - ``pair_skin``
     - Fully periodic systems only. All members share one neighbor list, which is kept until an atom
       has moved more than half of this distance (Angstrom, default ``1.0``) or the batch's atoms or
       cells change. ``0`` rebuilds it at every evaluation. A larger skin rebuilds less often but
       finds more pairs each time. ALF selects pairs once per evaluation for each distinct cutoff.
       Each worker should use its own evaluator so concurrent calls cannot replace each other's neighbor lists.
   * - ``neighbor_backend``
     - Fully periodic systems only. How that list is built, by one of ALF's batched neighbor searches; every
       one finds the same pairs. On the GPU, the sampler's distance screen reuses the list when it covers
       the batch. Otherwise it requests a fresh batched search with ``"auto"``. ASE checks any system whose
       minimum distance remains unknown. On the CPU, the screen uses ASE for each system by default.

       - ``"auto"`` (default): ``"alchemiops"`` when installed, else ``"torch_linked_cell"``; without TorchSim, ASE.
       - ``"torch_linked_cell"`` or ``"torch_n2"`` (all pairs within each system): TorchSim's, on the GPU,
         on NVIDIA and AMD alike.
       - ``"alchemiops"``: ALCHEMI's cell list, on NVIDIA GPUs.
       - ``"ase"`` or ``"vesin"``: one system at a time on the CPU. Vesin is usually faster; install it
         with the ``vesin`` extra (:doc:`../getting_started/installation`).

       For a batch of systems on the GPU, a search on the device is much faster than ASE, which checks one
       system at a time on the CPU. ``"auto"`` never uses Vesin, whose thread pool can hang a forked process at
       exit on systems that add exit hooks to every process.
   * - ``compile_networks``
     - ``true`` compiles each member's HIP-NN network with ``torch.compile`` (default ``false``).
       The first evaluation on a worker pays the compilation cost. The worker reuses the loaded ensemble
       while the model, device and loader options stay the same. Large batches and long trajectories
       are most likely to benefit. Floating-point rounding can change energies and forces slightly.
       Leave it off for unsupported networks or PyTorch installations.
   * - ``warn_low_distances``
     - ``null`` (default) follows HIPPYNN's ``WARN_LOW_DISTANCES`` setting, including during compilation.
       ``true`` enables and ``false`` disables warnings from this evaluator's standard Gaussian and inverse
       sensitivity layers. The warning checks whether a distance falls below the learned sensitivity
       range. Checking it can make the CPU wait for the GPU in each layer. The sampler independently
       checks ``distcut`` at the configured ``Ncheck`` interval. That cutoff can miss distances that would
       trigger a sensitivity warning.

Both options belong to the batched ground-state HIPPYNN loader. For example, to compile the networks
and retain HIPPYNN's warning preference, use

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "batched_calculator_options": {"compile_networks": true, "warn_low_distances": null}
   }

HIPPYNN keeps its kernel functions in the process. ALF temporarily wraps selected functions during
compiled evaluation and restores them on exit, including on errors. ALF serializes these calls with
other packed HIPPYNN evaluations and NTK kernel changes in the same process. Use separate worker
processes for parallel evaluations or for independent HIPPYNN calls outside ALF.

See :ref:`samplers-multi-trajectory`.

Ensemble Size
-------------

To spread an ensemble over several nodes, or to train a member on several GPUs, see
:ref:`ml-multinode-training`.

More members cost more than training time:

- More nodes make training faster, but not sampling. Every sampler task loads and evaluates every
  member, so MLMD with 40 members takes about 5 times as long per step as with 8.
- Every member reads all of the training data, so the load on shared storage grows with both the
  ensemble and the dataset.
- All members stay on the GPU during sampling, so check GPU memory before using a large ensemble.
- Uncertainty cutoffs may need adjusting. ALF uses the population standard deviation, which reads low
  for a small ensemble. For the same underlying spread, ``Es`` and ``Fs`` are on average about 23%
  higher with 40 members than with 4, and about 9% higher than with 8. Root-mean-square values such as
  ``Fsrms`` are about 14% and 6% higher. Cutoffs chosen for a smaller ensemble trigger earlier with a
  larger one.

Adding New ML Architectures
---------------------------

:ref:`extending-models` describes what a trainer and a model loader provide, with a
template for each.

ML Interface API Links
----------------------

You can link from this guide directly to API pages:

* :doc:`ML interfaces package API <../api_documentation/alframework.ml_interfaces>`
* :doc:`HIPPYNN interface module <../api_documentation/alframework.ml_interfaces.hippynn.interface>`
* :doc:`NeuroChem interface module <../api_documentation/alframework.ml_interfaces.neurochem_interface>`
* :doc:`Fine-tuning module <../api_documentation/alframework.ml_interfaces.fine_tuning>`, with its
  :doc:`HIPPYNN <../api_documentation/alframework.ml_interfaces.fine_tuning.hippynn>`,
  :doc:`MACE <../api_documentation/alframework.ml_interfaces.fine_tuning.mace>`, and
  :doc:`UMA <../api_documentation/alframework.ml_interfaces.fine_tuning.uma>` adapters
* :doc:`TorchSim ensemble module <../api_documentation/alframework.ml_interfaces.torchsim_ensemble>`
* :doc:`Ensemble inference module <../api_documentation/alframework.ml_interfaces.ensemble_inference>`
* :doc:`Uncertainty sources guide <uncertainty_sources>`
* :doc:`MLMD sampler guide <samplers>`
* :doc:`Parsl execution guide <parsl>`

Related Examples
----------------

- HIPPYNN trained from scratch: :doc:`../examples/simple_water`, :doc:`../examples/periodic_water`,
  :doc:`../examples/molten_salt`, and :doc:`../examples/reactive_sampling`.
- HIPPYNN for several electronic states: :doc:`../examples/acac_excited_pyseqm` and
  :doc:`../examples/cpp_excited_gpu4pyscf`.
- Fine-tuning: :doc:`../examples/fine_tuning` (HIPPYNN), :doc:`../examples/mace_fine_tuning`, and
  :doc:`../examples/uma_fine_tuning`.
- NeuroChem/ANI: :doc:`../examples/uo2`.
