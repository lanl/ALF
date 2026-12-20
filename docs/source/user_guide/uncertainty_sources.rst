Uncertainty Sources
===================

By default, acquisition reads the ensemble's spread: how much the members' energies
and forces disagree. A run can also label frames by other measures of uncertainty,
and each enters acquisition as a named term with its own cutoff (see
:ref:`acquisition-named-terms`). This page describes those sources: uncertainty a
model reports itself, local-environment novelty, and the neural tangent kernel
(NTK) of one model.

.. _acquisition-own-uncertainty:

A Model's Own Uncertainty
-------------------------

An ensemble's spread is one measure of uncertainty. A model can also report
uncertainty of its own, as one number per structure: from MC dropout, an evidential
or mean-variance head, last-layer, Laplace or Gaussian-process variance, a neural
tangent kernel, a distance in its latent space to the training data, or a committee
of different architectures.

**What the model reports.** A batched evaluator (``batched_calculator``) adds
``"uncertainty"`` to what ``predict`` returns: one dict of named numbers per structure.
From ``evaluate``, which the packed engines call, it sets ``last_uncertainty`` to the
same list. An ASE calculator (``ase_calculator``) puts the dict in
``results["alf_uncertainty"]``; an ensemble of calculators averages what its members
report. Each value is one number per structure, so reduce per-atom values first, for
example to their maximum. See :mod:`alframework.ml_interfaces.ensemble_inference`.

**Atom scores.** For diagnostics, the calculator can also report
``results["alf_atomic_uncertainty"]``, a mapping from score name to a finite,
nonnegative array with one value per atom in input order. A batched evaluator
uses ``"atomic_uncertainty"`` from ``predict`` or ``last_atomic_uncertainty``
after ``evaluate``, as a list of mappings in structure order. Supply arrays
on the host and use an empty mapping for any structure with no atom scores.
ASE ensembles average each named array over the members that report it.

Packed providers with expensive scoring can instead define
``observe_uncertainty(numbers, positions, cell, pbc)``. ALF calls it with the
current device tensors of one structure at an acquisition check. Return a
mapping with optional ``uncertainty`` and ``atomic_uncertainty`` mappings for
that structure. Use distinct names for any scores also returned from
``evaluate``.

To score the active structures together, a packed evaluator can instead implement
``observe_uncertainty_batch(numbers, positions, cells, pbc, counts, energies, forces)``.
The inputs use the same packed geometry as ``evaluate``, with unbiased energies
and forces on the engine device. Return one observation mapping per structure in
the same order. This hook takes precedence if both observation hooks are present.

A provider can expose multiple scores, for example:

.. code-block:: python

   self.results["alf_atomic_uncertainty"] = {
       "force_spread": force_spread_by_atom,
       "embedding_distance": embedding_distance_by_atom,
   }
   self.results["alf_uncertainty"] = {
       "force_spread_max": float(max(force_spread_by_atom)),
       "embedding_distance_max": float(max(embedding_distance_by_atom)),
   }

Configure each scalar reduction you want to use as an acquisition term.
For ground-state MLMD, selected frames carry the score arrays under
``atomic_uncertainty`` in their sampling metadata. With cohort selection, each
retained candidate carries its own arrays and the selected frame inherits them.
Enable the sampling metadata writer to keep these records on disk.

Try the :download:`two-source CPU replay <../../../examples/atom_resolved_uncertainty/replay.py>`
from the repository root. The two score sources trigger independently on
synthetic structures.

.. code-block:: sh

   python -m pip install -e .
   python examples/atom_resolved_uncertainty/replay.py

To use these values, name them as acquisition terms; see :ref:`acquisition-named-terms`.

Local Environment Novelty
-------------------------

Local novelty compares each atom's element-resolved radial descriptor with
reference environments of the same element. It reports the nearest distance
as ``local_novelty`` for each atom and ``local_novelty_max`` for the frame.
It needs geometry and an ASE-readable reference file containing structures from
the potential's training data. Include every element the model will sample.
The score is dimensionless and describes radial novelty. Choose a cutoff using
held-out QM force errors for the potential in use.

For TorchSim or ALCHEMI, wrap any single-member packed potential with the
loader below. It uses TorchSim's device neighbor search and scores only at
acquisition checks. The example uses a HIPPYNN loader for the underlying
potential. Preserve any options for that loader under ``base_options``.

.. code-block:: json

   {
     "batched_calculator": "alframework.samplers.local_novelty.load_local_novelty_batched",
     "batched_calculator_options": {
       "base_loader": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
       "reference_path": "/path/to/training-reference.xyz",
       "cutoff": 5.0,
       "radial_bins": 12
     },
     "acquisition": {
       "terms": {"novel": {"uncertainty": "local_novelty_max", "cutoff": 0.2}},
       "eligibility": ["novel"],
       "strategy": "largest"
     }
   }

``batched_calculator_options.cutoff`` is the descriptor radius in Å, and the
acquisition cutoff of 0.2 is illustrative. Packed periodic cells must have three
linearly independent cell vectors. Reference comparisons run in blocks to bound
temporary GPU memory. Start with a representative reference subset, since scoring
time and reference storage grow with the number of reference environments.

For ASE, a custom ``ase_calculator`` loader can return a list with one
``LocalNoveltyCalculator(base_calculator, novelty)``. Build ``novelty`` with
``LocalEnvironmentNovelty(reference_structures, device=device)`` from
``alframework.samplers.local_novelty``. The ASE wrapper uses the same radial
descriptor and nearest-reference scoring with ASE's neighbor search.

Neural Tangent Kernel
---------------------

These loaders give a ready NTK for a model trained or fine-tuned by ALF. Use one as
the sampler's ``batched_calculator``:

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Model
     - ``batched_calculator``
     - Setup
   * - HIPPYNN, ground state
     - ``alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk``
     - Prepare a basis after training; see :ref:`prepared-ground-state-hippynn-force-ntk`.
   * - HIPPYNN, excited states
     - ``alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk``
     - Fits on first load; see :doc:`excited_states`.
   * - MACE fine-tuned by ALF
     - ``alframework.ml_interfaces.ntk.mace.load_mace_ntk``
     - ``fine_tune.ntk``; see :doc:`fine_tuning_mace`.
   * - UMA fine-tuned by ALF
     - ``alframework.ml_interfaces.ntk.uma.load_uma_ntk``
     - ``fine_tune.ntk``; see :doc:`fine_tuning_uma`.
   * - Any other model
     - A loader of your own
     - Fit an estimator with an adapter, as described below.

The optional ``alframework.ml_interfaces.ntk`` package estimates the uncertainty of one frozen
potential. It linearizes the model in its weights and fits a posterior on the training geometries; see
:ref:`ntk-how-it-works`. The score of any quantity that is linear in the energies is its posterior standard deviation. Those
quantities are energies, forces, Hessian-vector products, and energy gaps. Adapters connect models:

- ``alframework.ml_interfaces.hippynn.ntk`` takes HIPPYNN graphs, molecular or periodic (with a
  ``CellNode`` input), with one ``[batch, 1]`` energy output per state.
- ``alframework.ml_interfaces.ntk.mace`` takes MACE models, molecular or periodic. It needs
  ``mace-torch``.
- ``alframework.ml_interfaces.ntk.uma`` takes UMA models fine-tuned by ALF, molecular or periodic. It
  needs ``fairchem-core``.

The posterior covers the model's trainable parameters. For a model fine-tuned with frozen layers or LoRA,
the frozen parameters stay out, and the training geometries are the fine-tuning data. The MACE adapter
also takes ``parameters="all"``, or a function of each parameter's name.

In your ``ase_calculator`` loader, load the model and the geometries that supplied its training labels,
fit one estimator, and return a list containing its calculator:

.. code-block:: python

   from alframework.ml_interfaces.hippynn.ntk import (
       EnergyForceNTK, NTKASECalculator, NTKPackedEvaluator,
   )

   estimator = EnergyForceNTK(energy_graph, training_atoms,
                              energy_scale=0.1, force_scale=1.0, seed=7,
                              device=device)
   calculators = [NTKASECalculator(estimator, hessian_probes=4)]

For a MACE copy fine-tuned by ALF, ``fine_tune.ntk`` fits the basis for you; see
:doc:`fine_tuning_mace`. For another MACE model, use
``NTKEstimator(MACENTKAdapter.from_checkpoint(path, device=device), training_atoms, ...)``
from ``alframework.ml_interfaces.ntk``. Each training geometry adds the rows its loss supervised, each
divided by its scale. The scales are an energy scale in eV and an optional force scale in eV/Å. An
optional ``hessian_scale`` in eV/Å² applies to geometries trained on Hessians:
``atoms.info["hessian_probes"]`` (``[k, N, 3]``) holds the fixed probes of `Projected Hessian Learning
<https://arxiv.org/abs/2603.04523>`__, and ``atoms.info["hessian"]`` marks a stored full Hessian. Use the
model's validation RMSE of each quantity as its scale.

Fit a new estimator after retraining the model. Pass the ``device`` argument supplied by ALF to the loader.
The estimator defaults to float64 on CPU and float32 on GPU. Use ``dtype=torch.float64`` to request
double precision on CUDA or ROCm; MPS uses float32. HIPPYNN scoring switches to plain-PyTorch
message-passing kernels and then restores the active ones, so MD forces can keep using Triton.
Recalibrate cutoffs for the deployed model and precision.

For HIPPYNN, supply real atoms only. ALF checks atomic numbers against the
graph's one-hot encoders before inserting any padding. Custom encoders must
check their own element sets. Use nonperiodic structures with a molecular
graph and fully periodic cells with a periodic graph. The prepared ground-state
loader checks both the elements and the boundary conditions once per packed
evaluation.

For TorchSim or ALCHEMI, return ``NTKPackedEvaluator(estimator)`` from a ``batched_calculator``
loader. It computes ordinary batched energies and forces at each step, and NTK scores only at
acquisition checks. The graph and sketch use the estimator's precision; the engines keep their
integration precision. Use TorchSim for ROCm, TorchSim or ALCHEMI for NVIDIA CUDA, and ASE for Apple MPS.

The following options select the scores for ``NTKASECalculator`` and the
generic ``NTKPackedEvaluator``. The :ref:`prepared-ground-state-hippynn-force-ntk`
loader has its own ``force_score`` setting.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Option
     - Reports
     - Meaning and cost
   * - always
     - ``ntk_energy``
     - Energy standard deviation in eV. Periodic cells also report ``ntk_energy_per_atom``
       except in the generic packed evaluator's adaptive energy report.
   * - ``forces=True``
     - ``ntk_force_max``, ``ntk_force_rms``, ``ntk_force`` (per atom)
     - Exact scores from every force component's row: 3N rows.
   * - ``force_probes=k`` with k > 0
     - ``ntk_force_rms``
     - The RMS force-component uncertainty from k random projections wᵀF, using E‖δF‖² = E[(wᵀδF)²]: k rows.
   * - ``hessian_probes=k``
     - ``ntk_hessian``
     - The RMS Hessian-element uncertainty in eV/Å² from k projections uᵀHv with independent Gaussian u
       and v, using E[(uᵀδHv)²] = ‖δH‖_F²: k rows. The full Hessian is never formed.
   * - ``hvp_probes=k``
     - ``ntk_hvp`` (per atom)
     - The per-atom Hessian uncertainty from k Hessian-vector products: 3N rows per probe.

Use ``forces=True`` for exact RMS, the maximum, and per-atom force scores
in eV/Å. A positive ``force_probes`` count alone selects projected RMS.
Explicit ``forces=True`` takes precedence over probes. With ``forces=False``
and no probes, ALF skips force uncertainty. Physical forces are available
in all cases.

With both options omitted, ``score``, ``predict`` and ``NTKASECalculator``
use exact force rows. The generic packed evaluator follows this default
except for a single-state basis fitted only on energies. In that case,
``NTKPackedEvaluator(estimator)`` reports energy uncertainty and the energy
row for :ref:`adaptive-ntk-selection`. To request projected RMS from the
same basis, use ``NTKPackedEvaluator(estimator, force_probes=8)``. The
energy row and the force scores share one derivative pass. Only the energy
row contributes to the adaptive update.

To take force scores from a separate force-fitted estimator, pass it as
``force_diagnostics``. It must use the same model, device and precision.
It supplies exact scores by default and honors the same force options.
The energy uncertainty and adaptive row always come from the energy basis.

A model with several states adds the state name to each score (``ntk_energy_E1``, ``ntk_hessian_E1``).
It reports adjacent gaps by default. To score specific pairs, give ``gap_pairs`` to ``predict`` or in
``batched_calculator_options.scores``. For example, ``{"gap_pairs": [[1, 2], [1, 3]], "forces": false}``
reports ``ntk_dE12`` and ``ntk_dE13`` for a four-state model. The ``ntk_near_crossing_E1`` flag still uses
adjacent gaps. It is 1.0 when a predicted gap
next to that state is below ``crossing_gap_eV``, an option of the calculator and evaluator (default
0.1 eV). Adiabatic energies are not smooth where states cross. Their Hessians and Hessian scores grow
like 1/gap there, so don't use per-state Hessian scores inside that window. The gap scores stay
meaningful through a crossing.

``predict(atoms, **options)`` returns the same scores as tensors, and
``predict_energy_forces(atoms)`` returns the force-component scores. For example, configure a force
trigger with ``"terms": {"force_ntk": {"uncertainty": "ntk_force_max", "cutoff": 0.2}}``,
``"eligibility": ["force_ntk"]`` and ``"strategy": "largest"`` inside ``acquisition``. The cutoff is
illustrative. Choose thresholds using independent reference energies, forces, or Hessians, and check them
on held-out structures.

Rows come from forward-mode differentiation (``torch.func``), which costs about one evaluation per sketch
dimension whatever the atom count, or from batched reverse mode, which costs about one backward pass per
row. HIPPYNN uses forward mode when it has many rows to compute. MACE uses reverse mode, because MACE's
forward pass can't run inside ``torch.func``.

The :download:`NTK replay example <../../../examples/atom_resolved_uncertainty/ntk_replay.py>`
generates an analytic bond dataset in memory, trains HIP-NN from scratch, and
compares standalone scores with ALF replay on six held-out structures. It
also runs two short trajectories and checks the saved atom scores at the
selected geometries. Run these checks from the repository root after
installing PyTorch and HIPPYNN.

.. code-block:: sh

   python examples/atom_resolved_uncertainty/ntk_replay.py
   PYTORCH_ENABLE_MPS_FALLBACK=0 python examples/atom_resolved_uncertainty/ntk_replay.py --device mps

For a native GPU run on Linux, use a PyTorch build for the target
hardware and install ALF's ``torchsim`` extra, plus ``alchemi`` for NVIDIA
ALCHEMI checks. PyTorch uses the device spelling ``cuda`` for both CUDA and
ROCm. Run the first two commands on NVIDIA and AMD, and the third on NVIDIA.

.. code-block:: sh

   ALF_TEST_NTK_DEVICE=cuda:0 python -m pytest tests/test_ntk.py -k hippynn
   python examples/atom_resolved_uncertainty/ntk_replay.py --device cuda:0 --engine torchsim
   python examples/atom_resolved_uncertainty/ntk_replay.py --device cuda:0 --engine alchemi

.. _ntk-how-it-works:

How The NTK Works
~~~~~~~~~~~~~~~~~

**Rows.** Near its trained weights θ, the model is close to linear in a small
weight change δ: E(x, θ + δ) ≈ E(x, θ) + jᵀδ, where j = ∂E/∂θ is the energy row
of structure x. Every quantity that is linear in the energy has a row of its own,
its derivative with respect to the weights: each force component, a Hessian
projection uᵀHw, a Hessian-vector product, and an energy gap. The inner product
of two structures' energy rows is the `neural tangent kernel
<https://arxiv.org/abs/1806.07572>`__ (Jacot, Gabriel and Hongler).

**Posterior.** Each training geometry adds the rows its loss supervised, each
divided by its scale s: its energy row, its 3N force rows when the model trained
on forces, and Hessian rows when it trained on Hessians. Together they form the
information matrix A = Σ r rᵀ / s². The posterior variance of a quantity with row
q is λ qᵀ(A + λI)⁻¹q. The ridge λ is ``ridge_factor`` times the mean diagonal of
A, so it follows the size of the training rows. With a small ridge, the variance
is close to the squared distance of q from the span of the training rows: a
quantity is uncertain when its row points in weight directions that the training
data leave unconstrained.

The scales act as observation noise. A quantity the model fits closely
constrains the weights more, which is why each scale is the validation RMSE of
its quantity. One training frame's 3N force rows usually constrain many more
directions than its single energy row.

**Sketch.** A model has far more weights than there are rows. Each row is
projected onto ``sketch_dim`` random directions in weight space before it enters
A, so A is a ``sketch_dim`` × ``sketch_dim`` matrix whatever the model's size.
The sketch width bounds how many independent directions the posterior can
resolve.

**Probes.** Scoring every force component takes 3N rows, and the full Hessian
has 9N² elements. Random Gaussian projections estimate the total uncertainty
from a few rows. For a force error δF and a Gaussian vector w,
E[(wᵀδF)²] = ‖δF‖². For a Hessian error δH and independent Gaussian vectors u
and v, E[(uᵀδHv)²] = ‖δH‖²_F. This is `Hutchinson's trace estimator
<https://doi.org/10.1080/03610918908812806>`__. ``force_probes`` and
``hessian_probes`` set the number of rows.

**Choosing a batch.** The variance depends on which rows a frame's labels would
add, not on the label values. A selector can therefore add a chosen frame's rows
to A before any label exists and score the remaining frames again. A frame that
repeats what a chosen frame supplies loses score, so the batch covers different
uncertain directions. The ``adaptive_ntk`` selector works this way, as does
`AdaptNTK <https://arxiv.org/abs/2609.00488>`__; see
:ref:`adaptive-ntk-selection`. `Holzmüller et al.
<https://arxiv.org/abs/2203.09410>`__ compare batch selection methods built on
these gradient kernels.

**Compared with an ensemble.** One model gives this estimate, where an ensemble
trains several. The estimate covers only the weights the posterior includes, such
as a fine-tuned model's trainable weights, and describes the model near its
trained weights. It ranks structures by how little the training data constrain
them. It is not a calibrated error, so choose cutoffs using independent reference
data.

.. _prepared-ground-state-hippynn-force-ntk:

Prepared Ground-State HIPPYNN Force NTK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For packed ground-state HIPPYNN, set ``record_ntk_training_split`` to ``true`` in
the ML configuration before training. Each member records its training rows
after filtering and splitting. Prepare the basis once after training. Use the
validation RMSE of total energy in eV and of force components in eV/Å for
the two scales. The numbers below are illustrative.

.. code-block:: sh

   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models/model-0000 \
       --member 0 --device cuda:0 --energy-scale 0.05 --force-scale 0.10

Omit ``--force-scale`` for an energy-only basis (see :ref:`adaptive-ntk-selection`).
This is required for a checkpoint trained without force labels. ALF still derives
physical forces from the energy gradient and can score force uncertainty.
Preparation writes ``ntk_basis.npz`` beside that
member's checkpoint and ``ntk_training_split.json``. Keep both files with the checkpoint. The
default device is CPU, sketch width is 64, and seed is 0. Use the target GPU when
preparing a basis in GPU precision. If the training shards moved, specify their
paths in manifest order with ``--shards`` and keep any backing parts alongside
them in their original relative layout. Use ``--basis-file`` to prepare a separate
artifact for different fit settings.

This sampler uses an illustrative cutoff of 0.05 eV/Å for the projected RMS.

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 8},
     "batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
     "batched_calculator_options": {
       "member": 0, "force_score": "projected", "force_probes": 8, "ntk_batch_size": 2
     },
     "acquisition": {
       "terms": {"force_ntk": {"uncertainty": "ntk_force_rms", "cutoff": 0.05}},
       "eligibility": ["force_ntk"],
       "strategy": "largest"
     }
   }

The same loader works with ALCHEMI. One chosen member evaluates the physical
energies and forces during packed MD. At acquisition checks, ``projected`` uses
eight force probes by default and reports only frame-level RMS uncertainty. For
exact atom scores, set ``force_score`` to ``"exact"`` and use ``ntk_force_max``
as the acquisition signal. Both modes use the same basis.

To replay the projected example on a held-out ASE structure ``atoms``, load the
same member and basis and match the sampler's probe count.

.. code-block:: python

   from alframework.ml_interfaces.hippynn.ntk_basis import load_hippynn_ground_state_ntk_estimator

   estimator = load_hippynn_ground_state_ntk_estimator("models/model-0000", member=0)
   replay = estimator.predict(atoms, force_probes=8)
   ntk_force_rms = replay["force_rms_uncertainty"][0].item()

Keep the atom order and orientation fixed when comparing projected scores.
Finite probes can change the RMS and which frames cross a cutoff. Calibrate the
chosen score against held-out force errors. For exact replay, use
``estimator.predict(atoms, forces=True)`` and compare with ``force_score="exact"``.

Loading checks both checkpoint files against the training manifest and verifies
the basis against the split without reopening label shards. If a file changed,
restore the matching checkpoint and manifest or prepare a basis for the new run.
For a basis saved before HIPPYNN distance cutoffs were included in the model
identity, refit using a new ``--basis-file`` and set ``basis_file`` to that name
in both the sampler and replay.

To compare derivative performance on the same basis, set ``ntk_engine`` in
``batched_calculator_options`` to ``"reverse"`` or ``"forward"``. The default
``"auto"`` chooses the differentiation backend from the number of requested rows
in each group.

For ground-state HIPPYNN, set ``ntk_batch_size`` in ``batched_calculator_options``
to limit how many active structures share a derivative calculation at an
acquisition check. Use a positive integer. The default of 1 scores each
structure separately. In the example above, the physical evaluator can
advance eight trajectories together and score them in groups of two.
If five trajectories remain, ALF scores two pairs and then the last structure.

Structures in a group share the model, basis and periodicity. They may have
different atom counts, cells and selected atoms. The model must recognize
every element in the group. Each trajectory keeps its own scores, local
atom indices and rows for adaptive selection. The setting leaves the
MD forces and the interval between acquisition checks unchanged.

Larger groups can share work in forward mode and require more memory.
Changing the group size can change which engine ``"auto"`` selects.
As with other batched operations, floating-point rounding can change scores
slightly, especially near an acquisition cutoff.
Reverse mode differentiates each requested output and can slow down with
larger groups. Compare throughput and peak memory on representative frames.
Reduce ``ntk_batch_size`` if the derivative calculation exceeds device memory.

To combine exact selected-atom forces and total-energy uncertainty, use the
same prepared basis and change the calculator options and acquisition block.

.. code-block:: json

   {
     "batched_calculator_options": {"member": 0, "force_score": "selected", "energy_score": true},
     "acquisition": {
       "force_atoms": {"indices": [12, 47]},
       "terms": {
         "site_force": {"uncertainty": "ntk_force_selected_max", "cutoff": 0.20},
         "total_energy": {"uncertainty": "ntk_energy", "cutoff": 0.10}
       },
       "eligibility": ["site_force", "total_energy"],
       "strategy": "largest"
     }
   }

At each check for this example, two selected atoms and the total energy need
seven sensitivity rows. Either term can trigger labeling. The energy cutoff
is in eV, and periodic frames also report ``ntk_energy_per_atom`` when energy
scoring is enabled. Use ``energy_score`` with projected or exact force modes as
well. It defaults to false. Projected Hessian scoring is available through the
general NTK evaluator above.

Uncertainty Source API Links
----------------------------

* :doc:`NTK package <../api_documentation/alframework.ml_interfaces.ntk>`
* :doc:`MACE NTK module <../api_documentation/alframework.ml_interfaces.ntk.mace>`
* :doc:`UMA NTK module <../api_documentation/alframework.ml_interfaces.ntk.uma>`
* :doc:`HIPPYNN NTK module <../api_documentation/alframework.ml_interfaces.hippynn.ntk>`
* :doc:`Prepared HIPPYNN NTK basis module <../api_documentation/alframework.ml_interfaces.hippynn.ntk_basis>`
* :doc:`Local novelty module <../api_documentation/alframework.samplers.local_novelty>`
* :doc:`Ensemble inference module <../api_documentation/alframework.ml_interfaces.ensemble_inference>`
