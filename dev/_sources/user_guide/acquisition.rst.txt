Acquisition
===========

Acquisition decides which sampled frames go to QM labeling. It answers three
questions, in this order:

Eligibility
   Is this frame uncertain enough to label at all?

Ranking
   How do eligible frames compare with each other?

Selection
   Which eligible frames are actually sent to QM?

The settings on this page go in an ``acquisition`` block in the sampler config.
They apply to ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``; see
:ref:`samplers-multi-trajectory`.

``simple_mlmd_sampling_task`` and ``simple_udd_sampling_task`` run one trajectory per
task and return its first eligible frame. They make the same eligibility decision,
from ``eligibility`` and ``terms`` below, and stop at startup if given
``acquisition.selection``. Both can use ``force_rms`` with an ASE ensemble.
The NeuroChem path reports only mean and maximum force spreads.

Eligibility
-----------

A frame is eligible when any of its eligibility terms exceeds that term's cutoff.
The built-in terms are standard deviations across the ensemble, computed from
unbiased predictions, so UDD and well-potential forces never affect them. Named
terms can read other sources of uncertainty; see :ref:`acquisition-named-terms`
and :doc:`uncertainty_sources`.

.. list-table::
   :header-rows: 1
   :widths: 16 40 18 26

   * - Term
     - Signal
     - Cutoff
     - Used by default
   * - ``energy``
     - Energy standard deviation
     - ``Escut``
     - Yes
   * - ``force_mean``
     - Mean per-component force standard deviation
     - ``Fscut``
     - Yes
   * - ``force_max``
     - Largest per-component force standard deviation
     - ``3 * Fscut``
     - Yes
   * - ``force_rms``
     - Root mean square per-component force standard deviation
     - ``Fscut``
     - No
   * - ``gap``
     - Standard deviation of an energy gap between two states
     - ``gap_std_cut``
     - No. See :doc:`excited_states`.

``Escut`` is in eV and applies to the spread of the members' total energies, which
grows with the size of the structure. ``Fscut`` is in eV/Å.

To choose different terms, list them in ``eligibility``. Each listed term then
needs a positive cutoff:

.. code-block:: json

   {
     "Escut": 0.5,
     "Fscut": 0.3,
     "acquisition": {"eligibility": ["energy", "force_mean"]}
   }

Two settings also apply, whichever terms you choose:

* ``min_time``: frames aren't checked until this simulation time, in picoseconds.
  The default is ``0``.
* ``distcut``: a frame with two atoms closer than this distance, in angstroms, is
  rejected and ends its trajectory, however uncertain it is. The default is ``1.2``,
  which rejects most bonds to hydrogen; see :doc:`samplers`. To label such frames instead, set
  ``acquisition.distcut_frames`` (see Selection below).

.. _acquisition-named-terms:

Named Terms
~~~~~~~~~~~

Besides the ensemble spread, a run can label frames by other uncertainty values: a
model's own reported uncertainty, local-environment novelty, or NTK scores. Each
source and its setup is described in :doc:`uncertainty_sources`.

``terms`` names each value, with the cutoff that normalizes it
like the built-in terms, and ``eligibility`` and the ranking can then use it:

.. code-block:: json

   {
     "acquisition": {
       "terms": {"dropout": {"uncertainty": "dropout_std", "cutoff": 0.05}},
       "eligibility": ["dropout"],
       "strategy": "largest"
     }
   }

The terms mix freely with the built-in ones, such as
``"eligibility": ["energy", "force_mean", "dropout"]``. ``Escut`` and ``Fscut`` are
needed only when a built-in term is used, as it is by default.

**One model.** Set ``n_models`` (or ``fine_tune.n_models``) to ``1`` when
eligibility and ranking use only the model's own uncertainty and ensemble
UDD is off. A single member's spread is zero. Giving a spread signal such
as ``Es`` or ``Fsrms`` a custom term name still requires an ensemble.
ALF checks both the configured member count and the loaded model.

**Records.** Each trajectory records the largest value each of these reached during
the trajectory, as ``max_uncertainty`` in its metadata and ``max_uncertainty_<name>``
in the trajectory summary. The run report adds a panel for each beside the spread
(see :doc:`monitoring`).

Named terms work with the single-structure and multi-trajectory MLMD samplers, with
every engine. UDD dynamics use the
ensemble's spread as their bias and still need an ensemble. Gap-seeking moves on the
mean state energies and forces, so one multi-state model can drive it.

Selecting Atoms For Force Uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``acquisition.force_atoms`` when a subset of atoms should drive force-based
acquisition. For a common atom order, give zero-based indices. This example
uses the maximum per-atom ensemble disagreement over atoms 12 and 47.

.. code-block:: json

   {
     "acquisition": {
       "force_atoms": {"indices": [12, 47]},
       "terms": {
         "site_force": {"uncertainty": "ensemble_force_selected_max", "cutoff": 0.20}
       },
       "eligibility": ["site_force"],
       "strategy": "largest"
     }
   }

When the selected atoms vary by structure, supply a one-dimensional boolean
ASE atom array with one entry per atom. For an array named ``active_site``, use
``"force_atoms": {"array": "active_site"}``. Each structure must select at least
one atom. The ensemble score for one atom is the norm of the three force
component standard deviations across the unbiased member predictions.
The cutoff above is illustrative and has units of eV/Å. The built-in
``force_max`` term reads a different quantity, the largest single component
standard deviation over all atoms, so on the same atom a selected-atom score can
be up to √3 times the ``force_max`` signal. Choose each cutoff for its own term.

For structures with explicit ASE tags, ``"force_atoms": {"tags": [1, 2]}``
selects every atom with either tag. The surface and quantum dot builders assign
these tags to the exposed substrate and adsorbates, respectively, and tag the
remaining substrate ``0``. The selection follows the
tags in each structure's atom order. Every structure must have explicit tags
and at least one matching atom. See :doc:`../examples/surface_training`.

For NTK, use ``ntk_force_selected_max`` with the same selector and an exact atom
score provider. The :ref:`prepared HIPPYNN sampler <prepared-ground-state-hippynn-force-ntk>`
has a mode that computes only
the selected atoms' sensitivity rows. Both methods evaluate the full structure
for MD and QM labeling. The existing whole-frame force and energy terms retain
their definitions. For selected frames, ``force_atom_indices`` lists the resolved
indices, and ``selected_force_uncertainty`` maps each selected-force signal name to
its per-atom scores in that order.

Ranking
-------

Each eligible frame gets a score built from normalized terms, where each term's
signal is divided by its cutoff.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``strategy``
     - Score
   * - ``"uncertainty"``
     - The default. The largest of ``energy``, ``force_mean``, and ``force_max``,
       meaning the worst violation of the default thresholds.
   * - ``"summed"``
     - A weighted sum of the terms named in ``weights``. Every term with a
       positive weight needs a positive cutoff.
   * - ``"largest"``
     - The largest of the run's ``eligibility`` terms, which suits a run whose
       terms are its own.
   * - ``"random"``
     - A reproducible pseudorandom number from ``random_seed``, the trajectory ID
       and the step. Every frame that passes ``min_time`` and ``distcut`` is
       eligible, whatever its uncertainty, so it takes no ``eligibility`` terms.
       Use it as a baseline for the other strategies.

.. code-block:: json

   {
     "acquisition": {
       "strategy": "summed",
       "weights": {"energy": 1.0, "force_rms": 1.0}
     }
   }

``w_energy`` and ``w_force`` can replace ``weights``, as shorthand for the
``energy`` and ``force_rms`` weights. Give both, and don't combine them with
``weights``.

Ranking only orders frames that are already eligible. A high summed score never
makes an ineligible frame eligible, so a term that only appears in ``weights``
affects ranking but doesn't trigger labeling.

Equal scores are ordered by trajectory ID and then step, so results don't depend
on the order in which tasks finish.

A trajectory whose predicted energies, forces or positions become infinite or NaN
fails at its next check, and that frame isn't labeled.

Selection
---------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``selection.mode``
     - Behavior
   * - ``"first_trigger"``
     - The default. Each trajectory stops at its first eligible frame and that
       frame is labeled. The score is only recorded.
   * - ``"cohort_top_k"``
     - Eligible frames from a group of trajectories, called a cohort, are pooled,
       and a selector chooses up to ``k`` frames to label.
   * - ``"final_frame"``
     - Each trajectory runs its full duration and its final frame is labeled, for
       benchmarks and debugging; see below.

Use ``acquisition.selection.mode: final_frame`` for fixed-duration benchmarks and
debugging with the multi-trajectory sampler. Each trajectory that finishes successfully
sends its final geometry to QM. The metadata records the first checked uncertainty
or distance violation after ``min_time``, with its geometry under
``first_threshold_violation``. Enable sampler metadata files to retain this field
when compact return metadata is enabled. The sampler always checks the final step,
even when ``Ncheck`` skips intermediate steps. Explicit topology and physical-force
screens still apply.

``acquisition.distcut_frames`` says what a ``distcut`` violation does. With
``"reject"``, the default, it ends the trajectory without a label as described
above. With ``"label"``, the frame is labeled instead, since a close contact the
model allowed is often worth learning:

.. code-block:: json

   "acquisition": {"selection": {"mode": "final_frame"}, "distcut_frames": "label"}

* With ``first_trigger``, a trajectory stops at its first frame that is either
  uncertain or closer than ``distcut``, and that frame is labeled.
* With ``final_frame``, every trajectory still runs its full duration, so step
  counts and step timings are those of ``final_frame`` alone. A trajectory that
  came closer than ``distcut`` is labeled at the first such frame rather than at
  its final frame, and one that never did is labeled at its final frame.
  Uncertainty violations stay diagnostics. The metadata's ``step``,
  ``frame_id``, ``simulationtime``, ``distmin``, geometry and uncertainty describe
  the labeled frame; ``trajectory_final_step`` records the last step run.

Cohort selection doesn't take ``"label"``. ``final_frame`` needs the batched
sampler, ``mlmd_trajectories_task``.

Use ``cohort_top_k`` when QM is expensive compared with sampling, so that QM goes
to the most uncertain frames rather than to whichever frames triggered first:

.. code-block:: json

   {
     "acquisition": {
       "trajectory_policy": "continue",
       "selection": {
         "mode": "cohort_top_k",
         "cohort_size": 50,
         "k": 16,
         "max_candidates_per_trajectory": 4
       }
     }
   }

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Field
     - Meaning
   * - ``selection.cohort_size``
     - Required. Number of trajectories in each cohort.
   * - ``selection.k``
     - Required. Number of frames to label from each cohort.
   * - ``selection.max_candidates_per_trajectory``
     - The most frames one trajectory can keep in the pool. Required for
       ``fps`` and ``adaptive_ntk``. With ``top_k``, a trajectory keeps at most
       ``k`` frames and the cap can reduce that limit.
   * - ``selection.selector``
     - Optional. ``"top_k"`` (default) uses fixed scores. ``"fps"`` uses geometry
       to diversify the batch. ``"adaptive_ntk"`` updates the remaining NTK
       scores after each choice.
   * - ``selection.ntk_score``
     - Optional, for ``adaptive_ntk``. ``"energy"`` (default), ``"forces"``,
       or ``"information_gain"``; see :ref:`adaptive-ntk-selection`.
   * - ``selection.group_by_selected_state``
     - Optional. ``true`` keeps a separate cohort for each selected state, so each
       state gets its own ``k`` frames rather than competing with the others. It
       requires ``"model_mode": "excited_state"``; see :doc:`excited_states`.
   * - ``trajectory_policy``
     - ``"stop"`` (default) ends a trajectory at its first eligible frame, so it
       adds at most one frame. ``"continue"`` keeps sampling so it can add more,
       and requires ``cohort_top_k``.

How cohorts run:

* **Admission:** structures join the open cohort one at a time as builders produce
  them. A cohort can be larger than ``parallel_samplers``, because members leave
  the sampler queue as they finish.
* **Model:** a cohort uses the model that was current when it opened. If a new
  model arrives, the open cohort finishes with its original model, and the next
  cohort uses the new one.
* **Finishing:** once a full cohort's trajectories have all finished, its selector
  sends up to ``k`` frames to QM. A trajectory finishes as ``eligible``, ``completed``,
  ``rejected``, or ``failed``.
* **Failures:** frames a trajectory contributed before ending remain in the pool.
  Frames held inside a worker that crashes are lost.
* **Grouping:** selection depends only on the frames themselves, not on how
  trajectories were grouped into tasks. Sampler ``batch_size`` and ``cohort_size``
  are independent.


Diverse Selection
~~~~~~~~~~~~~~~~~

Top-K can spend all of a cohort's labels on near-identical frames from one
uncertain region. ``"selector": "fps"`` instead uses farthest-point sampling on
each frame's sorted pair distances, so it picks frames that differ from each
other. Every frame in the pool is already eligible, but among those, scores
don't affect the choice.

.. code-block:: json

   {
     "acquisition": {
       "trajectory_policy": "continue",
       "selection": {
         "mode": "cohort_top_k",
         "cohort_size": 50,
         "k": 16,
         "selector": "fps",
         "max_candidates_per_trajectory": 8
       }
     }
   }

It requires ``max_candidates_per_trajectory``, which can be larger than ``k``.
Each trajectory keeps that many of its highest-scoring frames for the pool, so a
larger value gives the selector more to choose from and uses more memory. ALF
stops with an error if a cohort's frames mix compositions or are periodic.

.. _adaptive-ntk-selection:

Adaptive NTK Selection
~~~~~~~~~~~~~~~~~~~~~~

The ``adaptive_ntk`` selector chooses a cohort's batch one frame at a time from
gradients of the model with respect to its parameters, as in the `AdaptNTK
acquisition method <https://arxiv.org/html/2609.00488v1#S4.SS2>`_. The first
choice has the highest initial score. Each choice then adds the chosen frame's
rows to the basis's information matrix, as its label would in a refit, and the
remaining scores are recomputed. Frames that carry information a chosen frame
already supplies drop in rank. Selection runs before any of the cohort's QM
labels are available. :ref:`ntk-how-it-works` explains the rows, the posterior
and why a choice can update it before its label exists.

Each choice adds the same kinds of rows as the basis, each divided by its
observation scale, as the training frames were:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Basis
     - Rows each choice adds
   * - Energy rows
     - The frame's energy row. This is the AdaptNTK method. Fit it with
       ``fine_tune.ntk.rows`` set to ``["energy"]``.
   * - Energy and force rows
     - The energy row and ``pick_force_probes`` Gaussian projections of the
       force rows, which together estimate the frame's force information. This
       is the ``fine_tune.ntk`` default. Adding force rows to each choice extends
       AdaptNTK, which uses energy rows only.

For force rows, omit ``fine_tune.ntk.force_scale`` to use 0.1 eV/Å or supply a
finite positive value in eV/Å. An explicit ``null`` is invalid with force rows.
For an energy-only basis, set ``rows`` to ``["energy"]`` and omit ``force_scale``.

The model can train on forces either way. An energy basis matches the published
method. A basis with force rows matches what the model trained on and what each
label adds, and its force scores reflect the force labels. Compare the two with
replays before relying on either. `Force-aware NTK acquisition
<https://arxiv.org/abs/2605.13788>`_ has also been built from normalized
per-structure force features with a separate diversity step, LCMD from
`Holzmüller et al. <https://arxiv.org/abs/2203.09410>`__. Here, force rows
instead enter the same posterior as the energy rows, weighted by their
observation scales.

``selection.ntk_score`` sets how candidates are ranked:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``ntk_score``
     - Score
   * - ``"energy"``
     - Default. The energy posterior variance, in eV².
   * - ``"forces"``
     - The mean posterior variance of one force component, from the force
       projections, in eV²/Å². It requires a basis with force rows.
   * - ``"information_gain"``
     - The log-determinant of the information that all of the frame's rows would
       add, relative to the basis and the cohort's earlier choices. It is twice
       the Gaussian mutual information, in nats, between those labels and the
       model's parameters; the factor of two doesn't change which frames rank
       highest.

Each choice uses up to as many dimensions of the basis's random sketch of the
parameters as it adds rows: 1, plus ``pick_force_probes`` for a basis with
force rows. Once a cohort's choices fill
the sketch, the remaining scores no longer separate candidates. AdaptNTK used a
sketch width of 512 and found widths from 128 to 2048 similar. For adaptive
selection, set ``fine_tune.ntk.sketch_dim`` to at least 128, and well above ``k``
times the rows each choice adds.

The fine-tuned loaders ``load_mace_ntk`` and ``load_uma_ntk`` and the prepared
``load_hippynn_ground_state_ntk`` work as the sampler's ``batched_calculator``.
Set ``pick_force_probes`` (default 8) in ``batched_calculator_options``. ALF asks
the evaluator for each frame's rows only when the selector is ``adaptive_ntk``,
and computes them in the same derivative pass as the force score. For example,
a fine-tuned MACE copy can screen frames on the projected force score and then
choose the batch adaptively. The cutoff is illustrative:

.. code-block:: json

   {
     "driver": {"engine": "torchsim"},
     "batched_calculator": "alframework.ml_interfaces.ntk.mace.load_mace_ntk",
     "batched_calculator_options": {"force_score": "projected", "pick_force_probes": 8},
     "acquisition": {
       "terms": {"check": {"uncertainty": "ntk_force_rms", "cutoff": 0.05}},
       "eligibility": ["check"],
       "strategy": "largest",
       "trajectory_policy": "continue",
       "selection": {
         "mode": "cohort_top_k",
         "selector": "adaptive_ntk",
         "ntk_score": "information_gain",
         "cohort_size": 50,
         "k": 16,
         "max_candidates_per_trajectory": 8
       }
     }
   }

For another HIPPYNN checkpoint, fit and save an energy basis using the exact
geometries used to train that checkpoint:

.. code-block:: python

   from hippynn import custom_kernels
   from alframework.ml_interfaces.hippynn.ntk import EnergyNTK, NTKPackedEvaluator

   custom_kernels.set_custom_kernels(False)
   EnergyNTK(energy_graph, training_atoms, seed=7, device=device).save_basis(basis_path)

Publish the checkpoint and its basis together to the ALF workers. In the
``batched_calculator`` loader, load the same energy graph, then return
``NTKPackedEvaluator(EnergyNTK.from_basis(energy_graph, basis_path, device=device))``.
The loader checks the model and sketch against the saved basis. To retain
per-atom force diagnostics, also pass an ``EnergyForceNTK`` for the same
checkpoint, device, and dtype as ``force_diagnostics`` to the evaluator. The
basis stores the precision used for scoring, so fit in the precision you intend
to deploy. The graph contract and precision defaults are those of the NTK
estimator in :doc:`uncertainty_sources`.

A cohort uses one immutable basis. Use a ground-state packed sampler with
TorchSim (CUDA or ROCm) or ALCHEMI (NVIDIA CUDA). ALF first applies the
configured eligibility checks. Workers keep up to the explicit cap per
trajectory, ranked by the initial score. The coordinator fills the budget from
the retained pool. A higher cap gives it more alternatives and uses more memory.
Each selected frame's sampling metadata includes ``cohort_candidates_pruned`` and
an ``adaptive_ntk`` record with the basis ID, the score name, the rows each
choice added, the initial score, the score at selection, and the zero-based
selection order. The scalar signal ``ntk_energy`` is the square root of the
initial energy score, in eV.

A choice's rows are scaled like the training rows, so with an energy basis the
energy scale cancels and the choices don't depend on it. The ridge must stay
relative to the training rows, which is the default ``ridge_factor``.

The :download:`adaptive NTK replay example <../../../examples/atom_resolved_uncertainty/adaptive_ntk_replay.py>`
fits a scratch-trained HIP-NN model and compares fixed top-k with adaptive
selection on the same full geometry pool. Use ``--pool`` to replay every frame
of a nonperiodic hydrogen geometry file readable by ASE, and ``--budget`` to set
the shared label budget. With an engine specified, the example also
checks which frames two MD trajectories contribute and which frames the
coordinator sends to labeling.

.. code-block:: sh

   python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py
   PYTORCH_ENABLE_MPS_FALLBACK=0 python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py --device mps
   python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py --device cpu --engine torchsim

For native GPU review, use a PyTorch build for the target hardware and install
the relevant engine extra. Run the first two commands on NVIDIA CUDA and AMD
ROCm. Run the ALCHEMI command on NVIDIA CUDA.

.. code-block:: sh

   ALF_TEST_NTK_DEVICE=cuda:0 python -m pytest tests/test_ntk.py tests/test_acquisition.py -k 'hippynn or adaptive_ntk'
   python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py --device cuda:0 --engine torchsim
   python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py --device cuda:0 --engine alchemi

Checking Results
----------------

With cohorts, ALF's status output includes a ``cohorts:`` line showing the open
cohorts, how many trajectories each has admitted and finished, and how many frames
have been selected.

A selected frame's molecule ID is its trajectory ID plus its step, as in
``mol-0001-0000000042-s000000120``. Its metadata records ``cohort_id``,
``frame_id``, ``ranking_score``, and ``cohort_rank``.

Limits
------

* **First-trigger results can wait on batch-mates.** A task returns once, when its
  last trajectory finishes, so a slow trajectory can delay labeling for the others
  in its batch.
* **A cohort only finishes when it is full.** There is no timeout for admission and
  no selection from a partly filled cohort, so builders must keep producing
  structures until the cohort has ``cohort_size`` members.
* **Cohorts are held in memory.** Unfinished cohorts are lost if the ALF process
  restarts.
* **Settings are fixed at startup.** Restart ALF to change ``acquisition``, or
  ``Escut``, ``Fscut``, or ``gap_std_cut``. If you edit them during a run, ALF warns
  once and keeps the values it started with.

Acquisition API Links
---------------------

* :doc:`Acquisition module <../api_documentation/alframework.samplers.acquisition>`
* :doc:`Cohorts module <../api_documentation/alframework.tools.cohorts>`
