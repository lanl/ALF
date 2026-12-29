How Active Learning Works
=========================

This page explains the ideas behind ALF's loop and the choices you make when you set one up. The
settings themselves are described in the user guide pages linked from each section.

Why Label Selectively
---------------------

A machine-learned interatomic potential is reliable only near the structures it was trained on.
Away from them, its energies and forces can be wrong without any warning. One way to cover the
structures a simulation will visit is to label every frame of long reference trajectories, but
neighboring frames are nearly identical, and most of the QM cost goes to structures the model
already predicts well.

Active learning spends QM only where the model is unsure. The current model drives molecular
dynamics, which is cheap, and only the frames where it looks unreliable are labeled. Each round of
labels fills in what the model was missing, the retrained model explores further, and the dataset
grows where it is needed.

Uncertainty As A Stand-In For Error
-----------------------------------

During sampling there is no reference value to compare against, so ALF uses an estimate of the
model's uncertainty instead.

* **Ensemble disagreement.** Several models are trained on the same data from different random
  starts and data splits. Where the data is dense, they agree; away from it, their predictions
  drift apart. The spread of their energies and forces is the uncertainty.
* **One model's own estimate.** A single model can score how far a structure is from its training
  data, for example with a neural tangent kernel (NTK) estimate. This avoids training an ensemble,
  which matters when fine-tuning a large foundation model. See :doc:`../user_guide/uncertainty_sources`.

Either way, uncertainty is a stand-in, not the error itself. It ranks structures well enough to
decide what to label, but an ensemble can agree on a wrong answer, especially far from all of its
data. Testing the final model against independent reference data is still necessary (see
`Checking The Final Model`_).

The Bootstrap
-------------

The first model needs some data before it can drive dynamics. ALF builds a starting set of
structures, the bootstrap, labels all of them, and trains on them. The bootstrap only has to make
the first model stable enough to run short trajectories without falling apart; active learning
fills in the rest. It is usually small, and should be physically reasonable: atoms not too close,
densities and compositions near the conditions you care about. Use ``--test_builder`` to look at
it before a run (see :doc:`../user_guide/builders`).

Exploring
---------

The model only learns about structures that sampling visits, so the sampler settings decide what
the final dataset covers.

* **Temperature and density schedules** set how far trajectories move from their starting
  structures. Span the conditions where the finished model will be used, and a bit beyond.
* **Different starting structures**, from the builder, give trajectories different regions to
  explore.
* **Uncertainty-driven dynamics** adds a bias that pushes trajectories toward structures where the
  ensemble disagrees, reaching them sooner than plain MD at the same temperature.
* **Runtime screens** end trajectories that reach unphysical structures, such as atoms closer than
  ``distcut``, so they aren't sent to QM.

See :doc:`../user_guide/samplers` for these settings.

Choosing What To Label
----------------------

Every few steps, the sampler compares the uncertainty with cutoffs. ``Fscut`` (eV/Å) applies to
the force spread and ``Escut`` (eV) to the spread of total energies. Frames past a cutoff are
eligible for labeling. By default a trajectory stops at its first eligible frame and sends it to QM;
other policies keep sampling and choose among several frames (see :doc:`../user_guide/acquisition`).

The cutoffs set the trade-off. Too high, and nothing is selected: the run spends its time on
trajectories that never find anything to label. Too low, and the run labels structures the model
already handles well. A practical way to set them:

1. **Start from the accuracy you need.** A force cutoff well below the force error you can accept
   in production labels structures that are already good enough. A cutoff far above it misses
   real errors.
2. **Look at the uncertainty the models actually report.** With ``trajectory_summary_path`` set,
   ALF records each trajectory's peak ``Es``, ``Fs`` and ``Fsmax``, and the progress plots draw
   them against the cutoffs and give the share of trajectories past each one (see
   :doc:`../user_guide/monitoring`). If almost no trajectory reaches a cutoff, lower it; if almost
   every trajectory passes it early, raise it.
3. **Compare with the test errors.** Each training round reports its models' errors on held-out
   labels (see :doc:`../user_guide/monitoring`). An ensemble's spread is often smaller than its
   real error, so compare the two to see how they relate for your models, and set the cutoff on
   the scale of the spread.

Prefer force cutoffs for structures of different sizes: the energy spread is for the whole
structure, so it grows with the number of atoms.

Knowing When A Run Is Done
--------------------------

As the dataset improves, sampling finds less to label. Signs that a run is converging, all visible
in :doc:`../user_guide/monitoring`:

* More trajectories complete without passing a cutoff (the ``outcomes`` plot).
* Simulated time per trajectory grows (``simtime``), because the model stays confident for longer.
* Labels arrive more slowly for the same sampling effort.
* The models' test errors stop improving from one round to the next.

Set ``maximum_stored_labels`` to cap the cost: ALF stops once it has stored that many labels. A
run that stops early can be continued by raising the cap and running the same command again.

Checking The Final Model
------------------------

ALF's own test errors come from labels it selected, which are biased toward hard structures and
toward the conditions it sampled. Before relying on a model:

* Test it against an independent reference set, labeled with the same QM settings, that ALF did
  not choose.
* Run the simulation you built the model for, then label a sample of its frames with QM and
  compare. If errors are large in some region, extend the sampler's conditions to cover it and
  continue the run.
