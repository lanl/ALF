Uncertainty Replays
===================

``examples/atom_resolved_uncertainty`` holds three scripts that replay uncertainty through ALF's acquisition
code without a full run. Each builds its own small system in memory, so none needs a QM code, and each runs on a
CPU. Use them to see what an uncertainty source reports and how acquisition reads it before you configure one for
a campaign.

Before You Run
--------------

Run the scripts from the repository root after installing ALF. ``replay.py`` needs nothing else. The two NTK
scripts need PyTorch and HIPPYNN, and their engine options need the ``torchsim`` or ``alchemi`` extra.

The Scripts
-----------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Script
     - What it shows
   * - ``replay.py``
     - Two independent uncertainty signals from a toy two-spring calculator, each reported per atom and as a
       scalar, each with its own acquisition term and trigger. See :ref:`acquisition-own-uncertainty`.
   * - ``ntk_replay.py``
     - Trains a small HIP-NN model on an analytic bond, then compares its NTK energy and force scores computed
       on their own with the same scores replayed through ALF's sampler. See :doc:`../user_guide/uncertainty_sources`.
   * - ``adaptive_ntk_replay.py``
     - Compares fixed top-k selection with adaptive NTK selection on the same pool of geometries. See
       :ref:`adaptive-ntk-selection`.

Run Them
--------

.. code-block:: bash

   python examples/atom_resolved_uncertainty/replay.py
   python examples/atom_resolved_uncertainty/ntk_replay.py
   python examples/atom_resolved_uncertainty/adaptive_ntk_replay.py

``ntk_replay.py`` takes ``--device`` (``cpu``, ``mps``, or a PyTorch ``cuda`` device on CUDA or ROCm), ``--dtype``
for the scoring precision, and ``--engine`` (``ase``, ``torchsim`` or ``alchemi``) for its short trajectories.
``adaptive_ntk_replay.py`` takes ``--device``, ``--engine`` (``torchsim`` or ``alchemi``) to also run an MD
cohort, ``--pool`` to replay every frame of a nonperiodic hydrogen geometry file, and ``--budget`` for the label
budget. ALCHEMI needs NVIDIA CUDA; on Apple MPS, use the ASE engine.

Expected Outputs
----------------

Each script prints its results as JSON: the scores and which acquisition terms fired, or, for the adaptive replay,
the frames each selection chose. ``ntk_replay.py`` also checks that the scores ALF's replay reports match the
scores computed on their own, and that its trajectories save atom scores at the selected frames. With
``--engine``, ``adaptive_ntk_replay.py`` checks that the coordinator chooses the same frames from the MD cohort as
offline selection does. A script stops with an error when a check fails.

Adapting The Example
--------------------

To use an uncertainty source in a run, configure it as the sampler's calculator or ``batched_calculator`` and
name its scores as acquisition terms; see :doc:`../user_guide/uncertainty_sources` and
:ref:`acquisition-named-terms`.
