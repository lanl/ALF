Polymer Clusters
================

``examples/polymer_clusters`` runs a small active-learning campaign for polymers on one machine. Each structure
is a cluster cut out of a packed polymer box, as the OPoly26 dataset (Levine et al.,
`arXiv:2512.23117 <https://arxiv.org/abs/2512.23117>`__) cuts its clusters from polymer cells: whole repeat units
around a drawn one, with a hydrogen on each bond the cut breaks. PySCF labels the clusters at B3LYP/STO-3G, two
small HIPPYNN models train on the labels, and MD on the clusters finds more structures to label. The run stops
once 24 labels are stored.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Sets
   * - ``master_config_cpu.json``
     - Tasks, paths, and a finite run: 16 bootstrap labels, then sampling until 24 are stored, retraining after
       every 4 new labels.
   * - ``builder_config_cpu.json``
     - ``polymer_builder_task`` with polyethylene and methyl-capped poly(ethylene oxide): six chains of 3–5
       repeat units at 0.45–0.5 g/cm³, cut into clusters of at most 30 or 40 atoms.
   * - ``qm_config_pyscf_cpu.json``
     - PySCF B3LYP/STO-3G on one thread.
   * - ``mlmd_config_cpu.json``
     - 300 K MD of up to 0.25 ps. A spherical well (``well_params``, starting 8 Å from the center) keeps the
       pieces of each cluster together, and ``translate_to_center`` centers the cluster on the well. The
       uncertainty cutoffs are low, and close contacts are labeled; see below.
   * - ``hippynn_config_cpu.json``
     - Two small HIP-NN-TS models for H, C and O.
   * - ``parsl_configs.py``
     - ``config_local_cpu``: the sampler, labeler and trainer as local threads.

It needs ALF with RDKit (the ``topology`` extra), PySCF and HIPPYNN.

Preview The Clusters
--------------------

Copy the directory to a run directory and preview the builder:

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview

``preview/structures.extxyz`` holds four clusters to open in a viewer, and ``preview/report.json`` their formulas
and sizes. A cluster is several chain pieces, each ending where a cut was capped with hydrogen or at a chain
end. The builder packs a new box for every cluster, so no two clusters share a box. See
:doc:`../user_guide/builders` for the builder's settings.

Run The Campaign
----------------

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

``--test_qm`` labels one cluster and prints its energy and forces. The run labels 16 bootstrap clusters, trains
the first pair of models, and then samples a cluster at a time: a trajectory stops at its first uncertain frame,
which goes to PySCF. Labels go to ``h5store_cpu/``, models to ``models_cpu/``, and progress to
``status_cpu.txt``. Afterwards, ``--test_sampler`` runs one trajectory with the latest models and reports where
it stopped.

Two small models trained for a few epochs on a few labels disagree very little, even about geometries they
describe badly. ``Escut`` (0.1 eV) and ``Fscut`` (0.005 eV/Å) are therefore set low enough that most
trajectories reach a frame to label within the run, and ``acquisition.distcut_frames`` ``"label"`` labels a
frame whose atoms come closer than ``distcut`` instead of discarding the trajectory, which teaches the models
what too close looks like. Set the cutoffs for your own models from the spreads their trajectories record;
see :doc:`../user_guide/acquisition`.

Larger Clusters With A Teacher
------------------------------

``master_config_teacher.json`` labels clusters of up to 150, 300 or 500 atoms with UMA's molecular task
(``omol``) through ALF's teacher labeler (see :doc:`../user_guide/qm_interfaces`). UMA's ``omol`` task was trained
on OMol25 data, at the DFT level of OPoly26, and labels a cluster of a few hundred atoms in seconds on a CPU.
``builder_config_teacher.json`` packs boxes of about 2,000 atoms, 28–32 chains of polyethylene, capped
poly(ethylene oxide) and an ethylene–propylene copolymer, and cuts clusters of at most 150, 300 or 500 atoms.
``mlmd_config_teacher.json`` is the PySCF run's sampler with a 20 Å well, and ``qm_config_teacher_uma.json``
labels up to 4 clusters at once. The run stores 32 labels, retraining after every 8.

Install ALF with ``.[full,topology]`` for the coordinator, builder, sampler and trainer.
Set up a :ref:`separate UMA environment <model-environments>` for the labeler.
The ``config_teacher`` profile runs the QM worker in a local process using the interpreter
named by ``ALF_QM_PYTHON``. Set it to the absolute path of that environment's Python.

Accept the license for the gated UMA weights on Hugging Face. Use the Hugging Face CLI to download the
checkpoint into the run directory (see :doc:`../user_guide/teacher_student`). Run ALF in the HIPPYNN environment.

.. code-block:: bash

   hf auth login
   hf download facebook/UMA checkpoints/uma-s-1p2p1.pt --local-dir teachers
   export ALF_QM_PYTHON=/path/to/uma/bin/python
   python -m alframework --master master_config_teacher.json --check_config
   python -m alframework --master master_config_teacher.json --test_builder --builder_count 3 --builder_output_dir preview
   python -m alframework --master master_config_teacher.json --test_qm
   python -m alframework --master master_config_teacher.json

Scale Up
--------

The clusters are small so that every step runs on a laptop. For a real dataset, raise ``cluster.atoms`` toward
OPoly26's 150, 200 and 300 atoms, with enough chains for the box to hold the largest cluster
(``examples/structure_builders/polymer_cluster_builder.json`` cuts 300-atom clusters), and raise the well's
``r_start`` to clear it. Label with a molecular code at a production level, such as ORCA at OPoly26's
ωB97M-V/def2-TZVPD, or with a teacher model for molecules, and train larger models on GPUs with more samplers
and labelers at once.
