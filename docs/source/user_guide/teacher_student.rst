.. _qm-teacher-labeling:

Teacher–Student Labeling (Distillation)
=======================================

A foundation model such as MACE or UMA can label structures in place of QM. ALF then trains a
smaller, faster HIPPYNN model, the *student*, on those labels. This is a form of knowledge
distillation: the student learns to reproduce the teacher on the structures ALF's sampling finds,
at a fraction of the teacher's cost to run.

Storage, training, sampling, and promotion work exactly as with QM labels. Only the labeling task
changes. Only ground-state energies and forces are supported.

The teacher is a pretrained checkpoint as its authors publish it, such as MACE-MP-0 or
uma-s-1p2p1. A model that ALF has fine-tuned isn't a supported teacher; use it directly instead,
as :doc:`fine_tuning` describes.

When To Use It
--------------

* You need a model that is much faster than the foundation model, for long or large simulations.
* The foundation model is accurate enough for your system, so its labels are worth learning.
* QM labels would be too expensive for the amount of data the student needs.

If the foundation model itself isn't accurate enough, label with QM instead, or fine-tune the
foundation model on QM labels with :doc:`fine_tuning`.

Setting It Up
-------------

Install the teacher's package in the QM workers' environment with ALF's ``teacher-mace`` or
``teacher-uma`` extra. Keep UMA separate from MACE and the HIPPYNN student. Their dependencies
require different versions of e3nn or PyTorch. See :ref:`the installation guide <model-environments>`
for commands and :doc:`../examples/polymer_clusters` for separate workers on one machine.

Download the checkpoint once, and point the configuration at the local file (see `Getting A
Checkpoint`_). Compute nodes often have no network, and ALF records the checkpoint's hash with every label.

In the QM configuration:

.. code-block:: json

   {
     "teacher": {
       "loader": "alframework.qm_interfaces.teacher_interface.load_mace_teacher",
       "name": "mace-mp-0-small",
       "checkpoint": "teachers/mace-mp-0-small.model",
       "dtype": "float64"
     },
     "batching": {"mode": "native", "batch_size": 32, "max_wait_seconds": 30.0}
   }

Set ``QM_task`` to ``alframework.qm_interfaces.teacher_interface.teacher_batch_task``, which
evaluates each batch in one pass. ``teacher_task`` labels one structure per task, alone or with
``"mode": "sequential"``.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Setting
     - Meaning
   * - ``loader``
     - ``load_mace_teacher``, ``load_uma_teacher``, or your own function; see below.
   * - ``checkpoint``
     - Local checkpoint file. A relative path is taken from the master directory.
   * - ``name``
     - Recorded with every label. The default is the checkpoint's file name.
   * - ``task``
     - Required for UMA, with no default, because each task is a different level of theory:
       ``omol`` for molecules, ``omat`` for materials, and so on. MACE takes none and stops at
       startup if it's set; see ``options``.
   * - ``dtype``
     - ``float64`` (the default) or ``float32``. Prefer ``float64`` for labels. In fairchem-core 2.21's
       UMA TorchSim interface, this controls the input and output tensor precision; predictions are
       computed in float32, so selecting ``float64`` does not increase their numerical precision.
   * - ``device``
     - Optional. By default, each worker picks a GPU as the samplers do; see :doc:`parsl`.
   * - ``allow_periodic``
     - ``true`` lets a teacher whose task was trained only on non-periodic structures, such as UMA's
       ``omol``, label periodic ones. By default ALF refuses them; see below.
   * - ``allow_mixed_labels``
     - ``true`` lets a run add teacher labels to an ``h5_dir`` that already holds QM labels or
       another teacher's. By default ALF refuses, because a student would train on mixed
       reference levels. The run is then recorded as mixed, and QM labelers can join it too.
   * - ``options``
     - Extra keyword arguments for the model's constructor. A MACE model with several heads, such
       as MACE-MH, needs ``head``, a head's name or index, because each head was trained on a
       different level of theory. Without it, the run stops and the error lists the heads: at startup
       where MACE is installed on the coordinator, and otherwise when a worker loads the model.

``properties_list`` must contain ``energy`` (system) and may contain ``forces`` (atomic) and ``stress``
(system), each with a unit factor of ``1.0``, since teachers give eV, eV/Å and eV/Å³. ALF stops at
startup otherwise. This catches the Hartree factors in a QM configuration's ``properties_list``.
With ``stress``, the MACE and UMA teachers compute each structure's stress in ASE's convention (see
:ref:`qm-stress-labels`), so a student can train on it; a structure that isn't periodic in all three
directions is marked unconverged with the reason, so build only periodic cells. ``properties_list``
decides whether stress is stored: ``options.compute_stress`` set to ``true`` makes the model compute
stress the run doesn't store, and set to ``false`` while ``properties_list`` asks for stress, it stops
the run at startup.

ALF records the teacher's checkpoint hash, ``task``, loader and ``options.head`` in
``alf_label_settings.json`` beside the labels. A restart or a reloaded configuration with another
teacher, or another head of the same one, is refused, and so
is a QM labeler started on a label directory a teacher labeled. A shard written when no label
converged holds nothing to mix with, so a teacher's own restart accepts it.

How labels are judged
   A label is converged if its energy and forces are finite, and its stress, when requested. There's
   no force limit, because large forces are often real and the student needs them. Use the training filters,
   ``remove_high_forces_cut`` and ``remove_high_forces_std``, to keep outliers out of training while
   keeping them stored. A structure with an element the teacher wasn't trained on is marked
   unconverged with a reason. So is a charged or open-shell structure, for a teacher that assumes
   neutral singlets, as MACE does. UMA's ``omol`` task receives charge and multiplicity from each
   molecule's ``charge`` and ``mult`` metadata, which default to 0 and 1; a molecule whose electrons can't
   have that multiplicity, such as an odd-electron singlet, is marked unconverged. A periodic structure is
   marked unconverged for ``omol``, which was trained only on non-periodic structures, unless
   ``allow_periodic`` is ``true``. If one structure breaks a batch, ALF splits the batch and
   retries, so only that structure is lost.

Choosing a UMA task
   ``task`` picks the level of theory, and fairchem's
   `task notes <https://github.com/facebookresearch/fairchem/blob/main/docs/core/uma.md>`__ say what
   each suits. ``omol`` is for molecules and clusters, with charge and spin multiplicity. Its
   training data are all non-periodic, so fairchem advises caution with periodic systems, and ALF
   refuses them unless you set ``allow_periodic``. ``omat`` is for inorganic materials, ``omc`` for
   molecular crystals, ``odac`` for metal-organic frameworks, and ``oc20`` for catalysis. These
   periodic tasks take no charge or spin, so ALF gives them neutral structures only.

   The student must see the same structures as the teacher. A non-periodic student, with
   ``cell_key`` set to ``null``, can't learn a periodic teacher's labels, and a periodic student
   can't learn a cluster teacher's labels. Set the builder's ``periodic`` setting to match; see
   :doc:`builders`.

What's recorded
   Each label carries its ``label_source``: the teacher's name, package and version, checkpoint path
   and SHA-256, task, ``options``, data type, and units. ALF stores the distinct sources on each HDF5 shard, as its
   ``label_sources`` attribute, and ``alframework.tools.label_sources.read_label_sources`` reads them back.
   After each training, the ensemble directory gets ``label_sources.json``, listing the sources its data
   came from and any shards without a recorded source. Shards from before ALF used these names record
   ``label_provenance`` instead, and are still read.

Practical notes
   * Teacher labels are cheap, so sampling and training become the slow steps. Larger
     ``retraining.after`` and batch sizes than for QM usually make sense.
   * Choose a teacher trained on chemistry like yours. For example, MACE-MP is trained on materials,
     and MACE-OFF on organic molecules with a limited set of elements.
   * A student with a shorter cutoff than the teacher's reach can't reproduce it exactly.
   * Check each checkpoint's license. Some have restrictions, and data labeled with a teacher may be
     subject to its terms. ALF ships no model weights; see
     :ref:`fine-tuning-licenses` for where MACE and UMA models come from and their terms.
   * A worker uses its teacher from one thread at a time, because models such as MACE keep state
     between calls.

Your own teacher
   A loader is called as ``loader(settings, device)``, and returns an object with
   ``evaluate(atoms_list)``, which gives energies in eV and forces in eV/Å, in input order. It also
   needs ``package``, ``supported_numbers`` (a set of atomic numbers, or ``None``), and
   ``supports_charge_spin``. ``TorchSimTeacher`` wraps any TorchSim model in batches, and
   ``AseTeacher`` wraps any ASE calculator, one structure at a time; it resets the calculator before
   each structure, because ASE's result cache compares geometry but not the charge and spin in
   ``atoms.info``. Every teacher gets copies of the structures without their constraints, so a
   builder's ``FixAtoms`` doesn't zero any label's forces.

   To label stress, the loader declares ``supports_stress = True`` as an attribute of the loader
   function, which ALF checks at startup. When ``properties_list`` asks for stress, ``settings`` holds
   ``compute_stress`` set to ``true``, and ``evaluate`` returns each structure's stress as a third list,
   six values in eV/Å³ in ASE's Voigt order and sign. ``TorchSimTeacher`` and ``AseTeacher`` do this
   with ``stress=True``. An ``evaluate`` that returns the stress when it wasn't asked for, or leaves it
   out when it was, stops labeling with an error that names the loader.

Getting A Checkpoint
--------------------

Download each checkpoint once, on a machine with network access, and point ``checkpoint`` at the
local file.

**MACE.** With ``mace-torch`` installed, let MACE download its small MP model:

.. code-block:: bash

   python -c "from mace.calculators import mace_mp; mace_mp(model='small')"

MACE saves it under ``~/.cache/mace/``. Copy that ``.model`` file to where the configuration's
``checkpoint`` points, such as ``teachers/mace-mp-0-small.model``.

**UMA.** The weights are gated on Hugging Face, so the download needs your account. Only
the download does: compute nodes read the local file and never need a token.

1. Sign in at `huggingface.co/facebook/UMA <https://huggingface.co/facebook/UMA>`__ and accept the
   license. Access may need approval.
2. Create a read token at `huggingface.co/settings/tokens <https://huggingface.co/settings/tokens>`__.
   A fine-grained token needs "Read access to contents of all public gated repos you can access".
3. Use the Hugging Face CLI (``hf``) on a machine with network access, such as a login node.

   .. code-block:: bash

      hf auth login      # Paste the token. It is saved to ~/.cache/huggingface/token.
      hf auth whoami     # Check which account is logged in.
      hf download facebook/UMA checkpoints/uma-s-1p2p1.pt --local-dir teachers

   The checkpoint lands at ``teachers/checkpoints/uma-s-1p2p1.pt``. It is about 2.3 GB.

.. _teacher-student-check-qm:

Checking A Student Against QM
-----------------------------

A student can only be as good as its teacher, and its training metrics compare it with the teacher.
To measure it against QM, keep a few QM-labeled shards in their own directory, for example from a
short QM run on the same system. They must be in eV and eV/Å. Then add to the HIPPYNN configuration:

.. code-block:: json

   "h5_test_dir": "h5store_qm_test"

Each member then trains on all the teacher labels except its validation split, and its test metrics
in ``training_log.txt`` compare it with those QM labels. A relative path is taken from the master
directory. Keep this directory apart from ``h5_dir``, which the teacher's mixed-label check guards.

For a complete teacher run, see the teacher configuration of :doc:`../examples/simple_water`.

Next Steps
----------

* If the student matches the teacher but the teacher doesn't match QM, a student won't fix that.
  Fine-tune MACE or UMA on QM labels that ALF selects instead, and use the fine-tuned model
  directly; see :doc:`fine_tuning`.
* :doc:`batching` covers batch sizes for the teacher and for sampling.
* :doc:`units` lists the units each part of ALF uses.
