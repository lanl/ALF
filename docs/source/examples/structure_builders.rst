Nanotube, Polymer And Metal Complex Builders
============================================

``examples/structure_builders`` contains configurations for previewing structures before an ALF run.
:doc:`../user_guide/builders` explains the settings.

.. list-table::
   :header-rows: 1
   :widths: 30 26 44

   * - File
     - Builder task
     - Builds
   * - ``nanotube_builder.json``
     - ``nanotube_builder_task``
     - Periodic carbon nanotubes of four chiralities, 8–15 Å repeats, 12 Å of vacuum around each.
   * - ``nanotube_builder_finite.json``
     - ``nanotube_builder_task``
     - Finite boron nitride tubes, 8–12 Å long, with hydrogen on every bond the cut breaks.
   * - ``nanotube_builder_decorated.json``
     - ``nanotube_builder_task``
     - Periodic carbon nanotubes with nitrogen substitutions, optional vacancies and methylamine ligands.
   * - ``polymer_builder.json``
     - ``polymer_builder_task``
     - Periodic boxes of three or four chains at 0.4–0.5 g/cm³: polyethylene, methyl-capped poly(ethylene oxide),
       and a random ethylene–propylene copolymer.
   * - ``polymer_cluster_builder.json``
     - ``polymer_builder_task``
     - Finite clusters of up to 150, 200 or 300 atoms, whole repeat units capped with hydrogen, cut from boxes of
       the same three polymers.
   * - ``metal_complex_builder.json``
     - ``metal_complex_builder_task``
     - Octahedral iron(II) with three bipyridine ligands or cobalt(III) with six ammonia ligands.
       Both use a singlet state.

The task paths start with ``alframework.builders``. The modules are ``nanotube_builder``,
``polymer_builder`` and ``metal_complex_builder``.

Preview Structures
------------------

From the example directory, with ALF installed:

.. code-block:: bash

   python preview.py

The script writes three structures per configuration to a neighboring ``.extxyz`` file.
The polymer builder and the decorated nanotube need RDKit (the ``topology`` extra).
For metal complexes, set ``architector_python`` in ``metal_complex_builder.json`` if Architector
uses a separate environment. See :ref:`Architector installation <architector-install>`. The script skips configurations
with missing optional imports and includes ``charge`` and ``mult`` in each frame that has them.

Use In An ALF Run
-----------------

Set the builder task from the table as ``builder_task`` and point ``builder_config_path`` at the file. Then choose a
sampler and labeler for the structures:

* **Periodic nanotubes** list ``vacuum_axes`` ``["a", "b"]``, so a k-point spacing gives one point across the tube.
  Keep their cell fixed during sampling: leave ``end_dens`` null.
* **Finite nanotubes** are nonperiodic, in a box with vacuum. A local-basis labeler (ORCA, Q-Chem, PySCF) is the
  usual choice. A plane-wave labeler needs a correction for the periodic images: VASP applies one by default, and
  Quantum ESPRESSO needs ``assume_isolated``.
* **Polymer boxes** are built at about half a typical polymer density, since rigid chains can't pack closer.
  Compress them during sampling with the sampler's ``end_dens``.
* **Polymer clusters** are finite, like finite nanotubes. Keep them together during sampling with a well potential
  (``well_params``), and leave ``end_dens`` null.
* **Metal complexes** are nonperiodic. Leave ``end_dens`` null and use a labeler
  that reads the charge and multiplicity, such as :ref:`ORCA <qm-ase-orca-qchem>`.
  Check the preview for charges +2 and +3 and multiplicity 1.
  Each entry requests a single result to limit preview cost. See :ref:`builders-metal-complex`.

For full polymer campaigns, see :doc:`polymer_clusters` and :doc:`periodic_polymer_lammps`.
