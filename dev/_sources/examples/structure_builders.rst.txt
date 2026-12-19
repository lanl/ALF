Nanotube And Polymer Builders
=============================

``examples/structure_builders`` holds starting configurations for the nanotube and polymer builders, to preview
their structures and to adapt for your own system. :doc:`../user_guide/builders` explains every setting.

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
   * - ``polymer_builder.json``
     - ``polymer_builder_task``
     - Periodic boxes of three or four chains at 0.4–0.5 g/cm³: polyethylene, methyl-capped poly(ethylene oxide),
       and a random ethylene–propylene copolymer.
   * - ``polymer_cluster_builder.json``
     - ``polymer_builder_task``
     - Finite clusters of up to 150, 200 or 300 atoms, whole repeat units capped with hydrogen, cut from boxes of
       the same three polymers.

The tasks are ``alframework.builders.nanotube_builder.nanotube_builder_task`` and
``alframework.builders.polymer_builder.polymer_builder_task``.

Preview Structures
------------------

From the example directory, with ALF installed:

.. code-block:: bash

   python preview.py

It builds three structures from each file and writes them to ``.extxyz`` files beside it, for a viewer. The polymer
builder needs RDKit (the ``topology`` extra); without it, the script skips the polymer files.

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

For a full campaign with these builders, see :doc:`polymer_clusters` and :doc:`periodic_polymer_lammps`.
