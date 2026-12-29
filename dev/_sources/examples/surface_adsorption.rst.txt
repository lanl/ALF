Surface Builder
===============

``examples/surface_adsorption`` configures the surface builder alone, to preview slabs and adslabs before a run.
Its main configuration places CO near lead sites on a pseudocubic MAPbI₃(100) slab built from the Materials Project
cell ``mp-977013``: 96 substrate atoms plus CO, with 20 Å of vacuum. C–N, C–H and N–H distance cutoffs keep the
methylammonium ions intact during cleavage. :doc:`../user_guide/builders` explains every setting, and
:doc:`surface_training` connects the builder to labels and training.

Preview Structures
------------------

From the example directory, with ALF installed, build a few candidates and write them for a viewer:

.. code-block:: bash

   python - <<'PY'
   import json
   from ase.io import write
   from alframework.builders.surface_builder import build_surface

   with open("builder_config.json") as file:
       config = json.load(file)

   for mode in ("random", "binding_sites"):
       config["adsorbates"][0]["mode"] = mode
       candidates = [build_surface(f"preview-{i}", config).get_atoms() for i in range(5)]
       write(f"{mode}.extxyz", candidates)

   config.pop("adsorbates")
   write("bare.extxyz", build_surface("preview-bare", config).get_atoms())
   PY

The candidates use a fully periodic cell with a vacuum gap, centered along ``z``, and are starting points for
relaxation.

Other Builder Configurations
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - File
     - Builds
   * - ``builder_mp_materials.json``
     - Clean (100) slabs of four Materials Project perovskites under a 200-atom cap.
   * - ``builder_sweep.json``
     - A sweep of clean orthorhombic MAPbI₃ facets through ``max_miller: 1``, sampling the surviving facet
       families equally under a 300-atom cap. Families that fail the lattice bounds, atom cap or bond protection
       are reported and skipped.
   * - ``builder_materials.json``
     - Symmetric copper slabs carrying CO and clean MAPbI₃ slabs, two to one on average.

Facet symmetry, face symmetry and XYZ adsorbates need no extra installation. Adsorbates from SMILES need the
``topology`` extra; for example, ``{"smiles": "O", "anchor_indices": [0]}`` places water anchored at its oxygen,
with hydrogens counted against the atom cap. The example's ``README.md`` shows more previews and the overrides for a
compact slab from the orthorhombic cell.

Use In An ALF Run
-----------------

Set ``alframework.builders.surface_builder.surface_builder_task`` as ``builder_task`` and point
``builder_config_path`` at a configuration. Put the input geometries under the run's ``master_directory``, or use
absolute paths. Choose a labeler and sampler that support periodic cells and the system's elements, and keep the
cell fixed during sampling with ``end_dens`` null.

Structure Sources
-----------------

The ``mp-*.extxyz`` files are the Materials Project's conventional cells, unchanged. ``mapi_100K.extxyz`` is an ASE
conversion of a structure from the `Hybrid Perovskite Database, dataset 2900
<https://materials.hybrid3.duke.edu/materials/dataset/2900>`__, available under `CC BY 4.0
<https://creativecommons.org/licenses/by/4.0/>`__; the 100 K structure is from Weller et al., *Chem. Commun.*
**51**, 4180–4183 (2015), `doi:10.1039/C4CC09944C <https://doi.org/10.1039/C4CC09944C>`__.
