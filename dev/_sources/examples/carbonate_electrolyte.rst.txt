Carbonate Electrolyte
=====================

This example learns a lithium-ion battery electrolyte, LiPF₆ in a 1:1 mix of ethylene carbonate (EC) and
dimethyl carbonate (DMC), in periodic boxes. ``rdkit_condensed_phase_builder_task`` builds every molecule from
SMILES and packs the salt and solvents into a box, periodic DFT labels it, and a periodic HIPPYNN ensemble learns
from the labels. The files are in ``examples/carbonate_electrolyte``. A production profile labels with VASP on a
cluster; a local profile labels smaller boxes with PySCF on one machine.

How It Runs
-----------

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Stage
     - Production (``master_config.json``)
     - Local (``master_config_cpu.json``)
   * - Builder
     - 2 or 3 Li⁺/PF₆⁻ pairs in 13–14 Å boxes at 1.2–1.3 g/cm³ (``builder_config.json``)
     - 1 pair in 8.5–9 Å boxes at the same density (``builder_config_cpu.json``)
   * - Sampler
     - ``simple_mlmd_sampling_task``, 300–500 K, each trajectory's density drawn toward 1.1–1.4 g/cm³
       (``mlmd_config.json``)
     - ``simple_mlmd_sampling_task``, 300 K in a fixed cell, with low uncertainty cutoffs
       (``mlmd_config_cpu.json``)
   * - QM
     - ``VASP_ase_calculator_task``: PBE-D3(BJ), 650 eV, the Γ point (``vasp_config.json``)
     - ``pyscf_task``: PBE, GTH-DZVP with GTH pseudopotentials, at the Γ point (``qm_config_pyscf_cpu.json``)
   * - ML
     - ``train_HIPPYNN_ensemble_task`` with ``cell_key: "cell"``, 8 models (``hippynn_config.json``)
     - 2 small periodic models (``hippynn_config_cpu.json``)

``parsl_configs.py`` holds the Slurm profiles for production and ``config_local_cpu`` for the local run.

Building The Boxes
------------------

Each box draws a cell from ``cell_range``, one solute set from ``solute_molecule_options``, and a target density
from ``Rrange``. It places the solutes, then fills the box with solvent molecules, drawn by the weights in
``solvent_molecules``, until the density is reached, keeping atoms of different molecules at least ``min_dist``
apart. Every solute set is neutral as a whole and every solvent is neutral, so each salt is listed as a pair,
``"[Li+]", "F[P-](F)(F)(F)(F)F"``. RDKit has no geometry for phosphorus's six neighbors, so the builder sets the
fluorines of PF₆⁻ on an ideal octahedron. The same molecule ID and ``seed`` give the same box. See
:doc:`../user_guide/builders` for the builder's settings.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview_cpu

writes the boxes to ``preview_cpu/structures.extxyz`` with a ``report.json`` of their compositions and densities.
Because whole solvent molecules fill a small box, its density lands somewhat above or below the target.

Run Locally
-----------

The local profile needs ALF with RDKit (the ``topology`` extra), PySCF and HIPPYNN. From a copy of the directory:

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

PySCF labels a box in minutes on four threads, its ``num_threads``. The run labels 16 bootstrap boxes, trains the
first models, and samples until 20 labels are stored, retraining after every 4. Two small models trained on a few
labels disagree very little, even about geometries they describe badly. So ``Escut`` (0.1 eV) and ``Fscut``
(0.005 eV/Å) are set low enough that most trajectories reach a frame to label, and
``acquisition.distcut_frames`` ``"label"`` labels a frame whose atoms come closer than ``distcut`` instead of
discarding it. Set the cutoffs for your own models from the spreads their trajectories record; see
:doc:`../user_guide/acquisition`.

The VASP Settings
-----------------

Set the Slurm placeholders in ``parsl_configs.py`` and VASP's command and pseudopotentials for your site, then run
``master_config.json`` with the same steps. ``vasp_config.json`` is a starting point:

* ``encut`` 650 eV is about 1.3 times the largest default cutoff (ENMAX) of the PAW potentials used, ``Li_sv``
  among them, so labels across the sampler's range of cell volumes stay free of Pulay stress errors.
* ``kpts`` ``[1, 1, 1]`` with ``gamma`` labels every box at the Γ point alone, so a box the sampler compresses
  keeps the same mesh as the rest. VASP's Γ-only build, ``vasp_gam``, runs these labels faster than ``vasp_std``;
  see the VASP section of :doc:`../user_guide/qm_interfaces`.
* ``ivdw`` 12 adds Grimme's D3 correction with Becke–Johnson damping.
* ``free_energy`` is stored as the energy, consistent with the forces under Gaussian smearing; VASP's
  ``energy`` is kept as ``energyNonDiff``.

The production sampler draws each trajectory's final density from ``end_dens``, so the labels cover compressed
and expanded liquid as well as the starting density.
