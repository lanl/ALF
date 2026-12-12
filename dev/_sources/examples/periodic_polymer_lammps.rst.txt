Periodic Polymer With LAMMPS Dynamics
=====================================

This example learns amorphous polymer boxes with VASP labels and runs its MD in LAMMPS. The LAMMPS engine writes
each atom's ensemble energy spread, a per-atom uncertainty, into a dump file at every check, so you can see where
in a box the models disagree. The files are in ``examples/periodic_polymer_lammps``.

How It Runs
-----------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Stage
     - Task and settings
   * - Builder
     - ``polymer_builder_task``: four chains of polyethylene and methyl-capped poly(ethylene oxide), 3–6 repeat
       units each, packed into a periodic cubic box at 0.65–0.75 g/cm³, about 120–150 atoms and 11–13 Å across.
       ``conformers: 4`` and ``sweeps: 1000`` let the packing reach that density for every box.
   * - Sampler
     - ``mlmd_trajectories_task`` with ``"driver": {"strategy": "single", "engine": "lammps"}``: Langevin dynamics
       at 300–400 K in each box's fixed cell, up to 20 ps, checked every 100 steps (0.05 ps).
   * - QM
     - ``VASP_ase_calculator_task``: PBE with D3 dispersion (``ivdw: 12``) at the Γ point, 500 eV cutoff.
   * - ML
     - ``train_HIPPYNN_ensemble_task`` with ``cell_key: "cell"`` and two interaction layers, so the dynamics use
       LAMMPS's handling of ghost atoms for multi-layer models (see :doc:`../user_guide/samplers_lammps`).

Two configurations are provided:

``master_config.json``
   For GPU nodes: HIPPYNN trains four members, and each sampler runs LAMMPS on one GPU through KOKKOS
   (``mlmd_config.json``, ``"device": "cuda"``). On a GPU, per-atom outputs are arrays, so the energy spread is
   ``d2_energy_std`` with one column. ``parsl_configs.config_gpu`` runs VASP on CPU nodes and four samplers per
   GPU node.
``master_config_cpu.json``
   For CPU nodes: two members, and LAMMPS on the CPU (``mlmd_config_cpu.json``), where the energy spread is the
   vector ``d_energy_std``. ``parsl_configs.config_cpu`` runs everything on CPU nodes, with four samplers per
   node that each use a quarter of its cores as threads (``cpu_affinity="block"``).

Both evaluate the members at each check with ALF's own evaluator, so screening and acquisition work as with the
other engines. The LAMMPS block of the CPU sampler configuration is:

.. code-block:: json

   "lammps": {
     "atom_properties": {"d_energy_std": {"output": "atom_energies", "reduce": "std"}},
     "commands": ["dump spread all custom 100 energy_spread.lammpstrj id type x y z d_energy_std"]
   }

The boxes are packed somewhat below the density of a polymer melt, because the builder places rigid chain
conformers, and the LAMMPS engine keeps each box's cell fixed (see :doc:`../user_guide/samplers_lammps`).

Running
-------

Set ``QM_run_command`` in ``vasp_config.json`` to how your site starts VASP, such as ``srun vasp_gam``, and the
partitions and accounts in ``parsl_configs.py``. Then, from a copy of ``examples/periodic_polymer_lammps``:

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview
   python -m alframework --master master_config_cpu.json --test_qm
   python -m alframework --master master_config_cpu.json

Use ``master_config.json`` on GPU nodes. ``--test_builder`` writes the boxes to ``preview/structures.extxyz``,
for example:

.. code-block:: text

   mol-boot-0000000000  C38H84O10  132 atoms
   mol-boot-0000000001  C38H84O5  127 atoms

Reading The Energy Spread
-------------------------

Each trajectory runs in ``sampling_cpu/dynamics-<molecule id>/`` (``sampling/`` with the GPU configuration), which
holds LAMMPS's log and ``energy_spread.lammpstrj``. The dump lists each atom's ID, type, position and energy
spread in eV every 100 steps. Open it in OVITO or VMD and color the atoms by the last column to see which parts of
the box the models disagree on; the same frames' structures that cross the uncertainty thresholds go to VASP.
