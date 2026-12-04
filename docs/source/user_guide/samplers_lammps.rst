LAMMPS Dynamics
===============

The ``lammps`` dynamics engine runs ALF's MLMD sampling in LAMMPS. The models still drive the dynamics, and ALF
still screens frames, scores their uncertainty, and sends them to the labeler. LAMMPS adds its own sampling
methods, such as metadynamics with ``fix colvars`` or ``fix plumed`` and applied electric fields with
``fix efield``. It can also read per-atom outputs of the models, such as charges or each atom's ensemble energy
spread, through its variables, computes, dumps and fixes.

This page describes how the engine works, what it needs, how to configure it, and what it does and doesn't
support. :doc:`samplers` describes the sampler settings that all engines share.

How It Works
------------

Select the engine in a ``mlmd_trajectories_task`` sampler with
``"driver": {"strategy": "single", "engine": "lammps"}``. Each sampler task then runs one trajectory in LAMMPS:

* **One LAMMPS process per trajectory.** ALF starts LAMMPS in a child process of the sampler worker and drives it
  through LAMMPS's Python module. The LAMMPS library, and KOKKOS and MPI under it, can start only once per
  process, and a crash inside LAMMPS fails that trajectory instead of the sampler worker.
* **Forces through ML-IAP.** LAMMPS evaluates the models with its ML-IAP Unified pair style
  (``pair_style mliap unified``), its interface for Python models. ALF turns each ``model-*`` member of the
  current model generation into an ML-IAP model with ``lammps.mliap_member``, and
  :class:`~alframework.ml_interfaces.mliap.MLIAPEnsemble` gives LAMMPS the members' mean energy and forces. The
  members must share their element list and cutoff.
* **Uncertainty from ALF's own evaluator.** At each check, ALF evaluates the members with the sampler's
  ``ase_calculator`` or ``batched_calculator``, as the other engines do, so screening, acquisition, uncertainty
  hooks such as NTK scores, and ``acquisition.force_atoms`` work the same way. Without either setting,
  ``alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble`` is used.
* **A consistency check at the start.** Before the dynamics start, ALF compares LAMMPS's energy and forces with
  the evaluator's member mean, to 1e-3 eV (plus one part in a million of the energy) and 1e-3 eV/Angstrom, so
  that both load the same models. The check runs before the thermostat and your commands add forces.
* **Dynamics.** LAMMPS runs in ``units metal``; ALF converts its timestep, velocities and friction. With
  ``friction_per_fs: 0``, LAMMPS integrates at constant energy (``fix nve``); otherwise it adds a Langevin
  thermostat (``fix langevin ... zero yes``) that follows the temperature schedule. The center of mass is held at
  rest, and the recorded ``kinetic_temperature_K`` counts 3N-3 degrees of freedom. LAMMPS runs in chunks between
  ALF's checks and keeps its state, including fixes such as metadynamics hills, from one chunk to the next.
* **Files.** When ``meta_dir`` is set, LAMMPS runs in the directory ``dynamics-<molecule id>`` in the task's
  metadata directory, which holds its log (``log.lammps``) and the files your commands write.

Requirements
------------

* LAMMPS's Python module, built as a shared library with Python ML-IAP (the ``ML-IAP``, ``ML-SNAP`` and ``PYTHON``
  packages), against the Python that the sampler workers use. On Linux, the conda-forge ``lammps`` package
  includes it for the CPU; :doc:`../getting_started/installation` shows how to build LAMMPS from source. Add the
  packages that your commands use, such as ``COLVARS`` or ``PLUMED``.
* The model package's ML-IAP interface. HIPPYNN members work with HIPPYNN 0.1.3 and later; named per-atom outputs,
  such as charges, need a HIPPYNN whose ``MLIAPInterface`` takes ``atom_properties``. MACE members use MACE's
  ``LAMMPS_MLIAP_MACE``.
* For a GPU, LAMMPS built with KOKKOS's CUDA back end, and one NVIDIA GPU per sampler worker. For KOKKOS on the CPU
  (``lammps.kokkos: true`` with ``device: "cpu"``), LAMMPS built with KOKKOS's OpenMP or Serial back end. The back
  end is fixed when LAMMPS is built, so a GPU build of KOKKOS always runs on the GPU.

Configuring The Sampler
-----------------------

A minimal sampler configuration, on the CPU with Langevin dynamics:

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "device": "cpu",
     "ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble",
     "translate_to_center": false,
     "dt": 0.5,
     "end_dens": null,
     "meta_dir": "sampling/"
   }

The temperature schedule, ``Ncheck``, the uncertainty thresholds and the runtime screens work as for the other
engines. The settings specific to this engine are:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Meaning
   * - ``driver``
     - ``{"strategy": "single", "engine": "lammps"}``. Other strategies aren't supported.
   * - ``device``
     - ``"cpu"``, or a CUDA device such as ``"cuda:0"``. A GPU needs KOKKOS.
   * - ``friction_per_fs``
     - ``0`` for constant energy; otherwise the Langevin friction of ALF's thermostat.
   * - ``ase_calculator``, ``batched_calculator``
     - The evaluator for observations and the consistency check. It must load the same models as
       ``lammps.mliap_member``.
   * - ``lammps.commands``
     - Optional. LAMMPS commands, run after ALF has set up the box, atoms, potential, integrator and thermostat,
       and before the dynamics. See :ref:`samplers-lammps`.
   * - ``lammps.atom_properties``
     - Optional. Per-atom outputs of the models, written into LAMMPS at every force evaluation. See
       :ref:`samplers-lammps-atom-properties`.
   * - ``lammps.mliap_member``
     - Optional. The import path of a function ``(member_directory, device, outputs)`` that returns one member's
       ML-IAP model (an ``MLIAPUnified`` object). The default is
       ``alframework.ml_interfaces.hippynn.mliap.hippynn_mliap_member``. See `Other Models`_.
   * - ``lammps.kokkos``
     - Optional. Run LAMMPS with KOKKOS. The default is on for a GPU and off for the CPU.

What It Supports
----------------

Supported:

* Ground-state models, including HIPPYNN models trained with electrostatics.
* Finite molecules (in a shrink-wrapped box) and fully periodic orthorhombic cells.
* Models with several message-passing layers, on the CPU and the GPU (see `KOKKOS, GPUs And Multi-Layer Models`_).
* Any model with an ML-IAP interface, through ``lammps.mliap_member``.
* The CPU, one NVIDIA GPU through KOKKOS, and KOKKOS on the CPU.
* The sampler's uncertainty signals, acquisition and runtime screens, as with the other engines.

Not supported:

* ``driver.strategy`` other than ``single``: each task runs one trajectory.
* ``MLMD_calculator_options``, so wells and Uncertainty-Driven Dynamics aren't available.
* A changing cell: the density schedule (``end_dens``) and barostats. ALF refuses fixes that change the box,
  and a periodic box that changes anyway fails the trajectory.
* Triclinic cells, cells periodic along only some axes, and constraints such as ``FixAtoms``.
* Excited-state sampling (``model_mode`` must be ``ground_state``).
* Fixes that integrate the atoms, since ALF already does (see :ref:`samplers-lammps`).

.. _samplers-lammps:

LAMMPS Sampling Methods
-----------------------

The sampler's ``lammps.commands`` run LAMMPS's own sampling methods during ALF's dynamics. ALF still evaluates the
unbiased members at each check, so screening and acquisition score the structures that the biased dynamics visit
with the models' own uncertainty.

The commands can use these groups and variables, which ALF defines first:

* ``alf_<element>``, such as ``alf_O``: a group of the atoms of that element.
* ``alf_temperature``: the scheduled temperature in K, also without ALF's thermostat.
* ``alf_seed``: an integer seed for the trajectory.
* ``alf_dt_ps``: the timestep in ps.
* ``alf_run_dir``: the directory the sampler worker runs in, for input files such as a colvars file.
* ``alf_trajectory_dir``: the trajectory's directory, where LAMMPS runs.

Atom IDs follow the order of the input structure, starting at 1.

ALF refuses commands that set up or run the simulation itself: ``run``, ``rerun``, ``minimize``, ``clear``,
``units``, ``atom_style``, ``boundary``, ``read_data``, ``read_restart``, ``create_box``, ``create_atoms``,
``delete_atoms``, ``change_box``, ``pair_style`` and ``pair_coeff``. It also refuses fixes that change the box
(such as ``npt``, ``nph``, ``deform``, ``box/relax`` and ``press/berendsen``), since frames keep the starting
cell, and fixes that integrate the atoms (such as ``nve``, ``nvt`` and ``rigid``), since ALF already does. To use
another thermostat, set ``friction_per_fs: 0``, so that ALF integrates at constant energy, and add one that
doesn't integrate the atoms itself, such as ``fix temp/csvr``, ``fix temp/berendsen`` or ``fix langevin``, as a
command that reads ``v_alf_temperature``.

Metadynamics with colvars, reading ``colvars.inp`` from the directory the sampler worker runs in:

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "lammps": {
       "commands": ["fix meta all colvars ${alf_run_dir}/colvars.inp output meta seed ${alf_seed}"]
     }
   }

.. _samplers-lammps-atom-properties:

Per-Atom Outputs
----------------

``lammps.atom_properties`` writes per-atom outputs of the models into LAMMPS at every force evaluation. Each key
names where the values go:

* ``q``: the atom charges. ALF then uses ``atom_style charge``.
* ``d_<name>``: one custom value per atom.
* ``d2_<name>``: ``columns`` custom values per atom. ALF flattens trailing model dimensions in row-major order.

ALF defines the custom ones with ``fix property/atom``. LAMMPS keeps them with the atoms, and atom-style variables,
dumps, computes and other fixes read them as ``d_<name>`` and ``d2_<name>[i]``.

Each value names a model output, such as ``"charges"``, or is ``{"output": ..., "reduce": ...}``, with
``"reduce"`` either ``"mean"`` (default) or ``"std"``, the spread over the members, and ``"columns"`` for arrays.
``"atom_energies"`` with ``"std"`` is the members' spread of each atom's energy, a per-atom uncertainty, for any
members. Other outputs need members that compute them: HIPPYNN members name outputs by ``db_name`` or node name.

The values are written for the local atoms during the force evaluation, so fixes later in the same step, such as
``fix efield``, and computes, dumps and variables see the current values. Pair styles that read the charges of
ghost atoms don't. With ``fix efield`` and the model's charges, the field's force on each atom is its charge
times the field; the force from charges that change with geometry isn't included. A model trained with
electrostatics already includes its Coulomb energy, so don't add a LAMMPS Coulomb pair style on top.

An applied field of 0.05 V/Angstrom along z on the model's charges, with each atom's energy spread available to
computes and dumps as ``d_energy_std``:

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "device": "cpu",
     "lammps": {
       "atom_properties": {"q": "charges", "d_energy_std": {"output": "atom_energies", "reduce": "std"}},
       "commands": ["fix field all efield 0.0 0.0 0.05"]
     }
   }

A two-class HIPPYNN head named ``scores`` can provide both scores for each atom. In this synthetic example, column
1 scores class A and column 2 scores class B. The atom variable ``v_class`` stores the winning class ID for
coloring. A tie selects class A.

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "lammps": {
       "atom_properties": {"d2_scores": {"output": "scores", "columns": 2}},
       "commands": [
         "variable class atom \"1+(d2_scores[2]>d2_scores[1])\"",
         "dump classes all custom 10 scores.lammpstrj id x y z v_class d2_scores[1] d2_scores[2]"
       ]
     }
   }

On the CPU, with or without KOKKOS, all three kinds of target work; with KOKKOS, LAMMPS must be built in double
precision, the default. On a GPU, ``atom_properties`` take only ``d2_<name>`` arrays: ALF writes them to the host
copy, so use them with atom-style variables and dumps rather than fixes or computes that run on the GPU. For one
value per atom on a GPU, use an array with ``"columns": 1``.

KOKKOS, GPUs And Multi-Layer Models
-----------------------------------

A model with several message-passing layers needs the features of ghost atoms, the periodic images and
neighboring atoms that LAMMPS keeps around each process's atoms.

* With KOKKOS, on the GPU or the CPU, LAMMPS exchanges those features between layers.
* Without KOKKOS, in periodic cells, LAMMPS finds neighbors of ghost atoms through every interaction layer, so that
  the model computes the ghost features itself. This needs members that report how far that reaches (HIPPYNN's
  do). The forces of pairs between ghost atoms count too: LAMMPS releases from late 2023 apply them, while
  22Jul2025 update 5 and later, and 30Sep2026, skip them, so ALF checks which at the first force evaluation and
  applies them only if LAMMPS didn't.
* MACE models with more than one interaction layer only support the exchange, so they need KOKKOS, also on the CPU
  (``lammps.kokkos: true``).

ALF checks the LAMMPS build when it starts: KOKKOS on the CPU needs a CPU back end, and ``q`` or ``d_<name>``
targets under KOKKOS need double precision.

Other Models
------------

``lammps.mliap_member`` is the import path of a function ``(member_directory, device, outputs)`` that returns
one member's ML-IAP model. ALF provides two:

* ``alframework.ml_interfaces.hippynn.mliap.hippynn_mliap_member`` (the default), for HIPPYNN members that ALF
  trained. It reads the energy key each member was trained with.
* ``alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member``, for MACE members (``mace.model`` in each member
  directory).

For another model, write a function that builds its package's ML-IAP model. Members other than HIPPYNN's need the
sampler's ``ase_calculator`` or ``batched_calculator`` for the same models, since the default evaluator loads
HIPPYNN members.

Troubleshooting
---------------

``log.lammps`` in the trajectory's directory
   LAMMPS's own messages, including errors from your commands. A failed trajectory's error message names it.

``LAMMPS and the observation evaluator disagree on the starting structure``
   ``lammps.mliap_member`` and the sampler's ``ase_calculator`` or ``batched_calculator`` loaded different models,
   or treat the structure differently. The message gives both energies and the largest force difference.

``LAMMPS's Python ML-IAP can't run in this Python``
   ``lammps.mliap`` imported without its loaders, which happens when LAMMPS can't attach to the running Python, for
   example a statically linked one. Use a Python with a shared ``libpython``, as LAMMPS was built against.

``lammps.commands can't use ...``
   The command sets up or runs the simulation, changes the box, or integrates the atoms. See
   :ref:`samplers-lammps`.

``A LAMMPS command changed the periodic box``
   A command changed the cell during the dynamics, which the engine doesn't support.

Related Example And API
-----------------------

* :doc:`../examples/periodic_polymer_lammps`: periodic polymer boxes with VASP labels, on CPUs or GPUs, dumping
  each atom's energy spread.
* :doc:`LAMMPS engine module <../api_documentation/alframework.samplers.engines.lammps>`
* :doc:`ML-IAP ensemble module <../api_documentation/alframework.ml_interfaces.mliap>`
* :doc:`HIPPYNN ML-IAP members <../api_documentation/alframework.ml_interfaces.hippynn.mliap>`
