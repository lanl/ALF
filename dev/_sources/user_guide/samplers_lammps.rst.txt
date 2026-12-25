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

* **One LAMMPS run per trajectory.** ALF starts LAMMPS in a child process of the sampler worker, or in several MPI
  ranks (see `Cores, Threads And MPI`_), and drives it through LAMMPS's Python module. The LAMMPS library, and
  KOKKOS and MPI under it, can start only once per process, and a crash inside LAMMPS fails that trajectory instead
  of the sampler worker.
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
  the evaluator's member mean (with the Uncertainty-Driven Dynamics bias, when it is on), to 1e-3 eV (plus 1e-5 of
  the energy, for float32 sums over many atoms) and 1e-3 eV/Angstrom, so that both load the same models. The check
  rejects nonfinite values and runs before the thermostat, a well and your commands add forces.
* **Dynamics.** LAMMPS runs in ``units metal``; ALF converts its timestep, velocities and friction. With
  ``friction_per_fs: 0``, LAMMPS integrates at constant energy (``fix nve``); otherwise it adds a Langevin
  thermostat (``fix langevin``) that follows the temperature schedule, with ``fix momentum`` to remove the motion
  its random forces give the center of mass. As in the other engines, the center of mass is held at rest and
  ``kinetic_temperature_K`` counts 3N-3 degrees of freedom, unless ``FixAtoms`` anchors the structure: then the
  fixed atoms stay in place and each mobile atom counts three. LAMMPS runs in chunks between ALF's checks and keeps
  its state, including fixes such as metadynamics hills, from one chunk to the next.
* **Cells.** A periodic cell of any shape becomes LAMMPS's triclinic box, rotated so that its first vector lies
  along x, and reduced to the shortest equivalent cell vectors. ALF rotates positions, velocities and forces between
  the two frames, so frames and labels keep the structure's own cell and orientation.
* **Files.** When ``meta_dir`` is set, LAMMPS runs in the directory ``dynamics-<molecule id>`` in the task's
  metadata directory, which holds its log (``log.lammps``) and the files your commands write.

Requirements
------------

* LAMMPS's Python module, built as a shared library with Python ML-IAP (the ``ML-IAP``, ``ML-SNAP`` and ``PYTHON``
  packages), against the Python that the sampler workers use. On Linux, the conda-forge ``lammps`` package
  includes it for the CPU; :doc:`../getting_started/installation` shows how to build LAMMPS from source. Add the
  packages that your commands use, such as ``COLVARS`` or ``PLUMED``.
* The model package's ML-IAP interface. HIPPYNN members use HIPPYNN development. Named per-atom outputs,
  such as charges, need a development build whose ``MLIAPInterface`` takes ``atom_properties``. MACE members use MACE's
  ``LAMMPS_MLIAP_MACE``.
* For an NVIDIA GPU, LAMMPS built with KOKKOS's CUDA back end, and CuPy for the same CUDA version, which LAMMPS's
  ML-IAP bridge uses for the GPU's arrays.
* For an AMD GPU, LAMMPS built with KOKKOS's HIP back end, and ROCm builds of PyTorch and CuPy. LAMMPS's ML-IAP
  bridge must treat HIP arrays as GPU memory: if ``src/KOKKOS/mliap_data_kokkos.h`` in your LAMMPS sources sets
  ``dev(1)`` only under ``KOKKOS_ENABLE_CUDA``, add ``|| defined(KOKKOS_ENABLE_HIP)`` to that condition before
  building.
* Each trajectory, or each of its MPI ranks, uses one GPU.
* For KOKKOS on the CPU (``lammps.kokkos: true`` with ``device: "cpu"``), LAMMPS built with KOKKOS's OpenMP back
  end, or Serial for one thread. The back end is fixed when LAMMPS is built, so a GPU build of KOKKOS always runs
  on the GPU.
* For several MPI ranks per trajectory, LAMMPS built with MPI and ``mpi4py`` for the same MPI library, in the
  sampler workers' environment.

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
     - ``{"strategy": "single", "engine": "lammps"}``. Other strategies aren't supported. ``driver.threads`` sets
       the CPU threads of each trajectory, as in every engine (see `Cores, Threads And MPI`_).
   * - ``device``
     - ``"cpu"``, or a GPU as PyTorch names it, such as ``"cuda"`` or ``"cuda:0"``; ROCm builds of PyTorch use the
       same names for AMD GPUs. A GPU needs KOKKOS.
   * - ``friction_per_fs``
     - ``0`` for constant energy; otherwise the Langevin friction of ALF's thermostat.
   * - ``ase_calculator``, ``batched_calculator``
     - The evaluator for observations and the consistency check. It must load the same models as
       ``lammps.mliap_member``.
   * - ``MLMD_calculator_options``
     - Optional. A well (``well_params``) and Uncertainty-Driven Dynamics (``udd_bias_weight``,
       ``udd_bias_eps``), with the same formulas as the other engines.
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

Cores, Threads And MPI
----------------------

Each trajectory takes its CPU resources from the sampler worker that runs it, so they are set where the other
tasks' resources are, in the Parsl configuration.

* **Threads.** The model evaluation, and KOKKOS on the CPU, use as many threads as the sampler worker has: torch's
  default, which follows ``OMP_NUM_THREADS``. Parsl's ``cpu_affinity`` option of a ``HighThroughputExecutor``
  divides each node's cores between its workers and sets ``OMP_NUM_THREADS`` to each worker's share; a
  ``worker_init`` can also export it. ``driver.threads`` sets a number instead, for every engine. KOKKOS on the
  CPU uses those threads when LAMMPS is built with its OpenMP back end, and one thread with the Serial back end.
* **MPI ranks.** When the sampler executor runs in Parsl's MPI mode (an ``MPIExecutor``, or a
  ``HighThroughputExecutor`` with ``enable_mpi_mode=True``), each task's ``parsl_resource_specification`` sets its
  ranks, and Parsl gives the task the launcher command for them (``PARSL_MPI_PREFIX``). ALF starts LAMMPS under
  that command, so LAMMPS splits the box between the ranks. The master setting ``sampler_resource_specification``
  is the specification of every task on the sampler executor; builders run there too, and Parsl's MPI mode needs
  one for every task. Each rank loads the members; rank 0 also runs the observations.
* **GPUs.** Without MPI, a trajectory runs on the sampler's ``device``, and ALF hides the worker's other GPUs from
  LAMMPS. Under MPI, each rank uses one of the GPUs it sees, chosen by its rank on the node, so give the task one
  rank per GPU.

Threads help when one force evaluation is large enough to divide: a large model, or a large box. Small models on
boxes of a few hundred atoms, the size that labelers usually take, gain little from them, and running more
trajectories at once, with one or a few threads each, uses a node better. Ranks pay off for larger boxes, from a
few thousand atoms, where each rank's share of the box is much larger than the model's cutoff. Time a few steps of
your own models before choosing.

One trajectory per node, using all of its cores as threads (``parsl_configs.py``):

.. code-block:: python

   HighThroughputExecutor(label="alf_sampler_executor", max_workers_per_node=1, cpu_affinity="block", ...)

Four trajectories per node, each with a quarter of the cores: ``max_workers_per_node=4`` and
``cpu_affinity="block"``.

One trajectory over 32 MPI ranks on one node:

.. code-block:: python

   from parsl.executors import MPIExecutor
   from parsl.launchers import SimpleLauncher

   MPIExecutor(label="alf_sampler_executor", mpi_launcher="srun", max_workers_per_block=1,
               provider=SlurmProvider(..., nodes_per_block=1, launcher=SimpleLauncher()))

with, in the master configuration:

.. code-block:: json

   "sampler_resource_specification": {"num_nodes": 1, "num_ranks": 32}

Set ``driver.threads: 1`` with one rank per core, or fewer ranks with several threads each.

What It Supports
----------------

Supported:

* Ground-state models, including HIPPYNN models trained with electrostatics. LAMMPS finds their Coulomb pairs
  within ``r_coulomb_cut``, including periodic images, as ALF's training does for periodic data. With KOKKOS, which
  every GPU uses, these models run only for a finite molecule on one MPI rank; see
  `KOKKOS, GPUs And Multi-Layer Models`_.
* Finite molecules (in a shrink-wrapped box) and cells periodic along all three axes, of any shape, such as the
  slabs with vacuum that the surface builder makes.
* ``FixAtoms``, as in the TorchSim and ALCHEMI engines: the fixed atoms stay in place, and the constraint stays on
  the sampled frames.
* The density schedule (``end_dens``), which scales the cell and the atoms in it at each check, as in the other
  engines.
* Wells and Uncertainty-Driven Dynamics (``MLMD_calculator_options``), with the same formulas as the other
  engines. ALF sums each member's energy across MPI ranks before computing the spread. At or below
  ``udd_bias_eps``, the bias still contributes to total and per-atom energies while its force is zero.
* Models with several message-passing layers, on the CPU and the GPU (see `KOKKOS, GPUs And Multi-Layer Models`_).
* Any model with an ML-IAP interface, through ``lammps.mliap_member``.
* The CPU with threads or MPI ranks, KOKKOS on the CPU, and NVIDIA or AMD GPUs through KOKKOS, one per trajectory
  or per MPI rank.
* The sampler's uncertainty signals, acquisition and runtime screens, as with the other engines.

Not supported:

* ``driver.strategy`` other than ``single``: each task runs one trajectory.
* Barostats, and fixes that change the box: only the density schedule changes the cell, and a periodic box that
  changes otherwise fails the trajectory.
* Cells periodic along only some axes, and constraints other than ``FixAtoms``, such as ``FixCartesian``.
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
* ``alf_fixed`` and ``alf_mobile``: the atoms that ``FixAtoms`` holds, and the others (all atoms without it).
* ``alf_temperature``: the scheduled temperature in K, also without ALF's thermostat.
* ``alf_seed``: an integer seed for the trajectory.
* ``alf_dt_ps``: the timestep in ps.
* ``alf_run_dir``: the directory the sampler worker runs in, for input files such as a colvars file.
* ``alf_trajectory_dir``: the trajectory's directory, where LAMMPS runs.

Atom IDs follow the order of the input structure, starting at 1. Positions in LAMMPS are in its rotated frame
(see `How It Works`_), which is ASE's own frame for finite molecules and orthorhombic cells along the axes.

ALF refuses commands that set up or run the simulation itself: ``run``, ``rerun``, ``minimize``, ``clear``,
``units``, ``atom_style``, ``boundary``, ``read_data``, ``read_restart``, ``create_box``, ``create_atoms``,
``delete_atoms``, ``change_box``, ``pair_style`` and ``pair_coeff``. It also refuses fixes that change the box
(such as ``npt``, ``nph``, ``deform``, ``box/relax`` and ``press/berendsen``), since only ALF's density schedule
changes the cell, and fixes that integrate the atoms (such as ``nve``, ``nvt``, ``nvk`` and ``rigid``), since ALF
already does. Fixes that add or remove atoms, such as ``deposit``, ``evaporate`` and ``gcmc``, pass that check but
fail the trajectory at its next frame, since every frame needs the same atoms.

Other fixes run as commands, for example:

* Biases and enhanced sampling: ``fix colvars``, ``fix plumed``, ``fix spring``, ``fix restrain``,
  ``fix addforce``.
* Fields and walls: ``fix efield`` (see `Per-Atom Outputs`_ for the model's charges), ``fix wall/*``.
* Output: ``fix ave/time``, ``fix ave/atom``, ``fix print``, and computes, dumps and variables.

Each needs its package in the LAMMPS build. With KOKKOS on a GPU, a fix without a KOKKOS version still runs, but
LAMMPS copies the atoms' data to the CPU and back for it at each step, which slows the dynamics.

To hold atoms in place, give the structure a ``FixAtoms`` constraint. ``fix setforce`` alone doesn't hold them with
ALF's thermostat: its ``fix momentum`` moves every atom.

**Thermostats.** ALF's own thermostat is Langevin dynamics at the scheduled temperature (``friction_per_fs``), as in
the other engines. To use another, set ``friction_per_fs: 0``, so that ALF integrates at constant energy, and add a
thermostat that only changes the velocities. Give it ``v_alf_temperature`` as its start temperature, so that it
follows ALF's temperature schedule (LAMMPS then ignores the stop temperature, which must still be a number), and
apply it to ``alf_mobile``, so that atoms held by ``FixAtoms`` stay in place:

* ``fix temp/csvr``, stochastic velocity rescaling, samples the canonical ensemble with smaller changes to the
  dynamics than Langevin. It is the closest replacement for Nosé-Hoover, which LAMMPS provides only as an
  integrator (``fix nvt``).
* ``fix temp/rescale`` every step holds the kinetic energy at the target, which is close to constant
  kinetic-energy dynamics. ``fix nvk`` integrates its own equations of motion, so it isn't available.
* ``fix temp/berendsen`` relaxes the temperature smoothly, but doesn't sample the canonical ensemble.

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "friction_per_fs": 0,
     "lammps": {
       "commands": ["fix csvr alf_mobile temp/csvr v_alf_temperature 0.0 0.1 ${alf_seed}"]
     }
   }

Here ``0.1`` is the damping time in ps, in LAMMPS's ``metal`` units. For constant kinetic energy, the command is
``fix iso alf_mobile temp/rescale 1 v_alf_temperature 0.0 0.0 1.0``.

With a ``fix langevin`` of your own, leave its ``zero`` option at ``no`` and add
``fix com all momentum 1 linear 1 1 1`` for structures without fixed atoms. ``zero yes`` takes the same force from
every atom, whatever its mass, and heats small structures of mixed masses.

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
  Vector outputs, such as dipoles, keep the model's frame, which in a rotated triclinic cell is LAMMPS's.

ALF defines the custom ones with ``fix property/atom``. LAMMPS keeps them with the atoms, and atom-style variables,
dumps, computes and other fixes read them as ``d_<name>`` and ``d2_<name>[i]``.

Each value names a model output, such as ``"charges"``, or is ``{"output": ..., "reduce": ...}``, with
``"reduce"`` either ``"mean"`` (default) or ``"std"``, the spread over the members, and ``"columns"`` for arrays.
The spread is the population standard deviation, which divides by the number of members, as in ALF's other
ensemble spreads; HIPPYNN's own ensemble graphs use the sample standard deviation instead. Values are in the
model's own units: ALF doesn't convert them.

``"atom_energies"`` with ``"std"`` is the members' spread of each atom's energy, for any members.
Atom energies are each model's own division of its total energy among the atoms, so this spread
shows where the members disagree in a way that depends on that division; it isn't the spread of the forces or of
the total energy. Other outputs, such as charges, and their spread need members that compute them: HIPPYNN members
name outputs by ``db_name`` or node name, and need a HIPPYNN whose ``MLIAPInterface`` takes ``atom_properties``.

The values are written for the local atoms during the force evaluation, so fixes later in the same step, such as
``fix efield``, and computes, dumps and variables see the current values. Pair styles that read the charges of
ghost atoms don't. With ``fix efield`` and the model's charges, the field's force on each atom is its charge
times the field. When the charges change with geometry, the force from that change isn't included, so the
dynamics don't follow the gradient of an energy in the field. A model trained with electrostatics already includes
its Coulomb energy, so don't add a LAMMPS Coulomb pair style on top.

An applied field of 0.05 V/Angstrom along z on the model's charges, with the members' spread of each atom's charge
and energy available to computes and dumps as ``d_charge_std`` and ``d_energy_std``:

.. code-block:: json

   {
     "driver": {"strategy": "single", "engine": "lammps"},
     "device": "cpu",
     "lammps": {
       "atom_properties": {
         "q": "charges",
         "d_charge_std": {"output": "charges", "reduce": "std"},
         "d_energy_std": {"output": "atom_energies", "reduce": "std"}
       },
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
neighboring atoms that LAMMPS keeps around each process's atoms. LAMMPS has them in periodic cells, and whenever
MPI ranks split the box, also for a finite molecule.

* With KOKKOS, on the GPU or the CPU, LAMMPS exchanges those features between layers.
* Without KOKKOS, LAMMPS finds neighbors of ghost atoms through every interaction layer, so that the model computes
  the ghost features itself. Each member must report the required distance as ``ghost_neighbor_cutoff`` in Å,
  as ALF's HIPPYNN loader does. A local atom's energy can then depend on pairs centered on ghost atoms.
  ALF computes the ensemble mean or applies the uncertainty-driven dynamics (UDD) weights to all pair forces.
  Some LAMMPS versions apply pairs centered on ghosts and others skip them, so ALF applies those pairs itself. The
  global pressure includes them, and LAMMPS's per-atom stress doesn't.
* MACE models with more than one interaction layer only support the exchange, so they need KOKKOS, also on the CPU
  (``lammps.kokkos: true``).
* HIPPYNN models trained with electrostatics need the charges of ghost atoms too, and those depend on neighbors that
  the exchange doesn't cover. Without KOKKOS, ALF keeps ghost atoms out to ``r_coulomb_cut`` plus the network's cutoff
  times its number of layers. With KOKKOS, ALF refuses such a model in a periodic cell or on several MPI ranks, at
  startup if the ML configuration sets ``electrostatics_flag`` and ``cell_key`` and the sampler asks for KOKKOS or a
  GPU, and otherwise at the start of each trajectory. Use the TorchSim or ALCHEMI engine on a GPU, or LAMMPS on the
  CPU without KOKKOS.

ALF checks the LAMMPS build when it starts: KOKKOS on the CPU needs a CPU back end, more than one thread set by
``driver.threads`` needs its OpenMP back end, and ``q`` or ``d_<name>`` targets under KOKKOS need double
precision.

Other Models
------------

``lammps.mliap_member`` is the import path of a function ``(member_directory, device, outputs)`` that returns
one member's ML-IAP model. ALF provides two:

* ``alframework.ml_interfaces.hippynn.mliap.hippynn_mliap_member`` (the default), for HIPPYNN members that ALF
  trained. It reads the energy key each member was trained with.
* ``alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member``, for MACE members (``mace.model`` in each member
  directory, or ``mace_stagetwo.model`` when ``swa`` trained a second stage).

For another model, write a function that builds its package's ML-IAP model. Members other than HIPPYNN's need the
sampler's ``ase_calculator`` or ``batched_calculator`` for the same models, since the default evaluator loads
HIPPYNN members.

Report pair forces through ``data.update_pair_forces`` or its KOKKOS equivalent. Without KOKKOS, a member may add the
forces of pairs centered on ghost atoms to ``data.f`` itself. ALF then takes them from there and ignores any it also
reports for those pairs.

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
   A command changed the cell during the dynamics. Only the density schedule (``end_dens``) changes it.

``LAMMPS lost atoms during dynamics``
   A command added or removed atoms, such as ``fix deposit`` or ``fix evaporate``. Every frame needs the atoms
   the trajectory started with.

``The LAMMPS worker didn't connect`` or ``exited before connecting``
   LAMMPS, or its MPI launcher, didn't start. Under MPI, check that the launcher in ``PARSL_MPI_PREFIX`` runs in the
   sampler worker's environment, with ``mpi4py`` installed.

Related Example And API
-----------------------

* :doc:`../examples/periodic_polymer_lammps`: periodic polymer boxes with VASP labels, on CPUs or GPUs, dumping
  each atom's energy spread.
* :doc:`LAMMPS engine module <../api_documentation/alframework.samplers.engines.lammps>`
* :doc:`ML-IAP ensemble module <../api_documentation/alframework.ml_interfaces.mliap>`
* :doc:`HIPPYNN ML-IAP members <../api_documentation/alframework.ml_interfaces.hippynn.mliap>`
