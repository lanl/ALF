QM Interfaces
=============

QM interfaces connect ALF to electronic structure engines. They receive
candidate structures from the sampler, run or parse a quantum-mechanical
calculation, and return labeled data for storage in ALF's HDF5 training sets.

Supported QM Packages
---------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Package
     - Associated interface
   * - `PySCF <https://pyscf.org>`__ and `GPU4PySCF <https://github.com/pyscf/gpu4pyscf>`__
     - ``alframework.qm_interfaces.pyscf.pyscf_task``, on CPU or GPU, for molecules and periodic
       cells. The default for new examples, since both are free and pip-installable. See
       :ref:`qm-interfaces-pyscf`.
   * - PySCF, coupled cluster
     - ``ase_calculator_task`` with ``alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator``,
       for MP2, CCSD and CCSD(T) energies and forces of molecules, with basis-set corrections; see
       :ref:`qm-coupled-cluster`.
   * - `ORCA <https://www.faccts.de/orca/>`__
     - ``alframework.qm_interfaces.ase.generic.ase_calculator_task`` with ASE's
       ``ase.calculators.orca.ORCA``; see :ref:`qm-ase-orca-qchem`. To repeat a calculation and check that
       it agrees, see :ref:`qm-ase-workflows`. The legacy tasks in ``legacy.orca5_interface`` remain for
       properties ASE doesn't read, such as quadrupoles.
   * - `VASP <https://vasp.at/>`__
     - ``alframework.qm_interfaces.ase.vasp.VASP_ase_calculator_task``; see `VASP`_.
   * - `Quantum ESPRESSO <https://www.quantum-espresso.org/>`__
     - ``ase_calculator_task`` with ASE's ``ase.calculators.espresso.Espresso``; see
       :ref:`qm-quantum-espresso`.
   * - `Amsterdam Modeling Suite <https://www.scm.com/>`__ (AMS)
     - ``ase_calculator_task`` with PLAMS for ADF, BAND and other AMS engines. See :ref:`qm-ams`.
   * - `Q-Chem <https://www.q-chem.com/>`__
     - ``alframework.qm_interfaces.legacy.qchem_DFT_interface.qchem_dft_calculator_task``, or
       ``ase_calculator_task`` with ASE's Q-Chem calculator for energies and forces; see
       :ref:`qm-ase-orca-qchem`.
   * - `PySEQM <https://github.com/lanl/PYSEQM>`__
     - ``alframework.qm_interfaces.pyseqm_interface.pyseqm_task`` for ground states.
       For excited states, see :doc:`excited_states`.
   * - `GPU4PySCF <https://pyscf.org/user/gpu.html>`__, excited states
     - ``alframework.qm_interfaces.pyscf.gpu4pyscf.gpu4pyscf_excited_state_task``
       for excited states, or for ground-state DFT with ``nroots: 0``. See :doc:`excited_states` and
       :ref:`configuration-property-names`.
   * - `ASE-supported calculators <https://docs.ase-lib.org/ase/calculators/calculators.html#supported-calculators>`__
     - ``alframework.qm_interfaces.ase.generic.ase_calculator_task``
   * - Foundation models, such as MACE and UMA
     - ``alframework.qm_interfaces.teacher_interface.teacher_batch_task`` or ``teacher_task``,
       to label with a model instead of QM. See :ref:`qm-teacher-labeling`.

When a QM engine already has a reliable ASE calculator, the generic ASE task is
usually the easiest integration route. Write a small QM config that identifies
the ASE calculator class, command, and calculator options, then let ASE handle
input writing, execution, and result extraction.

.. _qm-interface-extension-points:

How ALF Uses QM Interfaces
--------------------------

ALF uses QM code through a small set of master-configuration hooks:

QM task
   The ``QM_task`` field in ``master_config.json`` is an import string for the
   labeling task. ALF submits this task through Parsl on the
   ``alf_QM_executor`` executor.

QM configuration
   The ``QM_config_path`` field points to an engine-specific JSON file. This
   file usually contains the executable command, method settings, CPU count,
   input blocks, and any engine-specific options.

Scratch directory
   The ``QM_scratch_dir`` field controls where per-structure calculation
   directories are created. QM tasks typically create one subdirectory per
   ``MoleculesObject`` id.

Properties
   The ``properties_list`` field defines which properties ALF requests and how
   those properties are written to HDF5. It also records whether each property
   is system-level or atom-level and includes the unit conversion used when
   storing data. See :doc:`units` for how these multipliers are applied.

Batched labeling
   A ``batching`` block in the QM config labels several structures in one task,
   either natively or by job packing. See :doc:`batching`.

Common Configuration Fields
---------------------------

Master configuration
   These fields connect the ALF active-learning loop to a QM engine.

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Field
        - Meaning
      * - ``QM_task``
        - Import string for the labeling task.
      * - ``QM_config_path``
        - JSON file containing engine-specific QM settings.
      * - ``QM_scratch_dir``
        - Directory for per-structure QM input, output, and scratch files.
      * - ``properties_list``
        - Requested properties, HDF5 dataset names, property scope, and unit
          conversion factors.

QM configuration
   Exact fields differ by backend, but QM config files commonly include:

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Field
        - Meaning
      * - ``QM_run_command``
        - Executable or launch command used by the QM task.
      * - ``ncpu``
        - CPU count passed to engines or input writers when supported.
      * - environment file
        - Optional shell setup file, such as ``orca_env_file`` or
          ``qchem_env_file``.
      * - method/input blocks
        - Engine-specific method, basis, SCF, memory, k-point, and property
          settings.
      * - scratch/output paths
        - Backend-specific controls for where input, output, and restart files
          are written.

.. note::
   ALF does not choose a universally appropriate QM method, basis set,
   pseudopotential, dispersion correction, or charge / spin state setting for a
   workflow. These choices should be made explicitly in the engine-specific QM
   configuration and checked against the intended chemistry. For ORCA and
   Q-Chem, the method, basis, and property requests come from the configured
   input/rem blocks. The legacy ORCA generator uses a neutral singlet; the
   legacy Q-Chem task uses the molecule's ``charge`` and ``mult`` metadata,
   defaulting to 0 and 1, and so do ORCA and Q-Chem through ASE.

For HPC runs, the QM command and Parsl resource configuration must agree. For
example, an MPI VASP command such as ``srun -n 128 vasp_std`` should be paired
with an ``alf_QM_executor`` configuration that requests the matching nodes,
tasks, walltime, modules, and launcher behavior. See :doc:`parsl` for
practical resource examples.

.. _qm-stress-labels:

Stress Labels
-------------

To store the stress of periodic cells, add it to ``properties_list``:

.. code-block:: json

   "properties_list": {"energy": ["energy", "system", 1.0],
                       "forces": ["forces", "atomic", 1.0],
                       "stress": ["stress", "system", 1.0]}

ALF uses ASE's convention for every labeler: ``(1/V) dE/dε`` in eV/Å³, a positive value for a cell under
tension, stored as six values in Voigt order xx, yy, zz, yz, xz, xy. ASE calculators, PySCF and the
foundation-model teachers report it this way, so the multiplier is ``1.0``. The scope must be ``system``,
which ALF checks at startup.

Stress is defined only for cells periodic in all three directions. A run that requests it should build
only such cells: a label of a molecule, cluster or slab with a stress, or a stress of any other shape than
six values, is stored as a failed label, with the reason in ``qm_error``. Adding ``stress`` to the
``properties_list`` of an existing run changes the recorded ``label_properties``, so ALF stops before
writing labels next to shards that lack it.

The ML trainers read the stress only when asked to: see ``stress_key`` in :doc:`ml_interfaces` and
``stress_dataset`` in :doc:`fine_tuning`.

.. _qm-ase-calculators:

ASE Calculators
---------------

``ase_calculator_task`` labels with any ASE calculator. What follows applies to every
label made through ASE, including ORCA, Q-Chem, and VASP.

Configure ``ase_calculator_task`` as the QM task and include an
``ASE_calculator`` import string in the QM config:

.. code-block:: json

   {
     "QM_task": "alframework.qm_interfaces.ase.generic.ase_calculator_task",
     "QM_config_path": "my_qm_config.json",
     "QM_scratch_dir": "qm_scratch/"
   }

.. code-block:: json

   {
     "ASE_calculator": "ase.calculators.mycode.MyCode",
     "QM_run_command": "mycode_executable",
     "input": {
       "xc": "PBE",
       "basis": "def2-SVP"
     }
   }

Put the calculator's options in ``input``, or list them beside the ALF settings; a configuration can't
mix the two. ``ASE_calculator``, ``QM_run_command``, ``batching``,
``initial_magnetic_moments``, ``remove_scratch_on_success``, ``profile`` and ``kpoint_spacing_A_inv`` are
ALF settings, never calculator options, and ALF sets ``atoms``, ``directory`` and ``command`` itself, so
``input`` can't contain them. ``label`` may be a file name, without a directory.
Calculators that run in ALF's process, such as EMT, need no ``QM_run_command``.

ALF checks the configuration when the coordinator starts. For each label it then creates a fresh
calculator in a fresh scratch directory (moving one left by an earlier attempt to ``.previous-N``),
calculates on a copy of the molecule's geometry, and keeps only results from that calculation. A label
fails, and the molecule returns unconverged, when:

* the calculator sets ``converged`` to anything but ``True``;
* a requested property is missing, not numeric, the wrong shape, or not finite;
* the calculator moved the geometry.

A failed label records what went wrong in ``qm_error`` and ``qm_error_type``, and the step it happened
at in ``qm_failed_stage``. In a sequential batch the other structures keep their labels.

A good label records its ``label_source``: the task, the calculator, the ASE version, ``input`` and any
``initial_magnetic_moments``, but not ``QM_run_command``, which names a machine's paths. Storage writes
each distinct source onto the HDF5 shard, and training lists them in ``label_sources.json`` beside the
ensemble, so a shard or a model says which method labeled it. ``VASP_ase_calculator_task`` records the
same. ``pyscf_task`` and ``gpu4pyscf_excited_state_task`` record the task, the backend and package
versions, the functional, the basis (or a periodic cell's ``periodic`` settings), the density fitting,
integration grid and number of excited states, and the energy offset and its source; GPU4PySCF also
records its ground-state grid response and solvent settings. See :doc:`teacher_student` for how a
teacher uses these sources.

Every run records which labeler made its labels in ``alf_label_settings.json``, beside the shards.
``ase_calculator_task`` adds ``ase_method``: the ``ASE_calculator``, its options,
``initial_magnetic_moments`` and ``kpoint_spacing_A_inv``. Options that set only how a code runs are
left out: Q-Chem's ``np`` and ``nt``; ORCA's ``label`` and the ``%pal`` and ``%maxcore`` entries of
``orcablocks``; Quantum ESPRESSO's ``outdir``, ``prefix``, ``pseudo_dir``, ``wfcdir``, ``verbosity``,
``disk_io``, ``max_seconds``, ``iprint`` and ``title``. The record also omits AMS's ``runscript.nproc``
and every calculator's ``QM_run_command`` and ``profile``. A calculator of your own records all its
options. ``ase_workflow_task`` records the same for each stage, with its result mode and agreement
tolerances. ``VASP_ase_calculator_task`` records its
``input`` tags as ``vasp_method``, except those that set parallelization, start-up and output
(``ncore``, ``npar``, ``kpar``, ``lplane``, ``nsim``, ``nblock``, ``kblock``, ``lscalapack``,
``lscalu``, ``istart``, ``lwave``, ``lcharg``, ``lvtot``, ``lvhar``, ``laechg``, ``lelf``, ``lorbit``,
``nwrite``) and the spin and charge tags it records separately. ``pyscf_task`` adds its functional, basis, density fitting, auxiliary basis, grid level and
``periodic`` settings; ``gpu4pyscf_excited_state_task`` its functional, basis, charge, multiplicity,
density fitting, auxiliary basis, grid level, ground-state grid response and solvent; and the PySEQM
tasks their method and ``pyseqm_parameters``, without the SCF convergence settings. The PySCF tasks
and the PySEQM excited-state tasks also record ``energy_offset_eV``, the energy in eV subtracted from
every stored energy; leaving it out and setting its default, ``0``, record the same value. A restart
or a reloaded configuration that changes any of these is refused, so one label directory holds one
reference level and one energy reference. For a run recorded before ALF recorded the offset, the
offset in its shards' label sources is checked instead. A labeler's one-structure and batch tasks count as the
same labeler, so a change of batching mode is accepted. To label another way, start a separate
label directory.

Scratch directories are kept by default. With ``"remove_scratch_on_success": true``, ALF deletes a
molecule's scratch directory once its label has passed every check, with any earlier attempts at it that
were moved aside (``<molecule>.previous-N``); a failed label's directory is always kept for inspection. Turn it on for production runs whose calculators leave large files, such as VASP's
``CHGCAR`` and ``WAVECAR``.

.. _qm-ase-moments:

``initial_magnetic_moments`` gives a starting moment, in Bohr magnetons, for each element:

.. code-block:: json

   {"initial_magnetic_moments": {"Fe": 2.2, "Co": 1.6}}

ASE calculators take initial moments per atom, so a per-atom list such as VASP's ``magmom`` fits only one
structure size, while ALF labels structures of many sizes. ALF sets each atom's moment from its element
on the copy it calculates on, and elements left out start at zero. Calculators that read initial moments
from the atoms, such as VASP, then use them. A configuration can't give both this and ``magmom`` in
``input``, and ORCA, Q-Chem and AMS take the spin state from the multiplicity and refuse this setting.

Property names in ``properties_list`` must be the calculator's property names, such as ``energy`` and
``forces``; the first entry of each property gives the HDF5 dataset to store it in.

.. _qm-ase-profiles:

Profile-Based Calculators
~~~~~~~~~~~~~~~~~~~~~~~~~

Some ASE calculators, such as Quantum ESPRESSO, ABINIT, FHI-aims and Octopus, take a *profile*: the
program's command and the paths it needs, such as a pseudopotential directory. ALF builds the profile
for each label from ``QM_run_command`` and the options in ``profile``:

.. code-block:: json

   {
     "ASE_calculator": "ase.calculators.abinit.Abinit",
     "QM_run_command": "abinit",
     "profile": {"pp_paths": ["/path/to/pseudopotentials"]},
     "input": {"ecut": 400, "kpts": [2, 2, 2]}
   }

``profile`` takes the options of the calculator's profile class (``AbinitProfile`` here) other than the
command. ALF checks them when the coordinator starts. Like ``QM_run_command``, they name a machine's
paths, so the label source leaves them out. ORCA takes its profile through ALF's own ORCA settings
instead (see :ref:`qm-ase-orca-qchem`), and Quantum ESPRESSO adds the settings in
:ref:`qm-quantum-espresso`.

.. _qm-ase-orca-qchem:

ORCA And Q-Chem Through ASE
---------------------------

``ase_calculator_task`` runs ORCA and Q-Chem with ASE's own calculators, ``ase.calculators.orca.ORCA`` and
``ase.calculators.qchem.QChem``: ASE writes the input and reads the output. ALF adds checks of the
configuration at startup and supplies each molecule's charge and multiplicity. A subclass of either
calculator is treated as any other ASE calculator. Both label nonperiodic molecules, as single points.

ORCA
   This needs an ASE version that provides ``OrcaProfile``. A configuration:

   .. code-block:: json

      {
        "ASE_calculator": "ase.calculators.orca.ORCA",
        "QM_run_command": "/path/to/orca-or-wrapper",
        "input": {
          "orcasimpleinput": "EnGrad PBE def2-SVP TightSCF",
          "orcablocks": "%pal nprocs 4 end\n%maxcore 2000",
          "charge": 0,
          "mult": 1
        }
      }

   ORCA labels ``energy``, ``free_energy``, ``forces`` and ``dipole``. Forces need ``EnGrad``, and a run that
   doesn't end with ORCA's normal-termination line fails. ``orcasimpleinput`` must name the method and basis,
   and can't request an optimization, dynamics or a scan; coordinates come from the molecule, so
   ``orcablocks`` can't contain a ``coords`` block. Set cores with ``%pal`` and match them to the QM
   executor's resources.

   ``QM_run_command`` is the ORCA executable, or a wrapper script that ends with
   ``exec /path/to/orca "$@"``; ASE adds the input file name and captures the output. It can't contain
   ``source``, redirection or ASE's ``PREFIX`` placeholder, so load modules in the executor's ``worker_init``
   or in the wrapper. See `ASE's ORCA documentation <https://docs.ase-lib.org/ase/calculators/orca.html>`__.

Q-Chem
   ASE's Q-Chem calculator labels energies and forces:

   .. code-block:: json

      {
        "ASE_calculator": "ase.calculators.qchem.QChem",
        "QM_run_command": "/path/to/qchem-wrapper PREFIX.inp PREFIX.out",
        "input": {"method": "pbe", "basis": "def2-svp", "nt": 4}
      }

   ``QM_run_command`` is the whole command, with ASE's ``PREFIX`` placeholders and any launch flags; it is
   used as written. Without it, ASE builds its usual command from ``np`` and ``nt``. This is not the
   command form of the legacy Q-Chem task, so its wrappers can't be reused unchanged. ``jobtype`` may be
   ``SP`` or ``FORCE``; leave it out and ASE chooses ``FORCE`` when forces are requested. Other ``$rem``
   values follow ASE's conventions, usually strings. For other Q-Chem blocks and properties, use the legacy
   task. ASE reads the SCF energy and the SCF gradient, so ``method``, ``exchange`` and ``correlation``
   must give a Hartree-Fock or DFT energy: MP2 and its variants, coupled cluster, configuration
   interaction beyond CIS, ADC, EOM, RPA, CASSCF, double hybrids and an excited state's gradient
   (``cis_state_deriv``) stop at startup. The legacy task refuses the same methods in ``rem``.

   ASE asks Q-Chem to keep the molecule's orientation with ``SYM_IGNORE``. A Q-Chem version that rotates the
   molecule anyway gives forces in another frame, and ALF marks such a label unconverged; add
   ``"no_reorient": "true"`` to ``input``.

Charge, spin and units
   ALF copies the molecule's ``charge`` and ``mult`` metadata into the atoms given to the calculator; the
   configured ``charge`` and ``mult`` (``multiplicity`` for Q-Chem) apply when a molecule has none, and
   otherwise 0 and 1. Both must be integers, and the multiplicity positive. The multiplicity must also suit
   the electrons, the atomic numbers' sum minus the charge: ``mult - 1`` unpaired electrons, no more than
   there are and of the same parity. The PySCF and coupled-cluster labelers, the teacher and the defect
   builders apply the same check. The label's metadata records the charge and multiplicity used, so the
   shard stores the same state as the calculation.

   Quantum ESPRESSO and AMS apply the charge and multiplicity too, as does
   ``VASP_ase_calculator_task``. ASE's other calculators ignore ``atoms.info``, so they refuse a structure
   with a charge other than 0 or a multiplicity other than 1, rather than label it in the wrong state.
   VASP in ``ase_calculator_task`` or a workflow stage runs the state its ``input`` sets; see `VASP`_.
   Calculators from other packages get both values in ``atoms.info`` and read them there, if at all.

   ASE gives energies in eV and forces in eV/Angstrom, so their multipliers in ``properties_list`` are
   ``1.0``:

   .. code-block:: json

      {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}

   ORCA dipoles are in electron-Angstrom about the coordinate origin: ASE moves ORCA's center-of-mass dipole
   there, which matters for charged molecules. The legacy ORCA task reports dipoles differently.

   **Changing a legacy ORCA run's task to this one also changes its units.** The legacy task's Hartree and
   Hartree/Bohr multipliers would convert ASE's results a second time: set them to ``1.0``, drop properties
   ASE doesn't read, and start in new output directories. For quadrupoles and Hirshfeld charges, keep the
   legacy task.

PySCF and GPU4PySCF
   ``pyscf_task`` and ``gpu4pyscf_excited_state_task`` call their calculators directly, with their own state
   names, gaps, energy offsets, periodic stress and GPU checks; use them rather than ``ase_calculator_task``
   with ``PySCFCalculator``.

Before a production run, label one structure with ``--test_qm`` on the installation you'll use, and check
the method, state, units and properties against the program's own output.

.. _qm-ase-workflows:

Several ASE Calculations On One Geometry
----------------------------------------

``alframework.qm_interfaces.ase.workflow.ase_workflow_task`` takes the same arguments as
``ase_calculator_task`` and runs a list of stages, each an ASE configuration as above with a ``name``, in
one QM worker. A Quantum ESPRESSO stage takes its ``profile`` and ``kpoint_spacing_A_inv`` as the single-step
task does:

.. code-block:: json

   {
     "result_mode": "last",
     "stages": [
       {"name": "guess", "ASE_calculator": "ase.calculators.orca.ORCA",
        "QM_run_command": "/path/to/orca-or-wrapper",
        "properties": ["energy"],
        "input": {"orcasimpleinput": "PBE def2-SVP TightSCF"}},
       {"name": "target", "ASE_calculator": "ase.calculators.orca.ORCA",
        "QM_run_command": "/path/to/orca-or-wrapper",
        "inputs_from_stages": [
          {"stage": "guess", "source": "orca.gbw", "destination": "guess.gbw"}
        ],
        "input": {"orcasimpleinput": "EnGrad PBE def2-TZVP TightSCF MORead",
                  "orcablocks": "%moinp \"guess.gbw\""}}
     ]
   }

Every stage runs on the original sampled geometry with a fresh calculator in
``<scratch>/<molecule>/<stage name>``. Stage names must be unique and usable as directory names. ALF validates
the workflow when the coordinator starts.

In ``last`` mode, ``inputs_from_stages`` declares files to pass on from earlier successful stages of the same
attempt. Give the source and destination as single filenames and use each destination once per receiving
stage. ALF places nonempty regular files before constructing the receiving calculator. The last stage to read
a file gets the file itself, moved without copying, so a large ``WAVECAR`` or ``CHGCAR`` isn't duplicated;
earlier readers get copies. Configure the receiving backend to read those files and check its output to
confirm it did so. A missing or unreadable file fails the label at ``<stage>:input_files``.

Each stage may set its own ``initial_magnetic_moments``. ``remove_scratch_on_success`` belongs to the
workflow, beside ``stages``, and removes the molecule's whole directory, with every stage, after a good label.

Every stage must succeed. Stages use the full ``properties_list`` by default. In ``last`` mode a preparatory
stage may request a subset via ``properties``. The final stage supplies the full training label.

``result_mode`` picks the label:

``last`` (the default)
   The final stage's results. See ``examples/staged_ase_qm`` for one-structure recipes for ORCA orbital warm
   starts and VASP charge-density restarts.

``mean_if_agree``
   Two or more identical independent stages using the full property list. The label is their mean if every pair
   agrees within ``agreement``, which gives the energy tolerance in eV and the force tolerance in
   eV/Angstrom:

   .. code-block:: json

      {"agreement": {"energy": 0.027211386024367243, "forces": 0.005142206709048065}}

   These are 1e-3 Hartree and 1e-4 Hartree/Bohr, the legacy ORCA double calculation's ``Ediff`` and
   ``Fdiff``. Every energy difference, and every force component's, must be below its tolerance, and the
   repeats' labels must have the same shapes. Agreement checks reproducibility. Two calculations can
   still agree on the wrong electronic state.

A failed stage stops the workflow and leaves the molecule unconverged. ``qm_failed_stage`` names the stage and
step, such as ``target:calculation``, and ``qm_workflow`` records each stage that ran: its name, calculator,
directory, convergence, declared inputs, and its electronic state or error. A retried structure's directory,
with all its stages, moves to ``.previous-N``. Sequential QM batching applies to whole workflows.

A good workflow label carries only what differs from label to label. Its ``label_source`` records the mode and
each stage's name, calculator, settings, properties and declared inputs, and for ``mean_if_agree`` the
tolerances; it is the same for every label, so each shard stores it once. For ``mean_if_agree``,
``qm_agreement_max_deviation`` gives the label's largest energy and force differences between repeats. Stage
directories follow from the stage names, ``<scratch>/<molecule>/<stage name>``.

VASP
----

.. note::

   New VASP configurations should use
   ``alframework.qm_interfaces.ase.vasp.VASP_ase_calculator_task``.
   The older ``alframework.qm_interfaces.legacy.vaspase_interface.VASPGenerator`` helper
   is deprecated and kept only for backward compatibility. For custom VASP-style
   workflows, prefer the generic ``ase_calculator_task`` whenever the engine can
   be represented as an ASE calculator.

ALF labels single points: it stores each label on the geometry it gave VASP.
So ``input`` must not move the ions: leave ``nsw`` unset or 0, or set
``ibrion`` to -1. ALF refuses other combinations at startup.

Set the top-level VASP QM option ``kpoint_spacing_A_inv`` to the maximum
reciprocal spacing in Å⁻¹. For each structure the task divides the
reciprocal vector lengths (including 2π) by this spacing and rounds up.
It writes a Γ-centered mesh. The cell must be periodic along all three axes, or
along none: a molecule in a box gets the Γ point alone.
Structure metadata ``vacuum_axes`` can list any of ``"a"``, ``"b"``, and
``"c"`` to use a single point along those cell directions. The surface builder
sets ``vacuum_axes`` to ``["c"]``, so one run can label both bulk cells and slabs.
The spacing is recorded in label provenance and the mesh is written to
``KPOINTS`` in the calculation directory.

Use either ``kpoint_spacing_A_inv``, a fixed ``input.kpts``, or VASP's
``input.kspacing``. The ALF spacing option also requires you to omit
per-structure ``kpoints``. The older ``slab_kspacing_A_inv`` option always
uses one point along ``c`` and requires ``c`` to be perpendicular to the slab plane.

Set the top-level VASP QM option ``slab_dipole_correction: true`` to apply
the dipole correction to neutral structures from the surface builder.
The task sets ``LDIPOL``, ``IDIPOL=3``, and ``DIPOL`` for each slab, using
the mass-weighted fractional position along ``c`` after unwrapping the
slab through its vacuum gap. The default is off. When enabling it, leave
these three INCAR tags and ``NELECT`` unset and use neutral electron counts.
The policy is recorded in label provenance.

VASP is always periodic, so a structure periodic in no direction, such as a
molecule or quantum dot in a box, is calculated as a periodic copy of its box,
and the stored structure keeps its own periodicity. It needs a full cell with
vacuum on every side; a structure periodic in only some directions is refused
before VASP starts.

Each calculation starts in an empty directory. One left by an earlier attempt at
the structure, with its ``CHGCAR`` and ``WAVECAR``, is moved to
``<molecule>.previous-N``. To start VASP from a charge density or orbitals, use a
workflow, described next.

For several VASP calculations per label, use ``ase.calculators.vasp.Vasp`` in the
stages of ``ase_workflow_task``. ``input`` then goes to VASP as it is, and none of the
ALF options above apply. The final stage's ``charge`` or ``nelect``, and ``nupdown``,
set the charge and multiplicity the label stores; without ``nupdown``, VASP finds its
own magnetization, and no multiplicity is stored. ALF doesn't pass a structure's own
charge or multiplicity to these stages. A structure whose state differs from the one a
stage's ``input`` runs fails before VASP starts. The same applies to
``ase_calculator_task``.

To label stress (see :ref:`qm-stress-labels`), VASP must compute the full stress tensor, which it does
for ``isif`` 2 or more; ``isif`` 1 gives only its trace. ``isif`` defaults to 0 with ``ibrion`` 0 or
``lhfcalc`` (hybrid functionals), and to 2 otherwise. With stress in ``properties_list``, ALF stops at
startup when ``input`` sets ``isif`` below 2, or leaves it unset with ``ibrion`` 0 or ``lhfcalc``. A
run that labels stress should build only bulk cells: VASP reports a stress for slabs and molecules in a
box too, and ALF stores those labels as failed.

Structures that are periodic in no direction, molecules and quantum dots in a
box, are corrected for their periodic images by default. For each such structure the
task sets ``LDIPOL``, ``IDIPOL=4`` and ``DIPOL`` at the middle of the cell,
and labels a copy with the structure's center of mass moved there; energies
and forces don't depend on where the molecule sits, and the stored geometry
is unchanged. The molecule must fit inside its cell around the middle, with
vacuum on every side. A charged molecule needs a cubic cell: VASP
`stops otherwise <https://www.vasp.at/wiki/index.php/LDIPOL>`__, so ALF refuses
it before VASP starts. Periodic cells and
slabs are left alone, so one run can label both, and the correction is
recorded in the provenance of the labels it applied to. Set
``molecule_dipole_correction: false`` to turn it off. An ``input`` that sets
its own ``ldipol``, ``idipol`` or ``dipol`` turns it off too, and setting
``molecule_dipole_correction: true`` beside those tags is an error.

Because these settings change the labels, ALF records the molecule correction,
the slab correction, the k-point spacing option with its value, and the ``ispin``,
``nupdown``, ``nelect``, ``charge`` and ``magmom`` tags of ``input`` with any
``initial_magnetic_moments`` in
``alf_label_settings.json``, beside the label shards. It refuses to start or
restart a run whose settings differ from the record, and a configuration
edited during a run that would change them is refused at reload, so the run
keeps its previous configuration. Label shards from before the record, such
as those from a run started with ALF main, which applied no correction, need the
molecule correction given explicitly: ``false`` keeps the new labels like the
old ones, and ``true`` corrects them from now on. A record written before ALF
recorded the slab correction and the spacing gains them at the next start.

Molecules usually label better and more cheaply with a local-basis code,
such as ORCA, Q-Chem or PySCF. Label them with VASP when
they must match periodic data at the same level of theory, such as
gas-phase references beside slabs.

A structure whose metadata has its own ``charge``, such as a dot from the
quantum dot builder, is labeled with that charge ahead of a configured
``input.charge``, as in ALF's other labelers. Such a structure can't also
set ``nelect`` or the deprecated ``net_charge``. A multiplicity other than
1 in its metadata sets ``ISPIN=2`` and ``NUPDOWN`` to the number of
unpaired electrons, and can't be combined with ``ispin: 1`` or another
``nupdown``; a multiplicity of 1 leaves the configured spin settings alone, but
can't be combined with a nonzero ``nupdown``. A structure's charge must be an integer.

``initial_magnetic_moments`` (see :ref:`above <qm-ase-moments>`) sets the starting
moments, and ASE then sets ``ISPIN=2`` for structures with a nonzero one. It can't
be combined with ``ispin: 1`` or ``input.magmom``.

A structure without its own charge or multiplicity is labeled with the state
``input`` sets, and its label stores that state, as ORCA and Q-Chem labels do:
the charge from ``charge``, or from ``nelect`` against the POTCARs' neutral
electron count, and the multiplicity ``nupdown`` + 1. ``input.charge`` must be
an integer and ``nupdown`` a nonnegative whole number. ``ispin: 2`` without
``nupdown`` fixes no multiplicity, so none is stored, and shards read the
default of 1. The slab dipole correction is recorded in the provenance of the
labels it applied to: slabs from the surface builder. A quantum dot also needs a
Γ-only mesh: leave ``kpts`` at ``[1, 1, 1]`` or unset, and don't set
``kspacing``, the slab spacing or the slab dipole options.

For VASP through the current ASE
interface, INCAR-style settings come from ``QM_config["input"]`` and ASE's
VASP calculator behavior. The deprecated legacy VASP helper is the exception
with ALF compatibility defaults documented further below.

With smearing, VASP's forces are derivatives of the free energy (``TOTEN``),
which ASE reports as ``free_energy``. ASE's ``energy`` is the σ→0
extrapolation. To keep training energies consistent with the forces, map
``free_energy`` to the ``energy`` dataset and keep ASE's ``energy`` as
``energyNonDiff`` for reference.

.. code-block:: json

   {
     "energy": ["energyNonDiff", "system", 1.0],
     "free_energy": ["energy", "system", 1.0],
     "forces": ["forces", "atomic", 1.0]
   }

Legacy Helper
~~~~~~~~~~~~~

``alframework.qm_interfaces.legacy.vaspase_interface.VASPGenerator`` is deprecated
and kept only for older imports. Do not start new configuration files from
``vaspase_interface.py``. It is unsupported for new workflows. Existing
users should migrate to
``alframework.qm_interfaces.ase.vasp.VASP_ase_calculator_task``
or the generic ``ase_calculator_task`` described above.

The legacy helper also applies ALF-specific VASP defaults before merging
user-provided ``vasp_options``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - VASP setting
     - Legacy default
   * - ``xc``
     - ``"pbe"``
   * - ``prec``
     - ``"Accurate"``
   * - ``ncore``
     - ``1`` unless ``vasp_options["ncore"]`` is provided.
   * - ``lreal``
     - ``"Auto"``
   * - ``nelm``
     - ``120`` unless ``vasp_options["nelm"]`` is provided.
   * - ``ivdw``
     - ``0`` unless ``vasp_options["ivdw"]`` is provided.

These are compatibility defaults from the old helper, not universal
recommendations for VASP calculations. In particular, users should be aware
that the legacy path sets ``LREAL = Auto`` by default; review this setting
when reproducing old calculations, comparing force labels, or migrating to
the ASE calculator interface. The old helper also maps ``vasp_options["kpoints"]``
to ASE's ``kpts`` option and falls back to atomic-number magnetic moments
unless ``magmom`` is provided.

.. _qm-quantum-espresso:

Quantum ESPRESSO
----------------

``ase_calculator_task`` labels with ``pw.x`` through ASE's ``Espresso`` calculator:

.. code-block:: json

   {
     "ASE_calculator": "ase.calculators.espresso.Espresso",
     "QM_run_command": "mpirun -np 16 pw.x",
     "profile": {"pseudo_dir": "/path/to/pseudopotentials"},
     "kpoint_spacing_A_inv": 0.25,
     "input": {
       "input_data": {
         "system": {"ecutwfc": 60, "ecutrho": 480, "occupations": "smearing", "degauss": 0.01},
         "electrons": {"conv_thr": 1e-8}
       },
       "pseudopotentials": {"X": "X.UPF", "Y": "Y.UPF"}
     }
   }

``pw.x`` settings go in ``input_data``, by namelist section, in any letter case, and ``pseudopotentials``
names a file in ``pseudo_dir`` for each element. ALF labels single points, so ``calculation`` must be ``scf`` or unset.
Hybrid functionals aren't supported, because ASE doesn't read the final energy ``pw.x`` prints for them. ALF stops at
startup when ``input_dft`` names one, and fails the label when the pseudopotentials set one.
For each structure, ALF adds:

* ``tprnfor`` when ``properties_list`` asks for forces, and ``tstress`` when it asks for stress;
* a Γ-centered mesh from ``kpoint_spacing_A_inv``, as for VASP: one point along each axis the builder
  lists in ``vacuum_axes``, and enough along the others to meet the spacing;
* the structure's own ``charge`` and multiplicity, when the builder gives them, as ``tot_charge``, and
  ``nspin: 2`` with ``tot_magnetization``. ``input_data`` can't set these to other values: a
  structure with ``mult`` 1 fails if ``tot_magnetization`` is configured as anything but 0. A
  structure without its own is labeled with the ``tot_charge`` and ``tot_magnetization`` that
  ``input_data`` sets, which must be whole numbers, and its label stores that charge and the
  multiplicity ``tot_magnetization`` + 1.

After each run, ALF reads ``pw.x``'s output and fails the label unless the run printed ``JOB DONE``,
holds exactly one SCF, which converged, and printed the structure ALF sent: the same elements in the
same order, the same cell, and the same positions modulo the cell. ASE would otherwise read the last
energy printed, converged or not.

A structure that is periodic in no direction is a molecule in a box: ``pw.x`` is still periodic, so its
cell must hold enough vacuum, and ALF uses the Γ point alone. Without ``kpoint_spacing_A_inv``, give
``kpts`` in ``input``, or leave it out for the Γ point.

``pw.x`` treats a charged molecule in a box as a periodic array of charges in a neutralizing background,
and a polar one as interacting with its images. To label isolated molecules, set ``assume_isolated`` in
``input_data``'s ``system`` section, for example ``"assume_isolated": "mt"`` (Martyna–Tuckerman), which
needs a box at least twice the molecule's extent in every direction. ALF leaves this setting to you,
since it applies to every structure the configuration labels.

ASE reads the total energy ``pw.x`` prints, which with smearing is the free energy the forces are
derivatives of, as both ``energy`` and ``free_energy``, in eV. Store it as ``energy``:

.. code-block:: json

   {
     "properties_list": {
       "energy": ["energy", "system", 1.0],
       "forces": ["forces", "atomic", 1.0]
     }
   }

``examples/periodic_water/master_config_espresso.json`` runs the periodic water example with
``qm_config_espresso.json``; set the pseudopotential directory and files for your library.

.. _qm-ams:

Amsterdam Modeling Suite Through ASE
-------------------------------------

Select ``alframework.qm_interfaces.ase.generic.ase_calculator_task`` in the master configuration.
Install the ``ams`` extra on the coordinator and QM workers. Set up AMS, including ``AMSBIN`` and
the license, in the workers' environment. Leave ``QM_run_command`` unset. Each label runs a
separate job under ``plams/ams`` in the molecule's scratch directory.

This QM configuration selects ADF for molecular single points through
`PLAMS's ASE calculator <https://www.scm.com/doc/plams/interfaces/amscalculator.html>`__.

.. code-block:: json

   {
     "ASE_calculator": "scm.plams.interfaces.adfsuite.ase_calculator.AMSCalculator",
     "input": {
       "settings": {
         "input": {
           "ams": {"Task": "SinglePoint"},
           "ADF": {"Basis": {"Type": "DZP"}, "XC": {"GGA": "PBE"}}
         }
       }
     }
   }

``input.settings`` holds the PLAMS job settings. Inside ``settings.input``, give an ``ams``
block and one engine block. ``Task`` defaults to ``SinglePoint``. ALF supplies ``System``,
including the geometry and charge. Use named settings in these blocks and ``ams.Properties``
so PLAMS writes every setting ALF adds. Omit ``Gradients`` and ``StressTensor`` from
``ams.Properties``. ALF requests them from ``properties_list``. For parallel execution, set
``settings.runscript.nproc`` to the number of processes available to one QM job.

**Restarts.** ALF compares PLAMS keyword names without regard to capitalization, including
in nested blocks and in existing label records. For example, ``Task`` and ``task`` name the
same setting. Give each keyword only once per block. If two spellings occur together,
the startup check reports the block and both values. Write the keyword alone as the JSON
key, without spaces. For example, use ``"EngineRestart": "A.rkf"``. ALF preserves the spelling of
file names and the order of repeated blocks. Changing either can change the method and
stops a restart. Changing ``settings.runscript.nproc`` alone is safe.

**Charge and spin.** For each of ``charge`` and ``mult``, ALF uses the molecule's metadata,
then ``atoms.info``, then the value alongside ``settings`` under ``input``. The defaults are 0
and 1. The charge already represents the whole structure, so ALF clears ASE initial atomic
charges on the calculation copy. ALF checks the electron count and records the state with
the label. Omit ``initial_magnetic_moments``.

For ``mult`` above 1, ALF sets ``Unrestricted`` and passes ``mult - 1`` as ADF's ``SpinPolarization``
or BAND's ``EnforcedSpinPolarization``. Omit these spin keys, ``Occupations``, ``IrrepOccupations``
and ``UnpairedElectrons`` from the engine block. Other engines, such as DFTB, require ``mult``
equal to 1 through this adapter.

**Properties and units.** Request ``energy`` (eV) and ``forces`` (eV/Å) in ``properties_list``
with multipliers of 1.0. PLAMS requests gradients for forces. ADF labels nonperiodic molecules
and reports an energy relative to its `reference fragments <https://www.scm.com/doc/ADF/Input/Results_Output.html>`__.
Keep different energy references in separate label directories. For a fully periodic cell and
an engine that provides stress, such as BAND, request ``stress`` (eV/Å³, system scope). PLAMS
returns the six components in ASE order ``xx, yy, zz, yz, xz, xy``. Failed jobs leave the
structure unconverged, with a diagnostic in ``qm_error``.

ADF must report full `SCF convergence <https://www.scm.com/doc/ADF/Input/SCF.html>`__.
Meeting only its secondary threshold can give a normal exit with a warning, which ALF rejects.
For BAND and DFTB, ALF checks the self-consistency flag when the engine reports one.

.. _qm-interfaces-pyscf:

PySCF And GPU4PySCF
-------------------

``pyscf_task`` runs DFT with PySCF on the CPU or GPU4PySCF on a GPU, one structure per task. It labels
molecules and periodic cells; ALF picks which from each structure's ``pbc``. The same calculation is
available outside ALF as an ASE calculator; see `Outside ALF`_.

Install PySCF with ALF's ``pyscf`` extra, ``pip install "alf[pyscf]"``; the ``full`` extra includes it too.
For the GPU, install GPU4PySCF and a CuPy build matching the QM workers' CUDA, for example
``pip install "alf[gpu4pyscf]"`` for CUDA 12, with a CUDA 12 toolkit's libraries on the workers'
library path (see :ref:`the installation note <gpu4pyscf-cuda-libraries>`). Each GPU QM worker must see
exactly one GPU; see :ref:`parsl-gpu4pyscf-workers`. GPU4PySCF runs on NVIDIA GPUs only: its kernels
are written for CUDA, and AMD support is an open request upstream (`gpu4pyscf#215
<https://github.com/pyscf/gpu4pyscf/issues/215>`__). On AMD GPUs, use PySCF on the CPU or another QM
code.

**Properties.** ``pyscf_task`` uses state names; see :ref:`configuration-property-names`:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Key
     - Meaning
   * - ``E0``, ``F0``
     - Ground-state energy (eV) and forces (eV/Å), for molecules and periodic cells. Store them as
       ``energy`` and ``forces`` for ground-state training and fine-tuning.
   * - ``E1``, ``F1``, ... and ``dE01``, ...
     - TDA excited states and gaps, for singlet molecules, with ``nroots`` excited states. See
       :doc:`excited_states`.
   * - ``stress``
     - Periodic stress in eV/Å³, in ASE's order and sign, ``(1/V) dE/dε``.

For ground-state labels:

.. code-block:: json

   "properties_list": {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}

.. _pyscf-electronic-state:

**Charge and spin.** Both ``pyscf_task`` and ``gpu4pyscf_excited_state_task`` resolve charge and
spin multiplicity independently. For each field, the first source that supplies it wins.

1. ALF molecule metadata (``charge``, ``mult``).
2. ASE ``atoms.info`` (``charge``, ``mult``).
3. QM configuration (``charge``, ``multiplicity``, defaulting to 0 and 1).

For example, if ALF supplies only ``mult`` and ASE supplies ``charge: 0``, the calculation uses
ALF's multiplicity and a neutral molecule even if the configured charge is nonzero. Invalid
values fail the label. ALF stores the resolved values in ``total_charge`` and ``spin_multiplicity``
for each structure.

**Settings,** in the QM configuration:

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Setting
     - Default
     - Meaning
   * - ``backend``
     - ``cpu``
     - ``cpu`` for PySCF, ``gpu`` for GPU4PySCF.
   * - ``xc``, ``basis``
     - ``pbe``, ``def2-svp``
     - Functional and, for molecules, basis set.
   * - ``ecp``
     - ``null``
     - Effective core potential for molecules, passed to PySCF: one name for every element that has it, such
       as ``"def2-svp"``, or a name per element, such as ``{"I": "def2-svp"}``. A basis set's name doesn't add
       the potential it was made for. The def2 sets need theirs from Rb on. Periodic cells use
       ``periodic.pseudo``.
   * - ``charge``, ``multiplicity``
     - ``0``, ``1``
     - Fallbacks for :ref:`charge and spin <pyscf-electronic-state>`. Open shells use UKS.
       Periodic cells must be neutral. A periodic structure's multiplicity is that of one cell, at any
       ``kpts``.
   * - ``density_fit``, ``auxbasis``
     - ``true``, ``null``
     - Density fitting for molecules.
   * - ``nroots``
     - ``0``
     - Number of TDA excited states, for molecules. ``0`` labels the ground state only.
   * - ``scf_conv_tol``, ``scf_max_cycle``
     - ``1e-10``, ``100``
     - SCF convergence. ``1e-8`` is usually enough for periodic cells.
   * - ``num_threads``, ``max_memory_mb``, ``verbosity``
     - ``1``, ``null``, ``0``
     - CPU threads, memory, and PySCF's output level.
   * - ``periodic``
     - see below
     - Settings for periodic cells.

The ``periodic`` block:

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Setting
     - Default
     - Meaning
   * - ``basis``, ``pseudo``
     - ``gth-dzvp``, ``gth-pbe``
     - Basis and pseudopotentials for periodic cells.
   * - ``kpts``
     - ``[1, 1, 1]``
     - k-point mesh. ``[1, 1, 1]`` is the Γ point.
   * - ``df``
     - ``multigrid``
     - How the Coulomb and exchange-correlation terms are computed: ``multigrid`` (Γ point only, fast,
       no stress on the CPU), ``fftdf`` (k-points and stress), or ``gdf`` (GPU only).
   * - ``ke_cutoff``
     - ``null``
     - Kinetic-energy cutoff in Hartree, for ``fftdf``; PySCF chooses one if unset.
   * - ``smearing_eV``
     - ``null``
     - Fermi smearing width. The energy is then the free energy ``E - σS``, whose gradient the forces
       are. Useful for metals, or when the SCF won't converge. An open-shell cell keeps the unpaired
       electrons its multiplicity asks for, since each spin has its own Fermi level.

For periodic cells, choose a functional without a dispersion suffix, such as ``pbe`` rather than ``pbe-d3bj``.
PySCF adds the dispersion to a periodic energy but leaves it out of the ``fftdf`` forces and of the stress, so the
labels would disagree with each other. Molecules, and ``multigrid`` cells on the CPU, have it in both energy and
forces.

What each backend gives. The GPU column follows GPU4PySCF 1.9's release notes:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Calculation
     - CPU (PySCF)
     - GPU (GPU4PySCF)
   * - Molecule, ground state, forces
     - Yes
     - Yes
   * - Molecule, excited states, forces
     - Yes, with ``density_fit: false``
     - Yes
   * - Periodic, forces at Γ
     - ``multigrid`` or ``fftdf``
     - ``multigrid``, ``fftdf``, or ``gdf``
   * - Periodic, forces with k-points
     - ``fftdf``
     - ``fftdf`` or ``gdf``
   * - Periodic, stress
     - ``fftdf``
     - Yes
   * - Periodic, excited states
     - No
     - No

For nonadiabatic couplings, optical properties, or implicit solvent, use ``gpu4pyscf_excited_state_task``;
see :doc:`excited_states`.

Each state gradient must contain one three-component vector per atom. Periodic stress must be a finite
3 × 3 tensor before conversion to ASE's six components. If the calculation fails or these checks fail,
ALF marks the structure unconverged, records ``qm_error`` and ``qm_failed_stage`` in its metadata, and skips
the label. Randomly packed structures with close contacts can have small gaps and fail
to converge. Prefer builder settings that keep atoms apart, such as a larger ``min_dist`` and a smaller
``shake``, to smearing.

Outside ALF
~~~~~~~~~~~

``alframework.qm_interfaces.pyscf.calculator.PySCFCalculator`` takes the same settings as keyword
arguments, and works anywhere ASE does:

.. code-block:: python

   from ase import units
   from ase.io import read
   from ase.md.verlet import VelocityVerlet
   from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator

   atoms = read("water_box.xyz")  # A periodic cell
   atoms.calc = PySCFCalculator(backend="gpu", xc="pbe", periodic={"df": "fftdf"})
   atoms.get_stress()
   VelocityVerlet(atoms, timestep=0.5 * units.fs).run(10)

Besides ``energy``, ``forces``, and ``stress``, it gives ``state_energies`` and ``state_forces`` for
excited states, through ``calc.get_property``. ``calc.metadata`` records the method, timings, and
versions. PySCF's own ASE calculator, ``pyscf.pbc.tools.pyscf_ase.PySCF``, needs a ready-made PySCF
method instead, and scales stress by one factor of the Bohr radius where three are needed.

When using ``PySCFCalculator`` or ``CoupledClusterCalculator`` directly with ASE, set a structure's
charge and spin multiplicity through ``atoms.info["charge"]`` and ``atoms.info["mult"]``.
Each takes precedence over the corresponding calculator setting. Changing either value triggers a
fresh calculation even at fixed geometry.

.. _qm-coupled-cluster:

Coupled Cluster With PySCF
--------------------------

``ase_calculator_task`` labels molecules with coupled cluster energies and analytic forces through
``alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator``. Each label is a composite: a base
term, such as CCSD(T) in a double-zeta basis, plus basis-set corrections. A correction is a cheaper method's
energy in a larger basis set minus its energy in a smaller one, and the forces combine the same way.
``examples/reactive_sampling/qm_config_uccsdt.json`` gives the UCCSD(T)/QZ\* composite of Allen et al.,
`J. Chem. Theory Comput. 2026, 22, 7286 <https://doi.org/10.1021/acs.jctc.6c00247>`__:

.. code-block:: json

   {
     "ASE_calculator": "alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator",
     "input": {
       "method": "ccsd(t)",
       "basis": "cc-pvdz",
       "corrections": [
         {"method": "ccsd", "basis": "cc-pvtz", "from_basis": "cc-pvdz", "max_force_eV_A": 5.0},
         {"method": "mp2", "basis": "cc-pvqz", "from_basis": "cc-pvtz", "max_force_eV_A": 1.0}
       ],
       "num_threads": 32,
       "max_memory_mb": 200000
     }
   }

That is, E = E(CCSD(T)/DZ) + [E(CCSD/TZ) − E(CCSD/DZ)] + [E(MP2/QZ) − E(MP2/TZ)], and likewise for the forces.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Meaning
   * - ``method``, ``basis``
     - The base term: ``"mp2"``, ``"ccsd"`` or ``"ccsd(t)"`` (default), and a PySCF basis set name
       (default ``"cc-pvdz"``).
   * - ``ecp``
     - Effective core potential for every term, as for ``pyscf_task`` (default ``null``).
   * - ``corrections``
     - A list of ``{"method", "basis", "from_basis"}``, each adding the method's energy and forces in
       ``basis`` minus those in ``from_basis``. ``max_force_eV_A`` refuses a structure whose correction has a
       larger force component.
   * - ``reference``
     - ``"unrestricted"`` (default), for any multiplicity, or ``"restricted"``, for singlets only.
   * - ``frozen_core``
     - Freeze the core orbitals in every correlated term (default ``true``).
   * - ``stability_max_follow``
     - How many times to follow a Hartree–Fock instability before giving up (default 10).
   * - ``max_spin_contamination_difference``
     - The largest difference in ⟨S²⟩ allowed between the basis sets (default 0.1); ``null`` turns the
       check off.
   * - ``restricted_check``
     - ``enabled`` (default ``true``), ``energy_window_eV`` (0.1) and ``max_force_difference_eV_A`` (1.0); see
       below.
   * - ``charge``, ``multiplicity``
     - Used when a structure's metadata has no ``charge`` or ``mult`` (defaults 0 and 1).
   * - ``scf_conv_tol``, ``scf_max_cycle``, ``cc_conv_tol``, ``cc_conv_tol_normt``, ``cc_max_cycle``,
       ``lambda_conv_tol``
     - Convergence settings for the Hartree–Fock, amplitude and lambda equations.
   * - ``num_threads``, ``max_memory_mb``, ``verbosity``
     - PySCF's threads and memory, and its log level.

**Reference.** Bond breaking and radicals need an unrestricted Hartree–Fock reference that breaks spin symmetry
where one exists. The labeler finds it by stability analysis and following:

* A singlet starts from restricted Hartree–Fock and moves to an unrestricted solution along any instability
  toward one.
* Internal instabilities of the unrestricted solution are then followed until it is stable.
* In each larger basis set, the labeler also starts from the base basis set's solution and keeps the lower of
  the stable solutions, so the basis sets describe the same state.

Each basis set's ⟨S²⟩ goes into the label's metadata.

**Filters.** Near a Coulson–Fischer point, where the unrestricted solution appears, the energy is continuous
but its derivative isn't, so forces there are unreliable, and the point can fall at slightly different
geometries in different basis sets. A structure is refused, and left unconverged with the reason in
``qm_error``, when:

* its ⟨S²⟩ differs between basis sets by more than ``max_spin_contamination_difference``;
* a correction's force has a component larger than its ``max_force_eV_A``;
* it is a singlet whose unrestricted reference broke spin symmetry, the restricted composite is lower or within
  ``energy_window_eV`` of it, and the two composites' forces differ by more than
  ``max_force_difference_eV_A``. Without forces, every such structure is refused.

The restricted check reruns the whole composite on restricted references, so it doubles the cost of
broken-symmetry singlets only.

**Cost.** Each method and basis set pair runs once, and CCSD and CCSD(T) in the same basis set share their
amplitudes. The gradients are PySCF's analytic MP2, CCSD and CCSD(T) gradients, which check their lambda
equations' convergence. They run on the CPU: GPU4PySCF has MP2 and CCSD energies but no coupled cluster or MP2
gradients. Correlated gradients in large basis sets need much memory, and PySCF writes its larger
intermediates to the molecule's scratch directory. Give each label a whole node, and set ``num_threads`` and
``max_memory_mb`` to match. PySCF's threads come from OpenMP, so check that the workers' PySCF build has it.

**Results.** ``energy`` and ``forces`` are in eV and eV/Å:

.. code-block:: json

   {
     "properties_list": {
       "energy": ["energy", "system", 1.0],
       "forces": ["forces", "atomic", 1.0]
     }
   }

The label's metadata lists each term's energy as ``cc_terms``, and each basis set's ⟨S²⟩, followed
instabilities and frozen orbitals as ``cc_references``. It also records the restricted check's result as
``cc_restricted_check``.

Coupled cluster labels are usually made for a selected subset of structures, to fine-tune a model trained on DFT;
see the coupled cluster section of :doc:`../examples/reactive_sampling`.

PySEQM
------

``pyseqm_task`` evaluates a batch of molecules in one call, and handles atom
sorting and padding internally. It has no single-structure form, so the QM config
must select ``"mode": "native"``:

.. code-block:: json

   {
     "method": "AM1",
     "scf_eps": 1e-8,
     "device": "cuda",
     "batching": {"mode": "native", "batch_size": 64}
   }

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``method``
     - Semiempirical method. The default is ``AM1``.
   * - ``scf_eps``, ``scf_converger``
     - SCF settings, passed to PySEQM. The defaults are ``1e-8`` and ``[2]``, Pulay DIIS.
       PySEQM has no DIIS for unrestricted solves, so without a ``scf_converger``, those use
       PySEQM's own default.
   * - ``pyseqm_parameters``
     - Optional extra PySEQM parameters, applied on top of these fields.
   * - ``device``
     - Torch device. The default is ``cpu``. For GPU labeling, place
       ``alf_QM_executor`` on GPU nodes.

PySEQM reports energies in eV and forces in eV/Angstrom. It doesn't support
periodic systems, and a molecule's ``charge`` and ``mult`` come from its metadata.
Both must be integers, with ``mult`` at least 1. Missing values default to 0 for
``charge`` and 1 for ``mult``.
Open-shell molecules (``mult`` other than 1) run unrestricted, with PySEQM's ``UHF``,
and singlets restricted, in separate solves, so a molecule's method doesn't depend on
its batch. A ``UHF`` that ``pyseqm_parameters`` sets applies to every molecule; since
PySEQM ignores ``mult`` without it, an open-shell molecule under ``UHF: false`` is
marked unconverged with the reason, as is one whose charge and multiplicity its
electrons can't have. A molecule whose SCF doesn't converge, or that can't be
labeled at all, such as a periodic one, is marked unconverged, and the rest of the
batch is kept.

Foundation-Model Teachers
-------------------------

A foundation model such as MACE or UMA can label structures in place of QM, so that a smaller
HIPPYNN student learns from it. Its settings, safeguards, and a walkthrough are in
:doc:`teacher_student`.

Legacy Interfaces
-----------------

These tasks write their programs' input and parse the output themselves. Prefer the ASE
tasks above for new runs; use these for properties ASE doesn't read.

ORCA Double Calculations
~~~~~~~~~~~~~~~~~~~~~~~~

``orca_double_calculator_task`` runs the same ORCA calculation twice and stores
the mean. A structure counts as converged only if both runs converge and agree
within the ``Ediff`` and ``Fdiff`` values in the QM config. The workflow task's
``mean_if_agree`` does the same through ASE; see :ref:`qm-ase-workflows`.

The ORCA tasks label nonperiodic molecules only. Each run first deletes the
``.log``, ``.engrad`` and ``_property.txt`` files an earlier attempt left in its
scratch directory, and counts as converged only if ORCA exits with status 0,
its log reports a converged SCF and a normal end, and every requested property
can be read. ``SCF_energy`` is the ``SCF Energy`` line of the property file.

Q-Chem Task
~~~~~~~~~~~

``qchem_dft_calculator_task`` runs ``QM_run_command`` with the scratch directory as its
last argument, from ``<scratch>/<prefix>/`` beside ``<prefix>.in``; the command must
print Q-Chem's output. ``qchem_env_file``, if set, is sourced with Bash first. A command
or environment that fails, or output missing a requested property or holding a nonfinite
value, gives an unconverged label with the reason in ``error``. With ``store_path`` set,
the output and error streams are kept there. The task reads the SCF energy and gradient,
so it refuses the methods the ASE Q-Chem labeler refuses, and it labels nonperiodic
molecules only.

Q-Chem rotates molecules to its standard nuclear orientation by default, and prints forces and multipole moments in
that frame. Add ``NO_REORIENT TRUE`` to ``rem`` to keep the structure's own. Where your Q-Chem version lacks it, use
``SYM_IGNORE TRUE`` (Q-Chem 5 and 6.0) or ``POINT_GROUP_SYMMETRY FALSE``. ALF compares the orientation Q-Chem prints
with the structure it sent, and a label with forces, a dipole or a quadrupole in another frame is unconverged. A
quadrupole, and the dipole of a charged molecule, also need the same origin.

.. _qm-interfaces-layout:

Module Paths
------------

The paths below start with ``alframework.qm_interfaces``.

``ase.generic``
   ``ase_calculator_task``, which labels with any ASE calculator.
``ase.orca``, ``ase.qchem``
   The checks and settings ``ase_calculator_task`` adds for ASE's own ORCA and Q-Chem calculators. See
   :ref:`qm-ase-orca-qchem`.
``ase.ams``
   The AMS job, electronic state and property requests for PLAMS. See :ref:`qm-ams`.
``ase.workflow``
   ``ase_workflow_task``, which runs several ASE calculations on one geometry. See :ref:`qm-ase-workflows`.
``ase.vasp``
   ``VASP_ase_calculator_task``.
``legacy``
   The older ORCA, Q-Chem and VASP interfaces, which write their programs' input and parse the output
   themselves: ``legacy.orca5_interface``, ``legacy.qchem_DFT_interface`` and ``legacy.vaspase_interface``.
``pyscf``, ``pyseqm_interface``, ``teacher_interface``
   PySCF and GPU4PySCF, PySEQM, and foundation-model teachers. ``pyscf.coupled_cluster`` holds the coupled
   cluster calculator; see :ref:`qm-coupled-cluster`.

Moved modules
   These modules moved into ``ase`` and ``legacy``. Their old paths still work, in configurations, imports
   and pickled objects, with a ``FutureWarning`` naming the new path; update configurations to the new
   paths. The tasks and classes keep their names.

   .. list-table::
      :header-rows: 1
      :widths: 50 50

      * - Old path
        - New path
      * - ``ase_calculator_interface.ase_calculator_task``, ``.fresh_scratch_directory``
        - ``ase.generic``, with the same names
      * - ``ase_calculator_interface.VASP_ase_calculator_task``
        - ``ase.vasp.VASP_ase_calculator_task``
      * - ``orca5_interface``
        - ``legacy.orca5_interface``
      * - ``qchem_DFT_interface``
        - ``legacy.qchem_DFT_interface``
      * - ``vaspase_interface``
        - ``legacy.vaspase_interface``

   A moved task behaves exactly as it did at its old path. Changing a legacy ORCA task to ``ase_calculator_task`` with ASE's
   ORCA calculator is a different interface, with different units; see :ref:`qm-ase-orca-qchem`.

.. _qm-interface-new-engine-template:

Adding New QM Engines
-----------------------------------

:doc:`extending` lists what a labeler is given and returns, and
``alframework.testing.check_labeler_task`` checks one in your own tests.

An engine that ASE supports needs no code of your own; see `ASE Calculators`_. For an
engine without an ASE calculator, write a labeler task; see :ref:`extending-labelers`.

QM Interface API Links
----------------------

You can link from this guide directly to API pages:

* :doc:`QM interfaces package API <../api_documentation/alframework.qm_interfaces>`
* :doc:`ASE calculator interface module <../api_documentation/alframework.qm_interfaces.ase.generic>`
* :doc:`AMS through ASE <../api_documentation/alframework.qm_interfaces.ase.ams>`
* :doc:`ORCA through ASE <../api_documentation/alframework.qm_interfaces.ase.orca>`
* :doc:`Q-Chem through ASE <../api_documentation/alframework.qm_interfaces.ase.qchem>`
* :doc:`ASE workflow task <../api_documentation/alframework.qm_interfaces.ase.workflow>`
* :doc:`VASP ASE task <../api_documentation/alframework.qm_interfaces.ase.vasp>`
* :doc:`ORCA interface module <../api_documentation/alframework.qm_interfaces.legacy.orca5_interface>`
* :doc:`QChem interface module <../api_documentation/alframework.qm_interfaces.legacy.qchem_DFT_interface>`
* :doc:`PySEQM interface module <../api_documentation/alframework.qm_interfaces.pyseqm_interface>`
* :doc:`PySCF interface module <../api_documentation/alframework.qm_interfaces.pyscf>`
* :doc:`PySCF ASE calculator <../api_documentation/alframework.qm_interfaces.pyscf.calculator>`
* :doc:`GPU4PySCF interface module <../api_documentation/alframework.qm_interfaces.pyscf.gpu4pyscf>`
* :doc:`Legacy VASP interface module <../api_documentation/alframework.qm_interfaces.legacy.vaspase_interface>`
* :doc:`Parsl execution guide <parsl>`

Related Examples
----------------

- ORCA through ASE: :doc:`../examples/simple_water`, :doc:`../examples/reactive_sampling`,
  :doc:`../examples/seeded_active_learning`, :doc:`../examples/fine_tuning`,
  :doc:`../examples/mace_fine_tuning`, and :doc:`../examples/uma_fine_tuning`. :doc:`../examples/il`
  repeats each ORCA calculation with ``ase_workflow_task``.
- VASP: :doc:`../examples/molten_salt` and :doc:`../examples/surface_training` use
  ``VASP_ase_calculator_task``, and :doc:`../examples/uo2` a VASP task of its own.
- PySCF: :doc:`../examples/periodic_water`, and ``simple_water``'s PySCF configuration.
- PySEQM: :doc:`../examples/acac_excited_pyseqm`.
- GPU4PySCF: :doc:`../examples/cpp_excited_gpu4pyscf`.
- A foundation-model teacher: :doc:`../examples/large_scale`.
