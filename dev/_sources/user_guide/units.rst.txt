Units And Property Conversion
=============================

Each ALF run chooses the units of its HDF5 training data. Keep the QM results,
HDF5 data, ML model, and sampler settings consistent. ALF can record your
declared stored units and check them before training.

ALF Data Path
-------------

For a normal active-learning iteration:

1. A QM task stores values in ``MoleculesObject.results``, in whatever units
   its engine reports.
2. ``properties_list`` in ``master_config.json`` selects which result keys are
   written to HDF5.
3. ``store_current_data(...)`` multiplies each saved property by the conversion
   factor in ``properties_list``. This is the only conversion ALF applies.
4. The trainers read the HDF5 values as they are. Training units are whatever
   the shards hold.
5. Samplers run dynamics in ASE units, using the trained model's energies and
   forces.

``properties_list`` Format
--------------------------

A molecular example labeled through ASE, which reports eV and eV/Å, uses factors of ``1.0``:

.. code-block:: json

   "properties_list": {
     "energy": ["energy", "system", 1.0],
     "forces": ["forces", "atomic", 1.0]
   }

A task that reports Hartree and Hartree/Bohr, such as a legacy ORCA task, converts to eV and eV/Å
with ``27.211386024367243`` and ``51.422067090480645`` instead.

Each property entry maps a parsed result to an HDF5 dataset:

.. list-table::
   :header-rows: 1
   :widths: 30 24 46

   * - JSON location
     - Example value
     - Meaning
   * - Property key
     - ``"energy"``
     - Property name expected in ``MoleculesObject.results``.
   * - First list entry
     - ``"energy"``
     - HDF5 dataset name written for ML training.
   * - Second list entry
     - ``"system"``
     - Property scope; see below.
   * - Third list entry
     - ``1.0``
     - Multiplicative conversion factor applied when writing the HDF5 dataset.

The property key and HDF5 dataset name are often the same, as in
``"energy": ["energy", ...]``, but they do not have to be. For example, a QM
task could store ``"SCF_energy"`` in ``MoleculesObject.results`` and write it
to an HDF5 dataset named ``"energy"``.

There are three scopes:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Scope
     - Shape
   * - ``system``
     - One value per structure, such as an energy or a dipole.
   * - ``atomic``
     - One value per atom, such as forces or charges.
   * - ``pair_atomic``
     - ``[pairs, atoms, 3]``, such as the nonadiabatic coupling vectors in
       :doc:`excited_states`.

ALF sorts atoms by atomic number before writing a shard, to match the sorted
``species`` and ``coordinates`` arrays. Atom-level values are reordered to
match, along the atom axis for both ``atomic`` and ``pair_atomic``.

Units Each Part Of ALF Uses
---------------------------

**QM tasks** store what their engine reports:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - QM task
     - Energies and forces
     - Usual factors
   * - Legacy ORCA and Q-Chem tasks
     - Hartree and Hartree/Bohr
     - ``27.211386024367243`` and ``51.422067090480645``, giving eV and eV/Å
   * - ASE calculators, including VASP, and ORCA and Q-Chem through ASE
     - eV and eV/Å, and stress in eV/Å³
     - ``1.0``
   * - PySEQM
     - eV and eV/Å
     - ``1.0``
   * - PySCF and GPU4PySCF (``pyscf_task``)
     - eV and eV/Å, and stress in eV/Å³
     - ``1.0``
   * - GPU4PySCF excited states
     - Converted to eV and eV/Å by the task. Dipoles stay in atomic units.
     - ``1.0``
   * - Foundation-model teachers
     - eV and eV/Å, and stress in eV/Å³
     - Must be ``1.0``. ALF stops at startup otherwise; see
       :ref:`qm-teacher-labeling`.

Through ASE, ORCA dipoles are in electron-Angstrom, unlike the legacy ORCA task's.
Moving a legacy ORCA run to ASE's ORCA calculator therefore changes units: set the
energy and force multipliers to ``1.0``, or the old conversion is applied a second
time, and check every other property. See :ref:`qm-ase-orca-qchem`.

**HIPPYNN models should be trained on eV and eV/Å.** ALF's HIPPYNN ASE
calculator declares its energies to be eV, and the batched sampling engines
take energies in eV and forces in eV/Å. A model trained on other units still
trains without error. But the samplers then run dynamics with every energy and
force scaled by the wrong factor.

**Stress is trained in eV/Å³**, ASE's unit and sign, by the HIPPYNN trainer and by every fine-tuning
family. See :ref:`qm-stress-labels`.

**Fine-tuning keeps the pretrained model's units.** MACE and UMA use eV and eV/Å, and so do HIPPYNN models
trained for ALF's samplers. Shards must hold the same units as the pretrained model, whatever the QM
engine; see :doc:`fine_tuning`.

**ANI models use Hartree.** If the QM task returns energies in eV, set the energy
multiplier in ``properties_list`` to ``0.03674932247495664`` to convert them to Hartree.

**Samplers** use ASE units: Ångström, eV, and time through ``ase.units.fs``.
``Escut`` and ``Fscut`` are compared with the model's predictions, so they are
in the training units, usually eV and eV/Å.

Units In Stored Shards
----------------------

New shards record the property mapping and conversion factors. To declare the
units after conversion, add ``label_units`` to the master configuration. Use
the stored HDF5 dataset names as keys, for example
``"label_units": {"energy": "eV", "forces": "eV/Å"}``.

HIPPYNN training and fine-tuning reject conflicting declarations for a target
and warn when a training round combines declared and unknown units. HIPPYNN
ground-state training and HIPPYNN, MACE and UMA fine-tuning stop at startup when
``label_units`` declares the energy or force dataset they read in anything but
eV and eV/Å (``eV``; ``eV/Å``, ``eV/A``, ``eV/Ang`` or ``eV/Angstrom``, in any case), or the stress
dataset they train on in anything but eV/Å³ (the same spellings followed by ``^3``, ``3``, ``**3`` or
``³``, such as ``eV/Å^3``). The same rule applies to the units each training shard declares, checked
before a round trains any member, and to the shards of an external ``h5_test_dir``, checked at
startup. Existing shards can still be read in place. Check the engine's raw units and
``properties_list``, since the declaration does not change the conversion.

What ALF Does Not Check
-----------------------

* ``label_units`` is optional. Without it, shards record only the property
  mapping, nothing compares units between shards, and nothing checks that a
  trainer gets the units it works in.
* A seed shard without declared units trains alongside declared ones with a
  warning, not an error. Seed shards must already be in the run's units.
* Apart from teachers, which record eV and eV/Å with their label source,
  nothing compares a conversion factor with the engine's units. Copying a QM
  config from an example that uses a different engine is the usual way to get
  this wrong.

Practical Checks
----------------

Use the QM test mode before launching a long run:

.. code-block:: bash

   python -m alframework --master master_config.json --test_qm

This writes ``qm_test.h5`` and prints both parsed QM values and HDF5 values
after conversion. Compare those numbers to the external QM output and the
units your ML model expects.

Before production runs, also check:

* ML config keys match the HDF5 dataset names in ``properties_list``.
* ``Escut`` and ``Fscut`` in sampler configs are in the training units.
* Custom ML calculators return eV and eV/Å, as ASE expects.
* Custom QM tasks document the units they place in
  ``MoleculesObject.results``.

Related Pages
-------------

* :doc:`configuration` for the master config structure.
* :doc:`qm_interfaces` for QM parser and task setup.
* :doc:`ml_interfaces` for ML data keys and sampler calculator setup.
* :doc:`samplers` for MLMD and reactive sampler thresholds.
