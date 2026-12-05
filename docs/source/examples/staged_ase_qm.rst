Staged QM Labeling Through ASE
==============================

``examples/staged_ase_qm`` runs two fixed-geometry calculations on one QM worker when the second needs a file the
first produces. The first stage prepares an initial electronic state; the target stage gives the energy and forces
ALF stores. Both workflows use ``alframework.qm_interfaces.ase.workflow.ase_workflow_task``; see
:doc:`../user_guide/qm_interfaces` for how stages pass files.

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Workflow
     - Prepared input
     - Files for an ALF run
   * - ORCA orbital warm start
     - Small-basis orbitals in ``orca.gbw``
     - ``staged_master_config_fragment.json`` and ``staged_orca_qm_config.json``
   * - VASP spin-polarized label
     - Nonmagnetic charge density in ``CHGCAR``
     - ``staged_vasp_master_config_fragment.json`` and ``staged_vasp_qm_config.json``

Before You Run
--------------

Run in an environment that can launch your licensed QM program. The ORCA workflow labels H₂. The VASP workflow
labels a two-atom periodic bcc iron cell and needs the Fe PAW potential available to ASE.

Run One Structure
-----------------

From the repository root:

.. code-block:: bash

   python examples/staged_ase_qm/run_workflow.py orca --command /absolute/path/to/orca
   python examples/staged_ase_qm/run_workflow.py vasp --command /absolute/path/to/vasp_std

``--command`` takes the same program or wrapper the QM worker uses, and ``--scratch-dir`` chooses where the stages
run. The script prints the stage directories and the final energy and forces.

ORCA Orbital Warm Start
-----------------------

The ``guess`` stage converges a smaller-basis calculation. ALF moves its ``orca.gbw`` to ``guess.gbw`` in the
``target`` directory, which reads it with ``MORead`` and ``%moinp`` and then computes the larger-basis energy and
gradient. Check ``target/orca.out`` for the report that it read the guess, and for normal termination. Before
adopting a warm start in production, compare the two stages' combined cost and final state with a target-only
calculation.

VASP Spin-Polarized Label
-------------------------

The ``charge_density`` stage runs with ``ISPIN=1`` and writes ``CHGCAR``. The ``magnetic`` stage reads it with
``ICHARG=1``, starts its wavefunctions with ``ISTART=0``, and sets an initial moment on every Fe atom through
``initial_magnetic_moments``. Check ``magnetic/vasp.out`` for the report that VASP read ``CHGCAR``, and
``magnetic/OUTCAR`` for convergence and the final magnetization. The master fragment stores ASE's ``free_energy``,
which the forces are derivatives of, as the ``energy`` dataset.

Use In An ALF Run
-----------------

Merge the chosen master fragment into your run's master configuration and copy the QM configuration it names. Set
``QM_run_command`` for both stages, match resources to the QM executor, and keep the energy and force multipliers at
1.0. Run ``python -m alframework --master master_config.json --test_qm`` before starting the loop. Stage files stay
in the QM scratch directory; ``"remove_scratch_on_success": true`` beside ``stages`` deletes a structure's directory
once its label passes ALF's checks, and keeps a failed label's directory for inspection.
