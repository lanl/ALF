# Labeling

## Where it is documented

- [QM interfaces](https://lanl.github.io/ALF/dev/user_guide/qm_interfaces.html): every supported code, common
  fields, PySCF and GPU4PySCF, coupled cluster, staged ASE calculations, teachers, and how to add a code.
- [Teacher and student](https://lanl.github.io/ALF/dev/user_guide/teacher_student.html): labeling with a foundation
  model instead of QM.
- [Units](https://lanl.github.io/ALF/dev/user_guide/units.html) and
  [excited states](https://lanl.github.io/ALF/dev/user_guide/excited_states.html).
- Source: `alframework/qm_interfaces/`.

## Which labeler fits

| Need | `QM_task` |
| --- | --- |
| DFT for molecules or periodic cells, CPU or NVIDIA GPU | `alframework.qm_interfaces.pyscf.pyscf_task` |
| Excited states on an NVIDIA GPU | `alframework.qm_interfaces.pyscf.gpu4pyscf.gpu4pyscf_excited_state_task` |
| Any ASE calculator (ORCA, Quantum ESPRESSO, and others) | `alframework.qm_interfaces.ase.generic.ase_calculator_task` |
| Several ASE calculations on one geometry | `alframework.qm_interfaces.ase.workflow.ase_workflow_task` |
| Coupled cluster for molecules | `ase_calculator_task` with `alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator` |
| VASP | `alframework.qm_interfaces.ase.vasp.VASP_ase_calculator_task` |
| Semiempirical ground states | `alframework.qm_interfaces.pyseqm_interface.pyseqm_task` |
| Semiempirical excited states | `alframework.qm_interfaces.pyseqm_interface.pyseqm_excited_state_batch_task` |
| A foundation model as the reference (MACE, UMA) | `alframework.qm_interfaces.teacher_interface.teacher_batch_task` or `teacher_task` |

Q-Chem energies and forces go through `ase_calculator_task` with `ase.calculators.qchem.QChem`; the legacy task in
`alframework.qm_interfaces.legacy.qchem_DFT_interface` remains for other Q-Chem blocks and properties. Both read the
SCF energy, so they take Hartree-Fock and DFT methods only.

## Choosing settings

- The method, basis set or plane-wave cutoff, spin and charge are the user's scientific choices. Ask; don't pick.
- External programs need a command that works on the compute nodes, such as ORCA's `QM_run_command`.
- Label settings that change what a label means (VASP's dipole correction, for example) are recorded beside the
  shards, and a later run that would label differently is refused at startup.
- A teacher's labels inherit the teacher's level of theory and its errors; check a sample against QM.

## Common mistakes

- Wrong `properties_list` multipliers for the code's units.
- ORCA and Q-Chem label nonperiodic molecules only; a periodic builder needs a periodic code.
- GPU4PySCF needs NVIDIA GPUs.
- Blaming the QM settings for convergence failures that come from strained structures. Look at
  `--test_builder` output first, and raise the builder's minimum distance or lower its density.

## How to check

After checking the Parsl configuration and output paths, use `--test_qm` to build and label a sample.
This replaces `qm_test.h5` without adding training shards. Inspect the failing stage and the reason ALF
reports. With the ASE calculator task, check the program's input and output in its scratch directory.
Compare a label with a trusted calculation before scaling up.
