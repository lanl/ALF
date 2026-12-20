# Sampling

## Where it is documented

- [Samplers](https://lanl.github.io/ALF/dev/user_guide/samplers.html): the sampler tasks, the dynamics engines,
  uncertainty-driven dynamics, temperatures, runtime screens and GPU selection.
- [LAMMPS sampler](https://lanl.github.io/ALF/dev/user_guide/samplers_lammps.html).
- [Acquisition](https://lanl.github.io/ALF/dev/user_guide/acquisition.html): eligibility, ranking and selection,
  including adaptive NTK selection.
- [How active learning works](https://lanl.github.io/ALF/dev/getting_started/how_active_learning_works.html).
- Source: `alframework/samplers/` and `alframework/samplers/engines/`.

## Which sampler fits

| Need | `sampler_task` |
| --- | --- |
| One trajectory per task, ASE dynamics | `alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task` |
| Bias the dynamics toward model disagreement | `alframework.samplers.udd_sampling.simple_udd_sampling_task` |
| Many trajectories per task, a choice of engine, frame ranking | `alframework.samplers.batched_mlmd.mlmd_trajectories_task` |
| Reaction paths | `alframework.samplers.reactive_sampler.reactive_sampling` |

The docs call the first the single-structure sampler and `mlmd_trajectories_task` the multi-trajectory sampler.

## Choosing settings

- **Engine** (`driver.engine`, multi-trajectory sampler): `"ase"` (default), `"torchsim"`, `"alchemi"`, `"lammps"`,
  or an engine class of your own. TorchSim runs on CUDA and ROCm, ALCHEMI on NVIDIA CUDA, ASE anywhere including
  Apple MPS, and LAMMPS through ML-IAP with its own commands. The packed engines take a `batched_calculator`, such
  as `alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble`.
- **Temperatures and length.** Confirm the intended temperatures and trajectory length. `maxt` is in ps.
  By default a pair closer than `distcut` (Å) stops the trajectory and ALF discards that frame. With
  `acquisition.distcut_frames` set to `"label"`, `first_trigger` stops and labels the contact, while
  `final_frame` labels the first contact and runs the full trajectory.
- **Acquisition.** `Escut` (eV, total-energy spread) and `Fscut` (eV/Å) are the default cutoffs.
  Only the multi-trajectory sampler accepts `acquisition.selection`. See the acquisition guide for eligibility,
  score terms and selection modes.

## Common mistakes

- Cutoffs above the models' uncertainty: no frames are selected. Compare the recorded uncertainty with the
  cutoffs before changing anything else.
- Cutoffs far below it: every trajectory is selected at once. Common in early rounds; raise them if it persists.
- Rescaling the cell of slabs, nanotubes, quantum dots or structures with `FixAtoms`: set `end_dens` to `null`.
- A starting structure with an element absent from training.

## How to check

`--test_sampler` runs the builder once and one sampler task with the current model, which must already exist. Look
at the sampler metadata it writes, and compare the recorded uncertainties with the cutoffs.
