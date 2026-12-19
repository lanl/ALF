# Clusters, Hardware and Scaling

## Where it is documented

- [First cluster run](https://lanl.github.io/ALF/dev/getting_started/first_cluster_run.html): layout, steps, and
  stopping and restarting.
- [Parsl](https://lanl.github.io/ALF/dev/user_guide/parsl.html): executors, templates, MPI codes, GPU executors,
  sampler cores, allocation rollover and release.
- [Running at scale](https://lanl.github.io/ALF/dev/user_guide/running_at_scale.html) and the
  [large_scale example](https://github.com/lanl/ALF/tree/development/examples/large_scale).
- [Batching](https://lanl.github.io/ALF/dev/user_guide/batching.html),
  [GPU sizing](https://lanl.github.io/ALF/dev/user_guide/gpu_sizing.html) and
  [monitoring](https://lanl.github.io/ALF/dev/user_guide/monitoring.html).
- Source: `alframework/tools/` (coordinator and tasks) and `alframework/benchmark/`.

## How a cluster run is laid out

Choose a coordinator node allowed by the site's policy. Parsl can submit blocks to the scheduler.
The master setting `parsl_configuration` names a configuration by import path, such as `parsl_configs.config_1node`.
The [simple_water example](https://github.com/lanl/ALF/tree/development/examples/simple_water)
includes a Slurm template with site placeholders in `parsl_configs.py`. Match the task labels to the executors
`alf_QM_executor`, `alf_ML_executor` and `alf_sampler_executor` (which also runs builders).
Optional `alf_QM_standby_executor` and `alf_sampler_standby_executor` add lower-priority capacity.
See Allocation Rollover in the Parsl guide for long runs. Stage checks that start Parsl use
`parsl_debug_configuration` if provided and otherwise use `parsl_configuration`. Inspect the selected
configuration before launching.

## Which hardware runs what

| Piece | Runs on |
| --- | --- |
| ASE dynamics engine | Whatever its calculator supports, including Apple MPS |
| TorchSim engine | CPU, NVIDIA and AMD GPUs |
| ALCHEMI engine | CPU and NVIDIA GPUs; use TorchSim on AMD |
| LAMMPS engine | CPU threads or MPI ranks, KOKKOS on the CPU, or one GPU per trajectory or rank through KOKKOS: NVIDIA, or AMD with the one-line LAMMPS source fix in the [LAMMPS guide](https://lanl.github.io/ALF/dev/user_guide/samplers_lammps.html) |
| PySCF labels | CPU |
| GPU4PySCF labels | Exactly one visible NVIDIA GPU per QM worker. Set visibility before CUDA starts. |
| NTK scores | CUDA and ROCm through TorchSim, CUDA through ALCHEMI, CPU, and Apple MPS through ASE |

## GPUs and MPI

- **`gpus_per_node`** is the number of GPUs on each ML or sampler node. Sampler workers without a visibility mask
  spread over that many GPUs by worker rank. A visibility mask from the scheduler or Parsl takes precedence, and GPU
  numbers inside a worker are relative to it. A sampler's `device` setting chooses explicitly; see GPU Selection in
  the [samplers guide](https://lanl.github.io/ALF/dev/user_guide/samplers.html).
- **MPI QM codes**, such as VASP: see "MPI-Based DFT Codes" and "One QM Job Per Allocation" in the Parsl guide.
- **LAMMPS over MPI ranks**: the sampler executor runs in Parsl's MPI mode, and
  `sampler_resource_specification` in the master config gives each sampler task its ranks; see "Cores For Sampler
  Tasks" in the Parsl guide and the LAMMPS guide.

## Finding and easing the bottleneck

Find the slow stage first, with the [monitoring guide](https://lanl.github.io/ALF/dev/user_guide/monitoring.html):
the status file's task counts, the task timeline, the coordinator loop timing (`coordinator_loop_path`), and the
run report (`python -m alframework.tools.run_report RUN_DIR --out NEW_DIR` for a separate copy).

| Bottleneck | Settings to look at |
| --- | --- |
| QM labeling | `target_queued_QM`, the QM executor's blocks and workers, a standby QM executor, QM batching (batching guide) |
| Sampling | `parallel_samplers`, the multi-trajectory sampler with the TorchSim or ALCHEMI engine, sampler cores |
| Training | The multinode trainer, the `retraining` cadence, "Training With Many Labels" in the scaling guide |
| The coordinator | The `scaling` block in the scaling guide |

`target_queued_QM` and `parallel_samplers` are queue depths: they don't request nodes. The Parsl configuration's
blocks and workers set how many nodes and tasks run.

## Choosing settings

- Accounts, partitions, walltimes and node counts are the user's; put them in their Parsl configuration or
  environment variables, never in shared files.
- `worker_init` must activate an environment with ALF and the run's dependencies on the compute nodes.
- `python -m alframework.benchmark` suggests batch sizes and memory limits for the user's GPUs; see the GPU sizing
  guide.

## Common mistakes

- Submitting jobs before the stage checks pass locally or on a debug allocation.
- A `worker_init` that doesn't activate ALF's environment: jobs start, but tasks never run.
- Two coordinators in one run directory; ALF refuses the second.
- Raising `target_queued_QM` or `parallel_samplers` and expecting more nodes: change the executors' blocks too.
- Treating a quiet coordinator as stuck: check the status file and the task counts first.

## How to check

`--check_config` binds tasks to executors and prints the capacity report without starting Parsl, so it runs on a
login node. During a run, the status file's `lifetime_failed_*` counters show which stage fails, and Parsl's logs
under `runinfo/` show scheduler and worker errors. Ask before submitting anything to the scheduler.
