# Clusters

## Where it is documented

- [First cluster run](https://lanl.github.io/ALF/dev/getting_started/first_cluster_run.html): layout, steps, and
  stopping and restarting.
- [Parsl](https://lanl.github.io/ALF/dev/user_guide/parsl.html): executors, templates, MPI codes, GPU executors,
  allocation rollover and release.
- [Running at scale](https://lanl.github.io/ALF/dev/user_guide/running_at_scale.html) and the
  [large_scale example](https://github.com/lanl/ALF/tree/development/examples/large_scale).
- [GPU sizing](https://lanl.github.io/ALF/dev/user_guide/gpu_sizing.html) and
  [monitoring](https://lanl.github.io/ALF/dev/user_guide/monitoring.html).
- Source: `alframework/tools/` (coordinator and tasks) and `alframework/benchmark/`.

## How a cluster run is laid out

The coordinator runs on a login or head node, inside `tmux` or `screen`, and submits Parsl blocks to the scheduler.
`parsl_configuration` in the master config names a Parsl configuration by import path, such as
`parsl_configs.config_1node` from a `parsl_configs.py` beside the configs. Its executors carry the labels tasks
need: `alf_QM_executor`, `alf_ML_executor` and `alf_sampler_executor` (which also runs builders), with optional
standby executors. `parsl_debug_configuration` gives the stage checks a smaller configuration.

## Choosing settings

- Accounts, partitions, walltimes and node counts are the user's; put them in their Parsl configuration or
  environment variables, never in shared files.
- `worker_init` must activate an environment with ALF and the run's dependencies on the compute nodes.
- `gpus_per_node` is shared by the ML and sampler executors.
- `python -m alframework.benchmark` suggests batch sizes and memory limits for the user's GPUs; see the GPU sizing
  guide.

## Common mistakes

- Submitting jobs before the stage checks pass locally or on a debug allocation.
- A `worker_init` that doesn't activate ALF's environment: jobs start, but tasks never run.
- Two coordinators in one run directory; ALF refuses the second.
- Treating a quiet coordinator as stuck: check the status file and the task counts first.

## How to check

`--check_config` binds tasks to executors and prints the capacity report without starting Parsl, so it runs on a
login node. During a run, the status file's `lifetime_failed_*` counters show which stage fails, and Parsl's logs
under `runinfo/` show scheduler and worker errors. Ask before submitting anything to the scheduler.
