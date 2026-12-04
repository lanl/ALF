"""Parsl resources for the periodic polymer example with LAMMPS dynamics.

This file controls only runtime resources: scheduler partitions, accounts, walltimes and worker counts. It doesn't
change the system, the VASP settings, the models or the sampling. Replace the placeholders below with values for
your site.

* ``config_gpu`` (``master_config.json``): VASP on CPU nodes, and HIPPYNN training and LAMMPS sampling on GPU nodes,
  one sampler per GPU.
* ``config_cpu`` (``master_config_cpu.json``): everything on CPU nodes.
"""

from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.launchers import SimpleLauncher, SingleNodeLauncher
from parsl.providers import SlurmProvider


# Replace these placeholders with names from your Slurm cluster. Set an account or QoS to None when your site
# doesn't need one.
CPU_PARTITION = "your_cpu_partition"
GPU_PARTITION = "your_gpu_partition"
CPU_ACCOUNT = None
GPU_ACCOUNT = "your_gpu_account"
QOS = None

# Scheduler resource lines are site-specific: some clusters use --gres, some --gpus.
CPU_RESOURCE_OPTIONS = "#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=36"
GPU_RESOURCE_OPTIONS = "#SBATCH --nodes=1\n#SBATCH --gres=gpu:4"

# Commands run before workers start, such as loading VASP and MPI modules on CPU nodes, or activating the Python
# environment with LAMMPS and HIPPYNN.
CPU_WORKER_INIT = ""
GPU_WORKER_INIT = ""


def slurm_options(extra_options="", account=None, qos=None):
    """Return optional #SBATCH lines for a SlurmProvider."""
    lines = [f"#SBATCH --account={account}"] if account else []
    if qos:
        lines.append(f"#SBATCH --qos={qos}")
    if extra_options:
        lines.append(extra_options)
    return "\n".join(lines)


def slurm_executor(label, partition, resources, account, worker_init, workers_per_node, walltime, launcher,
                   cpu_affinity="none"):
    """One ALF executor on Slurm allocations of one node, requested on demand, at most one at a time."""
    return HighThroughputExecutor(
        label=label,
        max_workers_per_node=workers_per_node,
        cpu_affinity=cpu_affinity,
        provider=SlurmProvider(
            partition=partition,
            init_blocks=0,
            min_blocks=0,
            max_blocks=1,
            nodes_per_block=1,
            scheduler_options=slurm_options(resources, account=account, qos=QOS),
            worker_init=worker_init,
            launcher=launcher,
            walltime=walltime,
            cmd_timeout=30,
        ),
    )


def vasp_executor():
    # One VASP calculation per node. QM_run_command in vasp_config.json is how it starts, such as srun vasp_gam.
    return slurm_executor("alf_QM_executor", CPU_PARTITION, CPU_RESOURCE_OPTIONS, CPU_ACCOUNT, CPU_WORKER_INIT, 1,
                          "12:00:00", SimpleLauncher())


config_gpu = Config(
    executors=[
        vasp_executor(),
        slurm_executor("alf_ML_executor", GPU_PARTITION, GPU_RESOURCE_OPTIONS, GPU_ACCOUNT, GPU_WORKER_INIT, 1,
                       "16:00:00", SingleNodeLauncher()),
        # With four workers and gpus_per_node: 4, each LAMMPS sampler gets its own GPU.
        slurm_executor("alf_sampler_executor", GPU_PARTITION, GPU_RESOURCE_OPTIONS, GPU_ACCOUNT, GPU_WORKER_INIT, 4,
                       "4:00:00", SingleNodeLauncher()),
    ]
)

config_cpu = Config(
    executors=[
        vasp_executor(),
        slurm_executor("alf_ML_executor", CPU_PARTITION, CPU_RESOURCE_OPTIONS, CPU_ACCOUNT, CPU_WORKER_INIT, 1,
                       "16:00:00", SingleNodeLauncher()),
        # Four LAMMPS samplers per node, each with a quarter of its cores as threads (cpu_affinity "block" sets
        # each worker's OMP_NUM_THREADS). For one trajectory over many MPI ranks, see "Cores, Threads And MPI" in
        # the LAMMPS dynamics guide: an MPIExecutor here and sampler_resource_specification in the master config.
        slurm_executor("alf_sampler_executor", CPU_PARTITION, CPU_RESOURCE_OPTIONS, CPU_ACCOUNT, CPU_WORKER_INIT, 4,
                       "4:00:00", SingleNodeLauncher(), cpu_affinity="block"),
    ]
)
