"""Legacy Slurm profiles kept for import compatibility.

Set ``ALF_ACCOUNT`` if the scheduler requires an account. For new runs, define
the executors in a local ``parsl_configs.py`` that matches the available resources.
The command timeout allows for delays in the scheduler's response.
"""
import os

import parsl
from parsl.config import Config
from parsl.executors import HighThroughputExecutor

from parsl.providers import SlurmProvider
from parsl.launchers import SrunLauncher
from parsl.launchers import SingleNodeLauncher
from parsl.launchers import SimpleLauncher

config_standard = Config(
    executors=[
        HighThroughputExecutor(
            label='alf_QM_executor',
            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='standard',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 50,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=36 --nodes=1',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_QM_standby_executor',
            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='standard',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 50,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=36 --nodes=1 --qos standby',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='1:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_ML_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_sampler_executor',

            max_workers_per_node=4,
            #cpu_affinity='alternating',

            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 5,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu --qos=standby --time-min=00:10:00',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_sampler_standby_executor',

            max_workers_per_node=4,
            #cpu_affinity='alternating',

            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 5,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        )
    ]
)

# Each parallel QM task occupies its entire Slurm allocation. Parsl schedules one worker
# per block, while the scheduler options request the nodes that the task uses.
config_gpu = Config(
    executors=[
        HighThroughputExecutor(
            label='alf_QM_executor',
            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 20,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=32 --nodes=4',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_QM_standby_executor',
            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 20,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=32 --nodes=4 --qos=standby --time-min=01:00:00',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='1:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_ML_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        ),
        HighThroughputExecutor(
            label='alf_sampler_executor',

            max_workers_per_node=4,
            #cpu_affinity='alternating',

            provider=SlurmProvider(
                partition='gpu',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='16:00:00',

                cmd_timeout=30,
            ),
        )
    ]
)


config_debug = Config(
    executors=[
        HighThroughputExecutor(
            label='alf_QM_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='debug',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 2,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=36 --nodes=1 --qos=debug',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='2:00:00',

                cmd_timeout=5,
            ),
        ),
        HighThroughputExecutor(
            label='alf_ML_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu_debug',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu --qos=debug',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='2:00:00',

                cmd_timeout=5,
            ),
        ),
        HighThroughputExecutor(
            label='alf_sampler_executor',

            max_workers_per_node=4,
            #cpu_affinity='alternating',

            provider=SlurmProvider(
                partition='gpu_debug',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu --qos=debug',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='2:00:00',

                cmd_timeout=5,
            ),
        )
    ]
)

config_debug_hybrid = Config(
    executors=[
        HighThroughputExecutor(
            label='alf_QM_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='standard',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 50,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                scheduler_options='#SBATCH --ntasks-per-node=36 --nodes=4',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SimpleLauncher(),
                walltime='16:00:00',

                cmd_timeout=120,
            ),
        ),
        HighThroughputExecutor(
            label='alf_ML_executor',

            max_workers_per_node=1,
            #cpu_affinity='alternating',


            provider=SlurmProvider(
                partition='gpu_debug',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu --qos=debug',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='1:00:00',

                cmd_timeout=120,
            ),
        ),
        HighThroughputExecutor(
            label='alf_sampler_executor',

            max_workers_per_node=4,
            #cpu_affinity='alternating',

            provider=SlurmProvider(
                partition='gpu_debug',
                account=os.environ.get('ALF_ACCOUNT') or None,
                init_blocks = 0,
                min_blocks = 0,
                max_blocks = 1,

                nodes_per_block=1,
                #workers_per_node=1,

                # string to prepend to #SBATCH blocks in the submit
                #scheduler_options='#SBATCH --qos=debug',
                scheduler_options='#SBATCH --nodes=1 -p gpu --qos=debug',

                # Command to be run before starting a worker
                #worker_init=

                launcher=SingleNodeLauncher(),
                walltime='1:00:00',

                cmd_timeout=120,
            ),
        )
    ]
)
