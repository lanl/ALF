"""Parsl resources for running the polymer cluster example on one machine.

``config_local_cpu`` runs the sampler, labeler and trainer as single local threads on the machine that starts ALF.
``config_teacher`` runs UMA in a separate local process using the Python interpreter in ``ALF_QM_PYTHON``.
"""

import sys

from parsl.config import Config
from parsl.executors import HighThroughputExecutor, ThreadPoolExecutor
from parsl.executors.high_throughput.executor import DEFAULT_LAUNCH_CMD
from parsl.providers import LocalProvider


config_local_cpu = Config(
    executors=[
        ThreadPoolExecutor(label="alf_sampler_executor", max_threads=1),
        ThreadPoolExecutor(label="alf_QM_executor", max_threads=1),
        ThreadPoolExecutor(label="alf_ML_executor", max_threads=1),
    ],
)

# The UMA teacher and HIPPYNN student require different PyTorch versions.
config_teacher = Config(
    executors=[
        ThreadPoolExecutor(label="alf_sampler_executor", max_threads=1),
        HighThroughputExecutor(
            label="alf_QM_executor", address="127.0.0.1", max_workers_per_node=1,
            provider=LocalProvider(init_blocks=1, min_blocks=1, max_blocks=1,
                                   worker_init=': "${ALF_QM_PYTHON:?Set ALF_QM_PYTHON to the UMA interpreter}"'),
            interchange_launch_cmd=[sys.executable, "-m", "parsl.executors.high_throughput.interchange"],
            launch_cmd='"$ALF_QM_PYTHON" -m parsl.executors.high_throughput.process_worker_pool'
                       + DEFAULT_LAUNCH_CMD.removeprefix("process_worker_pool.py"),
        ),
        ThreadPoolExecutor(label="alf_ML_executor", max_threads=1),
    ],
    strategy="none",
)
