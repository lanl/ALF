"""Parsl resources for running the polymer cluster example on one machine.

``config_local_cpu`` runs the sampler, labeler and trainer as single local threads on the machine that starts ALF.
"""

from parsl.config import Config
from parsl.executors import ThreadPoolExecutor


config_local_cpu = Config(
    executors=[
        ThreadPoolExecutor(label="alf_sampler_executor", max_threads=1),
        ThreadPoolExecutor(label="alf_QM_executor", max_threads=1),
        ThreadPoolExecutor(label="alf_ML_executor", max_threads=1),
    ],
)
