"""A stand-in for an MPI launcher such as ``srun --ntasks 2``, for ``PARSL_MPI_PREFIX`` in tests.

``python fake_mpi_launcher.py RECORD COMMAND...`` writes COMMAND to RECORD as JSON and runs it as a single process,
without the worker's trailing ``mpi`` argument, since the tests' environments have no MPI.
"""

import json
import os
import sys

record, *command = sys.argv[1:]
with open(record, 'w') as handle:
    json.dump(command, handle)
if command[-1] == 'mpi':
    command = command[:-1]
os.execv(command[0], command)
