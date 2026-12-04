"""A stand-in for the LAMMPS child process of ``driver.engine: lammps``, with known numbers.

It speaks the same protocol as ``alframework.samplers.engines._lammps_worker`` and moves every atom in a straight
line at its initial velocity, in LAMMPS ``units metal``, so tests can check the parent's unit conversions, chunking
and failure handling without LAMMPS. It records each ``advance`` chunk.
"""

import sys

import numpy as np

from alframework.samplers.engines import _lammps_worker
from alframework.samplers.engines.lammps import metal_timestep, metal_velocities

ENERGIES = [[1.0], [3.0]]


class FreeFlightWorker:
    def __init__(self, comm=None):
        self.lmp = None
        self.chunks = []

    def initialize(self, atoms, members, settings):
        self.positions = atoms.get_positions()
        self.velocities = metal_velocities(atoms.get_velocities())
        self.timestep = metal_timestep(settings['dt'])


    def advance(self, count):
        self.chunks.append(count)
        self.positions = self.positions + self.velocities * self.timestep * count
        return self.positions, self.velocities

    def predict(self, positions, score_uncertainty=True, force_atom_indices=None):
        # Echo what the parent asked for, so tests can check that it reaches the child.
        return {'energies': np.array(ENERGIES), 'forces': [np.zeros((2, len(positions), 3))],
                'scored': score_uncertainty, 'force_atom_indices': force_atom_indices}

    def recorded_chunks(self):
        return self.chunks

    def set_temperature(self, temperature):
        pass

    def scale_cell(self, scalar):
        self.positions = self.positions * scalar


if __name__ == '__main__':
    _lammps_worker.Worker = FreeFlightWorker
    _lammps_worker.main(sys.argv[1:])
