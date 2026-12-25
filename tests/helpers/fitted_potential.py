"""An ensemble of pair potentials for hydrogen and oxygen, fitted to label shards by linear least squares.

It trains in milliseconds without an ML package, so a coordinator test can check that a round of active learning
teaches the models something. A member is a sum of Gaussians of each pair's length, with a set of weights for each
kind of pair (H-H, O-H and O-O). Its fit stays close to its own random starting weights where the labels say nothing,
so members agree near the frames they were trained on and disagree away from them, as separately initialized neural
networks do. The labels come from ``reference_label``. Pairs are told apart by their elements, so labels whose
species, positions and forces no longer match can't be learned.
"""

import json
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.symbols import symbols2numbers

REST_LENGTH = 1.2
MORSE = {1: (1.5, 1.1), 8: (4.0, 1.6), 64: (2.0, 1.3)}  # Product of atomic numbers: depth (eV) and width (1/Å).
KINDS = list(MORSE)
CENTERS = np.arange(0.6, 2.05, 0.1)  # Å
WIDTH = 0.1  # Å
STARTING_WEIGHT = 0.1  # eV; the spread of the members' starting weights.
RIDGE = 1e-4  # Pull toward the starting weights, small beside any distance the labels cover.


def _pairs(numbers, positions):
    """Each pair's atoms, kind, length and unit vector from its second atom to its first."""
    for first, second in combinations(range(len(numbers)), 2):
        vector = positions[first] - positions[second]
        length = np.linalg.norm(vector)
        yield first, second, int(numbers[first] * numbers[second]), length, vector / length


def reference_label(atoms):
    """The energy (eV) and forces (eV/Å) the models are to learn: a Morse potential between every two atoms."""
    energy, forces = 0.0, np.zeros((len(atoms), 3))
    for first, second, kind, length, direction in _pairs(atoms.numbers, atoms.positions):
        depth, width = MORSE[kind]
        decay = np.exp(-width * (length - REST_LENGTH))
        energy += depth * (1 - decay) ** 2
        force = -2 * depth * width * (1 - decay) * decay * direction
        forces[first] += force
        forces[second] -= force
    return energy, forces


def _design(numbers, positions):
    """The energy and force rows of the linear model: a constant, then the Gaussians of each kind of pair."""
    size = 1 + len(KINDS) * len(CENTERS)
    energy, forces = np.zeros(size), np.zeros((len(numbers), 3, size))
    energy[0] = 1.0
    for first, second, kind, length, direction in _pairs(numbers, positions):
        start = 1 + KINDS.index(kind) * len(CENTERS)
        columns = slice(start, start + len(CENTERS))
        gaussians = np.exp(-0.5 * ((length - CENTERS) / WIDTH) ** 2)
        slopes = np.outer(direction, -(length - CENTERS) / WIDTH**2 * gaussians)
        energy[columns] += gaussians
        forces[first, :, columns] -= slopes
        forces[second, :, columns] += slopes
    return energy, forces


def train(shard_directory, model_directory, members=4, seed=0):
    """Fit the ensemble to the energy and forces of every frame in ``shard_directory``'s label shards."""
    rows, labels = [], []
    for path in sorted(Path(shard_directory).glob("data-*.h5")):
        with h5py.File(path) as handle:
            for group in handle.values():
                numbers = np.array(symbols2numbers([symbol.decode() for symbol in group["species"][()]]))
                for positions, energy, forces in zip(group["coordinates"][()], group["energy"][()], group["forces"][()],
                                                     strict=True):
                    energy_row, force_rows = _design(numbers, positions)
                    rows.append(np.vstack([energy_row, force_rows.reshape(positions.size, -1)]))
                    labels.append(np.append(energy, forces))
    design, target = np.vstack(rows), np.concatenate(labels)
    starting = np.random.default_rng(seed).normal(0.0, STARTING_WEIGHT, (members, design.shape[1]))
    normal = design.T @ design + RIDGE * np.eye(design.shape[1])
    weights = [np.linalg.solve(normal, design.T @ target + RIDGE * start).tolist() for start in starting]
    Path(model_directory).mkdir(parents=True)
    (Path(model_directory) / "model.json").write_text(json.dumps(weights))


class FittedPotential(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, weights):
        super().__init__()
        self.weights = np.array(weights)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = _design(self.atoms.numbers, self.atoms.positions)
        self.results = {"energy": float(energy @ self.weights), "forces": forces @ self.weights}


def load(model_directory, device="cpu"):
    """The trained members, as a sampler's ``ase_calculator``."""
    return [FittedPotential(member) for member in json.loads((Path(model_directory) / "model.json").read_text())]
