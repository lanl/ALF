"""Teachers for tests: a real TorchSim model, an ASE calculator, and a scripted stand-in."""

from pathlib import Path

import numpy as np

from alframework.qm_interfaces.teacher_interface import AseTeacher, TorchSimTeacher
from tests.helpers.fakes import PairSpringCalculator

LOADS = []


def load_lennard_jones_teacher(settings, device):
    """A real TorchSim model, so batching is exercised without MACE or fairchem."""
    import torch
    from torch_sim.models.lennard_jones import LennardJonesModel

    LOADS.append(settings["name"])
    model = LennardJonesModel(sigma=1.5, epsilon=0.05, cutoff=5.0, device=torch.device(device),
                              dtype=torch.float64, compute_forces=True, compute_stress=settings["compute_stress"])
    return TorchSimTeacher(model, "torch-sim-atomistic", settings["options"].get("elements"),
                           stress=settings["compute_stress"])


load_lennard_jones_teacher.supports_stress = True


def load_spring_teacher(settings, device):
    """An ASE calculator teacher that needs no torch."""
    LOADS.append(settings["name"])
    return AseTeacher(PairSpringCalculator(3.5), "ase", settings["options"].get("elements"),
                      settings["options"].get("charge_spin", False))


def scripted_label(atoms, energy=-1.0, force=0.1):
    """The scripted teacher's rule: values that depend on each atom's position, so two structures of the same size,
    or two atoms of one structure, never share a label."""
    return energy * len(atoms) + 0.01 * atoms.positions.sum(), force * (1.0 + atoms.positions)


class ScriptedTeacher:
    """Answers from a rule, and records each call, to test failures and grouping."""

    package = "tests"

    def __init__(self, options):
        self.options, self.calls, self.infos = options, [], []
        self.supported_numbers = None if options.get("elements") is None else set(options["elements"])
        self.supports_charge_spin = options.get("charge_spin", False)
        if "periodic" in options:  # Otherwise left out, as a custom teacher may leave it out.
            self.supports_periodic = options["periodic"]

    def evaluate(self, atoms_list):
        self.calls.append([len(atoms) for atoms in atoms_list])
        self.infos.extend(dict(atoms.info) for atoms in atoms_list)
        if any(len(atoms) == self.options.get("fail_on_size") for atoms in atoms_list):
            raise RuntimeError("unsupported structure")
        labels = [scripted_label(atoms, self.options.get("energy", -1.0), self.options.get("force", 0.1))
                  for atoms in atoms_list]
        energies, forces = [energy for energy, _ in labels], [force for _, force in labels]
        if self.options.get("drop_last") and len(atoms_list) > 1:
            energies, forces = energies[:-1], forces[:-1]
        if self.options.get("unasked_stress"):  # A mistake: stresses the loader wasn't asked to compute.
            return energies, forces, [np.zeros(6) for _ in atoms_list]
        return energies, forces


def load_scripted_teacher(settings, device):
    LOADS.append(settings["name"])
    teacher = ScriptedTeacher(settings["options"])
    teacher.weights = Path(settings["checkpoint"]).read_bytes()  # What this teacher was loaded from.
    return teacher


def load_broken_teacher(settings, device):
    raise RuntimeError("checkpoint is corrupt")


class StatefulTeacher(ScriptedTeacher):
    """Like a MACE model, it keeps state between calls, so overlapping calls corrupt each other."""

    def __init__(self, options):
        super().__init__(options)
        self.busy = False

    def evaluate(self, atoms_list):
        import time

        if self.busy:
            raise AttributeError("model state was changed by another call")
        self.busy = True
        try:
            time.sleep(0.005)
            return super().evaluate(atoms_list)
        finally:
            self.busy = False


def load_stateful_teacher(settings, device):
    LOADS.append(settings["name"])
    return StatefulTeacher(settings["options"])
