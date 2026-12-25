"""MACE models for ALF's NTK uncertainty, molecular or periodic.

``prepare_mace_ntk`` fits the basis of a copy fine-tuned with ``fine_tune.ntk``, on the training split ALF
recorded, and ``load_mace_ntk`` loads that copy for batched sampling with NTK acquisition.

MACE's forward pass calls ``positions.requires_grad_()``, which ``torch.func`` transforms forbid. So MACE
rows use batched reverse mode, falling back to one backward pass per output where needed. The neighbor
list is built once per scored geometry, and its fixed edges and shifts are differentiated through MACE's
smooth cutoff.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from ase import Atoms
from torch.func import functional_call

from alframework.ml_interfaces.ntk.adapter import (NTKAdapter, resolve_device_dtype, select_parameters,
                                                  update_state_digest)
from alframework.ml_interfaces.ntk.estimator import GroundStateNTKPackedEvaluator, NTKEstimator, read_basis_metadata

__all__ = ['MACENTKAdapter', 'fine_tuned_head', 'load_mace_ntk', 'load_mace_ntk_estimator', 'prepare_mace_ntk']


def _mace():
    try:
        from mace import data, tools
        from mace.tools import torch_geometric
    except ImportError as exc:
        raise ImportError("MACE NTK uncertainty requires mace-torch.") from exc
    return data, tools, torch_geometric


def _model_digest(model):
    digest = hashlib.sha256(repr((type(model).__module__, type(model).__qualname__)).encode())
    for name, parameter in model.named_parameters():
        digest.update(repr((name, parameter.requires_grad)).encode())
    update_state_digest(digest, model.state_dict())
    return digest.hexdigest()


class MACENTKAdapter(NTKAdapter):
    """A frozen copy of a MACE model on the scoring device and precision.

    ``head`` selects the output head of a multi-head model. The default is the model's first head.
    ``parameters`` chooses what the posterior covers (see :func:`~alframework.ml_interfaces.ntk.adapter.
    select_parameters`). The default keeps the checkpoint's trainable parameters, so a model fine-tuned
    with frozen layers or LoRA is linearized only in what was trained. A model with several energies
    names them ``E0, E1, …`` unless ``state_names`` is given.
    """

    supports_forward = False

    @torch.inference_mode(False)
    def __init__(self, model, *, device="cpu", dtype=None, head=None, parameters="trainable", state_names=None):
        data, tools, _ = _mace()
        self.device, self.dtype = resolve_device_dtype(device, dtype)
        self.model = deepcopy(model).to(device=self.device, dtype=self.dtype).eval()
        self._parameters = select_parameters(self.model, parameters)
        n_states = int(getattr(self.model, "n_energies", 1) or 1)
        if state_names is None:
            state_names = ("energy",) if n_states == 1 else tuple(f"E{i}" for i in range(n_states))
        if len(state_names) != n_states:
            raise ValueError(f"The model predicts {n_states} energies but {len(state_names)} state names were given.")
        self.state_names = tuple(state_names)
        self.z_table = tools.AtomicNumberTable([int(z) for z in self.model.atomic_numbers])
        self.cutoff = float(self.model.r_max)
        heads = list(getattr(self.model, "heads", None) or [])
        if head is not None and head not in heads:
            raise ValueError(f"MACE head {head!r} is not one of {heads}.")
        self.heads = heads or None
        self.head = head if head is not None else (heads[0] if heads else None)
        self._digest = _model_digest(self.model)

    @classmethod
    def from_checkpoint(cls, path, **options):
        """Load a whole-model MACE checkpoint, as written by MACE's training script."""
        _mace()  # MACE allowlists e3nn's constants for torch.load before e3nn is imported.
        return cls(torch.load(path, map_location="cpu", weights_only=False), **options)

    def _graph(self, items):
        _, _, torch_geometric = _mace()
        batch = torch_geometric.batch.Batch.from_data_list(items).to(self.device)
        graph = batch.to_dict()
        return {key: value.to(self.dtype) if torch.is_tensor(value) and value.is_floating_point() else value
                for key, value in graph.items()}

    def _item(self, numbers, positions, cell, pbc):
        data, _, _ = _mace()
        atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
        config = data.config_from_atoms(atoms)
        options = {"heads": self.heads} if self.heads else {}
        if self.heads:
            config.head = self.head
        return data.AtomicData.from_config(config, z_table=self.z_table, cutoff=self.cutoff, **options)

    def prepare(self, structure):
        missing = set(structure.numbers.tolist()) - set(self.z_table.zs)
        if missing:
            raise ValueError(f"The MACE model has no species {sorted(missing)}.")
        cell = structure.cell.cpu().numpy() if bool(structure.pbc.any()) else None
        structure.extra["mace"] = self._graph([self._item(
            structure.numbers.cpu().numpy(), structure.positions.cpu().double().numpy(), cell,
            structure.pbc.cpu().numpy())])

    def energies(self, structure, positions, params=None):
        graph = dict(structure.extra["mace"])
        graph["positions"] = positions
        options = {"compute_force": False, "training": False}
        if params is None:
            output = self.model(graph, **options)
        else:
            output = functional_call(self.model, params, (graph,), options)
        energy = output["energy"].reshape(-1)
        if len(energy) != len(self.state_names):
            raise ValueError(f"The model returned {len(energy)} energies for {len(self.state_names)} states.")
        return energy

    @torch.inference_mode(False)
    def predict_batch(self, numbers, positions, cells, pbc, counts):
        pbc = torch.as_tensor(pbc).cpu().numpy()
        items, start = [], 0
        numbers, positions = numbers.cpu().numpy(), positions.detach().cpu().double().numpy()
        for index, count in enumerate(counts):
            stop = start + count
            cell = None if cells is None or not pbc.any() else torch.as_tensor(cells[index]).cpu().numpy()
            items.append(self._item(numbers[start:stop], positions[start:stop], cell, pbc))
            start = stop
        graph = self._graph(items)
        with torch.inference_mode(False), torch.enable_grad():
            output = self.model(graph, compute_force=True, training=False)
        energies, forces = output["energy"].detach(), output["forces"].detach()
        if energies.ndim == 1:
            return energies[None], forces[None]
        # Several states: energies [systems, S] and forces [atoms, S, 3].
        return energies.T.contiguous(), forces.permute(1, 0, 2).contiguous()


# --- Fine-tuned copies ------------------------------------------------------------------------------

#: The charge and spin multiplicity MACE assumes for a structure that comes without them, as the adapter's do.
NEUTRAL_SINGLET = (0, 1)


def fine_tuned_head(model, head=None):
    """The head ALF fine-tuned: the only head, or the one beside MACE's replay ``pt_head``."""
    heads = list(getattr(model, "heads", None) or [])
    if head is not None:
        if head not in heads:
            raise ValueError(f"MACE head {head!r} is not one of {heads}.")
        return head
    if len(heads) <= 1:
        return heads[0] if heads else None
    candidates = [name for name in heads if name != "pt_head"]
    if len(candidates) != 1:
        raise ValueError(f"Choose the fine-tuned MACE head with head=, one of {heads}.")
    return candidates[0]


def _member_artifacts(directory):
    from alframework.ml_interfaces.fine_tuning.mace import SPLIT_FILE, member_model
    from alframework.tools.files import cached_sha256

    directory = Path(directory)
    try:
        content = (directory / SPLIT_FILE).read_bytes()
        split = json.loads(content)
        if split.get("version") != 1 or not isinstance(split.get("ntk"), dict):
            raise ValueError("MACE NTK requires a copy fine-tuned with fine_tune.ntk.")
        provenance = {"split_sha256": hashlib.sha256(content).hexdigest(),
                      "model_sha256": cached_sha256(member_model(directory))}
    except FileNotFoundError as exc:
        raise ValueError(f"Missing MACE NTK artifact {exc.filename}. Fine-tune with fine_tune.ntk.") from exc
    return directory, split, provenance


def _copy_adapter(directory, split, device, head):
    from alframework.ml_interfaces.fine_tuning.mace import member_model

    _mace()
    model = torch.load(member_model(directory), map_location="cpu", weights_only=False)
    selection = split["ntk"]["parameters"]
    if selection == "readouts":
        parameters = lambda name, _: name.startswith("readouts.")  # noqa: E731
    elif selection == "trainable":
        if split.get("freeze") is not None and all(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("The saved MACE copy doesn't record which layers freeze held fixed, so "
                             'fine_tune.ntk.parameters "trainable" would cover the whole model. Use "readouts".')
        parameters = "trainable"
    else:
        raise ValueError(f"Unknown fine_tune.ntk.parameters {selection!r}.")
    # The checkpoint's own precision, on any device, so the basis and the sampler's model agree.
    dtype = next(model.parameters()).dtype
    return MACENTKAdapter(model, device=device, dtype=dtype, head=fine_tuned_head(model, head),
                          parameters=parameters)


def _scales(split):
    from alframework.ml_interfaces.fine_tuning import ntk_estimator_options

    return ntk_estimator_options(split["ntk"])


def prepare_mace_ntk(member_directory, device="cpu", *, head=None):
    """Fit the NTK basis of one fine-tuned copy on the training frames ALF recorded for it."""
    from ase.io import read

    from alframework.ml_interfaces.fine_tuning.mace import BASIS_FILE, STATE_KEYS, reads_charge_and_spin
    from alframework.tools.files import cached_sha256

    directory, split, provenance = _member_artifacts(member_directory)
    train = split["train"]
    if cached_sha256(directory / train["file"]) != train["sha256"]:
        raise ValueError("The MACE training frames differ from the recorded split.")
    frames = read(str(directory / train["file"]), index=":", format="extxyz")
    if len(frames) != len(train["frames"]):
        raise ValueError("The MACE training frames differ from the recorded split.")
    adapter = _copy_adapter(directory, split, device, head)
    states = {tuple(int(atoms.info.get(key, default)) for (_, key), default in zip(STATE_KEYS, NEUTRAL_SINGLET))
              for atoms in frames}
    if reads_charge_and_spin(adapter.model) and states != {NEUTRAL_SINGLET}:
        raise ValueError("fine_tune.ntk supports only neutral singlets for a MACE model that reads charge and spin, "
                         f"but the training frames have (charge, multiplicity) {sorted(states)}. Remove fine_tune.ntk "
                         "and sample with an ensemble, or train on neutral singlets.")
    estimator = NTKEstimator(adapter, frames, fit_provenance=dict(provenance, head=adapter.head), **_scales(split))
    estimator.save_basis(directory / BASIS_FILE)
    return estimator


def load_mace_ntk_estimator(member_directory, device="cpu", *, head=None):
    """Restore a verified copy and its basis without reading the training frames."""
    from alframework.ml_interfaces.fine_tuning.mace import BASIS_FILE

    directory, split, provenance = _member_artifacts(member_directory)
    adapter = _copy_adapter(directory, split, device, head)
    try:
        with (directory / BASIS_FILE).open("rb") as stream:
            metadata = read_basis_metadata(stream)
            if (metadata.get("fit_provenance") != dict(provenance, head=adapter.head)
                    or metadata["training_structure_count"] != len(split["train"]["frames"])):
                raise ValueError("The MACE NTK basis does not match the copy, its head, or its training split.")
            stream.seek(0)
            return NTKEstimator.from_basis(adapter, stream)
    except FileNotFoundError as exc:
        raise ValueError(f"Missing MACE NTK basis {exc.filename}. Fine-tune with fine_tune.ntk.") from exc


def load_mace_ntk(model_directory, device="cuda:0", *, member=0, head=None, force_score="projected",
                  force_probes=8, energy_score=False, pick_force_probes=8):
    """Load one fine-tuned MACE copy for packed dynamics with NTK acquisition, molecular or periodic. A copy that reads
    charge and spin samples neutral singlets, and refuses structures recorded in another state."""
    from alframework.ml_interfaces.fine_tuning.mace import reads_charge_and_spin
    from alframework.tools.ensemble_training import select_member

    estimator = load_mace_ntk_estimator(select_member(model_directory, member), device=device, head=head)
    evaluator = GroundStateNTKPackedEvaluator(estimator, force_score=force_score, force_probes=force_probes,
                                              energy_score=energy_score, pick_force_probes=pick_force_probes)
    if reads_charge_and_spin(estimator.adapter.model):
        evaluator.charge, evaluator.spin = NEUTRAL_SINGLET
    return evaluator


if __name__ == "__main__":
    fitted = prepare_mace_ntk(*sys.argv[1:])
    print(json.dumps({"basis_id": fitted.basis_id, "device": str(fitted.device), **fitted.metadata}, indent=2))
