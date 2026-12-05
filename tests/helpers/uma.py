"""A tiny random UMA member laid out as ALF's UMA fine-tuner writes one, for NTK tests without UMA weights."""

import json
from pathlib import Path

import numpy as np


def tiny_model_config():
    """An eSCN-MD backbone and energy head with a few thousand parameters, for every UMA task."""
    from alframework.ml_interfaces.fine_tuning.uma import TASKS

    backbone = dict(
        model="fairchem.core.models.uma.escn_md.eSCNMDBackbone", max_num_elements=100, sphere_channels=8, lmax=1,
        mmax=1, grid_resolution=8, num_sphere_samples=16, otf_graph=True, max_neighbors=20, use_pbc=True,
        use_pbc_single=True, cutoff=5.0, edge_channels=8, distance_function="gaussian", num_distance_basis=8,
        direct_forces=False, regress_forces=True, direct_stress=False, regress_stress=False, num_layers=1,
        hidden_channels=8, norm_type="rms_norm_sh", act_type="gate", ff_type="grid", chg_spin_emb_type="rand_emb",
        cs_emb_grad=False, dataset_emb_grad=False, dataset_mapping={task: task for task in TASKS},
        use_dataset_embedding=True, always_use_pbc=False)
    return {"_target_": "fairchem.core.models.base.HydraModel", "backbone": backbone,
            "heads": {"efs": {"module": "fairchem.core.models.uma.escn_md.MLP_EFS_Head"}},
            "otf_graph": True, "pass_through_head_outputs": True}


def tasks_config(task):
    """The energy and force tasks of an ALF fine-tune, as ``training_config`` defines them."""
    normalizer = {"_target_": "fairchem.core.modules.normalization.normalizer.Normalizer", "mean": 0.0, "rmsd": 1.0}
    base = {"_target_": "fairchem.core.units.mlip_unit.mlip_unit.Task", "normalizer": normalizer, "datasets": [task]}
    references = {"_target_": "fairchem.core.modules.normalization.element_references.ElementReferences",
                  "element_references": {"_target_": "torch.DoubleTensor", "_args_": [[0.0] * 101]}}
    return [dict(base, name="energy", level="system", property="energy", out_spec={"dim": [1], "dtype": "float32"},
                 element_references=references),
            dict(base, name="forces", level="atom", property="forces", out_spec={"dim": [3], "dtype": "float32"})]


def labeled(atoms):
    """``atoms`` with the energy and force labels the fine-tuner reads from shards."""
    from alframework.ml_interfaces.fine_tuning import ENERGY_KEY, FORCES_KEY

    atoms = atoms.copy()
    atoms.info[ENERGY_KEY] = -1.0
    atoms.arrays[FORCES_KEY] = np.zeros((len(atoms), 3))
    return atoms


def tiny_uma_member(directory, task, frames, *, sketch_dim=16, seed=0, ntk=None):
    """Write ``directory`` as a head-only NTK fine-tune of ``task`` trained on ``frames``, with no basis yet.

    Pass the result to ``prepare_uma_ntk`` to fit the basis, as the fine-tuner does after training.
    """
    import hydra
    import torch
    from fairchem.core.units.mlip_unit.mlip_unit import MLIPInferenceCheckpoint
    from omegaconf import OmegaConf

    from alframework.ml_interfaces.fine_tuning.uma import MODEL_NAME, NTK_DEFAULTS, SPLIT_FILE, write_database
    from alframework.tools.files import cached_sha256

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.create(tiny_model_config())
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = hydra.utils.instantiate(config)
    model.backbone.requires_grad_(False)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    torch.save(MLIPInferenceCheckpoint(model_config=OmegaConf.to_container(config),
                                       model_state_dict=model.state_dict(), ema_state_dict=averaged.state_dict(),
                                       tasks_config=tasks_config(task)), directory / MODEL_NAME)
    frames = [labeled(atoms) for atoms in frames]
    for index, atoms in enumerate(frames):
        atoms.info["alf_frame"] = f"frame-{index}"
    write_database(directory / "data" / "train", frames, task)
    relative = "data/train/data.0000.aselmdb"
    entry = {"file": relative, "sha256": cached_sha256(directory / relative),
             "frames": [atoms.info["alf_frame"] for atoms in frames]}
    split = {"version": 1, "seed": seed, "task": task, "lora": False, "train": entry, "valid": dict(entry, frames=[]),
             "ntk": {**NTK_DEFAULTS, "sketch_dim": sketch_dim, **(ntk or {})}}
    if task == "omol":
        split.update(charge=0, spin=1)
    (directory / SPLIT_FILE).write_text(json.dumps(split))
    return directory
