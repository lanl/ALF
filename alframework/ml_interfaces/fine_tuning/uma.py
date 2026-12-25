"""Fine-tune a UMA checkpoint on ALF's labels, through ``fine_tuning.fine_tune_ensemble_task``.

Each copy runs fairchem's own training in a child process
(``python -m alframework.ml_interfaces.fine_tuning.uma``), from the local checkpoint, so compute
nodes need no network. ALF writes fairchem's training configuration itself. Its structure follows
fairchem's UMA fine-tuning templates (``configs/uma/finetune`` in fairchem 2.25, Copyright (c) Meta
Platforms, Inc. and affiliates, MIT license), which ship only in fairchem's git repository.

``load_uma_batched_ensemble`` loads the copies for the TorchSim and ALCHEMI sampling engines.
Nothing here imports fairchem or Torch until it's used.
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from alframework.ml_interfaces.fine_tuning import BASIS_FILE, NTK_DEFAULTS, SPLIT_FILE, run_ntk_fit
from alframework.tools.config import finite_float, integer

TASKS = ('omol', 'omat', 'odac', 'oc20', 'oc25', 'omc')
E0_CHOICES = ('average', 'foundation')
MODEL_NAME = 'uma.pt'
ARGUMENTS = 'fine_tune_args.json'
CONFIG = 'fine_tune.yaml'
LOG = 'train.log'
LORA_FILE = 'uma_lora.pt'
# As fairchem's template sets them; raise epochs for a small label set.
DEFAULTS = dict(epochs=1, steps=None, batch_size=2, lr=4e-4, weight_decay=1e-3, max_neighbors=300,
                ema_decay=None, valid_fraction=0.1, energy_dataset='energy', forces_dataset='forces',
                stress_dataset=None, stress_coefficient=1.0, keep_training_checkpoints=False, freeze_backbone=False,
                lora=False, lora_rank=4, lora_alpha=1.0, ntk=None)
# fairchem's job config takes the enum's names.
DEVICE_TYPES = {'cpu': 'CPU', 'cuda': 'CUDA'}


class UmaFineTuner:
    """Fine-tune one UMA task of a local checkpoint. Settings come from ``fine_tune``.

    ``task`` picks the UMA head, and so the level of theory the labels must match. ``E0s`` is
    ``"average"``, which refits per-element reference energies to the labels as fairchem's recipe
    does, or ``"foundation"``, which keeps the checkpoint's own references for that task.

    ``stress_dataset`` names the shard dataset of reference stress (eV/Å³, in ASE's Voigt order and sign) to train
    on as well, as fairchem's energy, force and stress template does, with the stress loss scaled by
    ``stress_coefficient`` (default 1, the template's).
    """

    #: The ``fine_tune`` settings this adapter reads, beside ``fine_tuning.COMMON_SETTINGS``.
    SETTINGS = frozenset((*DEFAULTS, 'task'))

    def __init__(self, settings):
        settings = {**DEFAULTS, **dict(settings)}
        if settings.get('task') not in TASKS:
            raise ValueError(f'fine_tune.task is required for UMA: one of {TASKS}. Each is a different level of '
                             'theory, and the labels must match it.')
        if settings.get('E0s') not in E0_CHOICES:
            raise ValueError(f"fine_tune.E0s is required for UMA: one of {E0_CHOICES}. 'average' refits the "
                             "per-element reference energies to the labels; 'foundation' keeps the checkpoint's.")
        if (settings['epochs'] is None) == (settings['steps'] is None):
            raise ValueError('Set exactly one of fine_tune.epochs and fine_tune.steps for UMA.')
        for key in ('epochs', 'steps', 'batch_size', 'max_neighbors'):
            if settings[key] is not None:
                integer(settings[key], f'fine_tune.{key}', minimum=1)
        finite_float(settings['lr'], 'fine_tune.lr', positive=True)
        finite_float(settings['stress_coefficient'], 'fine_tune.stress_coefficient', positive=True)
        from alframework.qm_interfaces.teacher_interface import uma_task_supports_periodic
        if settings['stress_dataset'] is not None and not uma_task_supports_periodic(settings['task']):
            raise ValueError(f"fine_tune.stress_dataset is {settings['stress_dataset']!r}, but fine_tune.task "
                             f"{settings['task']!r} was trained on nonperiodic structures, which have no stress; use "
                             'a periodic task such as omat, or remove stress_dataset.')
        finite_float(settings['weight_decay'], 'fine_tune.weight_decay', minimum=0)
        decay = settings['ema_decay']
        if decay is not None and not 0 <= finite_float(decay, 'fine_tune.ema_decay') < 1:
            raise ValueError(f"fine_tune.ema_decay must be at least 0 and below 1, or null to set it from the number "
                             f"of training steps, not {decay!r}.")
        if not 0 < settings['valid_fraction'] < 1:
            raise ValueError('fine_tune.valid_fraction must be between 0 and 1.')
        for key in ('freeze_backbone', 'lora'):
            if type(settings[key]) is not bool:
                raise ValueError(f'fine_tune.{key} must be a boolean.')
        if type(settings['lora_rank']) is not int or settings['lora_rank'] < 1:
            raise ValueError('fine_tune.lora_rank must be a positive integer.')
        alpha = settings['lora_alpha']
        if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('fine_tune.lora_alpha must be positive and finite.')
        ntk = settings['ntk']
        if ntk is not None:
            if not settings['freeze_backbone'] and not settings['lora']:
                raise ValueError('UMA NTK requires freeze_backbone or lora.')
            from alframework.ml_interfaces.fine_tuning import ntk_settings

            settings['ntk'] = ntk_settings(ntk, NTK_DEFAULTS)
        self.settings = settings

    def validate(self, master_config):
        if not Path(self.settings['foundation_model']).is_file():
            raise ValueError(f"A UMA foundation_model is a checkpoint file: {self.settings['foundation_model']}")
        names = {spec[0] for spec in (master_config.get('properties_list') or {}).values()}
        for key, dataset in (('energy', self.settings['energy_dataset']), ('forces', self.settings['forces_dataset'])):
            if dataset not in names:
                raise ValueError(f"UMA fine-tuning reads '{dataset}' from each shard, so properties_list must store "
                                 f"'{key}' there. Set fine_tune.{key}_dataset to match.")
        if self.settings['stress_dataset'] is not None:
            from alframework.tools.label_validation import require_stored_stress
            require_stored_stress(master_config.get('properties_list'), self.settings['stress_dataset'],
                                  'fine_tune.stress_dataset')
        from alframework.tools.label_hdf5 import require_ev_labels
        require_ev_labels(master_config, self.settings['energy_dataset'], self.settings['forces_dataset'],
                          'UMA fine-tuning', stress_dataset=self.settings['stress_dataset'])

    def identity(self):
        from importlib.metadata import PackageNotFoundError, version
        try:
            package_version = version('fairchem-core')
        except PackageNotFoundError:
            package_version = None
        return dict(package='fairchem-core', package_version=package_version)

    def prepare_data(self, shards, member_dir):
        """The copy converts the shards itself, with its own seed for its split, so this only checks them."""
        if not shards:
            raise ValueError('There are no labeled shards to fine-tune on.')
        return [str(shard) for shard in shards]

    def train_member(self, data, member_dir, member, seed, device, environment):
        member_dir = Path(member_dir).resolve()
        path = Path(member_dir) / ARGUMENTS
        path.write_text(json.dumps(dict(shards=data, member_dir=str(member_dir), seed=seed, device=device,
                                        settings=self.settings), indent=2, default=str) + '\n')
        log = Path(member_dir) / LOG
        with open(log, 'w') as handle:
            finished = subprocess.run([sys.executable, '-m', 'alframework.ml_interfaces.fine_tuning.uma', str(path)],
                                      cwd=member_dir, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if finished.returncode != 0:
            tail = log.read_text(errors='replace').strip().splitlines()[-3:]
            raise RuntimeError(f'UMA fine-tuning in {member_dir} exited with {finished.returncode}: ' + ' | '.join(tail))
        if self.settings['ntk'] is not None:
            run_ntk_fit('UMA', [sys.executable, '-m', 'alframework.ml_interfaces.ntk.uma', str(member_dir)],
                        member_dir, device, environment)

    def member_complete(self, member_dir):
        files = [MODEL_NAME]
        if self.settings['lora']:
            files.append(LORA_FILE)
        if self.settings['ntk'] is not None:
            files.extend((SPLIT_FILE, BASIS_FILE))
        return all((Path(member_dir) / name).is_file() for name in files)


def split(frames, fraction, seed):
    """Training and validation frames, split with this copy's seed. Each gets at least one."""
    from alframework.ml_interfaces.fine_tuning import split_frames
    return split_frames(frames, fraction, seed)


def ema_decay(settings, training_frames):
    """The decay of the running average of the weights, which is what fairchem exports and the sampler loads.

    fairchem starts the average at the model after the first step, whose output head is new and random, and that
    model keeps a weight of ``decay ** (steps - 1)``. fairchem's fixed 0.999 suits its own long runs. A round of
    active learning may take a few hundred steps, which would leave mostly that first model, so by default the
    average covers about the last tenth of the run, up to fairchem's own."""
    if settings['ema_decay'] is not None:
        return float(settings['ema_decay'])
    steps = settings['steps'] or settings['epochs'] * math.ceil(training_frames / settings['batch_size'])
    return min(0.999, max(0.0, 1 - 10 / steps))


def fitted_references(frames):
    """Per-element reference energies by least squares, and the force RMS, as fairchem's recipe fits them."""
    import numpy as np
    counts = np.vstack([np.bincount(atoms.numbers, minlength=100) for atoms in frames])
    energies = np.array([atoms.get_potential_energy() for atoms in frames])
    references = np.linalg.lstsq(counts, energies, rcond=None)[0]
    force_rms = float(np.sqrt(np.mean(np.concatenate([atoms.get_forces().reshape(-1) for atoms in frames]) ** 2)))
    if not (np.isfinite(references).all() and np.isfinite(force_rms)):
        raise ValueError('Fitting reference energies gave non-finite values; check the labels.')
    if force_rms <= 0:
        # fairchem divides energy and force targets by this scale, so zero would make them NaN or infinite.
        raise ValueError(f"E0s 'average' sets UMA's normalization scale to the force RMS of the training frames, "
                         f"and the {len(frames)} training frames give {force_rms!r} eV/Angstrom: every force is zero, "
                         "as with isolated-atom references alone. Train once more labels with nonzero forces are "
                         "stored, or use E0s 'foundation', which keeps the checkpoint's scale.")
    return references.tolist(), force_rms


def checkpoint_references(checkpoint, task):
    """The checkpoint's own reference energies and energy normalizer for ``task``."""
    import numpy as np
    import torch
    loaded = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for entry in getattr(loaded, 'tasks_config', None) or []:
        if entry.get('name') == f'{task}_energy':
            references = entry['element_references']['element_references']['_args_'][0]
            rmsd = float(entry['normalizer']['rmsd'])
            if not (np.isfinite(rmsd) and rmsd > 0):
                raise ValueError(f"{checkpoint} records an energy normalizer of {rmsd!r} for task {task!r}; "
                                 "fairchem needs a positive scale. Use E0s 'average'.")
            return [float(value) for value in references], rmsd
    raise ValueError(f"{checkpoint} records no reference energies for task {task!r}, so E0s 'foundation' "
                     "can't keep them. Use 'average'.")


def training_config(settings, train_dir, valid_dir, references, normalizer_rmsd, run_dir, seed, device):
    """fairchem's training configuration for one copy, as its UMA templates lay it out, in one file.
    ``settings['ema_decay']`` is a number here, from :func:`ema_decay`."""
    task = settings['task']
    dataset = dict(format='ase_db', transforms=dict(common_transform=dict(dataset_name='${data.dataset_name}'),
                                                    stress_reshape_transform=dict(dataset_name='${data.dataset_name}')))
    # Every task reads charge and spin. write_database sets them as fairchem does for each task.
    dataset['a2g_args'] = {'r_data_keys': ['spin', 'charge']}
    normalizer = {'_target_': 'fairchem.core.modules.normalization.normalizer.Normalizer', 'mean': 0.0,
                  'rmsd': '${data.normalizer_rmsd}'}
    task_base = {'_target_': 'fairchem.core.units.mlip_unit.mlip_unit.Task', 'normalizer': normalizer,
                 'datasets': ['${data.dataset_name}']}
    tasks = [
        dict(task_base, name='energy', level='system', property='energy',
             loss_fn={'_target_': 'fairchem.core.modules.loss.DDPMTLoss',
                      'loss_fn': {'_target_': 'fairchem.core.modules.loss.PerAtomMAELoss'}, 'coefficient': 20},
             out_spec={'dim': [1], 'dtype': 'float32'},
             element_references={'_target_': 'fairchem.core.modules.normalization.element_references.ElementReferences',
                                 'element_references': {'_target_': 'torch.DoubleTensor', '_args_': ['${data.elem_refs}']}},
             metrics=['mae', 'per_atom_mae']),
        dict(task_base, name='forces', level='atom', property='forces', train_on_free_atoms=True, eval_on_free_atoms=True,
             loss_fn={'_target_': 'fairchem.core.modules.loss.DDPMTLoss',
                      'loss_fn': {'_target_': 'fairchem.core.modules.loss.L2NormLoss'}, 'reduction': 'mean', 'coefficient': 2},
             out_spec={'dim': [3], 'dtype': 'float32'}, metrics=['mae', 'cosine_similarity', 'magnitude_error'])]
    stress = settings.get('stress_dataset') is not None
    if stress:
        # As fairchem's energy, force and stress template has it; the stress is the head's (1/V) dE/dε, flattened.
        tasks.append(dict(task_base, name='stress', level='system', property='stress',
                          loss_fn={'_target_': 'fairchem.core.modules.loss.DDPMTLoss',
                                   'loss_fn': {'_target_': 'fairchem.core.modules.loss.MAELoss'}, 'reduction': 'mean',
                                   'coefficient': settings['stress_coefficient']},
                          out_spec={'dim': [1, 9], 'dtype': 'float32'}, metrics=['mae']))
    data = dict(dataset_name=task, elem_refs=list(references), normalizer_rmsd=float(normalizer_rmsd),
                train_dataset=dict(splits=dict(train=dict(src=str(train_dir))), **dataset),
                val_dataset=dict(splits=dict(val=dict(src=str(valid_dir))), **dataset),
                # Without stress_dataset, the model is fine-tuned on energies and forces alone.
                regress_stress=stress, pass_through_head_outputs=True,
                heads=dict(efs=dict(module='fairchem.core.models.uma.escn_md.MLP_EFS_Head')), tasks_list=tasks)

    def loader(source, shuffle):
        return {'_target_': 'fairchem.core.components.common.dataloader_builder.get_dataloader', 'dataset': source,
                'batch_sampler_fn': {'_target_': 'fairchem.core.common.data_parallel.BalancedBatchSampler',
                                     '_partial_': True, 'batch_size': '${batch_size}', 'shuffle': shuffle, 'seed': seed},
                'num_workers': 0,
                'collate_fn': {'_target_': 'fairchem.core.units.mlip_unit.mlip_unit.mt_collater_adapter',
                               'tasks': '${data.tasks_list}'}}

    def concat(key):
        return {'_target_': 'fairchem.core.datasets.mt_concat_dataset.create_concat_dataset',
                'dataset_configs': {task: '${data.%s}' % key},
                'combined_dataset_config': {'sampling': {'type': 'temperature', 'temperature': 1.0}}}

    unit = {'_target_': 'fairchem.core.units.mlip_unit.mlip_unit.MLIPTrainEvalUnit', 'job_config': '${job}',
            'tasks': '${data.tasks_list}',
            'model': {'_target_': 'fairchem.core.units.mlip_unit.mlip_unit.initialize_finetuning_model',
                      # A local file, where fairchem's template downloads by name.
                      'checkpoint_location': str(settings['foundation_model']),
                      'overrides': {'backbone': {'otf_graph': True, 'max_neighbors': '${max_neighbors}',
                                                 'regress_stress': '${data.regress_stress}', 'always_use_pbc': False},
                                    'pass_through_head_outputs': '${data.pass_through_head_outputs}'},
                      'heads': '${data.heads}'},
            'optimizer_fn': {'_target_': 'torch.optim.AdamW', '_partial_': True, 'lr': '${lr}',
                             'weight_decay': '${weight_decay}'},
            'cosine_lr_scheduler_fn': {'_target_': 'alframework.ml_interfaces.fine_tuning.uma.cosine_lr_scheduler',
                                       '_partial_': True, 'warmup_factor': 0.2, 'warmup_epochs': 0.01,
                                       'lr_min_factor': 0.01, 'epochs': '${epochs}', 'steps': '${steps}'},
            'print_every': 10, 'clip_grad_norm': 100, 'ema_decay': settings['ema_decay']}
    model = unit['model']
    model['overrides']['freeze_backbone'] = bool(settings.get('freeze_backbone') or settings.get('lora'))
    if settings.get('lora'):
        model.update(_target_=f'{__package__}.uma_lora.initialize_lora_model',
                     rank=settings['lora_rank'], alpha=settings['lora_alpha'])
    return {
        'defaults': ['_self_'],
        'job': {'device_type': DEVICE_TYPES[device], 'scheduler': {'mode': 'LOCAL', 'ranks_per_node': 1, 'num_nodes': 1},
                'debug': True, 'logger': None, 'run_dir': str(run_dir), 'run_name': 'copy', 'timestamp_id': 'copy',
                'seed': seed},
        'data': data, 'max_neighbors': settings['max_neighbors'], 'epochs': settings['epochs'], 'steps': settings['steps'],
        'batch_size': settings['batch_size'], 'lr': settings['lr'], 'weight_decay': settings['weight_decay'],
        'evaluate_every_n_steps': 100, 'checkpoint_every_n_steps': 1000,
        'train_dataset': concat('train_dataset'), 'train_dataloader': loader('${train_dataset}', True),
        'val_dataset': concat('val_dataset'), 'eval_dataloader': loader('${val_dataset}', False),
        'runner': {'_target_': 'fairchem.core.components.train.train_runner.TrainEvalRunner',
                   'train_dataloader': '${train_dataloader}', 'eval_dataloader': '${eval_dataloader}',
                   'train_eval_unit': unit, 'max_epochs': '${epochs}', 'max_steps': '${steps}',
                   'evaluate_every_n_steps': '${evaluate_every_n_steps}',
                   'callbacks': [{'_target_': 'fairchem.core.components.callbacks.TrainCheckpointCallback',
                                  'checkpoint_every_n_steps': '${checkpoint_every_n_steps}', 'max_saved_checkpoints': 5}]}}


def cosine_lr_scheduler(warmup_factor, warmup_epochs, lr_min_factor, n_iters_per_epoch, optimizer, epochs=None,
                        steps=None):
    """FairChem's warm-up then cosine learning-rate schedule, built from its public ``CosineLRLambda``.

    The same schedule FairChem's UMA fine-tuning configurations build with its private
    ``mlip_unit._get_consine_lr_scheduler``; give either ``epochs`` or ``steps``.
    """
    import torch
    from fairchem.core.modules.scheduler import CosineLRLambda
    if (epochs is None) == (steps is None):
        raise ValueError('Give exactly one of epochs and steps for the learning-rate schedule.')
    total = int(epochs * n_iters_per_epoch) if steps is None else steps
    schedule = CosineLRLambda(warmup_epochs=max(int(warmup_epochs * n_iters_per_epoch), 1),
                              warmup_factor=warmup_factor, epochs=total, lr_min_factor=lr_min_factor)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def fairchem_main():
    """FairChem's command-line entry point, ``fairchem``, as its package registers it."""
    from importlib.metadata import entry_points
    found = entry_points(group='console_scripts', name='fairchem')
    if not found:
        raise RuntimeError("fairchem-core is installed without its 'fairchem' command.")
    return next(iter(found)).load()


def write_database(directory, frames, task):
    """Write frames as fairchem's ASE-LMDB, with the atom counts its samplers read.

    UMA mixes charge and spin embeddings into every task. ``omol`` frames keep the labeler's charge and
    spin multiplicity, defaulting to a neutral singlet. Every other task is pretrained, and sampled, at
    charge 0 and spin 0, so its frames get those values whatever the shard records.
    """
    import numpy as np
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.db import connect

    from alframework.ml_interfaces.fine_tuning import ENERGY_KEY, FORCES_KEY, STRESS_KEY
    directory.mkdir(parents=True, exist_ok=True)
    with connect(str(directory / 'data.0000.aselmdb')) as database:
        for atoms in frames:
            atoms = atoms.copy()
            energy, forces = atoms.info.pop(ENERGY_KEY), atoms.arrays.pop(FORCES_KEY)
            stress = atoms.info.pop(STRESS_KEY, None)
            atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces,
                                               **({} if stress is None else {'stress': stress}))
            if task == 'omol':
                atoms.info.setdefault('charge', 0)
                atoms.info.setdefault('spin', 1)
            else:
                atoms.info.update(charge=0, spin=0)
            database.write(atoms, data=atoms.info)
    np.savez_compressed(directory / 'metadata.npz', natoms=[len(atoms) for atoms in frames])


def fine_tune_uma_member(arguments):
    """Fine-tune one copy. ``arguments`` is what ``UmaFineTuner.train_member`` writes."""
    import argparse
    from importlib.util import find_spec

    from ase.calculators.singlepoint import SinglePointCalculator

    from alframework.ml_interfaces.fine_tuning import ENERGY_KEY, FORCES_KEY, shard_atoms
    from alframework.tools.files import cached_sha256, write_json_atomic

    settings, seed, member_dir = arguments['settings'], int(arguments['seed']), Path(arguments['member_dir'])
    record = settings.get('freeze_backbone') or settings.get('lora') or settings.get('ntk') is not None
    frames = shard_atoms(arguments['shards'], settings['energy_dataset'], settings['forces_dataset'],
                         settings.get('h5_read_workers'), max_inflight_bytes=settings.get('h5_read_max_inflight_bytes'),
                         include_frame_ids=record, stress_dataset=settings.get('stress_dataset'))
    train, valid = split(frames, settings['valid_fraction'], seed)
    molecular_ntk = settings.get('ntk') is not None and settings['task'] == 'omol'
    if molecular_ntk:
        # omol reads charge and spin, so one NTK basis covers one charge and spin multiplicity.
        states = {(atoms.info.get('charge', 0), atoms.info.get('spin', 1)) for atoms in frames}
        if len(states) != 1 or any(len(atoms) < 2 or atoms.pbc.any() for atoms in frames):
            raise ValueError('UMA NTK for omol requires nonperiodic molecules with at least two atoms and one '
                             'charge and spin multiplicity per run.')
    write_database(member_dir / 'data' / 'train', train, settings['task'])
    write_database(member_dir / 'data' / 'valid', valid, settings['task'])
    if record:
        split_record = {'version': 1, 'seed': seed, 'task': settings['task'], 'lora': bool(settings.get('lora'))}
        for name, subset in (('train', train), ('valid', valid)):
            relative = f'data/{name}/data.0000.aselmdb'
            split_record[name] = {'file': relative, 'sha256': cached_sha256(member_dir / relative),
                                  'frames': [frame.info['alf_frame'] for frame in subset]}
        if settings.get('ntk') is not None:
            split_record['ntk'] = settings['ntk']
        if molecular_ntk:
            charge, spin = next(iter(states))
            split_record.update(charge=charge, spin=spin)
        write_json_atomic(member_dir / SPLIT_FILE, split_record)
    if settings['E0s'] == 'average':
        labeled = []
        for atoms in train:
            copy = atoms.copy()
            copy.calc = SinglePointCalculator(copy, energy=atoms.info[ENERGY_KEY], forces=atoms.arrays[FORCES_KEY])
            labeled.append(copy)
        references, rmsd = fitted_references(labeled)
    else:
        references, rmsd = checkpoint_references(settings['foundation_model'], settings['task'])
    settings = dict(settings, ema_decay=ema_decay(settings, len(train)))
    config = training_config(settings, member_dir / 'data' / 'train', member_dir / 'data' / 'valid', references, rmsd,
                             member_dir / 'runs', seed, arguments['device'])
    if find_spec('fairchem.core.components.callbacks') is None:
        config['runner']['callbacks'][0]['_target_'] = 'fairchem.core.components.train.train_runner.TrainCheckpointCallback'
    # JSON is valid YAML, so Hydra reads it.
    (member_dir / CONFIG).write_text(json.dumps(config, indent=1) + '\n')
    print(f"Fine-tuning UMA task {settings['task']} from {settings['foundation_model']}: {len(train)} training and "
          f"{len(valid)} validation structures, seed {seed}, E0s {settings['E0s']}, "
          f"ema_decay {settings['ema_decay']:.4g}.", flush=True)
    fairchem_main()(argparse.Namespace(config=str(member_dir / CONFIG)), [])
    final = member_dir / 'runs' / 'copy' / 'checkpoints' / 'final' / 'inference_ckpt.pt'
    if not final.is_file():
        raise RuntimeError(f'fairchem finished without writing {final}.')
    if settings.get('lora'):
        from alframework.ml_interfaces.fine_tuning.uma_lora import export_lora_checkpoint

        export_lora_checkpoint(final, member_dir / MODEL_NAME, member_dir / LORA_FILE)
    else:
        shutil.copyfile(final, member_dir / MODEL_NAME)
    if not settings['keep_training_checkpoints']:
        # Resume checkpoints hold optimizer state and several copies of the weights; the copy is in uma.pt.
        shutil.rmtree(member_dir / 'runs' / 'copy' / 'checkpoints')


class UmaBatchedEnsemble:
    """Factory for every fine-tuned UMA copy, evaluated on a whole batch through fairchem's TorchSim model."""

    def __new__(cls, model_directory, task, device='cuda:0', dtype='float32', charge=None, spin=None):
        if task not in TASKS:
            raise ValueError(f'load_uma_batched_ensemble needs the task the copies were fine-tuned on: one of {TASKS}.')
        import torch
        from fairchem.core.calculate.torchsim_interface import FairChemModel

        from alframework.ml_interfaces.torchsim_ensemble import TorchSimBatchedEnsemble
        if task == 'omol':
            # ALF's engines pass no charge or spin per structure; without them, fairchem would use spin 0.
            charge = 0 if charge is None else charge
            spin = 1 if spin is None else spin
        precision = torch.float64 if dtype == 'float64' else torch.float32
        models = [FairChemModel(str(path), task_name=task, device=torch.device(device), dtype=precision)
                  for path in sorted(Path(model_directory).glob(f'model-*/{MODEL_NAME}'))]
        return TorchSimBatchedEnsemble(models, device=device, dtype=dtype, charge=charge, spin=spin,
                                       source=model_directory)


def load_uma_batched_ensemble(model_directory, task, device='cuda:0', dtype='float32', charge=None, spin=None):
    """Load fine-tuned UMA copies for batched sampling (``batched_calculator`` loader).

    ``task`` must be the one they were fine-tuned on. For ``omol``, ``charge`` and ``spin`` apply to
    every structure sampled, and default to a neutral singlet.
    """
    return UmaBatchedEnsemble(model_directory, task, device=device, dtype=dtype, charge=charge, spin=spin)


if __name__ == '__main__':
    fine_tune_uma_member(json.loads(Path(sys.argv[1]).read_text()))
