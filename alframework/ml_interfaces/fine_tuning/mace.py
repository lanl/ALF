"""MACE in ALF: fine-tune a MACE foundation model on ALF's labels, and sample with the copies.

``MaceFineTuner`` is the MACE adapter for ``fine_tuning.fine_tune_ensemble_task``. It writes ALF's shards
as extended XYZ and runs MACE's own training (``python -m mace.cli.run_train``) once per copy, in
that copy's directory, so each copy keeps MACE's logs and checkpoints. ``load_mace_batched_ensemble``
loads the copies for the TorchSim and ALCHEMI sampling engines.

Nothing here imports MACE or Torch until it's used, so ALF runs without them installed.
"""
import json
import subprocess
import sys
from pathlib import Path

from alframework.ml_interfaces.fine_tuning import ENERGY_KEY, FORCES_KEY, shard_atoms
from alframework.ml_interfaces.torchsim_ensemble import TorchSimBatchedEnsemble

MODEL_NAME = 'mace'
# With fine_tune.ntk, ALF makes each copy's training and validation split itself and records it, so the
# NTK basis covers exactly the frames the copy trained on.
FRAMES_FILE = 'train_frames.json'
NTK_TRAIN, NTK_VALID = 'ntk_train.xyz', 'ntk_valid.xyz'
TRAIN_SPLIT, VALID_SPLIT = 'train_split.xyz', 'valid_split.xyz'
SPLIT_FILE = 'training_split.json'
BASIS_FILE = 'ntk_basis.npz'
NTK_PARAMETERS = ('readouts', 'trainable')
NTK_DEFAULTS = dict(energy_scale=0.05, force_scale=0.1, sketch_dim=64, seed=0, ridge_factor=1e-3,
                    parameters='readouts')
DTYPES = ('float32', 'float64')
E0_CHOICES = ('average', 'foundation', 'estimated')
# Arguments ALF sets itself, from fine_tune settings or per copy.
MANAGED = {'name', 'seed', 'train_file', 'valid_file', 'valid_fraction', 'foundation_model', 'E0s',
           'energy_key', 'forces_key', 'lr', 'max_num_epochs', 'batch_size', 'valid_batch_size', 'device',
           'default_dtype', 'multiheads_finetuning', 'pt_train_file', 'freeze', 'lora', 'lora_rank', 'lora_alpha',
           'model_dir', 'work_dir', 'log_dir', 'checkpoints_dir', 'results_dir'}
# Defaults from MACE's own fine-tuning guidance (mace-docs, "Fine-tuning foundation models"), which
# mace_options can override: plain (naive) fine-tuning, and multihead fine-tuning with replay.
GUIDE = 'https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html'
NAIVE = dict(learning_rate=1e-3, max_num_epochs=6, options=dict(
    ema=True, ema_decay=0.999, amsgrad=True, clip_grad=1.0, weight_decay=0.0, energy_weight=10.0, forces_weight=10.0,
    scaling='rms_forces_scaling'))
REPLAY = dict(learning_rate=1e-4, max_num_epochs=20, options=dict(NAIVE['options'], ema_decay=0.9999))


def _positive(settings, key, kind):
    value = settings[key]
    kinds = (int, float) if kind is float else (kind,)
    if isinstance(value, bool) or not isinstance(value, kinds) or value <= 0:
        raise ValueError(f'fine_tune.{key} must be a positive {kind.__name__}, not {value!r}.')


class MaceFineTuner:
    """Fine-tune a MACE foundation model with MACE's own training. Settings come from ``fine_tune``.

    ``E0s`` has no default, because it depends on the labels' level of theory. MACE recommends
    isolated-atom energies (a dictionary from atomic number to energy, or a ``.json`` file), or else
    ``"estimated"``; ``"foundation"`` only for labels at the foundation model's level of theory; and
    not ``"average"``. Without ``replay_file``, copies are fine-tuned on ALF's labels alone; with it,
    MACE's multihead fine-tuning also trains on that local sample of the foundation model's data, to
    limit forgetting. The other defaults follow MACE's guidance for each of the two.

    ``lora`` (with ``lora_rank``, default 4, and ``lora_alpha``, default 1) freezes the foundation model and
    trains low-rank adapters in it, through MACE's own ``--lora``. MACE merges them into the model's
    weights when training ends, so the saved copy loads like any other.

    ``ntk`` fits a single-model NTK basis on each copy after training, for ``ntk.mace.load_mace_ntk``.
    The block can set ``energy_scale`` (eV), ``force_scale`` (eV/Å), ``sketch_dim``, ``seed``,
    ``ridge_factor``, and ``parameters``. ``parameters`` is ``"readouts"`` (the default), the readout
    layers, or ``"trainable"``, the parameters ``freeze`` left trainable. LoRA is merged into the weights,
    so it allows only ``"readouts"``.
    """

    def __init__(self, settings):
        settings = dict(settings)
        recipe = REPLAY if settings.get('replay_file') else NAIVE
        settings.setdefault('learning_rate', recipe['learning_rate'])
        settings.setdefault('max_num_epochs', recipe['max_num_epochs'])
        settings.setdefault('batch_size', 2)
        settings.setdefault('valid_fraction', 0.1)
        settings.setdefault('dtype', 'float64')
        settings.setdefault('freeze', None)
        settings.setdefault('lora', False)
        settings.setdefault('lora_rank', 4)
        settings.setdefault('lora_alpha', 1.0)
        settings.setdefault('replay_file', None)
        settings.setdefault('energy_dataset', 'energy')
        settings.setdefault('forces_dataset', 'forces')
        settings.setdefault('mace_options', {})
        settings.setdefault('ntk', None)
        if 'E0s' not in settings:
            raise ValueError("fine_tune.E0s is required, because it depends on the labels' level of theory: "
                             f"one of {E0_CHOICES}, a dictionary from atomic number to energy, or a .json file.")
        e0s = settings['E0s']
        if isinstance(e0s, dict):
            settings['E0s'] = str({int(z): float(energy) for z, energy in e0s.items()})
        elif not (isinstance(e0s, str) and (e0s.lower() in E0_CHOICES or e0s.endswith('.json'))):
            raise ValueError(f'fine_tune.E0s must be one of {E0_CHOICES}, a dictionary, or a .json file, not {e0s!r}.')
        _positive(settings, 'learning_rate', float)
        _positive(settings, 'max_num_epochs', int)
        _positive(settings, 'batch_size', int)
        if not isinstance(settings['lora'], bool):
            raise ValueError('fine_tune.lora must be true or false.')
        _positive(settings, 'lora_rank', int)
        _positive(settings, 'lora_alpha', float)
        if not 0 < settings['valid_fraction'] < 1:
            raise ValueError('fine_tune.valid_fraction must be between 0 and 1.')
        if settings['dtype'] not in DTYPES:
            raise ValueError(f"fine_tune.dtype must be one of {DTYPES}, not {settings['dtype']!r}.")
        freeze = settings['freeze']
        if freeze is not None and (isinstance(freeze, bool) or not isinstance(freeze, int)):
            raise ValueError('fine_tune.freeze must be an integer, as for MACE\'s --freeze, or null.')
        options = settings['mace_options']
        if not isinstance(options, dict):
            raise ValueError('fine_tune.mace_options must be a dictionary of extra mace_run_train arguments.')
        clash = sorted(MANAGED & set(options))
        if clash:
            raise ValueError(f'fine_tune.mace_options may not set {clash}; ALF sets them from fine_tune settings.')
        ntk = settings['ntk']
        if ntk is not None:
            if not isinstance(ntk, dict) or set(ntk) - set(NTK_DEFAULTS):
                raise ValueError(f'fine_tune.ntk takes settings from {sorted(NTK_DEFAULTS)}.')
            ntk = {**NTK_DEFAULTS, **ntk}
            for key in ('energy_scale', 'force_scale', 'ridge_factor'):
                _positive(ntk, key, float)
            _positive(ntk, 'sketch_dim', int)
            if isinstance(ntk['seed'], bool) or not isinstance(ntk['seed'], int) or ntk['seed'] < 0:
                raise ValueError('fine_tune.ntk.seed must be a nonnegative integer.')
            if ntk['parameters'] not in NTK_PARAMETERS:
                raise ValueError(f'fine_tune.ntk.parameters must be one of {NTK_PARAMETERS}.')
            if settings['lora'] and ntk['parameters'] == 'trainable':
                raise ValueError('MACE merges LoRA into the weights, so fine_tune.ntk.parameters must be '
                                 '"readouts" with lora.')
            settings['ntk'] = ntk
        # MACE's recommended options, under any the user sets; recorded in full in the lineage.
        settings['mace_options'] = {**recipe['options'], **options}
        self.settings = settings

    def validate(self, master_config):
        properties = master_config.get('properties_list') or {}
        names = {spec[0] for spec in properties.values()}
        for key, dataset in (('energy', self.settings['energy_dataset']), ('forces', self.settings['forces_dataset'])):
            if dataset not in names:
                raise ValueError(f"MACE fine-tuning reads '{dataset}' from each shard, so properties_list must store "
                                 f"'{key}' there. Set fine_tune.{key}_dataset to match.")
        replay = self.settings['replay_file']
        if replay is not None and not Path(replay).is_file():
            raise ValueError(f'fine_tune.replay_file not found: {replay}')
        if str(self.settings['E0s']).lower() == 'average':
            print("Warning: fine_tune.E0s is 'average', which MACE's fine-tuning guidance advises against. It "
                  f"recommends isolated-atom energies, or 'estimated'; see {GUIDE}.", flush=True)

    def identity(self):
        from importlib.metadata import PackageNotFoundError, version
        try:
            package_version = version('mace-torch')
        except PackageNotFoundError:
            package_version = None
        return dict(package='mace-torch', package_version=package_version)

    def prepare_data(self, shards, member_dir):
        """Write every labeled frame in ``shards`` to ``member_dir/train.xyz``, in eV and eV/Å."""
        from ase.io import write
        record = self.settings['ntk'] is not None
        frames = shard_atoms(shards, self.settings['energy_dataset'], self.settings['forces_dataset'],
                             self.settings.get('h5_read_workers'),
                             max_inflight_bytes=self.settings.get('h5_read_max_inflight_bytes'),
                             include_frame_ids=record)
        if not frames:
            raise ValueError('There are no labeled frames to fine-tune on.')
        from alframework.tools.files import replaced_atomically, write_json_atomic
        if record:
            # Frame IDs go beside the extended XYZ, in the same order, rather than into its comment lines.
            write_json_atomic(Path(member_dir) / FRAMES_FILE, [atoms.info.pop('alf_frame') for atoms in frames])
        path = Path(member_dir) / 'train.xyz'
        with replaced_atomically(path, suffix='.tmp', durable=False) as temporary:
            write(str(temporary), frames, format='extxyz')
        return str(path)

    def command(self, data, member_dir, seed, device, valid_file):
        s = self.settings
        arguments = dict(name=MODEL_NAME, work_dir=member_dir, model_dir=member_dir, seed=seed,
                         foundation_model=s['foundation_model'], train_file=data, valid_file=valid_file,
                         E0s=s['E0s'], energy_key=ENERGY_KEY, forces_key=FORCES_KEY, lr=s['learning_rate'],
                         max_num_epochs=s['max_num_epochs'], batch_size=s['batch_size'],
                         valid_batch_size=s['batch_size'], device=device, default_dtype=s['dtype'],
                         multiheads_finetuning=s['replay_file'] is not None)
        if s['replay_file'] is not None:
            arguments['pt_train_file'] = s['replay_file']
        if s['freeze'] is not None:
            arguments['freeze'] = s['freeze']
        if s['lora']:
            arguments.update(lora='True', lora_rank=s['lora_rank'], lora_alpha=s['lora_alpha'])
        arguments.update(s['mace_options'])
        command = [sys.executable, '-m', 'mace.cli.run_train']
        for key, value in arguments.items():
            if isinstance(value, bool) and key != 'multiheads_finetuning':
                if value:  # A switch, such as --swa.
                    command.append(f'--{key}')
            else:
                command.append(f'--{key}={value}')
        return command

    def record_split(self, data, member_dir, seed):
        """Split ``data`` with this copy's seed, write both parts, and record which frames each holds."""
        from ase.io import read, write

        from alframework.ml_interfaces.fine_tuning import split_frames
        from alframework.tools.files import cached_sha256, write_json_atomic
        member_dir = Path(member_dir)
        frames = read(data, index=':', format='extxyz')
        ids = json.loads((member_dir / FRAMES_FILE).read_text())
        if len(ids) != len(frames):
            raise ValueError(f'{member_dir / FRAMES_FILE} lists {len(ids)} frames for {len(frames)} in {data}.')
        for atoms, frame in zip(frames, ids):
            atoms.info['alf_frame'] = frame
        train, valid = split_frames(frames, self.settings['valid_fraction'], seed)
        record = {'version': 1, 'seed': seed, 'ntk': self.settings['ntk'], 'freeze': self.settings['freeze'],
                  'lora': self.settings['lora'], 'replay': self.settings['replay_file'] is not None}
        for name, file, subset in (('train', NTK_TRAIN, train), ('valid', NTK_VALID, valid)):
            frames_ids = [atoms.info.pop('alf_frame') for atoms in subset]
            write(str(member_dir / file), subset, format='extxyz')
            record[name] = {'file': file, 'sha256': cached_sha256(member_dir / file), 'frames': frames_ids}
        write_json_atomic(member_dir / SPLIT_FILE, record)
        return str(member_dir / NTK_TRAIN), str(member_dir / NTK_VALID)

    def split_data(self, data, member_dir, seed):
        """Split ``data`` with this copy's seed into ``train_split.xyz`` and ``valid_split.xyz``.

        ALF splits rather than MACE, so ``valid_fraction`` is sized as in every other trainer.
        """
        from ase.io import read, write

        from alframework.ml_interfaces.fine_tuning import split_frames
        member_dir = Path(member_dir)
        train, valid = split_frames(read(data, index=':', format='extxyz'), self.settings['valid_fraction'], seed)
        for file, subset in ((TRAIN_SPLIT, train), (VALID_SPLIT, valid)):
            write(str(member_dir / file), subset, format='extxyz')
        return str(member_dir / TRAIN_SPLIT), str(member_dir / VALID_SPLIT)

    def train_member(self, data, member_dir, member, seed, device, environment):
        member_dir = Path(member_dir)
        if self.settings['ntk'] is not None:
            data, valid = self.record_split(data, member_dir, seed)
        else:
            data, valid = self.split_data(data, member_dir, seed)
        log = member_dir / 'train.log'
        with open(log, 'w') as handle:
            finished = subprocess.run(self.command(data, str(member_dir), seed, device, valid_file=valid),
                                      cwd=member_dir, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if finished.returncode != 0:
            tail = log.read_text(errors='replace').strip().splitlines()[-5:]
            raise RuntimeError(f'MACE training in {member_dir} exited with {finished.returncode}: ' + ' | '.join(tail))
        if self.settings['ntk'] is not None:
            fit_device = 'cuda:0' if device == 'cuda' else device
            log = member_dir / 'ntk_fit.log'
            command = [sys.executable, '-m', 'alframework.ml_interfaces.ntk.mace', str(member_dir), fit_device]
            with log.open('w') as handle:
                finished = subprocess.run(command, cwd=member_dir, env=environment, stdout=handle,
                                          stderr=subprocess.STDOUT)
            if finished.returncode:
                tail = log.read_text(errors='replace').strip().splitlines()[-5:]
                raise RuntimeError(f'MACE NTK preparation in {member_dir} failed: ' + ' | '.join(tail))

    def member_complete(self, member_dir):
        files = [f'{MODEL_NAME}.model']
        if self.settings['ntk'] is not None:
            files.extend((SPLIT_FILE, BASIS_FILE))
        return all((Path(member_dir) / name).is_file() for name in files)


class MaceBatchedEnsemble(TorchSimBatchedEnsemble):
    """Every fine-tuned MACE copy, evaluated on a whole batch through MACE's own TorchSim interface."""

    def __init__(self, model_directory, device='cuda:0', dtype='float32', models=None):
        if models is None:
            import torch
            from mace.calculators.mace_torchsim import MaceTorchSimModel
            paths = sorted(Path(model_directory).glob(f'model-*/{MODEL_NAME}.model'))
            models = [MaceTorchSimModel(str(path), device=torch.device(device),
                                        dtype=torch.float64 if dtype == 'float64' else torch.float32,
                                        compute_forces=True, compute_stress=False) for path in paths]
        super().__init__(models, device=device, dtype=dtype, source=model_directory)


def load_mace_batched_ensemble(model_directory, device='cuda:0', dtype='float32'):
    """Load fine-tuned MACE copies for batched sampling (``batched_calculator`` loader)."""
    return MaceBatchedEnsemble(model_directory, device=device, dtype=dtype)


def mace_mliap_member(member_directory, device='cpu', outputs=()):
    """MACE's ML-IAP Unified model for one fine-tuned copy, for ``driver.engine: lammps`` (``lammps.mliap_member``).

    MACE places the model on the device of LAMMPS's KOKKOS data, or on the CPU without KOKKOS. A model with more
    than one interaction layer needs LAMMPS's KOKKOS coupling, which exchanges the features of ghost atoms.
    """
    if outputs:
        raise ValueError(f'MACE members report no per-atom outputs {list(outputs)}; only the atom energies\' spread '
                         f'(atom_energies with reduce "std") is available.')
    import torch
    from mace.calculators.lammps_mliap_mace import LAMMPS_MLIAP_MACE

    model = torch.load(Path(member_directory) / f'{MODEL_NAME}.model', map_location='cpu', weights_only=False)
    member = LAMMPS_MLIAP_MACE(model)
    config = getattr(member, 'config', None)
    if str(device) == 'cpu' and hasattr(config, 'allow_cpu'):
        # Under KOKKOS, MACE expects a GPU unless told otherwise (MACE_ALLOW_CPU); ALF's device says the CPU.
        config.allow_cpu = True
    return member
