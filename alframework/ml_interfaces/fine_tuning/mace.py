"""MACE in ALF: fine-tune a MACE foundation model on ALF's labels, and sample with the copies.

``MaceFineTuner`` is the MACE adapter for ``fine_tuning.fine_tune_ensemble_task``. It writes ALF's shards
as extended XYZ and runs MACE's own training (``python -m mace.cli.run_train``) once per copy, in
that copy's directory, so each copy keeps MACE's logs and checkpoints. ``load_mace_batched_ensemble``
loads the copies for the TorchSim and ALCHEMI sampling engines.

Nothing here imports MACE or Torch until it's used, so ALF runs without them installed.
"""
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

from alframework.ml_interfaces.fine_tuning import (BASIS_FILE, ENERGY_KEY, FORCES_KEY, NTK_DEFAULTS as SHARED_NTK,
                                                   SPLIT_FILE, STRESS_KEY, run_ntk_fit, shard_atoms)
from alframework.ml_interfaces.torchsim_ensemble import TorchSimBatchedEnsemble
from alframework.tools.config import finite_float, integer

MODEL_NAME = 'mace'
# With fine_tune.ntk, ALF makes each copy's training and validation split itself and records it, so the
# NTK basis covers exactly the frames the copy trained on.
FRAMES_FILE = 'train_frames.json'
NTK_TRAIN, NTK_VALID = 'ntk_train.xyz', 'ntk_valid.xyz'
TRAIN_SPLIT, VALID_SPLIT = 'train_split.xyz', 'valid_split.xyz'
NTK_PARAMETERS = ('readouts', 'trainable')
NTK_DEFAULTS = dict(SHARED_NTK, parameters='readouts')
DTYPES = ('float32', 'float64')
E0_CHOICES = ('average', 'foundation', 'estimated')
# Arguments ALF sets itself, from fine_tune settings or per copy.
MANAGED = {'name', 'seed', 'train_file', 'valid_file', 'valid_fraction', 'foundation_model', 'E0s',
           'energy_key', 'forces_key', 'stress_key', 'lr', 'max_num_epochs', 'batch_size', 'valid_batch_size', 'device',
           'default_dtype', 'multiheads_finetuning', 'pt_train_file', 'freeze', 'lora', 'lora_rank', 'lora_alpha',
           'model_dir', 'work_dir', 'log_dir', 'checkpoints_dir', 'results_dir'}
# The other settings' defaults. Those of learning_rate and max_num_epochs depend on replay_file, below.
DEFAULTS = dict(batch_size=2, valid_fraction=0.1, dtype='float64', freeze=None, lora=False, lora_rank=4, lora_alpha=1.0,
                replay_file=None, energy_dataset='energy', forces_dataset='forces', stress_dataset=None,
                mace_options={}, ntk=None)
#: ``mace_run_train`` arguments that take no value: naming one turns it on. MACE's other true-or-false arguments take
#: ``True`` or ``False``.
SWITCHES = {'distributed', 'pair_repulsion', 'disallow_random_padding_pt', 'amsgrad', 'swa', 'stage_two', 'lbfgs', 'ema',
            'keep_checkpoints', 'save_all_checkpoints', 'restart_latest', 'save_cpu', 'dry_run', 'wandb'}
# Defaults from MACE's own fine-tuning guidance (mace-docs, "Fine-tuning foundation models"), which
# mace_options can override: plain (naive) fine-tuning, and multihead fine-tuning with replay.
GUIDE = 'https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html'
NAIVE = dict(learning_rate=1e-3, max_num_epochs=6, options=dict(
    ema=True, ema_decay=0.999, amsgrad=True, clip_grad=1.0, weight_decay=0.0, energy_weight=10.0, forces_weight=10.0,
    scaling='rms_forces_scaling'))
# With replay, MACE always trains on its universal loss, and without force_mh_ft_lr it replaces the learning rate, ema
# and ema_decay with its own.
REPLAY_LOSS = 'universal'
REPLAY = dict(learning_rate=1e-4, max_num_epochs=20, options=dict(NAIVE['options'], ema_decay=0.9999, loss=REPLAY_LOSS,
                                                                  force_mh_ft_lr=True))
#: Where ``shard_atoms`` puts a frame's charge and spin multiplicity, and where MACE's reader looks for them.
STATE_KEYS = (('charge', 'total_charge'), ('spin', 'total_spin'))
#: MACE losses that include stress; with ``stress_dataset`` and no replay, ``mace_options.loss`` defaults to the first.
STRESS_LOSSES = ('stress', 'huber', 'universal')


def _second_stage(options):
    """Whether ``mace_options`` ask for MACE's second training stage, by either of its names."""
    return bool(options.get('swa') or options.get('stage_two'))


def member_model(member_directory):
    """The file to sample a copy with: with ``swa``, the model of MACE's second and last training stage, else its
    only model. MACE writes both, and ``mace.model`` is the first stage's."""
    second = Path(member_directory) / f'{MODEL_NAME}_stagetwo.model'
    return second if second.is_file() else Path(member_directory) / f'{MODEL_NAME}.model'


def reads_charge_and_spin(model):
    """Whether a MACE model takes a structure's total charge or spin multiplicity. Most take neither."""
    return (any(base.__name__ == 'PolarMACE' for base in type(model).__mro__)
            or any(key in (getattr(model, 'embedding_specs', None) or ()) for _, key in STATE_KEYS))


def require_replay_labels(path):
    """Refuse an extended XYZ replay file with neither energies nor forces under the names MACE is told to read.

    ASE reads a file's plain ``energy`` and ``forces`` into a calculator, where MACE doesn't look. MACE's reader takes
    the file if any frame has either label, and so does this."""
    if Path(path).suffix.lower() not in ('.xyz', '.extxyz'):
        return
    from ase.io import iread
    if not any(ENERGY_KEY in atoms.info or FORCES_KEY in atoms.arrays for atoms in iread(str(path), index=':')):
        raise ValueError(f'fine_tune.replay_file {path} has no labels MACE can read. Store each frame\'s energy (eV) as '
                         f'{ENERGY_KEY} and its forces (eV/Å) as {FORCES_KEY}; the fine-tuning guide for MACE shows '
                         'how to rename them.')


class MaceFineTuner:
    """Fine-tune a MACE foundation model with MACE's own training. Settings come from ``fine_tune``.

    ``E0s`` has no default, because it depends on the labels' level of theory. MACE recommends
    isolated-atom energies (a dictionary from atomic number to energy, or a ``.json`` file), or else
    ``"estimated"``; ``"foundation"`` only for labels at the foundation model's level of theory; and
    not ``"average"``. Without ``replay_file``, copies are fine-tuned on ALF's labels alone; with it,
    MACE's multihead fine-tuning also trains on that local sample of the foundation model's data, to
    limit forgetting. Its energies and forces are read as ``REF_energy`` and ``REF_forces``. The other defaults follow
    MACE's guidance for each of the two.

    ``lora`` (with ``lora_rank``, default 4, and ``lora_alpha``, default 1) freezes the foundation model and
    trains low-rank adapters in it, through MACE's own ``--lora``. MACE merges them into the model's
    weights when training ends, so the saved copy loads like any other.

    ``ntk`` fits a single-model NTK basis on each copy after training, for ``ntk.mace.load_mace_ntk``.
    The block can set ``energy_scale`` (eV), ``force_scale`` (eV/Å), ``sketch_dim``, ``seed``,
    ``ridge_factor``, and ``parameters``. ``parameters`` is ``"readouts"`` (the default), the readout
    layers, or ``"trainable"``, the parameters ``freeze`` left trainable. LoRA is merged into the weights,
    so it allows only ``"readouts"``.

    ``stress_dataset`` names the shard dataset of reference stress (eV/Å³, in ASE's Voigt order and sign) to train
    on as well, through MACE's stress loss: ``mace_options.loss`` defaults to ``"stress"``, and may be
    ``"huber"`` or ``"universal"``, the only loss MACE uses with replay; ``mace_options.stress_weight`` sets its
    weight, MACE's own default otherwise.

    With ``mace_options.swa``, the copy to sample is the second stage's model (:func:`member_model`).
    """

    #: The ``fine_tune`` settings this adapter reads, beside ``fine_tuning.COMMON_SETTINGS``.
    SETTINGS = frozenset((*DEFAULTS, 'learning_rate', 'max_num_epochs'))

    def __init__(self, settings):
        recipe = REPLAY if settings.get('replay_file') else NAIVE
        settings = {**DEFAULTS, 'learning_rate': recipe['learning_rate'], 'max_num_epochs': recipe['max_num_epochs'],
                    **settings}
        if 'E0s' not in settings:
            raise ValueError("fine_tune.E0s is required, because it depends on the labels' level of theory: "
                             f"one of {E0_CHOICES}, a dictionary from atomic number to energy, or a .json file.")
        e0s = settings['E0s']
        if isinstance(e0s, dict):
            settings['E0s'] = str({int(z): float(energy) for z, energy in e0s.items()})
        elif not (isinstance(e0s, str) and (e0s.lower() in E0_CHOICES or e0s.endswith('.json'))):
            raise ValueError(f'fine_tune.E0s must be one of {E0_CHOICES}, a dictionary, or a .json file, not {e0s!r}.')
        elif recipe is REPLAY and e0s.lower() == 'average':
            raise ValueError("fine_tune.E0s is 'average', which MACE's training with a replay_file refuses; give "
                             "isolated-atom energies or use 'estimated'.")
        finite_float(settings['learning_rate'], 'fine_tune.learning_rate', positive=True)
        integer(settings['max_num_epochs'], 'fine_tune.max_num_epochs', minimum=1)
        integer(settings['batch_size'], 'fine_tune.batch_size', minimum=1)
        if not isinstance(settings['lora'], bool):
            raise ValueError('fine_tune.lora must be true or false.')
        integer(settings['lora_rank'], 'fine_tune.lora_rank', minimum=1)
        finite_float(settings['lora_alpha'], 'fine_tune.lora_alpha', positive=True)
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
        if options.get('amsgrad') is False:
            raise ValueError('fine_tune.mace_options.amsgrad is false, but MACE uses AMSGrad by default and has no '
                             'argument that turns it off; remove amsgrad.')
        if recipe is REPLAY and options.get('loss', REPLAY_LOSS) != REPLAY_LOSS:
            raise ValueError(f"fine_tune.mace_options.loss is {options['loss']!r}, but with a replay_file MACE always "
                             f'trains on its {REPLAY_LOSS!r} loss; remove loss, or remove replay_file.')
        if _second_stage(options):
            epochs = settings['max_num_epochs']
            # MACE's default is three quarters of the way through. A stage that starts too late never runs.
            start = options.get('start_swa', options.get('start_stage_two')) or max(1, epochs // 4 * 3)
            if start >= epochs:
                raise ValueError(f'fine_tune.mace_options.start_swa is {start}, but fine_tune.max_num_epochs is '
                                 f"{epochs}, so MACE's second stage (swa) would never run. Start it earlier, train "
                                 'for more epochs, or remove swa.')
        if settings['stress_dataset'] is not None:
            options = {'loss': recipe['options'].get('loss', STRESS_LOSSES[0]), **options}
            if options['loss'] not in STRESS_LOSSES:
                raise ValueError(f"fine_tune.mace_options.loss is {options['loss']!r}, which leaves out the stress "
                                 f'that fine_tune.stress_dataset asks for; use one of {STRESS_LOSSES}, or remove '
                                 'stress_dataset.')
        ntk = settings['ntk']
        if ntk is not None:
            from alframework.ml_interfaces.fine_tuning import ntk_settings

            ntk = ntk_settings(ntk, NTK_DEFAULTS)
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
        if self.settings['stress_dataset'] is not None:
            from alframework.tools.label_validation import require_stored_stress
            require_stored_stress(properties, self.settings['stress_dataset'], 'fine_tune.stress_dataset')
        from alframework.tools.label_hdf5 import require_ev_labels
        require_ev_labels(master_config, self.settings['energy_dataset'], self.settings['forces_dataset'],
                          'MACE fine-tuning', stress_dataset=self.settings['stress_dataset'])
        replay = self.settings['replay_file']
        if replay is not None and not Path(replay).is_file():
            raise ValueError(f'fine_tune.replay_file not found: {replay}')
        if replay is not None and not self.settings['mace_options'].get('pseudolabel_replay'):
            require_replay_labels(replay)
        self.check_arguments()
        if str(self.settings['E0s']).lower() == 'average':
            print("Warning: fine_tune.E0s is 'average', which MACE's fine-tuning guidance advises against. It "
                  f"recommends isolated-atom energies, or 'estimated'; see {GUIDE}.", flush=True)

    def check_arguments(self):
        """Where MACE is installed, have its own parser read the training arguments, so a misspelled option or a value
        of the wrong kind in ``mace_options`` stops the run at startup instead of in training."""
        try:
            from mace.tools import build_default_arg_parser
        except ImportError:
            return
        messages = io.StringIO()
        try:
            with contextlib.redirect_stderr(messages):
                build_default_arg_parser().parse_args(
                    self.command('train.xyz', '.', 0, self.settings['device'], 'valid.xyz')[3:])
        except SystemExit:
            reason = messages.getvalue().strip().rpartition('error: ')[2]
            raise ValueError(f"MACE's training refuses its arguments ({reason}); check fine_tune.mace_options."
                             ) from None

    def identity(self):
        from importlib.metadata import PackageNotFoundError, version
        try:
            package_version = version('mace-torch')
        except PackageNotFoundError:
            package_version = None
        return dict(package='mace-torch', package_version=package_version)

    def prepare_data(self, shards, member_dir):
        """Write every labeled frame in ``shards`` to ``member_dir/train.xyz``, in eV, eV/Å and eV/Å³, with the
        charge and spin multiplicity its shard stores under the names MACE reads."""
        from ase.io import write
        record = self.settings['ntk'] is not None
        frames = shard_atoms(shards, self.settings['energy_dataset'], self.settings['forces_dataset'],
                             self.settings.get('h5_read_workers'),
                             max_inflight_bytes=self.settings.get('h5_read_max_inflight_bytes'),
                             include_frame_ids=record, stress_dataset=self.settings['stress_dataset'])
        if not frames:
            raise ValueError('There are no labeled frames to fine-tune on.')
        for atoms in frames:
            atoms.info.update({key: atoms.info[name] for name, key in STATE_KEYS if name in atoms.info})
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
        if s['stress_dataset'] is not None:
            arguments['stress_key'] = STRESS_KEY
        if s['replay_file'] is not None:
            arguments['pt_train_file'] = s['replay_file']
        if s['freeze'] is not None:
            arguments['freeze'] = s['freeze']
        if s['lora']:
            arguments.update(lora='True', lora_rank=s['lora_rank'], lora_alpha=s['lora_alpha'])
        arguments.update(s['mace_options'])
        command = [sys.executable, '-m', 'mace.cli.run_train']
        for key, value in arguments.items():
            if key in SWITCHES and isinstance(value, bool):
                if value:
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
            run_ntk_fit('MACE', [sys.executable, '-m', 'alframework.ml_interfaces.ntk.mace', str(member_dir)],
                        member_dir, device, environment)

    def member_complete(self, member_dir):
        files = [f'{MODEL_NAME}.model']
        if _second_stage(self.settings['mace_options']):
            files.append(f'{MODEL_NAME}_stagetwo.model')
        if self.settings['ntk'] is not None:
            files.extend((SPLIT_FILE, BASIS_FILE))
        return all((Path(member_dir) / name).is_file() for name in files)


# Searches MACE's TorchSim model can use for any periodicity: ALF's on-device ones, or "torchsim" for TorchSim's own
# choice. ALF's "ase" and "vesin" searches handle only fully periodic systems, one at a time on the CPU.
MACE_NEIGHBOR_BACKENDS = ('auto', 'alchemiops', 'torch_linked_cell', 'torch_n2', 'torchsim')


def mace_neighbor_list(backend='auto'):
    """The ``neighbor_list_fn`` for MACE's TorchSim model, or None for TorchSim's own choice (``"torchsim"``).

    ``"auto"`` is ALF's :func:`~alframework.tools.geometry.neighbor_search`: ALCHEMI's cell list on NVIDIA GPUs,
    else TorchSim's linked cell. TorchSim's own choice is ALCHEMI's all-pairs search on NVIDIA GPUs, else Vesin
    one system at a time on the CPU when it is installed, else the linked cell.
    """
    if backend not in MACE_NEIGHBOR_BACKENDS:
        raise ValueError(f'MACE neighbor_backend must be one of {list(MACE_NEIGHBOR_BACKENDS)}; received {backend!r}.')
    if backend == 'torchsim':
        return None
    from alframework.tools.geometry import neighbor_search
    return neighbor_search(backend)


class MaceBatchedEnsemble(TorchSimBatchedEnsemble):
    """Every fine-tuned MACE copy, evaluated on a whole batch through MACE's own TorchSim interface."""

    def __init__(self, model_directory, device='cuda:0', dtype='float32', models=None, neighbor_backend='auto',
                 charge=None, spin=None):
        search = mace_neighbor_list(neighbor_backend)  # check the name now, also for given models
        if models is None:
            import torch
            from mace.calculators.mace_torchsim import MaceTorchSimModel
            paths = [member_model(member) for member in sorted(Path(model_directory).glob('model-*'))]
            models = [MaceTorchSimModel(str(path), device=torch.device(device),
                                        dtype=torch.float64 if dtype == 'float64' else torch.float32,
                                        compute_forces=True, compute_stress=False, neighbor_list_fn=search)
                      for path in paths if path.is_file()]
        if any(reads_charge_and_spin(getattr(model, 'model', model)) for model in models):
            # ALF's engines pass no state per structure, so one state applies to all: a neutral singlet by default.
            charge = 0 if charge is None else integer(charge, 'batched_calculator_options.charge')
            spin = 1 if spin is None else integer(spin, 'batched_calculator_options.spin', minimum=1)
        elif models:
            for name, value in (('charge', charge), ('spin', spin)):
                if value is not None:
                    raise ValueError(f"batched_calculator_options.{name} is {value!r}, but these MACE copies don't "
                                     f'read a charge or spin. Remove {name}.')
        super().__init__(models, device=device, dtype=dtype, charge=charge, spin=spin, source=model_directory)


def load_mace_batched_ensemble(model_directory, device='cuda:0', dtype='float32', neighbor_backend='auto',
                               charge=None, spin=None):
    """Load fine-tuned MACE copies for batched sampling (``batched_calculator`` loader).

    ``neighbor_backend`` (:data:`MACE_NEIGHBOR_BACKENDS`) chooses the neighbor search, rebuilt at every evaluation:
    ``"auto"`` (default) is ALF's choice of the fastest on-device search installed; ``"torchsim"`` is TorchSim's own
    choice (see :func:`mace_neighbor_list`).

    ``charge`` and ``spin``, the spin multiplicity, apply to every structure sampled, for foundation models that read
    them, and default to a neutral singlet. Copies of other models refuse them.
    """
    return MaceBatchedEnsemble(model_directory, device=device, dtype=dtype, neighbor_backend=neighbor_backend,
                               charge=charge, spin=spin)


def mace_mliap_member(member_directory, device='cpu', outputs=()):
    """MACE's ML-IAP Unified model for one fine-tuned copy, for ``driver.engine: lammps`` (``lammps.mliap_member``).

    MACE places the model on the device of LAMMPS's KOKKOS data, or on the CPU without KOKKOS. A model with more
    than one interaction layer needs LAMMPS's KOKKOS coupling, which exchanges the features of ghost atoms. MACE gives
    LAMMPS no charge or spin, so a model that reads them runs as a neutral singlet.
    """
    if outputs:
        raise ValueError(f'MACE members report no per-atom outputs {list(outputs)}; only the atom energies\' spread '
                         f'(atom_energies with reduce "std") is available.')
    import torch
    from mace.calculators.lammps_mliap_mace import LAMMPS_MLIAP_MACE

    model = torch.load(member_model(member_directory), map_location='cpu', weights_only=False)
    member = LAMMPS_MLIAP_MACE(model)
    config = getattr(member, 'config', None)
    if str(device) == 'cpu' and hasattr(config, 'allow_cpu'):
        # Under KOKKOS, MACE expects a GPU unless told otherwise (MACE_ALLOW_CPU); ALF's device says the CPU.
        config.allow_cpu = True
    return member
