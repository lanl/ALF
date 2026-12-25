"""Fine-tune copies of an existing model in ALF's loop, so ALF selects the samples that adapt it.

Each round trains ``n_models`` copies of the original checkpoint on every stored label, each with
its own seed and validation split. Their disagreement drives sampling and selection exactly as a
trained ensemble's does, and ``__main__.py`` doesn't change: the bootstrap labels the first
round, and each later store starts another round from the original checkpoint.

A model family plugs in through an adapter class, named by ``fine_tune.adapter``. It is
constructed with the validated settings and provides:

- ``validate(master_config)``: check the run's configuration at startup;
- ``prepare_data(shards, member_dir)``: turn ALF's HDF5 shards into the family's training input;
- ``train_member(data, member_dir, member, seed, device, environment)``: fine-tune copy ``member``;
- ``member_complete(member_dir)``: whether that copy finished;
- ``identity()``: package name and version, recorded with each round.

An adapter that lists the settings it reads in ``SETTINGS`` has the ``fine_tune`` block's names checked at startup
(:func:`check_setting_names`).

An adapter whose source is several files, such as a model directory, also provides
``fingerprint()``, returning each file's SHA-256 for the lineage.

The adapters are ``fine_tuning.hippynn.HippynnFineTuner``, ``fine_tuning.mace.MaceFineTuner``, and
``fine_tuning.uma.UmaFineTuner``. ``shard_atoms`` reads ALF's shards for the families that train on
``ase.Atoms``.
"""
import concurrent.futures
import difflib
import json
import os
import queue
import time
from pathlib import Path

from alframework.tools import ensemble_training
from alframework.tools.config import finite_float, integer, load_module_from_string
from alframework.tools.gpu import HIDDEN_MASKS, mask_entries
from alframework.tools.files import cached_sha256, resolve_path, write_json_atomic
from alframework.tools.tasks import alf_task, alf_join_task, configured_executor

DEVICES = ('cpu', 'cuda')
# Where shard_atoms puts each frame's labels, as MACE's extended XYZ names them.
ENERGY_KEY, FORCES_KEY, STRESS_KEY = 'REF_energy', 'REF_forces', 'REF_stress'
LINEAGE = 'fine_tune_lineage.json'
# The rows each training frame adds to a fine-tuned copy's NTK basis, and so each adaptive pick adds too.
NTK_ROWS = ('energy', 'forces')
#: A fine-tuned copy's record of its training split and NTK settings, and its fitted NTK basis.
SPLIT_FILE, BASIS_FILE = 'training_split.json', 'ntk_basis.npz'
#: ``fine_tune.ntk`` defaults every family shares: scales in eV and eV/Å, sketch size, seed and ridge factor.
NTK_DEFAULTS = dict(energy_scale=0.05, force_scale=0.1, sketch_dim=64, seed=0, ridge_factor=1e-3)
#: Settings of the ``fine_tune`` block that every family takes.
COMMON_SETTINGS = ('adapter', 'foundation_model', 'n_models', 'seed', 'device', 'E0s')
#: One setting under the names the families give it, where a dot means a key of a nested block.
SAME_SETTING = (
    ('learning_rate', 'lr'),
    ('max_num_epochs', 'epochs', 'controller_options.max_epochs'),
    ('batch_size', 'controller_options.batch_size'),
    ('valid_fraction', 'valid_size'),
    ('ema_decay', 'mace_options.ema_decay'),
    ('weight_decay', 'mace_options.weight_decay'),
    ('energy_dataset', 'energy_key'),
    ('forces_dataset', 'force_key'),
    ('stress_dataset', 'stress_key'),
    ('freeze', 'freeze_backbone'),
)


def fine_tune_settings(ML_config, master_directory=None):
    """Return the validated ``fine_tune`` block, with the foundation model as an absolute path."""
    block = (ML_config or {}).get('fine_tune')
    if not isinstance(block, dict):
        raise ValueError("Fine-tuning needs a 'fine_tune' block in the ML configuration.")
    settings = dict(block)
    for key in ('adapter', 'foundation_model'):
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"fine_tune.{key} must name {'an adapter class' if key == 'adapter' else 'a local model'}.")
    settings['foundation_model'] = str(resolve_path(settings['foundation_model'], master_directory))
    # Other local files an adapter reads, such as a replay set, are resolved the same way, except the names an
    # adapter declares in MODEL_FILES, which name files inside the foundation model's directory.
    model_files = getattr(load_module_from_string(settings['adapter']), 'MODEL_FILES', ())
    for key, value in list(settings.items()):
        if key.endswith('_file') and key not in model_files and isinstance(value, str) and value:
            settings[key] = str(resolve_path(value, master_directory))
    n_models = settings.setdefault('n_models', 4)
    # One copy suits a run that chooses frames by the model's own uncertainty; the coordinator refuses one for a run
    # whose acquisition reads the copies' disagreement (alframework.samplers.acquisition.uses_spread).
    integer(n_models, 'fine_tune.n_models', minimum=1)
    integer(settings.setdefault('seed', 0), 'fine_tune.seed', minimum=0)
    if settings.setdefault('device', 'cuda') not in DEVICES:
        raise ValueError(f"fine_tune.device must be one of {DEVICES}, not {settings['device']!r}.")
    # How many processes read each shard; ML_config's own setting, shared with HIPPYNN training.
    from alframework.tools.h5_parallel import read_budget_setting, read_workers_setting
    settings['h5_read_workers'] = read_workers_setting((ML_config or {}).get('h5_read_workers'))
    settings['h5_read_max_inflight_bytes'] = read_budget_setting((ML_config or {}).get('h5_read_max_inflight_bytes'))
    return settings


def ntk_settings(ntk, defaults):
    """Validate ``fine_tune.ntk`` against a fine-tuner's defaults, the same way for every fine-tuner.

    ``rows`` chooses what each training frame adds to the basis: ``["energy", "forces"]`` (the default), or
    ``["energy"]``, the AdaptNTK basis. Without force rows, ``force_scale`` is ``None``.
    """
    allowed = set(defaults) | {'rows'}
    if not isinstance(ntk, dict) or set(ntk) - allowed:
        raise ValueError(f'fine_tune.ntk takes settings from {sorted(allowed)}.')
    rows = ntk.get('rows', ['energy', 'forces'])
    if not isinstance(rows, (list, tuple)) or not all(isinstance(kind, str) for kind in rows) \
            or len(set(rows)) != len(rows):
        raise ValueError('fine_tune.ntk.rows must be a list of distinct row kinds.')
    if set(rows) - set(NTK_ROWS) or 'energy' not in rows:
        raise ValueError(f'fine_tune.ntk.rows must be ["energy"] or ["energy", "forces"], not {rows!r}.')
    # None is the recorded form of an unused scale, validated again in workers.
    if 'forces' not in rows and ntk.get('force_scale') is not None:
        raise ValueError('fine_tune.ntk.force_scale applies only when fine_tune.ntk.rows includes "forces".')
    merged = {**defaults, **ntk, 'rows': [kind for kind in NTK_ROWS if kind in rows]}
    if 'forces' not in rows:
        merged['force_scale'] = None
    for key in ('energy_scale', 'force_scale', 'ridge_factor'):
        if key != 'force_scale' or 'forces' in rows:
            finite_float(merged[key], f'fine_tune.ntk.{key}', positive=True)
    integer(merged['sketch_dim'], 'fine_tune.ntk.sketch_dim', minimum=1)
    if type(merged['seed']) is not int or merged['seed'] < 0:
        raise ValueError('fine_tune.ntk.seed must be a nonnegative integer.')
    return merged


def ntk_estimator_options(ntk):
    """The ``NTKEstimator`` keywords of a recorded ``fine_tune.ntk``."""
    return {key: value for key, value in ntk.items() if key not in ('rows', 'parameters')}


def run_ntk_fit(family, command, member_dir, device, environment):
    """Fit a fine-tuned copy's NTK basis with ``command`` (an argument list ending in the device) in a child
    process, logging to ``ntk_fit.log`` in ``member_dir``; on failure, raise with the log's last lines."""
    import subprocess

    log = Path(member_dir) / 'ntk_fit.log'
    with log.open('w') as handle:
        finished = subprocess.run([*command, 'cuda:0' if device == 'cuda' else device], cwd=member_dir,
                                  env=environment, stdout=handle, stderr=subprocess.STDOUT)
    if finished.returncode:
        tail = log.read_text(errors='replace').strip().splitlines()[-5:]
        raise RuntimeError(f'{family} NTK preparation in {member_dir} failed: ' + ' | '.join(tail))


def check_setting_names(block, adapter):
    """Check the names in a ``fine_tune`` block against the ``SETTINGS`` its ``adapter`` class reads.

    The families name some settings differently, such as ``lr`` for UMA and ``learning_rate`` for MACE, and one an
    adapter doesn't read would leave its own at the default. A name that only another family reads is an error that
    gives this family's name for it, and any other unread name is a warning. A null setting asks for nothing, and an
    adapter without ``SETTINGS`` isn't checked.
    """
    own = getattr(adapter, 'SETTINGS', None)
    if own is None:
        return
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner
    from alframework.ml_interfaces.fine_tuning.mace import MaceFineTuner
    from alframework.ml_interfaces.fine_tuning.uma import UmaFineTuner
    own, name = {*own, *COMMON_SETTINGS}, adapter.__name__
    for key in (key for key, value in block.items() if key not in own and value is not None):
        families = [family.__name__ for family in (HippynnFineTuner, MaceFineTuner, UmaFineTuner)
                    if key in family.SETTINGS]
        if families:
            instead = next((other for names in SAME_SETTING if key in names for other in names
                            if other.partition('.')[0] in own), None)
            raise ValueError(f"fine_tune.{key} is a setting of {' and '.join(families)}, and {name} doesn't read it; "
                             + (f'use fine_tune.{instead}.' if instead else 'remove it.'))
        close = difflib.get_close_matches(key, sorted(own), n=1, cutoff=0.8)
        print(f"Warning: {name} doesn't read fine_tune.{key}, so it has no effect"
              + (f'; did you mean fine_tune.{close[0]}?' if close else '.'), flush=True)


def load_adapter(settings):
    return load_module_from_string(settings['adapter'])(settings)


def validate_fine_tune_config(ML_config, master_config=None):
    """Check a fine-tuning configuration when ALF starts, rather than after the bootstrap is labeled."""
    master_config = master_config or {}
    settings = fine_tune_settings(ML_config, master_config.get('master_directory'))
    check_setting_names(ML_config['fine_tune'], load_module_from_string(settings['adapter']))
    if not Path(settings['foundation_model']).exists():
        raise ValueError(f"Foundation model not found: {settings['foundation_model']}")
    load_adapter(settings).validate(master_config)


def _training_shards(settings, h5_dir, h5_path, current_h5_id):
    """A round's shards, frozen by :func:`alframework.tools.ensemble_training.training_shards` once the labels the
    copies train on are checked: each declares one unit across the shards, and eV, eV/Å or eV/Å³ for energy,
    forces and stress."""
    from alframework.tools.label_hdf5 import ev_units
    stress = quadrupole = None
    # A multi-state adapter names its state datasets; shards with the first state's labels train it.
    energies, forces = settings.get('energy_datasets'), settings.get('forces_datasets')
    if energies and forces:
        energy, force = energies[0], forces[0]
    elif settings.get('n_states'):
        energy, force = 'E0', 'F0'
    else:
        energy = settings.get('energy_dataset', settings.get('energy_key', 'energy'))
        force = settings.get('forces_dataset', settings.get('force_key', 'forces'))
        stress = settings.get('stress_dataset', settings.get('stress_key'))
        quadrupole = settings.get('quadrupole_key')
    return ensemble_training.training_shards(h5_dir, h5_path, current_h5_id,
                                             targets=(energy, force, stress, quadrupole),
                                             required=ev_units(energy, force, stress))


def split_frames(frames, fraction, seed):
    """Training and validation frames, split with a copy's seed by :func:`alframework.tools.splits.random_split`, with
    every element in training."""
    from alframework.tools.splits import keep_elements_in_training, random_split
    if len(frames) < 2:
        raise ValueError(f'Fine-tuning with a recorded split needs at least 2 labeled structures, not {len(frames)}.')
    parts = random_split(len(frames), test_size=0, valid_size=fraction, seed=seed)
    train, valid, _ = keep_elements_in_training(parts, [atoms.numbers for atoms in frames])
    return [frames[i] for i in train], [frames[i] for i in valid]


def shard_atoms(shards, energy_dataset='energy', forces_dataset='forces', read_workers=None, *,
                max_inflight_bytes=None, include_frame_ids=False, stress_dataset=None):
    """Read ALF shards as ``ase.Atoms`` carrying ``REF_energy`` and ``REF_forces``, and with ``stress_dataset``,
    ``REF_stress``: the Voigt stress in eV/Å³, in ASE's order and sign.

    A frame's cell and periodicity follow :func:`alframework.tools.label_hdf5.frame_boundary`: an explicit ``pbc``
    wins, a stored cell otherwise means periodic, and a partly periodic frame is refused.
    A shard's ``total_charge`` and ``spin_multiplicity``, if it has them, go to ``atoms.info`` as
    ``charge`` and ``spin``. A shard published over label parts is read from its parts, and a missing part
    is an error (see :func:`alframework.tools.h5_parallel.read_shard`). With ``include_frame_ids``,
    ``atoms.info['alf_frame']`` records the shard, group, row, and optional ALF structure ID.
    """
    import numpy as np
    from ase import Atoms

    from alframework.tools.data_shards import STRUCTURE_STATE_DATASETS
    from alframework.tools.elements import atomic_numbers_of
    from alframework.tools.h5_parallel import read_shard
    from alframework.tools.label_hdf5 import frame_boundary, require_periodic_stress

    keys = {'species', 'coordinates', 'cell', 'pbc', energy_dataset, forces_dataset, *STRUCTURE_STATE_DATASETS}
    if stress_dataset is not None:
        keys.add(stress_dataset)
    if include_frame_ids:
        keys.add('_id')
    frames = []
    for shard in shards:
        source = str(Path(shard).resolve()) if include_frame_ids else None
        for group in read_shard(shard, keys, read_workers, max_inflight_bytes=max_inflight_bytes):
            if energy_dataset not in group:
                continue
            # One row for the group (grouped by formula) or a row per frame (grouped by atom count).
            rows = np.atleast_2d(atomic_numbers_of(group['species']))
            coordinates = group['coordinates']
            energies = np.asarray(group[energy_dataset], dtype=float).reshape(-1)
            forces = group.get(forces_dataset)
            if forces is None:
                raise ValueError(f'{shard}:{group["path"].lstrip("/")} has no {forces_dataset!r} dataset to '
                                 'fine-tune forces on.')
            stresses = None if stress_dataset is None else group.get(stress_dataset)
            if stress_dataset is not None and stresses is None:
                raise ValueError(f'{shard}:{group["path"].lstrip("/")} has no {stress_dataset!r} dataset to '
                                 'fine-tune stress on; set fine_tune.stress_dataset to the dataset that holds the '
                                 'stress, or train on shards that store it.')
            if stress_dataset is not None:
                require_periodic_stress(group, stress_dataset, f'{shard}:{group["path"].lstrip("/")}')
            ids = group.get('_id')
            for index in range(len(energies)):
                cell, pbc = frame_boundary(group, index)
                if pbc.any() and not pbc.all():
                    raise ValueError(f'{shard}:{group["path"].lstrip("/")} frame {index} is periodic in some '
                                     f'directions but not others (pbc={pbc.tolist()}); fine-tuning takes frames '
                                     'periodic in all directions or in none.')
                atoms = Atoms(numbers=rows[index if len(rows) > 1 else 0], positions=coordinates[index],
                              cell=cell, pbc=pbc)
                atoms.info[ENERGY_KEY] = float(energies[index])
                atoms.arrays[FORCES_KEY] = np.asarray(forces[index], dtype=float)
                if stresses is not None:
                    atoms.info[STRESS_KEY] = np.asarray(stresses[index], dtype=float)
                if include_frame_ids:
                    atoms.info['alf_frame'] = dict(shard=source, group=group['path'], row=index,
                                                   id=None if ids is None else str(ids[index]))
                for key, dataset in zip(('charge', 'spin'), STRUCTURE_STATE_DATASETS):
                    if dataset in group:
                        atoms.info[key] = int(group[dataset][index])
                frames.append(atoms)
    return frames


def child_environment(device):
    """Return the device name and environment for a child process that should use ``device``.

    ``device`` is ``'cpu'`` or a local ordinal such as ``'cuda:2'``, counted among the GPUs this worker
    sees. The child sees only that GPU. Its mask narrows the worker's innermost one: ``HIP_VISIBLE_DEVICES``
    when set, else ``CUDA_VISIBLE_DEVICES``. A ROCr mask (``ROCR_VISIBLE_DEVICES``, which Slurm sets on AMD
    nodes) is inherited unchanged, since both of those apply to the GPUs it leaves, numbered from 0.
    """
    environment = dict(os.environ)
    if device == 'cpu':
        return 'cpu', environment
    if environment.get('HIP_VISIBLE_DEVICES') is not None and environment.get('CUDA_VISIBLE_DEVICES') is not None:
        raise NotImplementedError('Fine-tuning cannot pick a GPU when both HIP_VISIBLE_DEVICES and '
                                  'CUDA_VISIBLE_DEVICES are set; keep one of them.')
    index = int(str(device).partition(':')[2] or 0)
    name = 'HIP_VISIBLE_DEVICES' if environment.get('HIP_VISIBLE_DEVICES') is not None else 'CUDA_VISIBLE_DEVICES'
    mask = environment.get(name)
    if mask is not None:
        visible = mask_entries(mask)
        if index >= len(visible):
            raise ValueError(f'{device} is outside this worker\'s {name}={mask!r}.')
        environment[name] = visible[index]
    else:
        environment['CUDA_VISIBLE_DEVICES'] = str(index)
    return 'cuda', environment


def member_seed(settings, member):
    return settings['seed'] + member


def fine_tune_member(settings, shards, member_dir, member, device):
    """Fine-tune one copy of the foundation model in ``member_dir``. Returns whether it finished."""
    member_dir = Path(member_dir)
    member_dir.mkdir(parents=True, exist_ok=True)
    if any(member_dir.iterdir()):
        raise FileExistsError(f'Refusing to fine-tune into nonempty {member_dir}')
    adapter = load_adapter(settings)
    name, environment = child_environment(device)
    data = adapter.prepare_data(shards, member_dir)
    adapter.train_member(data, member_dir, member, member_seed(settings, member), name, environment)
    return bool(adapter.member_complete(member_dir))


def write_lineage(ensemble_dir, settings, shards, completed=None):
    """Record what a round started from and learned from, beside its members."""
    adapter = load_adapter(settings)
    fingerprint = getattr(adapter, 'fingerprint', None)
    source = (dict(foundation_model_files=fingerprint()) if fingerprint is not None
              else dict(foundation_model_sha256=cached_sha256(settings['foundation_model'])))
    record = dict(
        foundation_model=settings['foundation_model'], **source,
        adapter=settings['adapter'], **adapter.identity(),
        # The adapter's settings include its defaults, so the record says exactly what ran.
        settings={key: value for key, value in getattr(adapter, 'settings', settings).items()
                  if key not in ('adapter', 'foundation_model')},
        shards=[os.path.basename(shard) for shard in shards],
        seeds=[member_seed(settings, member) for member in range(settings['n_models'])],
        completed=completed, written=time.time())
    write_json_atomic(Path(ensemble_dir) / LINEAGE, record)


def _single_node_devices(settings, gpus_per_node):
    if settings['device'] == 'cpu':
        return ['cpu']  # Each copy uses every core, so they run one after another.
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is not None and mask.strip() in HIDDEN_MASKS:
        raise RuntimeError(f"fine_tune.device is {settings['device']!r}, but CUDA_VISIBLE_DEVICES={mask!r} hides every "
                           "GPU on this worker; set fine_tune.device to 'cpu' or expose GPUs.")
    visible = len(mask_entries(mask)) if mask is not None else None
    count = min(filter(None, (gpus_per_node, visible)), default=1)
    return [f'cuda:{index}' for index in range(count)]


def fine_tune_ensemble(ML_config, h5_dir, model_path, current_training_id, gpus_per_node=None, h5_path=None,
                       current_h5_id=None, master_directory=None):
    """Fine-tune every copy on this worker, one per GPU at a time. Returns ``(completed, training_id)``."""
    settings = fine_tune_settings(ML_config, master_directory)
    shards = _training_shards(settings, h5_dir, h5_path, current_h5_id)
    ensemble_dir = model_path.format(int(current_training_id))
    root = Path(ensemble_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty ensemble directory {root}')
    free = queue.Queue()
    for device in _single_node_devices(settings, gpus_per_node):
        free.put(device)

    def run(member):
        device = free.get()
        try:
            return fine_tune_member(settings, shards, ensemble_training.member_directory(ensemble_dir, member), member,
                                    device)
        except Exception as exc:
            print(f'Fine-tuning {int(current_training_id):04d}: member {member} failed: '
                  f'{type(exc).__name__}: {exc}', flush=True)
            return False
        finally:
            free.put(device)

    with concurrent.futures.ThreadPoolExecutor(max_workers=free.qsize()) as pool:
        completed = list(pool.map(run, range(settings['n_models'])))
    write_lineage(ensemble_dir, settings, shards, completed)
    from alframework.tools.label_sources import write_label_sources
    write_label_sources(ensemble_dir, shards=shards)
    return completed, int(current_training_id)


@alf_task('ML', declares=('h5_read_workers', 'h5_read_max_inflight_bytes'), validate_config=validate_fine_tune_config)
def fine_tune_ensemble_task(ML_config, h5_dir, model_path, current_training_id, gpus_per_node=None,
                            h5_path=None, current_h5_id=None, master_directory=None):
    """Fine-tune ``fine_tune.n_models`` copies of the foundation model on one node.

    ``h5_path`` and ``current_h5_id`` come from the master configuration and status; with both
    given, training waits until every stored shard is visible.
    """
    from alframework.ml_interfaces.fine_tuning import fine_tune_ensemble
    return fine_tune_ensemble(ML_config, h5_dir, model_path, current_training_id, gpus_per_node, h5_path,
                              current_h5_id, master_directory)


def _fine_tune_member_in_child(settings, shards, member_dir, member, gpus_per_node, attempt):
    device = ensemble_training.member_device(settings['device'], gpus_per_node)
    with ensemble_training.member_placement(member_dir, attempt, device) as record:
        record['completed'] = fine_tune_member(settings, shards, member_dir, member, device)
    return record['completed']


@alf_task('ML')
def _fine_tune_member_task(settings, shards, member_dir, member, gpus_per_node, attempt):
    from alframework.ml_interfaces import fine_tuning
    from alframework.tools import ensemble_training
    ensemble_training.wait_for_shards(shards)
    return ensemble_training.run_member_in_child(fine_tuning._fine_tune_member_in_child, settings, shards,
                                                 member_dir, member, gpus_per_node, attempt)


def _fine_tune_member_layout(ML_config):
    """Each copy trains on one GPU of the configured device, as fine_tune_ensemble_multinode_task submits it."""
    return (ML_config.get('fine_tune') or {}).get('device', 'cuda'), 1, 1


@alf_join_task('ML', declares=('h5_read_workers', 'h5_read_max_inflight_bytes'),
               validate_config=validate_fine_tune_config, member_layout=_fine_tune_member_layout)
def fine_tune_ensemble_multinode_task(ML_config, h5_dir, model_path, current_training_id, gpus_per_node=None,
                                      master_directory=None, member_retries=1, h5_path=None, current_h5_id=None):
    """Fine-tune each copy as its own app, so a round can span any number of nodes.

    This body runs on the coordinator and doesn't train. Failed members are retried as for the
    HIPPYNN multi-node tasks; see the ML interfaces guide for the Parsl setup.
    """
    settings = fine_tune_settings(ML_config, master_directory)
    ensemble_dir = model_path.format(int(current_training_id))
    root = Path(ensemble_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty ensemble directory {root}')
    shards = _training_shards(settings, h5_dir, h5_path, current_h5_id)
    executor = configured_executor('ML')

    def finish():
        from alframework.tools.label_sources import write_label_sources
        # Placement is written by the actual member child before its app
        # returns. Use the last attempt, including failed attempts, rather
        # than treating the mere existence of a checkpoint as success.
        completed = []
        for member in range(settings['n_models']):
            attempts = [json.loads(path.read_text()) for path in
                        root.glob(f'placement-model-{member:02d}-attempt-*.json')]
            latest = max(attempts, key=lambda record: record['attempt'], default={})
            completed.append(bool(latest.get('completed', False)))
        write_lineage(ensemble_dir, settings, shards, completed)
        write_label_sources(ensemble_dir, shards=shards)

    return ensemble_training.train_ensemble_across_nodes(
        lambda member, attempt: _fine_tune_member_task(
            settings, shards, ensemble_training.member_directory(ensemble_dir, member), member, gpus_per_node, attempt),
        settings['n_models'], ensemble_dir, int(current_training_id), gpus_per_node, settings['device'],
        member_retries, executor, finish=finish)
