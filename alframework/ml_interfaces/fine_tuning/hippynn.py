"""Fine-tune a pretrained HIPPYNN model on ALF's labels, through ``fine_tuning.fine_tune_ensemble_task``.

Each copy loads the pretrained graph and weights (``restart_db=False``), trains them with a fresh
optimizer on every stored shard, and is written in HIPPYNN's usual layout, so every ALF loader for
HIPPYNN ensembles reads it unchanged. The source is one model directory, which every copy starts
from, or an ensemble directory of ``model-*`` members, where copy ``i`` starts from member ``i``.

Training runs in a child process (``python -m alframework.ml_interfaces.fine_tuning.hippynn``), so
each copy sees only its own GPU, as for MACE. Nothing here imports Torch until training starts.
"""
import json
import subprocess
import sys
from pathlib import Path

from alframework.ml_interfaces.fine_tuning import NTK_DEFAULTS, run_ntk_fit
from alframework.tools.config import finite_float, integer

E0_CHOICES = ('foundation', 'average')
ARGUMENTS = 'fine_tune_args.json'
LOG = 'fine_tune.log'
DEFAULTS = dict(learning_rate=1e-4, scheduler_options={}, controller_options={}, stopping_key=None,
                valid_size=0.1, test_size=0.1, h5_test_dir=None, freeze=[], energy_key='energy',
                force_key='forces', stress_key=None, species_key='species', coordinates_key='coordinates',
                quadrupole_key=None,
                remove_high_energy_cut=None, remove_high_energy_std=None, remove_high_forces_cut=None,
                remove_high_forces_std=None, structure_file='experiment_structure.pt',
                checkpoint_file='best_checkpoint.pt', lora=False, lora_rank=4, lora_alpha=1.0, lora_targets=None,
                record_ntk_training_split=False, ntk=None)
CONTROLLER_DEFAULTS = dict(batch_size=32, eval_batch_size=64, max_epochs=200, termination_patience=51)
SCHEDULER_DEFAULTS = dict(max_batch_size=64, patience=20, factor=0.5)


class HippynnFineTuner:
    """Fine-tune a pretrained HIPPYNN model or ensemble. Settings come from ``fine_tune``.

    ``E0s`` has no default: ``"foundation"`` keeps the model's atomic energies, for labels at its
    level of theory, and ``"average"`` refits them to the labels, for labels at another level of theory,
    such as coupled cluster after DFT. A refit changes only the atomic energies; the rest of the energy head
    keeps its pretrained weights.
    ``freeze`` lists graph node names, such as ``"hipnn"``, or parameter-name prefixes, whose
    weights stay fixed.

    ``lora`` freezes the targeted nodes and trains low-rank updates of their weights
    (:mod:`alframework.ml_interfaces.hippynn.lora`), with ``lora_rank`` (default 4) and ``lora_alpha``
    (default 1). ``lora_targets`` names the nodes to adapt; the default is every network node, so the
    energy heads train fully. The saved copy keeps the low-rank form, which ALF's loaders read, and NTK
    linearizes it in exactly what LoRA trained.

    A model trained on stress (``stress_key`` of ALF's HIPPYNN trainer) keeps training on it, and
    ``stress_key`` names the dataset that holds it, as the model was trained; a model trained without stress
    can't start.
    """

    #: Settings that name files inside each source member's directory, not paths from the master directory.
    MODEL_FILES = ('structure_file', 'checkpoint_file')
    #: The ``fine_tune`` settings this adapter reads, beside ``fine_tuning.COMMON_SETTINGS``.
    SETTINGS = frozenset(DEFAULTS)

    def __init__(self, settings):
        settings = {**DEFAULTS, **dict(settings)}
        settings['controller_options'] = {**CONTROLLER_DEFAULTS, **dict(settings['controller_options'] or {})}
        settings['scheduler_options'] = {**SCHEDULER_DEFAULTS, **dict(settings['scheduler_options'] or {})}
        if settings.get('E0s') not in E0_CHOICES:
            raise ValueError(f"fine_tune.E0s is required for HIPPYNN: one of {E0_CHOICES}. 'foundation' keeps the "
                             "model's atomic energies, and 'average' refits them to the labels.")
        finite_float(settings['learning_rate'], 'fine_tune.learning_rate', positive=True)
        from alframework.tools.splits import check_split_fractions
        try:
            check_split_fractions(settings['valid_size'],
                                  0 if settings['h5_test_dir'] is not None else settings['test_size'])
        except (TypeError, ValueError) as error:
            raise ValueError(f'fine_tune: {error}') from None
        freeze = settings['freeze']
        if not isinstance(freeze, list) or not all(isinstance(entry, str) and entry for entry in freeze):
            raise ValueError('fine_tune.freeze must be a list of node names or parameter-name prefixes.')
        if not isinstance(settings['lora'], bool):
            raise ValueError('fine_tune.lora must be true or false.')
        integer(settings['lora_rank'], 'fine_tune.lora_rank', minimum=1)
        finite_float(settings['lora_alpha'], 'fine_tune.lora_alpha', positive=True)
        targets = settings['lora_targets']
        if targets is not None and (not isinstance(targets, list) or not all(isinstance(t, str) and t for t in targets)):
            raise ValueError('fine_tune.lora_targets must be a list of node names, or null for every network node.')
        if type(settings['record_ntk_training_split']) is not bool:
            raise ValueError('fine_tune.record_ntk_training_split must be a boolean.')
        ntk = settings['ntk']
        if ntk is not None:
            from alframework.ml_interfaces.fine_tuning import ntk_settings

            settings.update(ntk=ntk_settings(ntk, NTK_DEFAULTS), record_ntk_training_split=True)
        if settings['record_ntk_training_split'] and not settings['force_key']:
            raise ValueError('Recording a force NTK split requires fine_tune.force_key.')
        self.settings = settings

    def sources(self):
        """The model directories copies start from: one model, or each member of an ensemble."""
        root = Path(self.settings['foundation_model'])
        if (root / self.settings['structure_file']).is_file():
            members = [root]
        else:
            members = sorted(path for path in root.glob('model-*') if (path / self.settings['structure_file']).is_file())
        if not members:
            raise ValueError(f"{root} holds neither a HIPPYNN model ({self.settings['structure_file']}) nor model-* "
                             'members with one.')
        for member in members:
            checkpoint = member / self.settings['checkpoint_file']
            if not checkpoint.is_file():
                raise ValueError(f'{checkpoint} not found; fine-tuning starts from the checkpoint, not best_model.pt.')
        return members

    def source(self, member):
        members = self.sources()
        return members[member % len(members)]

    def validate(self, master_config):
        self.sources()
        names = {spec[0] for spec in (master_config.get('properties_list') or {}).values()}
        for key in ('energy_key', 'force_key'):
            dataset = self.settings[key]
            if names and dataset is not None and dataset not in names:
                raise ValueError(f"fine_tune.{key} is {dataset!r}, which properties_list doesn't store.")
        if names and self.settings['stress_key'] is not None:
            from alframework.tools.label_validation import require_stored_stress
            require_stored_stress(master_config['properties_list'], self.settings['stress_key'], 'fine_tune.stress_key')
        from alframework.tools.label_hdf5 import check_external_test_set, require_ev_labels, validate_test_set_units
        require_ev_labels(master_config, self.settings['energy_key'], self.settings['force_key'], 'HIPPYNN fine-tuning',
                          stress_dataset=self.settings['stress_key'])
        test_dir = self.settings['h5_test_dir']
        if test_dir is not None and not Path(test_dir).is_dir():
            raise ValueError(f'fine_tune.h5_test_dir not found: {test_dir}')
        if test_dir is not None:
            validate_test_set_units(test_dir, self.settings['energy_key'], self.settings['force_key'],
                                    self.settings['stress_key'])
        if test_dir is not None and master_config.get('h5_dir') is not None:
            check_external_test_set(master_config['h5_dir'], test_dir)
        # Whether a source trained on stress decides fine_tune.stress_key; read each one, as a copy will, before any
        # copy starts. (load_checkpoint would also reset this process's random state.)
        from alframework.ml_interfaces.hippynn.compat import load_saved_tensors
        for member in self.sources():
            files = [member / self.settings[key] for key in ('structure_file', 'checkpoint_file')]
            try:
                modules = load_saved_tensors(*map(str, files), map_location='cpu')[0]['training_modules']
            except Exception as exc:
                raise ValueError(f"{member} doesn't hold a HIPPYNN checkpoint ALF can read in "
                                 f"{files[0].name} and {files[1].name} (fine_tune.structure_file and "
                                 f'checkpoint_file): {type(exc).__name__}: {exc}') from exc
            check_stress_key(modules.model, self.settings)
            bind_reference_targets(modules, self.settings)

    def fingerprint(self):
        from alframework.tools.files import cached_sha256
        root = Path(self.settings['foundation_model'])
        return {str(path.relative_to(root)) if path != root else path.name: cached_sha256(path)
                for member in self.sources()
                for path in (member / self.settings['structure_file'], member / self.settings['checkpoint_file'])}

    def identity(self):
        from importlib.metadata import PackageNotFoundError, version
        try:
            package_version = version('hippynn')
        except PackageNotFoundError:
            package_version = None
        return dict(package='hippynn', package_version=package_version)

    def prepare_data(self, shards, member_dir):
        """HIPPYNN reads the shards where they are, so nothing is copied."""
        if not shards:
            raise ValueError('There are no labeled shards to fine-tune on.')
        directories = {str(Path(shard).parent) for shard in shards}
        if len(directories) != 1:
            raise ValueError(f'Shards must share one directory, not {sorted(directories)}.')
        return dict(directory=directories.pop(), files=[Path(shard).name for shard in shards])

    def train_member(self, data, member_dir, member, seed, device, environment):
        arguments = dict(source=str(self.source(member)), data=data, member_dir=str(member_dir), seed=seed,
                         device=device, settings=self.settings)
        path = Path(member_dir) / ARGUMENTS
        path.write_text(json.dumps(arguments, indent=2, default=str) + '\n')
        log = Path(member_dir) / LOG
        with open(log, 'w') as handle:
            finished = subprocess.run([sys.executable, '-m', 'alframework.ml_interfaces.fine_tuning.hippynn', str(path)],
                                      cwd=member_dir, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if finished.returncode != 0:
            # HIPPYNN writes its own output, including the traceback, to training_log.txt once training starts.
            training_log = Path(member_dir) / 'training_log.txt'
            source = training_log if training_log.is_file() else log
            tail = source.read_text(errors='replace').strip().splitlines()[-3:]
            raise RuntimeError(f'HIPPYNN fine-tuning in {member_dir} exited with {finished.returncode}: ' + ' | '.join(tail))
        if self.settings['ntk'] is not None:
            command = [sys.executable, '-m', 'alframework.ml_interfaces.hippynn.ntk_basis', 'prepare',
                       str(Path(member_dir).resolve())]
            for key, value in self.settings['ntk'].items():
                if key != 'rows' and value is not None:  # Without force rows, prepare omits --force-scale.
                    command.extend((f'--{key.replace("_", "-")}', str(value)))
            run_ntk_fit('HIPPYNN', [*command, '--device'], member_dir, device, environment)

    def member_complete(self, member_dir):
        member_dir = Path(member_dir)
        log = member_dir / 'training_log.txt'
        from alframework.ml_interfaces.hippynn.ntk_basis import BASIS_FILE, MANIFEST_FILE

        files = ['best_model.pt']
        if self.settings['record_ntk_training_split']:
            files.append(MANIFEST_FILE)
        if self.settings['ntk'] is not None:
            files.append(BASIS_FILE)
        return (all((member_dir / name).is_file() for name in files) and log.is_file()
                and log.read_text(errors='replace').count('Training complete') == 1)


def trainable_names(model):
    """Parameters training updates. Integer ones, such as HIPPYNN's species map, never are."""
    return [name for name, parameter in model.named_parameters()
            if parameter.is_floating_point() and parameter.requires_grad]


def frozen_parameters(model, entries):
    """Names of the trainable parameters ``entries`` select: graph node names, or parameter-name prefixes."""
    names = trainable_names(model)
    by_node = {node.name: f'moddict.{key}.' for node, key in model.names_dict.items()}
    selected = set()
    for entry in entries:
        prefix = by_node.get(entry, entry)
        matches = {name for name in names if name.startswith(prefix)}
        if not matches:
            raise ValueError(f'fine_tune.freeze entry {entry!r} matches no parameters. Nodes with parameters: '
                             f'{sorted(n for n, p in by_node.items() if any(x.startswith(p) for x in names))}.')
        selected |= matches
    return sorted(selected)


def bind_reference_targets(modules, settings):
    """Bind an ALF checkpoint's energy and force losses to the selected shard columns.

    The loss consumes targets by position. Keep their order and update the model's output names too, so a
    saved copy and its NTK manifest identify the same reference that supplied its targets.
    """
    from hippynn.graphs.nodes.physics import GradientNode, StressForceNode
    from hippynn.graphs.nodes.targets import HEnergyNode

    targets = modules.evaluator.db_info['targets']
    outputs = [node for node in modules.model.nodes_to_compute if node.db_name in targets]
    energies = [node.db_name for node in outputs if node.db_name and
                (node.db_name + 'peratom' in targets or (node.parents and isinstance(node.parents[0], HEnergyNode)))]
    forces = [node.db_name for node in outputs if isinstance(node, GradientNode) or
              (node.parents and isinstance(node.parents[0], StressForceNode) and node is node.parents[0].forces)]
    mapping = {}
    for key, names in (('energy_key', energies), ('force_key', forces)):
        selected = settings[key]
        if len(names) == 1 and selected is not None:
            mapping[names[0]] = selected
            if key == 'energy_key':
                mapping[names[0] + 'peratom'] = selected + 'peratom'
        elif ((names and selected not in names)
              or (key == 'energy_key' and not names and selected not in targets)):
            raise ValueError(f'Cannot identify one checkpoint target for fine_tune.{key} = {selected!r} '
                             f'among {targets}. Use a single ground-state checkpoint with matching outputs.')
    renamed = [mapping.get(key, key) for key in targets]
    if len(set(renamed)) != len(set(targets)):
        raise ValueError(f'The selected energy and force columns overlap another checkpoint target: {renamed}.')
    modules.evaluator.db_info['targets'] = renamed
    for node in outputs:
        if node.db_name in mapping:
            node.db_name = mapping[node.db_name]


def trained_stress_key(model):
    """The dataset a HIPPYNN model was trained to predict as stress, or None if it wasn't trained on stress."""
    from hippynn.graphs.nodes.physics import StressForceNode

    keys = [node.db_name for node in model.nodes_to_compute
            if node.parents and isinstance(node.parents[0], StressForceNode) and node is node.parents[0].stress]
    return keys[0] if keys else None


def check_stress_key(model, settings):
    """Refuse a ``stress_key`` that doesn't name the stress ``model`` was trained on, if any."""
    trained, requested = trained_stress_key(model), settings['stress_key']
    if trained != requested:
        if trained is None:
            raise ValueError(f'fine_tune.stress_key is {requested!r}, but this HIPPYNN model was trained without '
                             'stress, and fine-tuning keeps its training targets; remove fine_tune.stress_key, or '
                             'start from a model trained with stress_key.')
        raise ValueError(f'This HIPPYNN model was trained on stress stored as {trained!r}, and fine-tuning keeps its '
                         f'training targets; set fine_tune.stress_key to {trained!r}, not {requested!r}.')


def clean_arrays(database, db_info, settings, cell_key=None):
    """Give the shards the form the model trains on, as ALF's HIPPYNN trainer does."""
    import torch
    arrays = database.arr_dict
    species, energy = settings['species_key'], settings['energy_key']
    arrays[species] = torch.as_tensor(arrays[species]).to(torch.int64)
    if energy + 'peratom' not in arrays and energy in arrays:
        arrays[energy + 'peratom'] = arrays[energy] / arrays[species].to(torch.bool).to(torch.int32).sum(dim=1)
    quadrupole = settings['quadrupole_key']
    if quadrupole is not None and quadrupole in arrays:
        from alframework.ml_interfaces.hippynn.interface import packed_quadrupoles
        arrays[quadrupole] = packed_quadrupoles(arrays[quadrupole], quadrupole)
    for key, value in list(arrays.items()):
        if value.dtype == torch.float64:
            arrays[key] = value.to(torch.float32)
    database.inputs, database.targets = db_info['inputs'], db_info['targets']
    missing = [key for key in set(db_info['inputs']) | set(db_info['targets']) if key not in arrays]
    if missing:
        raise ValueError(f'The model needs {sorted(missing)}, which the shards lack. It reads {db_info}.')
    if settings['stress_key'] is not None:
        from alframework.ml_interfaces.hippynn.interface import full_stress_targets
        full_stress_targets(arrays, settings['stress_key'], cell_key)
    for key in list(arrays):
        if key not in db_info['inputs'] and key not in db_info['targets'] and key != 'indices':
            del arrays[key]
    force = settings['force_key']
    if force is not None and force in arrays:
        database.remove_high_property(force, True, species_key=species, cut=settings['remove_high_forces_cut'],
                                      std_factor=settings['remove_high_forces_std'])
    if energy in arrays:
        from alframework.ml_interfaces.hippynn.interface import remove_energy_outliers
        remove_energy_outliers(database, energy, species, cut=settings['remove_high_energy_cut'],
                               std_factor=settings['remove_high_energy_std'])


def refit_e0s(model, database, settings, device):
    """Shift the model's atomic energies (E0s) by a least-squares fit of the labels' offset from its predictions.

    Fitting the offset, rather than the labels' total energies, leaves the energy the interaction layers already
    give in place: a total-energy fit would count again any part of it that is linear in composition. For the same
    reason, the predictions of a model with charges include its Coulomb energy. The E0s stay fixed during training,
    as HIPPYNN keeps them. Returns the shift for each species."""
    import torch
    from hippynn.graphs import Predictor, find_unique_relative
    from hippynn.graphs.nodes.tags import Encoder
    from hippynn.graphs.nodes.targets import HEnergyNode
    from hippynn.networks.hipnn import compute_hipnn_e0

    from alframework.ml_interfaces.hippynn.interface import _target

    henergy = find_unique_relative(model.nodes_to_compute, HEnergyNode, why_desc='Refitting E0s')
    if henergy.torch_module.first_is_interacting:
        raise ValueError("fine_tune.E0s 'average' refits the model's atomic energies, but this model has no E0 "
                         "term (first_is_interacting); use E0s 'foundation'.")
    encoder = find_unique_relative(henergy, Encoder, why_desc='Refitting E0s').torch_module
    train = database.splits['train']
    predictor = Predictor.from_graph(model, model_device=device, return_device=device)
    batch_size = settings['controller_options'].get('eval_batch_size', 64)
    predicted = predictor(node_values={node: train[node.db_name] for node in predictor.inputs},
                          batch_size=batch_size)[_target(model, settings['energy_key'])]
    labels = torch.as_tensor(train[settings['energy_key']]).to(device)
    species = torch.as_tensor(train[settings['species_key']]).to(device)
    encoder.to(device)
    shift = compute_hipnn_e0(encoder, species, labels - predicted.reshape(labels.shape).to(labels.dtype))
    layer = henergy.torch_module.layers[0]
    layer.weight.data += shift.reshape(1, -1).to(layer.weight)
    layer.weight.requires_grad_(False)
    return shift.detach().cpu().numpy()


def fine_tune_hippynn_member(arguments):
    """Fine-tune one copy. ``arguments`` is what ``HippynnFineTuner.train_member`` writes."""
    import numpy as np
    import torch
    from alframework.tools.label_arrays import print_arrays
    from hippynn.experiment import SetupParams, setup_and_train
    from hippynn.experiment.controllers import PatienceController, RaiseBatchSizeOnPlateau
    from alframework.ml_interfaces.hippynn.compat import load_checkpoint
    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes.inputs import CellNode
    from hippynn.graphs.nodes.targets import HEnergyNode
    from alframework.tools.files import logged_output, working_directory

    from alframework.ml_interfaces.hippynn.interface import (ALFPyAniDirectoryDB, check_train_eval_fraction,
                                                             make_held_out_splits, require_finite_parameters,
                                                             use_separate_test_set)

    settings, seed = arguments['settings'], int(arguments['seed'])
    record_split = settings.get('record_ntk_training_split', False)
    source, member_dir = Path(arguments['source']), str(Path(arguments['member_dir']).resolve())
    device = 'cuda:0' if arguments['device'] == 'cuda' else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device != 'cpu':
        torch.cuda.set_device(device)
    Path(member_dir).mkdir(parents=True, exist_ok=True)
    with working_directory(member_dir, create=False):
        with logged_output('training_log.txt', 'wt'):
            print(f"Fine-tuning from {source} on {arguments['device']}, seed {seed}.")
            bundle = load_checkpoint(str(source / settings['structure_file']), str(source / settings['checkpoint_file']),
                                     restart_db=False, map_location='cpu')
            training_modules = bundle['training_modules']
            bind_reference_targets(training_modules, settings)
            db_info = training_modules.evaluator.db_info
            check_stress_key(training_modules.model, settings)
            cell_key = next((node.db_name for node in training_modules.model.input_nodes
                             if isinstance(node, CellNode)), None)
            if record_split and settings['force_key'] not in db_info['targets']:
                raise ValueError('Recording a force NTK split requires a model trained on the configured force key.')
            stopping_key = settings['stopping_key'] or bundle['controller'].stopping_key
            losses = list(training_modules.evaluator.loss_names)
            if stopping_key not in losses:
                raise ValueError(f'stopping_key {stopping_key!r} is not one of the model\'s validation losses, {losses}.')

            schema = dict(species_key=settings['species_key'], coordinates_key=settings['coordinates_key'],
                          atom_keys=(settings['coordinates_key'], settings['force_key']),
                          read_workers=settings.get('h5_read_workers'),
                          max_inflight_bytes=settings.get('h5_read_max_inflight_bytes'),
                          stress_key=settings['stress_key'], cell_key=cell_key)
            data = arguments['data']
            database = ALFPyAniDirectoryDB(directory=data['directory'], files=data['files'], allow_unfound=True,
                                           quiet=False, seed=seed, inputs=None, targets=None,
                                           record_frame_groups=record_split, **schema)
            if record_split:
                original_indices = database.arr_dict['indices'].cpu().numpy().copy()
            clean_arrays(database, db_info, settings, cell_key)
            print('Array Shapes After Cleaning')
            print_arrays(database.arr_dict)
            separate_test = settings['h5_test_dir'] is not None
            needed = 2 if separate_test else 3
            if len(database) < needed:
                raise ValueError(f'Fine-tuning needs at least {needed} labeled structures for its training, validation, '
                                 f'and test splits, but the shards hold {len(database)} after filtering.')
            make_held_out_splits(database, valid_size=settings['valid_size'],
                                 test_size=0 if separate_test else settings['test_size'], seed=seed)
            if separate_test:
                use_separate_test_set(database, settings['h5_test_dir'], db_info, schema, settings['species_key'],
                                      settings['energy_key'], settings['quadrupole_key'], settings['stress_key'],
                                      cell_key)
            else:
                database.split_the_rest('train')

            if record_split:
                from alframework.ml_interfaces.hippynn.ntk_basis import capture_training_split, write_training_split

                split = capture_training_split(database, original_indices, species_key=settings['species_key'],
                                               coordinates_key=settings['coordinates_key'], cell_key=cell_key,
                                               energy_key=settings['energy_key'], force_key=settings['force_key'])

            if settings['E0s'] == 'average':
                shift = refit_e0s(training_modules.model, database, settings, device)
                print(f'Shifted the atomic energies (E0s) to the labels by {shift}.')

            if settings['lora']:
                from alframework.ml_interfaces.hippynn.lora import apply_lora, lora_parameter_count
                apply_lora(training_modules.model, rank=settings['lora_rank'], alpha=settings['lora_alpha'],
                           targets=settings['lora_targets'], seed=seed)
                print(f"LoRA rank {settings['lora_rank']}, alpha {settings['lora_alpha']}: "
                      f"{lora_parameter_count(training_modules.model)} low-rank parameters.")
            frozen = set(frozen_parameters(training_modules.model, settings['freeze']))
            names = set(trainable_names(training_modules.model))
            trainable = []
            for name, parameter in training_modules.model.named_parameters():
                if name in frozen:
                    parameter.requires_grad_(False)
                elif name in names:
                    trainable.append(parameter)
            print(f'Frozen parameters: {len(frozen)}; trainable: {len(trainable)}.')
            optimizer = torch.optim.Adam(trainable, lr=settings['learning_rate'])
            scheduler = RaiseBatchSizeOnPlateau(optimizer=optimizer, **settings['scheduler_options'])
            controller_options = dict(settings['controller_options'])
            check_train_eval_fraction(len(database.splits['train']['indices']),
                                      controller_options.get('fraction_train_eval', 0.1))
            controller = PatienceController(optimizer=optimizer, scheduler=scheduler, stopping_key=stopping_key,
                                            **controller_options)
            setup_and_train(training_modules=training_modules, database=database,
                            setup_params=SetupParams(controller=controller, device=device))
            require_finite_parameters(training_modules.model)
            if record_split:
                write_training_split(split)


if __name__ == '__main__':
    fine_tune_hippynn_member(json.loads(Path(sys.argv[1]).read_text()))
