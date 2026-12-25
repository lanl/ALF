"""Run a small, local bootstrap preview without opening a campaign."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from ase.io import write
from parsl.app.errors import RemoteExceptionWrapper

from alframework.tools import config
from alframework.tools.bootstrap import next_bootstrap_ids
from alframework.tools.builder_outputs import builder_outputs, builder_width, builds_batches
from alframework.tools.capabilities import validate_task_config
from alframework.tools.files import replaced_atomically, write_json_atomic
from alframework.tools.label_validation import validate_geometry
from alframework.tools.sizing import apply_sizing, sizing_block
from alframework.tools.task_timeline import ENV, HUGE_PAGES_ENV


@contextmanager
def _local_task_environment():
    """Keep the builder's task wrapper from changing campaign timing or worker settings."""
    settings = {key: os.environ.pop(key) for key in (ENV, HUGE_PAGES_ENV) if key in os.environ}
    try:
        yield
    finally:
        os.environ.update(settings)


def _output_directory(master, output_dir):
    if output_dir is None:
        root = Path(master.get('master_directory') or '.').resolve()
        return Path(mkdtemp(prefix='builder_preview-', dir=root))
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _json_value(value):
    """Convert ASE/NumPy metadata and leave custom types as readable text."""
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def _preview_frame(structure):
    atoms = structure.get_atoms()
    moleculeid = structure.get_moleculeid()
    try:
        validate_geometry(atoms)
        if atoms.pbc.any() and not atoms.pbc.all():
            raise ValueError('Partly periodic structures cannot be stored by ALF.')
    except ValueError as exc:
        raise ValueError(f'Invalid builder geometry for {moleculeid}. {exc}') from exc

    fixed = {int(index) for constraint in atoms.constraints if isinstance(constraint, FixAtoms)
             for index in constraint.get_indices()}
    record = dict(moleculeid=moleculeid, formula=atoms.get_chemical_formula(), atom_count=len(atoms),
                  cell=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist(), fixed_atom_indices=sorted(fixed),
                  metadata=_json_value(structure.get_metadata()))
    frame = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc,
                  tags=atoms.get_tags(), info={'molecule_id': moleculeid})
    # Extended XYZ stores fixed atoms and fixed Cartesian components as a move_mask column.
    frame.set_constraint([constraint.copy() for constraint in atoms.constraints
                          if isinstance(constraint, (FixAtoms, FixCartesian))])
    return frame, record


def _repeated_frames(records):
    """How many structures repeat a source frame another one uses, or None for a builder that doesn't record it."""
    frames = [record['metadata'].get('geometry_index') for record in records]
    return None if not frames or None in frames else len(frames) - len(set(frames))


def preview_builder(configs, *, count, output_dir=None):
    """Build up to `count` requested bootstrap IDs and return a CLI exit status."""
    master = configs.master
    name = master['builder_task']
    try:
        directory = _output_directory(master, output_dir)
    except OSError as exc:
        print(f'Could not create the builder preview directory. {exc}', file=sys.stderr)
        return 1

    report = dict(builder_task=name, requested_count=count, requested_ids=[], missing_ids=[], structures=[], error=None)
    frames = []
    state = dict(current_molecule_id=0, current_h5_id=0, current_training_id=0, current_model_id=-1,
                 lifetime_failed_builder_tasks=0, lifetime_failed_sampler_tasks=0,
                 lifetime_failed_ML_tasks=0, lifetime_failed_QM_tasks=0)
    finite = master.get('finite_bootstrap', False)
    requested = []
    try:
        builder_path = master.get('builder_config_path')
        if builder_path is None or not Path(builder_path).is_file():
            raise FileNotFoundError(f'The master configuration\'s builder_config_path {builder_path!r} does not name a file.')
        task = config.load_module_from_string(name)
        validate_task_config(task, configs.builder, master)
        # Apply the width the campaign would derive, without resolving unrelated executor or ML sizing.
        sizing = sizing_block(master) or {}
        if builds_batches(task) and 'trajectories_per_sampler_task' in sizing:
            derived = dict(master=dict(maximum_builder_structures=sizing['trajectories_per_sampler_task']),
                           sampler={}, QM={}, ML={})
            apply_sizing(derived, master, configs.sampler, configs.QM)
        width = builder_width(task, master)
        function = getattr(task, 'func', task)
        with _local_task_environment():
            while state['current_molecule_id'] < count:
                start = state['current_molecule_id']
                requested, state['current_molecule_id'] = next_bootstrap_ids(
                    start, master.get('bootstrap_set'), min(width, count - start), finite)
                if not requested:
                    break
                report['requested_ids'].extend(requested)
                task_inputs = dict(moleculeid=requested[0], moleculeids=list(requested), builder_config=configs.builder)
                kwargs = config.build_input_dict(function, [task_inputs, *configs.as_list(), state], raise_on_fail=True)
                outputs = function(**kwargs)
                if isinstance(outputs, RemoteExceptionWrapper):
                    outputs.reraise()
                returned = set()
                for structure in builder_outputs(outputs, name):
                    moleculeid = structure.get_moleculeid()
                    if moleculeid not in requested or moleculeid in returned:
                        raise ValueError(f'Builder returned an unexpected or duplicate molecule ID {moleculeid!r}.')
                    frame, record = _preview_frame(structure)
                    record['frame_index'] = len(frames)
                    frames.append(frame)
                    report['structures'].append(record)
                    returned.add(moleculeid)
                report['missing_ids'].extend(moleculeid for moleculeid in requested if moleculeid not in returned)
    except Exception as exc:
        report['error'] = dict(requested_ids=requested, type=type(exc).__name__, message=str(exc))

    if not frames and report['error'] is None:
        report['error'] = dict(requested_ids=report['requested_ids'], type='ValueError',
                               message='Builder returned no structures for --test_builder.')
    if frames:
        with replaced_atomically(directory / 'structures.extxyz') as temporary:
            write(temporary, frames, format='extxyz', columns=['symbols', 'positions', 'tags', 'move_mask'])
    repeated = _repeated_frames(report['structures'])
    if repeated is not None:
        report['repeated_source_frames'] = repeated
    write_json_atomic(directory / 'report.json', report)
    print(f'Builder preview saved {len(frames)} structures from {len(report["requested_ids"])} requested IDs in '
          f'{directory}')
    for record in report['structures']:
        print(f'  {record["moleculeid"]}  {record["formula"]}  {record["atom_count"]} atoms')
    if repeated:
        print(f'{repeated} of {len(frames)} structures repeat a source frame that another one uses.')
    if report['missing_ids']:
        print(f'Builder returned no structure for {len(report["missing_ids"])} requested IDs. See report.json.')
    if error := report['error']:
        identifiers = ', '.join(error['requested_ids']) or 'bootstrap setup'
        print(f'Builder {name} failed for {identifiers}. {error["type"]}: {error["message"]}', file=sys.stderr)
        return 1
    if len(report['requested_ids']) < count:
        print(f'The finite bootstrap limited the preview to {len(report["requested_ids"])} of {count} IDs.')
    return 0
