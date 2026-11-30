"""Pilots for UMA OC25 fine-tuning on the chalcogenide slabs, before choosing case study 1's setup.

``modes`` fine-tunes one copy per fine-tuning mode (full, LoRA, head-only) on the same labels with the
same seed and schedule, and scores each copy, and the untouched foundation model, on held-out labels
with ``chalcogenide.score``: adsorbate, near-adsorbate, and all-atom force errors, and relative pose
energies. Label the training pool and the HgSe holdout with ``chalcogenide.py label`` first.

``ntk-cost`` measures single-model NTK cost. It builds slabs with the example's builder, labels them with
the foundation UMA (the labels only need to be realistic, not DFT), and fine-tunes one copy, LoRA or
head-only, with ``fine_tune.ntk``; the fine-tuner also fits the basis. The basis covers the head, or the
head and the LoRA factors, so the two modes cost differently. It then times, on held-out slabs at several
batch sizes, the energy and force call every MD step makes, per-atom NTK scoring of the exposed substrate
and ligand (tags 1 and 2) at an acquisition check, and projected whole-frame scoring.

Each writes a JSON report.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

if __package__:
    from .chalcogenide import MASTER, benchmark_frames, read_json, score, write_json
else:
    from chalcogenide import MASTER, benchmark_frames, read_json, score, write_json

INTERFACE_TAGS = (1, 2)
MODES = {'full': dict(freeze_backbone=False, lora=False), 'lora': dict(freeze_backbone=False, lora=True),
         'head': dict(freeze_backbone=True, lora=False)}


def label_with_foundation(frames, checkpoint, device, properties_list):
    """Store the foundation model's OC25 energy and forces on each frame, as a converged label."""
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    calculator = FAIRChemCalculator(load_predict_unit(str(checkpoint), device=device), task_name='oc25')
    energy_key = next(key for key, spec in properties_list.items() if spec[0] == 'energy')
    forces_key = next(key for key, spec in properties_list.items() if spec[0] == 'forces')
    for frame in frames:
        atoms = frame.get_atoms().copy()
        atoms.calc = calculator
        frame.store_results({energy_key: float(atoms.get_potential_energy()), forces_key: atoms.get_forces()})
        frame.set_converged_flag(True)


def fine_tune_copy(run, member, shards, checkpoint, device, mode, *, ntk=False, steps=None, epochs=None, seed=None):
    """Fine-tune one copy in ``member`` with the example's settings and seed, in ``mode``. Returns seconds."""
    from alframework.ml_interfaces.fine_tuning import fine_tune_member, fine_tune_settings

    block = dict(read_json(run / read_json(run / MASTER)['ML_config_path'])['fine_tune'])
    if steps is not None or epochs is not None:
        # The fine-tuner fills in a default epoch count, so set the unused schedule to None explicitly.
        block.update(steps=steps, epochs=None) if steps is not None else block.update(epochs=epochs, steps=None)
    block.update(foundation_model=str(checkpoint), n_models=1, device=device, **MODES[mode])
    if seed is not None:
        block['seed'] = seed
    if ntk:
        block['ntk'] = {}
    settings = fine_tune_settings({'fine_tune': block}, str(run))
    started = time.perf_counter()
    if not fine_tune_member(settings, shards, member, 0, device):
        raise RuntimeError(f'The fine-tuned copy in {member} is incomplete; see its logs.')
    return time.perf_counter() - started


def compare_modes(run, output, shards, holdout, checkpoint, device, modes, epochs, seeds):
    """One copy per mode and seed, each scored alone, so seeds show how much of a difference is noise."""
    report = {'foundation_model': checkpoint.name, 'training_shards': [str(shard) for shard in shards],
              'holdout': str(holdout), 'epochs': epochs, 'foundation': score(holdout, checkpoint, device), 'modes': {}}
    for mode in modes:
        report['modes'][mode] = {}
        for seed in seeds:
            models = output / mode / f'seed-{seed}' / 'models'
            seconds = fine_tune_copy(run, models / 'model-00', shards, checkpoint, device, mode, epochs=epochs,
                                     seed=seed)
            report['modes'][mode][f'seed-{seed}'] = {'fine_tune_seconds': seconds,
                                                     'holdout': score(holdout, models, device)}
    return report


def fine_tune_one_copy(run, output, shards, checkpoint, steps, device, mode):
    if mode == 'full':
        raise ValueError('NTK needs head-only or LoRA fine-tuning.')
    member = output / 'models' / 'model-00'
    seconds = fine_tune_copy(run, member, shards, checkpoint, device, mode, ntk=True, steps=steps)
    log = (member / 'ntk_fit.log').read_text()
    fit = json.loads(log[log.rindex('\n{') + 1:] if '\n{' in log else log[log.index('{'):])
    return member.parent, {'fine_tune_and_fit_seconds': seconds, 'ntk_fit_seconds': fit['fit_seconds'],
                           'ntk_fit_peak_gpu_bytes': fit['peak_gpu_bytes'], 'ntk_rows': fit['rows'],
                           'ntk_training_structures': fit['training_structure_count'], 'sketch_dim': fit['sketch_dim']}


def packed(frames, torch, device):
    atoms_list = [frame.get_atoms() for frame in frames]
    numbers = torch.tensor(np.concatenate([atoms.numbers for atoms in atoms_list]), device=device)
    positions = torch.tensor(np.concatenate([atoms.positions for atoms in atoms_list]), dtype=torch.float32,
                             device=device)
    cells = torch.tensor(np.stack([np.asarray(atoms.cell) for atoms in atoms_list]), dtype=torch.float32,
                         device=device)
    pbc = torch.tensor(atoms_list[0].pbc, device=device)
    selections = [tuple(np.flatnonzero(np.isin(atoms.get_tags(), INTERFACE_TAGS)).tolist()) for atoms in atoms_list]
    return (numbers, positions, cells, pbc, [len(atoms) for atoms in atoms_list]), selections


def timed(call, torch, device, repeats):
    """Median seconds over ``repeats`` calls after one warm-up, and the peak GPU memory of one call."""
    cuda = torch.device(device).type == 'cuda'
    call()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - started)
    return {'median_seconds': statistics.median(seconds), 'min_seconds': min(seconds),
            'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if cuda else None}


def measure(model_directory, queries, batch_sizes, repeats, device, n_check):
    import torch

    from alframework.ml_interfaces.ntk.uma import load_uma_ntk

    selected = load_uma_ntk(model_directory, device=device, force_score='selected')
    projected = load_uma_ntk(model_directory, device=device, force_score='projected')
    rows = []
    for size in batch_sizes:
        inputs, selections = packed(queries[:size], torch, device)
        energies, forces = selected.evaluate(*inputs)
        step = timed(lambda: selected.evaluate(*inputs), torch, device, repeats)
        local = timed(lambda: selected.observe_uncertainty_batch(*inputs, energies[0], forces[0],
                                                                  force_atom_indices=selections),
                      torch, device, repeats)
        frame = timed(lambda: projected.observe_uncertainty_batch(*inputs, energies[0], forces[0]),
                      torch, device, repeats)
        rows.append({'batch_size': size, 'atoms_per_structure': inputs[4],
                     'selected_atoms_per_structure': [len(selection) for selection in selections],
                     'md_step': step, 'selected_atom_check': local, 'projected_frame_check': frame,
                     # A check every n_check steps, relative to the force calls of those steps.
                     'selected_check_overhead': local['median_seconds'] / (n_check * step['median_seconds']),
                     'projected_check_overhead': frame['median_seconds'] / (n_check * step['median_seconds'])})
    return rows


def ntk_cost(args, run, master, checkpoint):
    import torch
    from importlib.metadata import version

    from alframework.tools.data_shards import store_current_data

    if max(args.batch_sizes) > args.query_frames:
        raise ValueError('Each batch size must be at most --query-frames.')
    sampler = read_json(run / master['sampler_config_path'])
    frames = benchmark_frames(run, 'ntk-cost', args.train_frames + args.query_frames)
    train, queries = frames[:args.train_frames], frames[args.train_frames:]
    label_with_foundation(train, checkpoint, args.device, master['properties_list'])
    shard = args.output / 'h5' / 'data-0000.h5'
    shard.parent.mkdir()
    store_current_data(str(shard), train, master['properties_list'])
    model_directory, fit = fine_tune_one_copy(run, args.output, [str(shard)], checkpoint, args.steps,
                                              args.device, args.mode)
    rows = measure(model_directory, queries, args.batch_sizes, args.repeats, args.device, sampler['Ncheck'])
    device = torch.device(args.device)
    return {'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
            'torch': torch.__version__, 'fairchem_core': version('fairchem-core'), 'foundation_model': checkpoint.name,
            'mode': args.mode, 'train_frames': args.train_frames, 'fine_tune_steps': args.steps,
            'Ncheck': sampler['Ncheck'], **fit, 'timings': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent,
                        help="The surface_training example directory (default: this script's).")
    parser.add_argument('--foundation', type=Path, help="UMA checkpoint (default: the example's foundation_model).")
    parser.add_argument('--device', default='cuda:0')
    commands = parser.add_subparsers(dest='command', required=True)
    modes = commands.add_parser('modes', help='Compare full, LoRA, and head-only fine-tuning on held-out labels.')
    modes.add_argument('output', type=Path, help='New directory for the copies and report.json.')
    modes.add_argument('--train', type=Path, nargs='+', required=True, help='Labeled HDF5 shards to fine-tune on.')
    modes.add_argument('--holdout', type=Path, required=True, help='Held-out labels as extended XYZ.')
    modes.add_argument('--modes', nargs='+', choices=sorted(MODES), default=['full', 'lora', 'head'])
    modes.add_argument('--epochs', type=int, help="Override the example's fine-tuning epochs (10).")
    modes.add_argument('--seeds', type=int, nargs='+', default=[17], help='One copy per seed and mode.')
    cost = commands.add_parser('ntk-cost', help='Time single-model NTK scoring against the MD force call.')
    cost.add_argument('output', type=Path, help='New directory for the shard, the copy, and report.json.')
    cost.add_argument('--train-frames', type=int, default=8)
    cost.add_argument('--query-frames', type=int, default=4)
    cost.add_argument('--steps', type=int, default=20, help="Fine-tuning steps; cost doesn't need a good fit.")
    cost.add_argument('--mode', choices=('lora', 'head'), default='lora', help='LoRA, or head-only fine-tuning.')
    cost.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2, 4])
    cost.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    run = args.run.resolve()
    master = read_json(run / MASTER)
    checkpoint = (args.foundation or run / read_json(run / master['ML_config_path'])['fine_tune']['foundation_model'])
    checkpoint = checkpoint.resolve()
    args.output.mkdir(parents=True)
    if args.command == 'modes':
        report = compare_modes(run, args.output, [str(path.resolve()) for path in args.train], args.holdout.resolve(),
                               checkpoint, args.device, args.modes, args.epochs, args.seeds)
    else:
        report = ntk_cost(args, run, master, checkpoint)
    write_json(args.output / 'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
