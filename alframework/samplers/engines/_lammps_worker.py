"""The LAMMPS process behind :class:`alframework.samplers.engines.lammps.LammpsEngine`.

Run as ``python -m alframework.samplers.engines._lammps_worker FD``. It answers each ``(command, args)`` message on the
pipe with file descriptor ``FD`` with ``(True, result)``, or with ``(False, traceback)`` and then exits. It closes
LAMMPS when the pipe closes.
"""

import sys
import traceback
from multiprocessing.connection import Connection

import numpy as np

from alframework.samplers.engines.lammps import langevin_damping_ps, metal_timestep, metal_velocities

NEIGHBOR_SKIN = 1.0  # Angstrom
ATOM_ENERGY_SPREAD = 'atom_energy_std'  # What MLIAPEnsemble calls the members' atom-energy spread.
# How far LAMMPS's start may be from the observation evaluator's: float32 models agree to far better than this.
ENERGY_TOLERANCE = 1e-3  # eV, plus 1e-6 of the energy
FORCE_TOLERANCE = 1e-3  # eV/Angstrom


def property_key(output, reduce):
    """The name under which :class:`~alframework.ml_interfaces.mliap.MLIAPEnsemble` reports ``output`` reduced over
    the members."""
    if output == 'atom_energies':
        return ATOM_ENERGY_SPREAD
    return output if reduce == 'mean' else f'{output}_std'


def load_members(members, device, loader, outputs=()):
    """The members' :class:`~alframework.ml_interfaces.mliap.MLIAPEnsemble`, built with the ``lammps.mliap_member``
    loader (an import path)."""
    from alframework.ml_interfaces.mliap import MLIAPEnsemble
    from alframework.tools.config import load_module_from_string

    build = load_module_from_string(loader)
    return MLIAPEnsemble([build(str(member), device, tuple(outputs)) for member in members])


class BatchedObserver:
    """``predict`` for a batched evaluator (``evaluate(numbers, positions, cells, pbc, counts)``), one structure at a
    time, in the form of :class:`~alframework.ml_interfaces.ensemble_inference.ASEEnsembleEvaluator`."""

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.n_models = evaluator.n_models
        self.last = None

    def predict(self, atoms_list):
        import torch

        (atoms,) = atoms_list
        inputs = (torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.positions, dtype=torch.float64),
                  torch.as_tensor(atoms.cell.array[None], dtype=torch.float64), torch.as_tensor(atoms.pbc))
        energies, forces = self.evaluator.evaluate(*inputs, [len(atoms)])
        # observe_uncertainty_batch reuses the members' predictions for the same structure.
        self.last = inputs, energies, forces
        prediction = {'energies': energies.detach().cpu().double().numpy(),
                      'forces': [forces.detach().cpu().double().numpy()]}
        for name, key in (('last_uncertainty', 'uncertainty'), ('last_atomic_uncertainty', 'atomic_uncertainty')):
            if getattr(self.evaluator, name, None) is not None:
                prediction[key] = getattr(self.evaluator, name)
        return prediction


def add_uncertainty(prediction, observer, atoms, force_atom_indices=None):
    """Add the scores of an evaluator's uncertainty hooks (such as NTK signals) to ``prediction``, as the other
    engines do: ``observe_uncertainty_batch`` of a batched evaluator, or ``observe_uncertainty``."""
    from alframework.ml_interfaces.ensemble_inference import (batched_uncertainty_observations,
                                                              merge_uncertainty_observations)

    evaluator = observer.evaluator if isinstance(observer, BatchedObserver) else observer
    selection = {}
    if getattr(evaluator, 'requires_force_atom_indices', False):
        if force_atom_indices is None:
            raise ValueError('This evaluator requires acquisition.force_atoms.')
        selection['force_atom_indices'] = force_atom_indices
    counts = [len(atoms)]
    if isinstance(observer, BatchedObserver) and callable(getattr(evaluator, 'observe_uncertainty_batch', None)):
        (numbers, positions, cells, pbc), energies, forces = observer.last
        rows = batched_uncertainty_observations(evaluator, numbers, positions, cells, pbc, counts, energies, forces,
                                                **{key: [value] for key, value in selection.items()})
        merge_uncertainty_observations(prediction, rows, counts)
    elif callable(getattr(evaluator, 'observe_uncertainty', None)):
        observation = evaluator.observe_uncertainty(atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc,
                                                    **selection)
        merge_uncertainty_observations(prediction, [observation], counts)


def load_observer(settings, directory, device):
    """The members' evaluator for observations, from the sampler's ``ase_calculator`` or ``batched_calculator``."""
    from alframework.ml_interfaces.ensemble_inference import ASEEnsembleEvaluator
    from alframework.samplers.batched_mlmd import worker_ensemble

    models = worker_ensemble(settings, str(directory) + '/', device)
    if hasattr(models, 'predict'):
        return models
    if hasattr(models, 'evaluate'):
        return BatchedObserver(models)
    return ASEEnsembleEvaluator(list(models))


def check_consistency(lmp, atoms, prediction):
    """Raise unless LAMMPS's energy and forces match the observation evaluator's member mean."""
    energy = float(np.mean(prediction['energies']))
    forces = np.mean(prediction['forces'][0], axis=0)
    lammps_energy = lmp.get_thermo('pe')
    lammps_forces = np.asarray(lmp.gather_atoms('f', 1, 3)).reshape(-1, 3)
    gap = float(np.abs(lammps_forces - forces).max())
    if abs(lammps_energy - energy) > ENERGY_TOLERANCE + 1e-6 * abs(energy) or gap > FORCE_TOLERANCE:
        raise ValueError(f'LAMMPS and the observation evaluator disagree on the starting structure: energy '
                         f'{lammps_energy} eV against {energy} eV, forces up to {gap} eV/Angstrom apart. Check that '
                         f'lammps.mliap_member and the sampler\'s ase_calculator or batched_calculator load the same '
                         f'models.')


def check_kokkos_build(config, gpu, atom_properties):
    """Refuse KOKKOS builds that can't run as requested.

    The KOKKOS back end is fixed when LAMMPS is built: with a GPU back end, KOKKOS runs on the GPU even when ALF's
    device is the CPU. On a CPU back end in double precision, KOKKOS's copies of ``q`` and ``d_<name>`` vectors are
    the host arrays ALF writes; in single or mixed precision they are separate.

    Args:
        config (dict): The build's ``accelerator_config['KOKKOS']``, with ``api`` and ``precision`` lists.
        gpu (bool): Whether ALF runs on a GPU.
        atom_properties: The ``(target, output, reduce, columns)`` tuples of ``lammps.atom_properties``.
    """
    apis = set(config.get('api') or ())
    on_gpu = bool(apis & {'cuda', 'hip'})
    if not gpu and on_gpu:
        raise RuntimeError(f"lammps.kokkos on the CPU needs a LAMMPS built with KOKKOS's OpenMP or Serial back end; "
                           f"this one's KOKKOS back ends are {sorted(apis)}.")
    precision = config.get('precision') or ['double']  # Builds before KOKKOS precision options are double.
    if 'double' not in precision and any(columns is None for _, _, _, columns in atom_properties):
        raise RuntimeError(f'lammps.atom_properties for q or d_<name> under KOKKOS need a double-precision KOKKOS '
                           f'build; this one is {precision[0]}. Use d2_<name> arrays or a double-precision build.')


def box_commands(atoms, padding):
    """The LAMMPS boundary and region for ``atoms``, positions inside the box, and image flags (or None)."""
    positions = atoms.get_positions()
    if atoms.pbc.all():
        lo, hi = np.zeros(3), atoms.cell.lengths()
        images = np.floor(positions / hi).astype(int)
        positions = positions - images * hi
        boundary = 'p p p'
    else:
        # Shrink-wrapped with the initial box as the minimum, so atoms can't leave it and the box never gets
        # smaller than the neighbor cutoff.
        lo, hi = positions.min(axis=0) - padding, positions.max(axis=0) + padding
        images = None
        boundary = 'm m m'
    bounds = ' '.join(str(value) for value in np.stack((lo, hi), axis=1).ravel())
    return [f'boundary {boundary}', f'region alf_box block {bounds} units box'], positions, images


class Worker:
    def __init__(self):
        self.lmp = None
        self.atom_property_error = None
        self.box = None

    def initialize(self, atoms, members, settings):
        import torch
        from lammps import lammps, mliap

        if not hasattr(mliap, 'activate_mliappy'):
            # lammps.mliap skips its loaders, with a warning, when this Python isn't the shared library that
            # LAMMPS can attach to, such as a statically linked Python.
            raise RuntimeError("LAMMPS's Python ML-IAP can't run in this Python: lammps.mliap found no initialized "
                               "Python shared library. Use a Python built with a shared libpython, as LAMMPS was.")
        gpu, kokkos = settings['gpu'], settings['kokkos']
        periodic = bool(atoms.pbc.all())
        if gpu:
            if not torch.cuda.is_available() or torch.version.hip is not None:
                raise RuntimeError("driver.engine 'lammps' on a GPU needs a visible NVIDIA CUDA device.")
            torch.cuda.set_device(0)
        else:
            torch.set_num_threads(1)
        device = 'cuda:0' if gpu else 'cpu'
        requested = settings['atom_properties']
        outputs = list(dict.fromkeys(output for _, output, _, _ in requested if output != 'atom_energies'))
        unified = load_members(members, device, settings['mliap_member'], outputs)
        self.evaluator = load_observer(settings['observer'], members[0].parent, device)
        missing = sorted(set(atoms.get_chemical_symbols()) - set(unified.element_types))
        if missing:
            raise ValueError(f'The ML-IAP members have no species {missing}; they have {unified.element_types}.')
        # On KOKKOS, LAMMPS exchanges the members' interaction features of periodic ghosts. Without it, LAMMPS
        # builds neighbors for ghost atoms deep enough for every interaction layer, if the members say how deep.
        ghost_neighbors = periodic and not kokkos
        if ghost_neighbors and unified.ghost_neighbor_cutoff is None:
            raise ValueError('These ML-IAP members need KOKKOS in periodic cells (lammps.kokkos: true): they don\'t '
                             'report a ghost_neighbor_cutoff.')

        self.atoms = atoms
        # LAMMPS's log, including errors from lammps.commands, goes to the trajectory's own directory.
        self.log = settings.get('log')
        args = ['-log', self.log or 'none', '-screen', 'none', '-nocite']
        if kokkos:
            # ML-IAP requests its own full neighbor list and needs Newton on; KOKKOS rejects a global full list
            # with Newton on, so the global setting stays half.
            args += ['-k', 'on', *(['g', '1'] if gpu else ['t', '1']), '-pk', 'kokkos', 'neigh', 'half', 'newton', 'on',
                     *(['gpu/aware', 'off'] if gpu else [])]
        self.lmp = lmp = lammps(cmdargs=args)
        if kokkos:
            check_kokkos_build(lmp.accelerator_config.get('KOKKOS', {}), gpu, requested)
        suffix = '/kk' if kokkos else ''
        pair_style = f'mliap{suffix}'
        if not lmp.has_style('pair', pair_style):
            raise RuntimeError(f'This LAMMPS library has no {pair_style} pair style.')
        if kokkos:
            mliap.activate_mliappy_kokkos(lmp)
            mliap.load_unified_kokkos(unified)
        else:
            mliap.activate_mliappy(lmp)
            mliap.load_unified(unified)

        # One LAMMPS type per element and mass, in order of first appearance.
        types = list(zip(atoms.get_chemical_symbols(), atoms.get_masses()))
        distinct = list(dict.fromkeys(types))
        box, positions, images = box_commands(atoms, padding=2 * unified.rcutfac + NEIGHBOR_SKIN)
        atom_style = 'charge' if any(target == 'q' for target, _, _, _ in requested) else 'atomic'
        lmp.commands_list(['units metal', f'atom_style {atom_style}{suffix}', 'atom_modify map array', box[0],
                           'newton on', box[1], f'create_box {len(distinct)} alf_box'])
        type_ids = {key: index for index, key in enumerate(distinct, 1)}
        velocities = atoms.get_momenta() / atoms.get_masses()[:, None]
        created = lmp.create_atoms(
            len(atoms), list(range(1, len(atoms) + 1)), [type_ids[key] for key in types], positions.ravel(),
            metal_velocities(velocities).ravel(),
            image=None if images is None else [lmp.encode_image_flags(*row) for row in images.tolist()])
        if created != len(atoms):
            raise RuntimeError(f'LAMMPS created {created} of {len(atoms)} atoms.')
        for index, (_, mass) in enumerate(distinct, 1):
            lmp.command(f'mass {index} {mass}')
        # Hold the center of mass at rest, as FixCom does in the other engines.
        lmp.command('velocity all zero linear')
        for symbol in dict.fromkeys(symbol for symbol, _ in distinct):
            ids = ' '.join(str(index) for (element, _), index in type_ids.items() if element == symbol)
            lmp.command(f'group alf_{symbol} type {ids}')

        lmp.commands_list([
            f'pair_style {pair_style} unified EXISTS {int(ghost_neighbors)}',
            'pair_coeff * * ' + ' '.join(symbol for symbol, _ in distinct),
            f'neighbor {NEIGHBOR_SKIN} bin', 'neigh_modify every 1 delay 0 check yes',
        ])
        if ghost_neighbors:
            lmp.command(f'comm_modify cutoff {unified.ghost_neighbor_cutoff + NEIGHBOR_SKIN}')
        custom = [target if columns is None else f'{target} {columns}'
                  for target, _, _, columns in requested if target != 'q']
        if custom:
            lmp.command(f'fix alf_properties all property/atom{suffix} ' + ' '.join(custom))
        if requested:
            unified.atom_property_callback = self._writer(requested)

        timestep = metal_timestep(settings['dt'])
        lmp.commands_list([
            f'variable alf_seed equal {settings["seed"]}',
            f'variable alf_dt_ps equal {timestep}',
            f'variable alf_run_dir string "{settings["run_dir"]}"',
            f'variable alf_trajectory_dir string "{settings["trajectory_dir"]}"',
            f'run_style verlet{suffix}', f'timestep {timestep}', f'fix alf_integrate all nve{suffix}',
        ])
        # The model's own forces, before the thermostat and commands add theirs.
        self._run('run 0')
        check_consistency(lmp, atoms, self.evaluator.predict([atoms]))
        self.set_temperature(settings['temperature'])
        if settings['friction'] > 0:
            lmp.command(f'fix alf_thermostat all langevin{suffix} v_alf_temperature 0.0 '
                        f'{langevin_damping_ps(settings["friction"])} {settings["seed"]} zero yes')
        lmp.commands_list(settings['commands'])
        self._run('run 0')
        self.box = self._box()

    def _writer(self, properties):
        """Copy local-atom values into LAMMPS host storage on each force evaluation."""
        def write(values, data):
            nlocal = self.lmp.extract_setting('nlocal')
            for target, output, reduce, columns in properties:
                value = values[property_key(output, reduce)]
                if value.ndim == 1:
                    value = value[:, None]
                width = columns if columns is not None else 1
                if value.shape != (nlocal, width):
                    self.atom_property_error = ValueError(
                        f'lammps.atom_properties[{target!r}] for {output!r} needs {width} values per atom for '
                        f'{nlocal} local atoms, but the model returned {value.shape[1]} values for {len(value)} atoms.')
                    raise self.atom_property_error
                # Extract a fresh view since LAMMPS can reorder or reallocate atoms.
                host = value.cpu().numpy()
                if columns is None:
                    self.lmp.numpy.extract_atom(target)[:len(value)] = host[:, 0]
                elif len(value):
                    # The Python NumPy wrapper treats a one-column double** as a double*.
                    rows = self.lmp.extract_atom(target)
                    np.ctypeslib.as_array(rows[0], shape=host.shape)[:] = host
        return write

    def _run(self, command):
        self.atom_property_error = None
        try:
            self.lmp.command(command)
        except Exception as error:
            # The ML-IAP coupling replaces Python callback exceptions with a generic LAMMPS error.
            if self.atom_property_error is not None and self.atom_property_error is not error:
                raise self.atom_property_error from error
            raise

    def advance(self, count):
        # run 0 set up the integrator. pre no / post no keep its forces and thermostat state across ALF's chunks,
        # including chunks split for trajectory output.
        self._run(f'run {count} pre no post no')
        if self._box() != self.box:
            # Frames carry the starting cell, and positions are unwrapped with it.
            raise RuntimeError('A LAMMPS command changed the periodic box; driver.engine \'lammps\' keeps a fixed '
                               'cell.')
        return self._gather('x', unwrap=True), self._gather('v')

    def _box(self):
        """The periodic box, or None for a finite molecule, whose shrink-wrapped box follows the atoms."""
        if not self.atoms.pbc.all():
            return None
        low, high, xy, yz, xz, _, _ = self.lmp.extract_box()
        return tuple(low), tuple(high), xy, yz, xz

    def _gather(self, name, unwrap=False):
        lmp = self.lmp
        if lmp.get_natoms() != len(self.atoms):
            raise RuntimeError('LAMMPS lost atoms during dynamics.')
        values = np.asarray(lmp.gather_atoms(name, 1, 3)).reshape(-1, 3)
        if unwrap and self.atoms.pbc.all():
            images = np.asarray(lmp.gather_atoms('image', 0, 3)).reshape(-1, 3)
            values = values + images * self.atoms.cell.lengths()
        if not np.isfinite(values).all():
            raise RuntimeError(f'LAMMPS returned nonfinite values for {name}.')
        return values

    def predict(self, positions, score_uncertainty=True, force_atom_indices=None):
        self.atoms.set_positions(positions)
        prediction = self.evaluator.predict([self.atoms])
        if score_uncertainty:
            add_uncertainty(prediction, self.evaluator, self.atoms, force_atom_indices)
        return prediction

    def set_temperature(self, temperature):
        # Defined with or without ALF's thermostat, for commands that read v_alf_temperature.
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError('The LAMMPS temperature must be finite and nonnegative.')
        self.lmp.command(f'variable alf_temperature equal {temperature}')


def main(fd):
    worker = Worker()
    with Connection(fd) as channel:
        try:
            while True:
                command, args = channel.recv()
                channel.send((True, getattr(worker, command)(*args)))
        except EOFError:
            pass
        except Exception:
            log = getattr(worker, 'log', None)
            channel.send((False, traceback.format_exc() + (f'LAMMPS log: {log}\n' if log else '')))
        finally:
            if worker.lmp is not None:
                worker.lmp.close()
                worker.lmp.lib.lammps_kokkos_finalize()
                worker.lmp.lib.lammps_mpi_finalize()


if __name__ == '__main__':
    main(int(sys.argv[1]))
