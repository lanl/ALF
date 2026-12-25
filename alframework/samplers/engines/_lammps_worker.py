"""The LAMMPS process behind :class:`alframework.samplers.engines.lammps.LammpsEngine`.

Run as ``python -m alframework.samplers.engines._lammps_worker CONNECT_FILE [mpi]``. It connects to the address in
``CONNECT_FILE`` with the key there, and answers each ``(command, args)`` message with ``(True, result)``, or with
``(False, traceback)`` and then exits. It closes LAMMPS when the connection closes.

With ``mpi``, every rank of ``MPI.COMM_WORLD`` runs one LAMMPS together: rank 0 connects, passes each command to
all ranks, since LAMMPS's commands and gathers are collective, and answers with its result or the first rank's
error.
"""

import json
import sys
import traceback
from multiprocessing.connection import Client

import numpy as np

from alframework.samplers.engines.lammps import (CHARGE_MODEL_REMEDY, CHARGES_NEED_NEIGHBORS, langevin_damping_ps,
                                                 metal_timestep, metal_velocities)

NEIGHBOR_SKIN = 1.0  # Angstrom
ATOM_ENERGY_SPREAD = 'atom_energy_std'  # What MLIAPEnsemble calls the members' atom-energy spread.
# How far LAMMPS's start may be from the observation evaluator's: float32 models agree to far better than this. The
# total energy is a float32 sum of every atom's energy, in a different order in LAMMPS than in the evaluator, so
# its tolerance grows with the energy; the forces are what tell different models apart.
ENERGY_TOLERANCE = 1e-3  # eV, plus ENERGY_RELATIVE_TOLERANCE of the energy
ENERGY_RELATIVE_TOLERANCE = 1e-5
FORCE_TOLERANCE = 1e-3  # eV/Angstrom


def property_key(output, reduce):
    """The name under which :class:`~alframework.ml_interfaces.mliap.MLIAPEnsemble` reports ``output`` reduced over
    the members."""
    if output == 'atom_energies':
        return ATOM_ENERGY_SPREAD
    return output if reduce == 'mean' else f'{output}_std'


def load_members(members, device, loader, outputs=(), udd_bias_weight=None, udd_bias_eps=1e-12, comm=None):
    """The members' :class:`~alframework.ml_interfaces.mliap.MLIAPEnsemble`, built with the ``lammps.mliap_member``
    loader (an import path), with the UDD bias of ``MLMD_calculator_options`` when ``udd_bias_weight`` is set."""
    from alframework.ml_interfaces.mliap import MLIAPEnsemble
    from alframework.tools.config import load_module_from_string

    build = load_module_from_string(loader)
    return MLIAPEnsemble([build(str(member), device, tuple(outputs)) for member in members],
                         udd_bias_weight=udd_bias_weight, udd_bias_eps=udd_bias_eps, comm=comm)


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


def check_consistency(lammps_energy, lammps_forces, prediction, comm=None, bias=None):
    """Raise unless LAMMPS's energy and forces (in ASE's frame) match the observation evaluator's member mean, plus
    the UDD bias of ``bias`` (``calculator_options``) when it sets one. Under MPI every rank raises together; only
    rank 0 has the ``prediction``."""
    message = None
    if prediction is not None:
        member_energies = np.asarray(prediction['energies'], dtype=float).reshape(-1)
        member_forces = np.asarray(prediction['forces'][0], dtype=float)
        energy, forces = float(member_energies.mean()), member_forces.mean(axis=0)
        if bias is not None and bias.get('udd_bias_weight') is not None:
            from alframework.samplers.engines.biases import udd_coefficients

            coefficients, energy_bias = udd_coefficients(member_energies, bias['udd_bias_weight'],
                                                         bias['udd_bias_eps'])
            energy += float(energy_bias)
            forces = forces + np.tensordot(coefficients, member_forces - forces, axes=1)
        gap = float(np.abs(lammps_forces - forces).max())
        if not np.isfinite((lammps_energy, energy, gap)).all():
            message = (f'Nonfinite energy or force on the starting structure. LAMMPS energy {lammps_energy} eV, '
                       f'observation energy {energy} eV, maximum force difference {gap} eV/Angstrom. '
                       f'Check the starting geometry and both model evaluations.')
        elif (abs(lammps_energy - energy) > ENERGY_TOLERANCE + ENERGY_RELATIVE_TOLERANCE * abs(energy)
              or gap > FORCE_TOLERANCE):
            message = (f'LAMMPS and the observation evaluator disagree on the starting structure: energy '
                       f'{lammps_energy} eV against {energy} eV, forces up to {gap} eV/Angstrom apart. Check that '
                       f'lammps.mliap_member and the sampler\'s ase_calculator or batched_calculator load the same '
                       f'models.')
    if comm is not None:
        message = comm.bcast(message, root=0)
    if message:
        raise ValueError(message)


def check_kokkos_build(config, gpu, atom_properties, gpu_api='cuda'):
    """Refuse KOKKOS builds that can't run as requested.

    The KOKKOS back end is fixed when LAMMPS is built: with a GPU back end, KOKKOS runs on the GPU even when ALF's
    device is the CPU. On a CPU back end in double precision, KOKKOS's copies of ``q`` and ``d_<name>`` vectors are
    the host arrays ALF writes; in single or mixed precision they are separate.

    Args:
        config (dict): The build's ``accelerator_config['KOKKOS']``, with ``api`` and ``precision`` lists.
        gpu (bool): Whether ALF runs on a GPU.
        atom_properties: The ``(target, output, reduce, columns)`` tuples of ``lammps.atom_properties``.
        gpu_api (str): The GPU back end of this torch: ``'cuda'`` (NVIDIA) or ``'hip'`` (AMD ROCm).
    """
    apis = set(config.get('api') or ())
    on_gpu = bool(apis & {'cuda', 'hip'})
    if gpu and gpu_api not in apis:
        raise RuntimeError(f"driver.engine 'lammps' on this GPU needs a LAMMPS built with KOKKOS's "
                           f"{gpu_api.upper()} back end, as torch uses; this one's KOKKOS back ends are "
                           f"{sorted(apis)}.")
    if not gpu and on_gpu:
        raise RuntimeError(f"lammps.kokkos on the CPU needs a LAMMPS built with KOKKOS's OpenMP or Serial back end; "
                           f"this one's KOKKOS back ends are {sorted(apis)}.")
    precision = config.get('precision') or ['double']  # Builds before KOKKOS precision options are double.
    if 'double' not in precision and any(columns is None for _, _, _, columns in atom_properties):
        raise RuntimeError(f'lammps.atom_properties for q or d_<name> under KOKKOS need a double-precision KOKKOS '
                           f'build; this one is {precision[0]}. Use d2_<name> arrays or a double-precision build.')


def kokkos_threads(config, threads, requested):
    """KOKKOS's CPU threads: the trajectory's ``threads`` when the build has a threaded back end (OpenMP or
    pthreads), else 1. An explicit ``driver.threads`` above 1 (``requested``) on a build without one is refused,
    while inherited threads still go to the model."""
    if set(config.get('api') or ()) & {'openmp', 'pthreads'}:
        return threads
    if requested is not None and requested > 1:
        raise RuntimeError(f"driver.threads {requested} under KOKKOS needs a LAMMPS built with KOKKOS's OpenMP back "
                           f"end; this one's KOKKOS back ends are {sorted(config.get('api') or ())}. Use an OpenMP "
                           f"build, or driver.threads: 1.")
    return 1


class Frame:
    """How a structure sits in LAMMPS: the box commands, and the rotation between ASE's frame and LAMMPS's.

    A periodic cell becomes LAMMPS's restricted triclinic box (ASE's ``Prism``): ``a`` along x, ``b`` in the xy plane,
    with the cell reduced to the shortest equivalent basis, which spans the same lattice. ``to_lammps`` rotates
    vectors into LAMMPS's frame and ``to_ase`` back; a finite molecule's frame is ASE's own.
    """

    def __init__(self, atoms, padding):
        positions = atoms.get_positions()
        self.rotation = np.eye(3)
        if atoms.pbc.all():
            from ase.calculators.lammps import Prism

            prism = Prism(atoms.cell.array, pbc=True, reduce_cell=True)
            self.rotation = prism.rot_mat
            self.cell = np.array(prism.cell)  # Rows are LAMMPS's box vectors.
            # Round-off tilts of an orthogonal cell are zero, so that LAMMPS gets an orthogonal box.
            self.cell[np.abs(self.cell) < 1e-10 * np.abs(self.cell).max()] = 0.0
            rotated = positions @ self.rotation
            self.images = np.floor(np.linalg.solve(self.cell.T, rotated.T).T).astype(int)
            self.positions = rotated - self.images @ self.cell
            boundary = 'p p p'
            region = self.region_command(self.cell)
        else:
            # Shrink-wrapped with the initial box as the minimum, so atoms can't leave it and the box never gets
            # smaller than the neighbor cutoff.
            self.cell = self.images = None
            self.positions = positions
            lo, hi = positions.min(axis=0) - padding, positions.max(axis=0) + padding
            bounds = ' '.join(str(value) for value in np.stack((lo, hi), axis=1).ravel())
            boundary = 'm m m'
            region = f'region alf_box block {bounds} units box'
        self.commands = [f'boundary {boundary}', region]

    @staticmethod
    def region_command(cell):
        (xx, _, _), (xy, yy, _), (xz, yz, zz) = cell
        if xy == 0 and xz == 0 and yz == 0:
            return f'region alf_box block 0 {xx} 0 {yy} 0 {zz} units box'
        return f'region alf_box prism 0 {xx} 0 {yy} 0 {zz} {xy} {xz} {yz} units box'

    def to_lammps(self, vectors):
        return vectors @ self.rotation

    def to_ase(self, vectors):
        return vectors @ self.rotation.T


class Worker:
    def __init__(self, comm=None):
        self.comm = comm  # MPI.COMM_WORLD under MPI, else None.
        self.root = comm is None or comm.rank == 0
        self.lmp = None
        self.atom_property_error = None
        self.box = None
        self.evaluator = None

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
            if not torch.cuda.is_available():
                raise RuntimeError("driver.engine 'lammps' on a GPU needs a visible CUDA (NVIDIA) or ROCm (AMD) "
                                   "device.")
            # Under MPI, each rank on a node takes the next visible GPU, as KOKKOS assigns them.
            torch.cuda.set_device(self._local_rank() % torch.cuda.device_count())
        # The worker's threads (torch's default, which follows OMP_NUM_THREADS), unless driver.threads sets them.
        if settings.get('threads') is not None:
            torch.set_num_threads(settings['threads'])
        threads = torch.get_num_threads()
        device = f'cuda:{torch.cuda.current_device()}' if gpu else 'cpu'
        requested = settings['atom_properties']
        outputs = list(dict.fromkeys(output for _, output, _, _ in requested if output != 'atom_energies'))
        bias = settings.get('bias') or {}
        unified = load_members(members, device, settings['mliap_member'], outputs, bias.get('udd_bias_weight'),
                               bias.get('udd_bias_eps', 1e-12), self.comm)
        # Every rank runs the members inside LAMMPS; rank 0 alone observes.
        self.evaluator = self._on_root(lambda: load_observer(settings['observer'], members[0].parent, device))
        missing = sorted(set(atoms.get_chemical_symbols()) - set(unified.element_types))
        if missing:
            raise ValueError(f'The ML-IAP members have no species {missing}; they have {unified.element_types}.')
        # LAMMPS has ghost atoms in periodic cells, and wherever MPI ranks split the box. On KOKKOS, LAMMPS
        # exchanges the members' interaction features of ghosts. Without it, LAMMPS builds neighbors for ghost
        # atoms deep enough for every interaction layer, if the members say how deep.
        ranks = 1 if self.comm is None else self.comm.Get_size()
        has_ghosts = periodic or ranks > 1
        if has_ghosts and kokkos and unified.needs_ghost_neighbors:
            raise ValueError(f'{CHARGES_NEED_NEIGHBORS} This trajectory has them because '
                             f'{"its cell is periodic" if periodic else f"{ranks} MPI ranks split it"}. '
                             f'{CHARGE_MODEL_REMEDY}')
        ghost_neighbors = has_ghosts and not kokkos
        if ghost_neighbors and unified.ghost_neighbor_cutoff is None:
            raise ValueError('These ML-IAP members need KOKKOS (lammps.kokkos: true) in periodic cells or on several '
                             'MPI ranks: they don\'t report a ghost_neighbor_cutoff.')

        self.atoms = atoms
        # LAMMPS's log, including errors from lammps.commands, goes to the trajectory's own directory.
        self.log = settings.get('log')
        args = ['-log', self.log or 'none', '-screen', 'none', '-nocite']
        if kokkos:
            # KOKKOS starts once per process, so read the build's back ends from a plain instance first.
            probe = lammps(cmdargs=['-log', 'none', '-screen', 'none', '-nocite'], comm=self.comm)
            config = probe.accelerator_config.get('KOKKOS', {})
            probe.close()
            check_kokkos_build(config, gpu, requested, gpu_api='hip' if torch.version.hip is not None else 'cuda')
            # ML-IAP requests its own full neighbor list and needs Newton on; KOKKOS rejects a global full list
            # with Newton on, so the global setting stays half.
            if gpu:
                cores = ['g', str(torch.cuda.device_count())]
            else:
                cores = ['t', str(kokkos_threads(config, threads, settings.get('threads')))]
            args += ['-k', 'on', *cores, '-pk', 'kokkos', 'neigh', 'half', 'newton', 'on',
                     *(['gpu/aware', 'off'] if gpu else [])]
        self.lmp = lmp = lammps(cmdargs=args, comm=self.comm)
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
        self.frame = frame = Frame(atoms, padding=2 * unified.rcutfac + NEIGHBOR_SKIN)
        box = frame.commands
        atom_style = 'charge' if any(target == 'q' for target, _, _, _ in requested) else 'atomic'
        lmp.commands_list(['units metal', f'atom_style {atom_style}{suffix}', 'atom_modify map array', box[0],
                           'newton on', box[1], f'create_box {len(distinct)} alf_box'])
        type_ids = {key: index for index, key in enumerate(distinct, 1)}
        velocities = atoms.get_momenta() / atoms.get_masses()[:, None]
        created = lmp.create_atoms(
            len(atoms), list(range(1, len(atoms) + 1)), [type_ids[key] for key in types], frame.positions.ravel(),
            metal_velocities(frame.to_lammps(velocities)).ravel(),
            image=None if frame.images is None else [lmp.encode_image_flags(*row) for row in frame.images.tolist()])
        if created != len(atoms):
            raise RuntimeError(f'LAMMPS created {created} of {len(atoms)} atoms.')
        for index, (_, mass) in enumerate(distinct, 1):
            lmp.command(f'mass {index} {mass}')
        # FixAtoms holds its atoms in place, as in the other engines. Otherwise the center of mass stays at rest, as
        # FixCom holds it in the other engines.
        fixed = [int(index) + 1 for index in settings.get('fixed', ())]
        if fixed:
            lmp.commands_list([f'group alf_fixed id {" ".join(map(str, fixed))}',
                               'group alf_mobile subtract all alf_fixed', 'velocity alf_fixed set 0.0 0.0 0.0'])
        else:
            lmp.commands_list(['group alf_fixed empty', 'group alf_mobile union all', 'velocity all zero linear'])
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
            f'run_style verlet{suffix}', f'timestep {timestep}', f'fix alf_integrate alf_mobile nve{suffix}',
        ])
        # The model's own forces, before the thermostat and commands add theirs.
        self._run('run 0')
        prediction = self._on_root(lambda: self.evaluator.predict([atoms]))
        check_consistency(lmp.get_thermo('pe'), self._gather('f'), prediction, self.comm, bias)
        self.set_temperature(settings['temperature'])
        if settings['friction'] > 0:
            lmp.command(f'fix alf_thermostat alf_mobile langevin{suffix} v_alf_temperature 0.0 '
                        f'{langevin_damping_ps(settings["friction"])} {settings["seed"]} zero no')
            if not fixed:
                # The random forces don't sum to zero, so remove the center of mass's velocity at each step, as
                # FixCom does. zero yes would take an equal share of their sum from every atom instead, whatever its
                # mass. Light atoms would then share heavy atoms' noise, which heats structures of mixed masses.
                lmp.command(f'fix alf_momentum all momentum{suffix} 1 linear 1 1 1')
        if bias.get('well_params') is not None:
            self._add_well(bias['well_params'], atoms.get_masses())
        lmp.commands_list(settings['commands'])
        self._run('run 0')
        self.box = self._box()

    def _add_well(self, params, masses):
        """The ``well_params`` well of ``MLMD_calculator_options``, applied by ``fix external`` with the formula every
        engine uses, at unwrapped positions in ASE's frame."""
        from alframework.samplers.engines.biases import well_atom_energies_forces

        lmp, frame = self.lmp, self.frame
        image = {name: lmp.extract_setting(name) for name in ('IMGMASK', 'IMGBITS', 'IMG2BITS', 'IMGMAX')}

        def apply(caller, step, nlocal, tag, x, f):
            positions = np.array(x[:nlocal], dtype=float)
            if frame.cell is not None and nlocal:
                flags = np.asarray(lmp.numpy.extract_atom('image')[:nlocal]).astype(np.int64)
                images = np.stack([(flags & image['IMGMASK']) - image['IMGMAX'],
                                   ((flags >> image['IMGBITS']) & image['IMGMASK']) - image['IMGMAX'],
                                   (flags >> image['IMG2BITS']) - image['IMGMAX']], axis=1)
                positions = positions + images @ frame.cell
            energies, forces = well_atom_energies_forces(frame.to_ase(positions),
                                                         masses[np.asarray(tag[:nlocal]) - 1], params)
            f[:nlocal] = frame.to_lammps(forces)
            energy = float(energies.sum())
            # fix external takes the total over all ranks.
            total = energy if self.comm is None else self.comm.allreduce(energy)
            lmp.fix_external_set_energy_global('alf_well', total)

        lmp.commands_list(['fix alf_well all external pf/callback 1 1', 'fix_modify alf_well energy yes'])
        lmp.set_fix_external_callback('alf_well', apply)

    def _on_root(self, function):
        """``function()`` on rank 0 (None on the others). Under MPI, a failure there raises on every rank, so that no
        rank waits in a collective LAMMPS call for one that raised."""
        if self.comm is None:
            return function()
        result = error = None
        if self.root:
            try:
                result = function()
            except Exception:
                error = traceback.format_exc()
        error = self.comm.bcast(error, root=0)
        if error:
            raise RuntimeError(f'Rank 0 failed:\n{error}')
        return result

    def _local_rank(self):
        """This rank's index among the ranks on its node (0 without MPI)."""
        if self.comm is None:
            return 0
        from mpi4py import MPI

        return self.comm.Split_type(MPI.COMM_TYPE_SHARED).rank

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
            # Frames carry ALF's cell, and positions are unwrapped with it.
            raise RuntimeError('A LAMMPS command changed the periodic box; under driver.engine \'lammps\' only ALF\'s '
                               'density schedule (end_dens) changes the cell.')
        return self._gather('x', unwrap=True), self._gather('v')

    def scale_cell(self, scalar):
        """Scale the periodic cell and the atoms in it by ``scalar``, as the density schedule (``end_dens``) does in
        every engine."""
        cell = self.frame.cell * scalar
        (xx, _, _), (xy, yy, _), (xz, yz, zz) = cell
        tilts = f' xy final {xy} xz final {xz} yz final {yz}' if self.lmp.extract_setting('triclinic') else ''
        self.lmp.command(f'change_box all x final 0 {xx} y final 0 {yy} z final 0 {zz}{tilts} remap units box')
        self.frame.cell = cell
        self.atoms.set_cell(self.atoms.cell.array * scalar, scale_atoms=True)
        # advance continues with pre no, which keeps the old cell's ghost atoms, neighbor list and forces. run 0
        # sets them up again for the new cell.
        self._run('run 0')
        self.box = self._box()

    def _box(self):
        """The periodic box, or None for a finite molecule, whose shrink-wrapped box follows the atoms."""
        if not self.atoms.pbc.all():
            return None
        low, high, xy, yz, xz, _, _ = self.lmp.extract_box()
        return tuple(low), tuple(high), xy, yz, xz

    def _gather(self, name, unwrap=False):
        """A per-atom vector of every atom, in ASE's frame and atom order; positions unwrapped with ``unwrap``."""
        lmp = self.lmp
        if lmp.get_natoms() != len(self.atoms):
            raise RuntimeError('LAMMPS lost atoms during dynamics.')
        values = np.asarray(lmp.gather_atoms(name, 1, 3)).reshape(-1, 3)
        if unwrap and self.frame.cell is not None:
            images = np.asarray(lmp.gather_atoms('image', 0, 3)).reshape(-1, 3)
            values = values + images @ self.frame.cell
        if not np.isfinite(values).all():
            raise RuntimeError(f'LAMMPS returned nonfinite values for {name}.')
        return self.frame.to_ase(values)

    def predict(self, positions, score_uncertainty=True, force_atom_indices=None):
        if not self.root:
            return None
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


def _serve(worker, channel, comm):
    """Answer the parent's commands until it disconnects or a command fails on some rank."""
    root = comm is None or comm.rank == 0
    while True:
        message = None
        if root:
            try:
                message = channel.recv()
            except EOFError:
                pass
        if comm is not None:
            message = comm.bcast(message, root=0)
        if message is None:
            return
        command, args = message
        try:
            reply = (True, getattr(worker, command)(*args))
        except Exception:
            log = getattr(worker, 'log', None)
            reply = (False, traceback.format_exc() + (f'LAMMPS log: {log}\n' if log else ''))
        if comm is not None:
            # Only rank 0's result goes back; the others report whether they failed.
            replies = comm.gather(reply if root or not reply[0] else (True, None), root=0)
            if root:
                reply = next((entry for entry in replies if not entry[0]), reply)
            failed = comm.bcast(not reply[0] if root else None, root=0)
        else:
            failed = not reply[0]
        if root:
            channel.send(reply)
        if failed:
            return


def main(argv):
    connect_file, *mode = argv
    comm = None
    if mode == ['mpi']:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    worker = Worker(comm)
    channel = None
    try:
        if comm is None or comm.rank == 0:
            with open(connect_file) as handle:
                details = json.load(handle)
            channel = Client(tuple(details['address']), authkey=bytes.fromhex(details['key']))
        _serve(worker, channel, comm)
    finally:
        if channel is not None:
            channel.close()
        if worker.lmp is not None:
            worker.lmp.close()
            worker.lmp.lib.lammps_kokkos_finalize()
            # LAMMPS initializes MPI through mpi4py when both are available, and mpi4py then finalizes it at exit.
            if 'mpi4py.MPI' not in sys.modules:
                worker.lmp.lib.lammps_mpi_finalize()


if __name__ == '__main__':
    main(sys.argv[1:])
