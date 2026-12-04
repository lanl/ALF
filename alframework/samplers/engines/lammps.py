"""LAMMPS dynamics for the multi-trajectory sampler (``driver.engine: lammps``).

LAMMPS integrates one trajectory per task with its ML-IAP Unified pair style, LAMMPS's interface for Python models.
Each ``model-*`` member becomes an ``MLIAPUnified`` object through ``lammps.mliap_member``, an import path of
``(member_directory, device, outputs) -> MLIAPUnified``: HIPPYNN's ``MLIAPInterface`` by default
(:func:`alframework.ml_interfaces.hippynn.mliap.hippynn_mliap_member`), or MACE's ``LAMMPS_MLIAP_MACE``
(:func:`alframework.ml_interfaces.fine_tuning.mace.mace_mliap_member`).
:class:`alframework.ml_interfaces.mliap.MLIAPEnsemble` gives LAMMPS the members' mean. At each observation, ALF
evaluates the members with the sampler's own ``ase_calculator`` or ``batched_calculator``, as the other engines do,
and at the start it checks that LAMMPS's energy and forces match that evaluator's mean.

LAMMPS runs in a child process for the whole trajectory (``python -m alframework.samplers.engines._lammps_worker``,
driven over a pipe), started on first use in the trajectory's directory. The LAMMPS library, and KOKKOS and MPI under
it, can be initialized only once per process, and a crash inside LAMMPS then fails one trajectory instead of the
sampler worker.

The sampler's ``lammps`` block opens LAMMPS's own sampling methods to ALF:

- ``commands``: LAMMPS commands run after ALF's setup and before the dynamics, such as metadynamics with
  ``fix colvars`` or ``fix plumed``, or an applied field with ``fix efield``. They can use the groups ``alf_<element>``
  and the variables ``alf_temperature`` (the scheduled temperature), ``alf_seed``, ``alf_dt_ps``, ``alf_run_dir`` (the
  directory the sampler worker runs in) and ``alf_trajectory_dir`` (the trajectory's directory, where LAMMPS runs).
- ``atom_properties``: per-atom outputs of the model written into LAMMPS at every force evaluation, mapping ``q``,
  ``d_<name>`` (one value per atom) or ``d2_<name>`` (``columns`` values per atom), custom per-atom properties of
  ``fix property/atom``, to a model output, as ``"charges"`` or ``{"output": "charges", "reduce": "std"}``.
  ``"reduce"`` is ``"mean"`` (default) or ``"std"`` over the members; ``atom_energies`` with ``"std"`` is the
  members' per-atom energy spread.

Scope: ground-state models, finite molecules or fully periodic orthorhombic cells, a fixed cell, no constraints, no
``MLMD_calculator_options`` bias, and
``driver.strategy: single``. LAMMPS removes the center-of-mass velocity at the start, and the center of mass then
stays at rest, as ``FixCom`` keeps it in the other engines. With ``friction_per_fs: 0`` LAMMPS integrates NVE
(velocity Verlet); otherwise it adds ``fix langevin`` at the scheduled temperature, with ``zero yes`` so that the
random forces have no net force. The device is the CPU, or one NVIDIA GPU through KOKKOS CUDA. ``lammps.kokkos``
(default: on for a GPU) also turns on KOKKOS on the CPU, which members whose features of ghost atoms LAMMPS must
exchange (such as MACE models with several interaction layers) need; it needs a LAMMPS whose KOKKOS back end is
OpenMP or Serial. On a GPU, ``atom_properties`` take only ``d2_<name>`` arrays, for host-side consumers such as
atom-style variables and dumps.

ALF works in ASE units (Angstrom, eV, amu, ASE time; ``dt`` in fs); LAMMPS runs in ``units metal`` (ps, Angstrom/ps).
"""

import os
import subprocess
import sys
from dataclasses import dataclass, field
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
from ase import units
from ase.constraints import FixCom
from ase.io.trajectory import Trajectory

from alframework.tools.geometry import minimum_distance

PICOSECOND = 1000 * units.fs  # One picosecond in ASE time units.
WORKER_POLL_S = 1.0
LAMMPS_SETTINGS = ('commands', 'atom_properties', 'mliap_member', 'kokkos')
DEFAULT_MLIAP_MEMBER = 'alframework.ml_interfaces.hippynn.mliap.hippynn_mliap_member'
# What evaluates the members at observations when the sampler names neither, matching the default member.
DEFAULT_OBSERVER = {'ase_calculator': 'alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble'}
OBSERVER_SETTINGS = ('ase_calculator', 'batched_calculator', 'batched_calculator_options')
# The default observer loads HIPPYNN members, so other members need the loader that evaluates them.
MISSING_OBSERVER = ('a lammps.mliap_member other than the HIPPYNN default needs ase_calculator or batched_calculator '
                    'for the same models, which ALF evaluates them with at each check')
# ALF sets up the box, atoms and potential, and runs the dynamics in chunks between its checks.
ALF_OWNED_COMMANDS = frozenset({
    'run', 'rerun', 'minimize', 'clear', 'units', 'atom_style', 'boundary', 'read_data', 'read_restart',
    'create_box', 'create_atoms', 'delete_atoms', 'change_box', 'pair_style', 'pair_coeff',
})
# Fix styles that change the box: ALF keeps the cell it starts with on every frame.
BOX_FIXES = frozenset({'deform', 'deform/pressure', 'box/relax', 'press/berendsen', 'press/langevin'})
BOX_FIX_PREFIXES = ('npt', 'nph', 'rigid/np', 'tgnpt')
# Fix styles that integrate the atoms, which ALF's fix alf_integrate (nve) already does.
INTEGRATING_FIX_PREFIXES = ('nve', 'nvt', 'npt', 'nph', 'rigid', 'nvk', 'tgnvt', 'tgnpt')
ACCELERATOR_SUFFIXES = ('/kk/host', '/kk/device', '/kk', '/omp', '/gpu', '/intel', '/opt')


def _fix_style(words):
    """The style of a ``fix ID group style ...`` command, without an accelerator suffix, or None."""
    if len(words) < 4 or words[0].lower() != 'fix':
        return None
    style = words[3].lower()
    for suffix in ACCELERATOR_SUFFIXES:
        if style.endswith(suffix):
            return style[:-len(suffix)]
    return style


def metal_timestep(dt_fs):
    """An ALF timestep (fs) in LAMMPS ``units metal`` (ps)."""
    return dt_fs / 1000


def metal_velocities(velocities):
    """ASE velocities (Angstrom per ASE time unit) in LAMMPS ``units metal`` (Angstrom/ps)."""
    return np.asarray(velocities) * PICOSECOND


def ase_velocities(velocities):
    """LAMMPS ``units metal`` velocities (Angstrom/ps) in ASE units."""
    return np.asarray(velocities) / PICOSECOND


def langevin_damping_ps(friction):
    """The ``fix langevin`` damping time (ps) for an ALF friction (inverse ASE time units)."""
    return 1 / (friction * PICOSECOND)


def lammps_settings(sampler_config):
    """The sampler's validated ``lammps`` block.

    Returns:
        dict: ``commands``, a list of LAMMPS commands; ``atom_properties``, a list of
        ``(target, output, reduce, columns)``;
        ``mliap_member``, an import path; and ``kokkos``, True, False or None (on for a GPU).
    """
    block = sampler_config.get('lammps') or {}
    if not isinstance(block, dict):
        raise ValueError('lammps must be a dictionary.')
    unknown = sorted(set(block) - set(LAMMPS_SETTINGS))
    if unknown:
        raise ValueError(f'Unknown lammps settings: {unknown}.')
    commands = block.get('commands') or []
    if isinstance(commands, str) or not all(isinstance(command, str) for command in commands):
        raise ValueError('lammps.commands must be a list of LAMMPS commands.')
    for command in commands:
        words = command.split()
        if words and words[0].lower() in ALF_OWNED_COMMANDS:
            raise ValueError(f'lammps.commands can\'t use {words[0]!r}: ALF sets up the box, atoms and potential, '
                             f'and runs the dynamics.')
        style = _fix_style(words)
        if style is None:
            continue
        if style in BOX_FIXES or style.startswith(BOX_FIX_PREFIXES):
            raise ValueError(f'lammps.commands can\'t use fix {words[3]}: it changes the box, and the LAMMPS engine '
                             f'keeps a fixed cell.')
        if style.startswith(INTEGRATING_FIX_PREFIXES):
            raise ValueError(f'lammps.commands can\'t use fix {words[3]}: ALF already integrates the atoms (fix '
                             f'alf_integrate nve). For another thermostat, set friction_per_fs: 0 and add one that '
                             f'doesn\'t integrate, such as fix temp/csvr, temp/berendsen or langevin.')
    properties = []
    custom_names = set()
    specs = block.get('atom_properties') or {}
    if not isinstance(specs, dict):
        raise ValueError('lammps.atom_properties must map LAMMPS per-atom fields to model outputs.')
    for target, spec in specs.items():
        if not isinstance(target, str):
            raise ValueError(f'lammps.atom_properties target {target!r} must be a string.')
        array = target.startswith('d2_')
        name = target[3:] if array else target[2:] if target.startswith('d_') else ''
        if target != 'q':
            if not (name and name.isascii() and name.replace('_', '').isalnum()):
                raise ValueError(f"lammps.atom_properties targets are 'q', 'd_<name>' or 'd2_<name>'; "
                                 f"received {target!r}.")
            if name in custom_names:
                raise ValueError(f'lammps.atom_properties target {target!r} repeats the custom name {name!r}.')
            custom_names.add(name)
        if isinstance(spec, str):
            spec = {'output': spec}
        if not isinstance(spec, dict) or set(spec) - {'output', 'reduce', 'columns'} or not isinstance(
                spec.get('output'), str) or not spec['output']:
            raise ValueError(f'lammps.atom_properties[{target!r}] must name a model output.')
        output = spec['output']
        columns = spec.get('columns')
        if array and (type(columns) is not int or columns < 1):
            raise ValueError(f'lammps.atom_properties[{target!r}] for {output!r} requires positive integer columns.')
        if not array and 'columns' in spec:
            raise ValueError(f'lammps.atom_properties[{target!r}] for {output!r} takes a scalar per atom.')
        reduce = spec.get('reduce', 'mean')
        if reduce not in ('mean', 'std'):
            raise ValueError(f'lammps.atom_properties[{target!r}].reduce must be "mean" or "std".')
        if output == 'atom_energies' and reduce == 'mean':
            raise ValueError("Use compute pe/atom for mean atom energies or reduce std for the members' spread.")
        properties.append((target, output, reduce, columns))
    member = block.get('mliap_member', DEFAULT_MLIAP_MEMBER)
    if not isinstance(member, str) or '.' not in member:
        raise ValueError('lammps.mliap_member must be the import path of a function that builds one member\'s '
                         'MLIAPUnified object.')
    kokkos = block.get('kokkos')
    if kokkos is not None and not isinstance(kokkos, bool):
        raise ValueError('lammps.kokkos must be true or false.')
    return {'commands': list(commands), 'atom_properties': properties, 'mliap_member': member, 'kokkos': kokkos}


@dataclass(frozen=True)
class LammpsEnsemble:
    """The ``model-*`` members of one model generation, which the LAMMPS child process loads, and the sampler's
    ``lammps`` settings and observation loader."""
    members: tuple[Path, ...]
    commands: tuple[str, ...] = ()
    atom_properties: tuple[tuple[str, str, str, int | None], ...] = ()
    mliap_member: str = DEFAULT_MLIAP_MEMBER
    kokkos: bool | None = None
    observer: dict = field(default_factory=lambda: dict(DEFAULT_OBSERVER))

    @property
    def n_models(self):
        return len(self.members)

    @property
    def directory(self):
        return self.members[0].parent

    @classmethod
    def from_directory(cls, directory, sampler_config=None):
        sampler_config = sampler_config or {}
        members = tuple(sorted(path for path in Path(directory).resolve().glob('model-*') if path.is_dir()))
        if not members:
            raise ValueError(f'No model-* members in {directory}.')
        settings = lammps_settings(sampler_config)
        observer = _observer_settings(sampler_config)
        if settings['mliap_member'] != DEFAULT_MLIAP_MEMBER and not observer:
            raise ValueError(f"driver.engine 'lammps': {MISSING_OBSERVER}.")
        return cls(members, tuple(settings['commands']), tuple(settings['atom_properties']), settings['mliap_member'],
                   settings['kokkos'], observer if observer else dict(DEFAULT_OBSERVER))


def _observer_settings(sampler_config):
    return {key: sampler_config[key] for key in OBSERVER_SETTINGS if sampler_config.get(key) is not None}


def _child_environment(device):
    """The child's environment, with the assigned CUDA device as its only visible device (or none for the CPU)."""
    env = os.environ.copy()
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        return env
    prefix, separator, ordinal = device.partition(':')
    if prefix != 'cuda' or not separator or not ordinal.isascii() or not ordinal.isdecimal():
        raise ValueError(f'driver.engine lammps needs "cpu" or a resolved CUDA device such as "cuda:0", received '
                         f'{device!r}.')
    visible = env.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        env['CUDA_VISIBLE_DEVICES'] = ordinal
    else:
        entries = visible.split(',')
        if int(ordinal) >= len(entries) or not entries[int(ordinal)].strip():
            raise ValueError(f'{device} is outside the worker CUDA_VISIBLE_DEVICES mask {visible!r}.')
        env['CUDA_VISIBLE_DEVICES'] = entries[int(ordinal)].strip()
    return env


def _bias_options(options):
    """The ``MLMD_calculator_options`` that are set, which LAMMPS dynamics don't apply."""
    return sorted(name for name, value in (options or {}).items() if value is not None)


class LammpsEngine:
    """One trajectory in a LAMMPS library instance that lives in a child process."""

    accepts_batched_calculator = True  # Observations can use the sampler's batched_calculator.
    worker_module = 'alframework.samplers.engines._lammps_worker'

    @staticmethod
    def validate_settings(sampler_config, strategy):
        """Refuse sampler settings that LAMMPS dynamics don't support."""
        from alframework.tools.sampler_coordinator import state_settings

        settings = lammps_settings(sampler_config)
        unsupported = []
        if settings['mliap_member'] != DEFAULT_MLIAP_MEMBER and not _observer_settings(sampler_config):
            unsupported.append(MISSING_OBSERVER)
        if strategy != 'single':
            unsupported.append("driver.strategy must be 'single'")
        if state_settings(sampler_config) is not None:
            unsupported.append('model_mode must be ground_state')
        if sampler_config.get('end_dens') is not None:
            unsupported.append('end_dens must be null (a fixed cell)')
        if _bias_options(sampler_config.get('MLMD_calculator_options')):
            unsupported.append(f"MLMD_calculator_options can't set "
                               f"{', '.join(_bias_options(sampler_config['MLMD_calculator_options']))}")
        if unsupported:
            raise ValueError(f"driver.engine 'lammps': {'; '.join(unsupported)}.")

    @staticmethod
    def load_models(model_directory, device, sampler_config=None):
        """The members, ``lammps`` settings and observation loader for the child process; this process loads no
        model."""
        return LammpsEnsemble.from_directory(model_directory, sampler_config)

    def __init__(self, atoms_list, models, dt, temperatures_K, rngs, calculator_options=None,
                 device='cpu', friction=0.02):
        if len(atoms_list) != 1:
            raise ValueError("driver.engine 'lammps' runs one trajectory per task (driver.strategy 'single').")
        if not isinstance(models, LammpsEnsemble):
            raise ValueError("driver.engine 'lammps' takes the LammpsEnsemble of LammpsEngine.load_models.")
        if _bias_options(calculator_options):
            raise ValueError(f"driver.engine 'lammps' doesn't apply MLMD_calculator_options "
                             f"{_bias_options(calculator_options)}.")
        atoms = atoms_list[0].copy()
        if atoms.constraints or not len(atoms):
            raise ValueError("driver.engine 'lammps' needs a nonempty structure without constraints.")
        cell = atoms.cell.array
        if atoms.pbc.any() and (not atoms.pbc.all() or not np.array_equal(cell, np.diag(cell.diagonal()))
                                or np.any(cell.diagonal() <= 0)):
            raise ValueError("driver.engine 'lammps' needs a finite molecule or a fully periodic orthorhombic cell.")
        if not all(np.isfinite(values).all() for values in (cell, atoms.positions, atoms.get_momenta())):
            raise ValueError("driver.engine 'lammps' needs a finite cell, positions and momenta.")
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(friction) or friction < 0:
            raise ValueError("driver.engine 'lammps' needs a positive timestep and a nonnegative friction.")
        gpu = str(device) != 'cpu'
        kokkos = gpu if models.kokkos is None else models.kokkos
        if gpu and not kokkos:
            raise ValueError("driver.engine 'lammps' on a GPU needs KOKKOS; leave lammps.kokkos unset or true.")
        if gpu and any(columns is None for _, _, _, columns in models.atom_properties):
            raise ValueError("On a GPU, lammps.atom_properties take only d2_<name> arrays: KOKKOS keeps q and "
                             "d_<name> vectors on the GPU, where ALF's values don't reach them.")

        self._env = _child_environment(str(device))
        self._initial = atoms_list[0].copy()
        self._models = models
        self._settings = dict(dt=float(dt), temperature=float(temperatures_K[0]), friction=float(friction), gpu=gpu,
                              kokkos=kokkos, seed=int(rngs[0].randint(1, 900_000_000)), run_dir=os.getcwd(),
                              commands=list(models.commands), atom_properties=list(models.atom_properties),
                              mliap_member=models.mliap_member, observer=dict(models.observer))
        # LAMMPS holds the center of mass at rest; FixCom here makes the recorded temperatures count 3N - 3.
        atoms.set_constraint(FixCom())
        self._atoms = atoms
        self.steps = [0]
        self._writer = None
        self._force_atom_indices = None
        self._interval = None
        self._directory = None
        self._process = None
        self._channel = None
        self._closed = False

    def attach_directory(self, index, path):
        """Run LAMMPS in ``path``, so that its log and the files its commands write stay with the trajectory."""
        if self._process is not None:
            raise RuntimeError('attach_directory must come before the dynamics start.')
        self._directory = str(path)

    def _start(self):
        directory = self._directory or os.getcwd()
        os.makedirs(directory, exist_ok=True)
        self._channel, child = Pipe()
        try:
            self._process = subprocess.Popen([sys.executable, '-m', self.worker_module, str(child.fileno())],
                                             env=self._env, cwd=directory, pass_fds=(child.fileno(),))
            child.close()
            log = os.path.join(os.path.abspath(directory), 'log.lammps') if self._directory else None
            self._call('initialize', self._initial, self._models.members,
                       dict(self._settings, trajectory_dir=os.path.abspath(directory), log=log))
        except BaseException:
            self.close()
            raise
        finally:
            child.close()

    def _call(self, command, *args):
        """Run ``command`` in the child, starting it first if needed, and wait for as long as it is alive."""
        if self._closed:
            raise RuntimeError(f'The LAMMPS worker was closed before {command}.')
        if self._process is None:
            self._start()
        try:
            self._channel.send((command, args))
            while not self._channel.poll(WORKER_POLL_S):
                if self._process.poll() is not None:
                    raise EOFError
            ok, value = self._channel.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError(f'The LAMMPS worker exited during {command}.') from exc
        if not ok:
            raise RuntimeError(f'LAMMPS {command} failed:\n{value}')
        return value

    def step(self, indices, n):
        if not indices:
            return {}
        try:
            target = self.steps[0] + n
            while self.steps[0] < target:
                chunk = target - self.steps[0]
                if self._interval:
                    chunk = min(chunk, self._interval - self.steps[0] % self._interval)
                positions, velocities = self._call('advance', chunk)
                self._atoms.set_positions(positions, apply_constraint=False)
                self._atoms.set_momenta(ase_velocities(velocities) * self._atoms.get_masses()[:, None],
                                        apply_constraint=False)
                self.steps[0] += chunk
                if self._writer is not None and self.steps[0] % self._interval == 0:
                    self._writer.write(self.snapshot(0))
        except Exception as exc:
            return {0: exc}
        return {}

    def observe(self, index):
        return self._observe(score_uncertainty=True)

    def observe_physical(self, index):
        """The members' predictions without the evaluator's uncertainty scores, for screening before dynamics."""
        return self._observe(score_uncertainty=False)

    def _observe(self, *, score_uncertainty):
        prediction = self._call('predict', self._atoms.positions, score_uncertainty, self._force_atom_indices)
        return dict(prediction=prediction, min_distance=minimum_distance(self._atoms))

    def set_force_atom_indices(self, selections):
        """The trajectory's ``acquisition.force_atoms``, for evaluators that score selected atoms' forces."""
        self._force_atom_indices = None if selections is None else [int(i) for i in selections[0]]

    def atoms(self, index):
        return self._atoms

    def snapshot(self, index):
        """A copy of the current frame without the FixCom used for bookkeeping."""
        snapshot = self._atoms.copy()
        snapshot.set_constraint()
        return snapshot

    def attach_trajectory(self, index, path, interval):
        self._interval = int(interval)
        if self._interval <= 0:
            raise ValueError('trajectory_interval must be positive.')
        self._writer = Trajectory(path, mode='w')
        self._writer.write(self.snapshot(0))

    def set_temperature(self, index, temperature_K):
        if self._process is None:
            self._settings['temperature'] = float(temperature_K)
        else:
            self._call('set_temperature', temperature_K)

    def scale_cell(self, index, scalar):
        raise ValueError("driver.engine 'lammps' needs a fixed cell (end_dens: null).")

    def finish(self, index):
        """The only trajectory is done, so the child process ends too."""
        self.close()

    def close(self):
        """Close the trajectory file and end the child process. Safe to call more than once."""
        self._closed = True
        try:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
        finally:
            # EOF lets the child close LAMMPS normally. Bound the wait for a stuck MPI library or a child that
            # never initialized.
            if self._channel is not None:
                self._channel.close()
            if self._process is not None:
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
                self._process = None
