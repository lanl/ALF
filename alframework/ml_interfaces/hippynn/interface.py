"""HIPPYNN training and loading for ALF, for the ground state and for excited states.

- **Ground-state training.** :func:`train_HIPNN_model` trains one model from the run's HDF5 shards: it reads and
  filters the labels, splits them (:func:`alframework.tools.splits.split_counts`), builds the HIP-NN graph and its
  losses, and trains with HIPPYNN's controller. :func:`train_HIPPYNN_ensemble_task` trains the ensemble on one node,
  one member per GPU; :func:`train_HIPPYNN_ensemble_multinode_task` submits one app per member, so members can span
  nodes.
- **Excited-state training.** :func:`train_excited_state_HIPPYNN_ensemble_task` and its multinode form train
  shared-trunk models with one energy head per state, with losses on energies, forces and gaps
  (:func:`build_excited_state_training_graph`).
- **Loading for samplers.** :func:`HIPNN_ASE_load_ensemble` gives the single-structure samplers ASE calculators.
  :func:`load_hippynn_batched_ensemble` gives the packed engines a :class:`HippynnBatchedEnsemble`, which evaluates
  padded batches for every member on one device with shared Verlet pairs. :func:`load_hippynn_excited_state_ensemble`
  does the same for state heads.

PyTorch and HIPPYNN are imported inside functions, after a training worker has chosen its device, so importing this
module needs neither. The module's ``__getattr__`` exposes the training database class at a stable path for
checkpoint reloads. Legacy checkpoint support lives in :mod:`alframework.ml_interfaces.hippynn.compat`.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import re
import numpy as np
import glob
import os
from ase import units
import json
import math
import traceback
from pathlib import Path
from typing import Any, NamedTuple
from alframework.tools.atom_order import TOPOLOGY_ATOM_IDS, canonical_orders
from alframework.tools import ensemble_training
from alframework.ml_interfaces.hippynn import compat
from alframework.tools.excited_state_schema import derive_state_property_table, derive_gap_property_table
from alframework.tools.files import cached_sha256, write_json_atomic
from alframework.tools.data_shards import PAIR_INDEX_DATASET, STRUCTURE_STATE_DATASETS
from alframework.tools.molecules import MOLECULE_ID
from alframework.tools.tasks import alf_task, alf_join_task, configured_executor


def _species_numbers(values):
    """Atomic numbers of a species column, with a leading frame axis (one row when stored once per group)."""
    from alframework.tools.elements import atomic_numbers_of

    species = atomic_numbers_of(values)
    return species[None] if species.ndim == 1 else species


def __getattr__(name):
    # Keep HIPPYNN/Torch imports after the training worker's device setup while
    # exposing the database class at a stable module path for checkpoint reload.
    if name != 'ALFPyAniDirectoryDB':
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    import os
    from hippynn.databases.database import Database
    from hippynn.databases.restarter import Restartable
    from alframework.tools.h5_parallel import READ_WORKERS, read_shard
    from alframework.tools.label_arrays import assemble_label_arrays, atom_axes, detect_species_key
    from alframework.tools.label_hdf5 import discover_label_shards, frame_boundary, require_periodic_stress

    class ALFPyAniDirectoryDB(Database, Restartable):
        """ALF's label shards as a HIPPYNN database.

        ALF reads the shards (:func:`alframework.tools.h5_parallel.read_shard`) and assembles whole padded arrays
        (:func:`alframework.tools.label_arrays.assemble_label_arrays`), for either label grouping; HIPPYNN's generic
        ``Database`` holds them, splits them and makes the loaders. A checkpoint records how to rebuild it, under
        this name and with these arguments. With ``stress_key``, a frame that stores that stress must be periodic in
        all three directions. ``cell_key`` ``None`` says the model reads no cell, so no frame may be periodic.
        """
        _IGNORE_KEYS = ('path', 'Jnames')

        def __init__(self, directory, inputs, targets, *args, files=None, allow_unfound=False, species_key=None,
                     quiet=False, driver='core', coordinates_key='coordinates', atom_keys=(),
                     excited_state_properties=None, retained_indices=None, read_workers=None,
                     max_inflight_bytes=None, split_indices=None, record_frame_groups=False,
                     mixed_molecules=False, stress_key=None, cell_key='cell', **kwargs):
            self.directory = directory
            self.inputs, self.targets = inputs, targets
            self.species_key = species_key
            self.driver = driver
            self.coordinates_key = coordinates_key
            self.excited_state_properties = excited_state_properties
            self.mixed_molecules = mixed_molecules
            self.stress_key = stress_key
            self.cell_key = cell_key
            self.retained_indices = retained_indices
            # ML_config's h5_read_workers.
            self.read_workers = read_workers
            self.max_inflight_bytes = max_inflight_bytes
            self.alf_frame_manifest = []
            self.alf_frame_groups = [] if record_frame_groups else None
            self.atom_keys = tuple(dict.fromkeys(('coordinates', 'forces', 'charges', coordinates_key,
                                                 *(key for key in atom_keys if key is not None))))
            if not files:
                files = discover_label_shards(directory)
                if not files:
                    raise FileNotFoundError(f"No ALF HDF5 shards were found in {str(directory)!r}.")
            self.files = files
            arr_dict = self.load_arrays(allow_unfound=allow_unfound, quiet=quiet)
            Database.__init__(self, arr_dict, inputs, targets, *args, **kwargs, quiet=quiet,
                              allow_unfound=allow_unfound)
            # HIPPYNN persists this restarter in checkpoints; retain custom schema.
            self.restarter = self.make_restarter(directory, inputs, targets, *args, files=files, quiet=quiet,
                                                 species_key=self.species_key, **kwargs)
            self.restarter.kwargs.update(coordinates_key=coordinates_key, atom_keys=self.atom_keys,
                                        read_workers=read_workers, max_inflight_bytes=max_inflight_bytes,
                                        allow_unfound=allow_unfound)
            if stress_key is not None:
                self.restarter.kwargs.update(stress_key=stress_key, cell_key=cell_key)
            if excited_state_properties is not None:
                self.restarter.kwargs.update(excited_state_properties=excited_state_properties,
                                            retained_indices=retained_indices, mixed_molecules=mixed_molecules)
            if split_indices is not None:
                # An explicit (for example gap-stratified) split, replayed exactly on a checkpoint restart.
                self.apply_split_indices(split_indices)

        def apply_split_indices(self, split_indices):
            import torch
            for name in ('test', 'valid'):
                self.make_explicit_split(name, torch.as_tensor(np.asarray(split_indices[name], dtype=int)))
            self.split_the_rest('train')
            self.restarter.kwargs.pop('test_size', None)
            self.restarter.kwargs.pop('valid_size', None)
            self.restarter.kwargs.update(split_indices={name: [int(i) for i in split_indices[name]]
                                                        for name in ('test', 'valid')})

        def _extract_groups(self, file, species_key, permit_only):
            from collections import Counter
            wanted = set(self.inputs or ()) | set(self.targets or ())
            # Columns that describe a frame, not targets: only some groups may have them.
            dropped = {MOLECULE_ID, TOPOLOGY_ATOM_IDS, *STRUCTURE_STATE_DATASETS} - wanted
            keys = set(permit_only) | {species_key} if permit_only and species_key is not None else None
            if keys is not None and self.cell_key is None:
                keys |= {'pbc', 'cell'}
            elif keys is not None and self.stress_key is not None:
                keys |= {'pbc', self.cell_key}
            group_keys = {self.coordinates_key, species_key} - {None}
            n_atoms_max, batches, counter = 0, [], Counter()
            for group in read_shard(file, keys, self.read_workers, group_keys=group_keys,
                                    max_inflight_bytes=self.max_inflight_bytes):
                if species_key is None:
                    species_key = self.species_key = detect_species_key(group)
                if species_key not in group:
                    raise ValueError(f"Species key '{species_key}' not found' in file {file}!\n"
                                     f"\tFound keys: {set(group.keys())}")
                context = f"{file}:{group['path'].lstrip('/')}"
                if self.cell_key is None:
                    refuse_periodic_frames(group, len(group[self.coordinates_key]), context)
                if self.stress_key is not None:
                    if self.stress_key not in group:
                        raise ValueError(f'{context} has no stress dataset {self.stress_key!r}.')
                    require_periodic_stress(group, self.stress_key, context, cell_key=self.cell_key,
                                            coordinates_key=self.coordinates_key)
                batch = {}
                for key, value in group.items():
                    # nac_pairs describes the group's pair order once, not a value per frame.
                    if key in self._IGNORE_KEYS or key in dropped or key == PAIR_INDEX_DATASET or (
                            permit_only and key != species_key and key not in permit_only):
                        continue
                    value = value if np.isscalar(value) else np.asarray(value)
                    if key == species_key:
                        value = _species_numbers(value)
                        n_atoms_max = max(n_atoms_max, value.shape[1])
                    counter[key] += value.shape[0]
                    batch[key] = value
                if self.alf_frame_groups is not None:
                    self.alf_frame_groups.append((str(Path(file).resolve()), group['path'],
                                                  len(batch[self.coordinates_key])))
                batches.append(batch)
            return batches, n_atoms_max, (max(counter.values()) if counter else 0)

        def extract_full_file(self, file, species_key='species', permit_only=None):
            if self.excited_state_properties is None:
                return self._extract_groups(file, species_key, permit_only)
            # The excited-state path selects its datasets explicitly below.
            states = validate_excited_state_training_properties(self.excited_state_properties)
            gaps = derive_gap_property_table(self.excited_state_properties)
            # Select datasets before reading: pair indices/NACs and optics may
            # have unrelated axes and can be much larger than training targets.
            keys = {self.coordinates_key, species_key, TOPOLOGY_ATOM_IDS, '_id', 'pbc', 'cell'}
            if self.mixed_molecules:
                keys.add(MOLECULE_ID)
            keys.update(row[key] for row in states for key in ('energy_db_name', 'force_db_name'))
            keys.update(row['gap_db_name'] for row in gaps)
            selected = []
            workers = self.read_workers
            if workers is None and not os.environ.get(READ_WORKERS):
                workers = 1
            for batch in read_shard(file, keys, workers, group_keys={self.coordinates_key, species_key},
                                    sort_groups=True, max_inflight_bytes=self.max_inflight_bytes):
                name = batch.pop('path').lstrip('/') or '/'
                context = f'{file}:{name}'
                if self.coordinates_key not in batch or species_key not in batch:
                    raise KeyError(f'{context}: missing required coordinates/species datasets')
                coordinates = np.asarray(batch[self.coordinates_key], dtype=np.float64)
                if coordinates.ndim != 3 or coordinates.shape[-1] != 3 or min(coordinates.shape[:2]) < 1:
                    raise ValueError(f'{context}: coordinates must be nonempty [frames, atoms, 3]')
                count, atoms = coordinates.shape[:2]
                species = _species_numbers(batch[species_key])
                # One composition per group (grouped by formula), or one species row per frame (by atom count).
                if species.shape not in ((1, atoms), (count, atoms)):
                    raise ValueError(f'{context}: species must describe one composition per group or each frame')
                per_frame = species.shape[0] != 1
                species_rows = np.broadcast_to(species, (count, atoms)).copy()
                orders = None
                if TOPOLOGY_ATOM_IDS in batch:
                    orders = canonical_orders(batch[TOPOLOGY_ATOM_IDS], count, atoms, context=context)
                # Storage order preserves aligned coordinates and forces even when
                # two isomers use different reference atom orders.
                if self.mixed_molecules:
                    orders = None
                if orders is not None:
                    species_rows = np.take_along_axis(species_rows, orders, axis=1)
                    coordinates = np.take_along_axis(coordinates, orders[:, :, None], axis=1)
                if not per_frame and not np.all(species_rows == species_rows[0]):
                    raise ValueError(f'{context}: topology mappings change the atomic-number sequence')
                # ALF's writer marks a periodic frame by its cell, other writers may add pbc; frame_boundary reads both.
                periodic = [index for index in range(count) if frame_boundary(batch, index)[1].any()]
                if periodic:
                    raise ValueError(f'{context}: excited-state training takes nonperiodic molecules, but frame '
                                     f'{periodic[0]} of {count} is periodic. A boxed molecule needs pbc false in '
                                     'every direction.')
                out = {self.coordinates_key: coordinates, species_key: species_rows if per_frame else species_rows[:1]}
                if self.mixed_molecules and np.any(species <= 0):
                    raise ValueError(f'{context}: stored atomic numbers must be positive')
                for row in states:
                    ekey, fkey = row['energy_db_name'], row['force_db_name']
                    if ekey not in batch or fkey not in batch:
                        raise KeyError(f'{context}: missing required state energy/force datasets {ekey}, {fkey}')
                    energy = np.asarray(batch[ekey], dtype=np.float64)
                    if energy.shape == (count, 1):
                        energy = energy[:, 0]
                    if energy.shape != (count,):
                        raise ValueError(f'{context}:{ekey} must contain one energy per structure')
                    forces = np.asarray(batch[fkey], dtype=np.float64)
                    if forces.shape != (count, atoms, 3):
                        raise ValueError(f'{context}:{fkey} must have shape [frames, atoms, 3]')
                    if orders is not None:
                        forces = np.take_along_axis(forces, orders[:, :, None], axis=1)
                    out.update({ekey: energy, fkey: forces})
                for row in gaps:
                    key = row['gap_db_name']
                    if key not in batch:
                        raise KeyError(f'{context}: missing required datasets: {key}')
                    values = np.asarray(batch[key], dtype=np.float64).reshape(-1)
                    if not np.isfinite(values).all():
                        raise ValueError(f'{context}:{key} contains nonfinite values')
                    expected = (out[self.excited_state_properties[row['upper_energy_key']][0]]
                                - out[self.excited_state_properties[row['lower_energy_key']][0]])
                    if values.shape != (count,) or not np.allclose(values, expected, rtol=1e-7, atol=1e-7):
                        raise ValueError(f'{context}: gap {key} is inconsistent with upper minus lower energy')
                    out[key] = values
                for key, values in out.items():
                    if not np.isfinite(values).all():
                        raise ValueError(f'{context}:{key} contains nonfinite values')
                source_ids = np.asarray(batch.get('_id', [f'{context}:{i}' for i in range(count)])).reshape(-1)
                if len(source_ids) != count:
                    raise ValueError(f'{context}: ID count does not match coordinates')
                frames = [dict(file=str(Path(file).resolve()), group=name,
                               frame=i, id=v.decode() if isinstance(v, bytes) else str(v))
                          for i, v in enumerate(source_ids)]
                if self.mixed_molecules:
                    identities = np.asarray(batch.get(MOLECULE_ID, ()))
                    if identities.shape != (count,) or identities.dtype.kind not in 'SU':
                        raise ValueError(f'{context}: expected one molecule_id string per frame')
                    for frame, identity in zip(frames, identities.astype(str)):
                        if not identity.strip():
                            raise ValueError(f'{context}: missing molecule_id for {frame["id"]}')
                        frame[MOLECULE_ID] = str(identity)
                self.alf_frame_manifest.extend(frames)
                selected.append(out)
            if not selected:
                raise ValueError(f'No structure groups in {file}')
            n_atoms_max = max(b[species_key].shape[-1] for b in selected)
            return selected, n_atoms_max, sum(len(b[self.coordinates_key]) for b in selected)

        def load_arrays(self, allow_unfound=False, quiet=False):
            files = sorted(os.path.join(self.directory, file) for file in self.files)
            if not quiet:
                print('Gathering data from files:\n\t', end='')
                print(*files, sep='\n\t')
            # Without allow_unfound, read only the inputs and targets.
            permit_only = (not allow_unfound) and set(self.var_list)
            batches = []
            for file in files:
                batches.extend(self.extract_full_file(file, species_key=self.species_key, permit_only=permit_only)[0])
            axes = atom_axes(files, self.species_key, self.coordinates_key, self.atom_keys)
            arrays = assemble_label_arrays(batches, axes, self.species_key, self.coordinates_key)
            arrays = self._filter_arrays(arrays, allow_unfound=allow_unfound, quiet=quiet)
            if self.excited_state_properties is not None and self.retained_indices is not None:
                indices = np.asarray(self.retained_indices, dtype=int)
                arrays = {key: value[indices] for key, value in arrays.items()}
                arrays['indices'] = indices
                self.alf_frame_manifest = [self.alf_frame_manifest[i] for i in indices]
            return arrays

        def _filter_arrays(self, arrays, allow_unfound=False, quiet=False):
            """Keep only the inputs and targets unless ``allow_unfound``, and store 64-bit floats in torch's
            default floating type."""
            import torch
            if not quiet:
                print('Arrays found: ', list(arrays))
            floating = torch.ones(1, dtype=torch.get_default_dtype()).numpy().dtype
            wanted = set(self.inputs or ()) | set(self.targets or ())
            kept = {}
            for key, value in arrays.items():
                if not allow_unfound and key not in wanted:
                    continue
                kept[key] = value.astype(floating) if value.dtype == np.float64 else value
            if not quiet:
                print('Data types:')
                print({key: value.dtype for key, value in kept.items()})
            return kept

    def refuse_periodic_frames(group, count, context):
        """Without the cell, HIPPYNN would fit a periodic frame's labels to an isolated cluster of its atoms."""
        if 'pbc' not in group and 'cell' not in group:
            return
        periodic = next((index for index in range(count) if frame_boundary(group, index)[1].any()), None)
        if periodic is not None:
            raise ValueError(f'{context} frame {periodic} is periodic, but cell_key is not set, so HIPPYNN would treat '
                             'its atoms as an isolated cluster. Set cell_key to the cell dataset ("cell"). To '
                             'fine-tune on periodic data, start from a model trained with cell_key. A molecule in a '
                             'box needs a pbc dataset that is false in every direction.')

    ALFPyAniDirectoryDB.__qualname__ = 'ALFPyAniDirectoryDB'
    globals()[name] = ALFPyAniDirectoryDB
    return ALFPyAniDirectoryDB


def root_mean_square_error(node):
    """A loss node for the RMSE of ``node``'s predictions, whose gradient is zero where they equal the labels.

    The derivative of a square root is infinite at zero, so the gradient of a batch that is already exact would be
    NaN, whatever the term's weight. The constant is too small to change any other single-precision error.
    """
    from hippynn.graphs import loss
    return (loss.MSELoss.of_node(node) + 1e-30) ** 0.5


def training_minimum_distances(arrays, species_key, coordinates_key, cell_key, device, dist_hard_max=6.0,
                               batch_size=256, devices=None):
    """Each structure's minimum interatomic distance, for the low-distance filter before training.

    Periodic data use ALF's batched neighbor search (the sampler's screen,
    ``tools.geometry.batched_minimum_distances``), which finds the minimum within its search radius; a structure
    with no pair that close, or every structure where no batched search is installed, gets its exact
    minimum-image minimum from ``minimum_distance``. Data without a cell are measured exactly over every pair of
    real atoms (``tools.geometry.padded_minimum_distances``). Every value is the structure's own, whatever its
    batch. (HIPPYNN's ``calculate_min_dists``, used before for data without a cell, looked only within
    ``dist_hard_max`` and gave a structure with no pair that close the largest distance in its batch; a filter
    below ``dist_hard_max`` keeps the same structures either way.) Returns a CPU tensor in the positions' dtype.

    ``devices``, a list, shares the periodic batches among several devices, one thread each, such as the
    GPUs of a member's node. Each structure's value doesn't depend on its batch, so the result is the same.
    ``dist_hard_max`` is accepted for callers that pass it; no search radius depends on it.
    """
    import torch
    from ase import Atoms
    from alframework.tools.geometry import batched_minimum_distances, minimum_distance, padded_minimum_distances

    species = torch.as_tensor(arrays[species_key])
    positions = torch.as_tensor(arrays[coordinates_key])
    if not cell_key or cell_key not in arrays:
        return torch.as_tensor(padded_minimum_distances(positions, species != 0, device=device)).to(positions.dtype)
    cells = torch.as_tensor(arrays[cell_key])
    targets = [torch.device(d) for d in devices] if devices else \
        [torch.device(device) if device is not None else torch.device('cpu')]
    found = torch.full((len(species),), float('inf'), dtype=torch.float64)
    starts = list(range(0, len(species), batch_size))

    def screen(worker):
        target = targets[worker]
        context = torch.cuda.device(target) if target.type == 'cuda' else contextlib.nullcontext()
        with context:
            for start in starts[worker::len(targets)]:
                chunk = slice(start, start + batch_size)
                real = species[chunk].to(target) != 0  # padding atoms have species 0
                system_idx = torch.arange(real.shape[0], device=target).unsqueeze(1).expand_as(real)[real]
                batch = batched_minimum_distances(positions[chunk].to(target)[real], cells[chunk].to(target),
                                                  system_idx, real.shape[0])
                if batch is None:
                    return  # No batched search installed: every structure is measured one by one below.
                found[chunk] = batch.cpu()

    if len(targets) == 1:
        screen(0)
    else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
            list(pool.map(screen, range(len(targets))))
    for i in (~torch.isfinite(found)).nonzero().squeeze(1).tolist():
        real = species[i] != 0
        found[i] = minimum_distance(Atoms(numbers=species[i][real].numpy(), positions=positions[i][real].numpy(),
                                          cell=cells[i].numpy(), pbc=True))
    return found.to(positions.dtype)


class _PreparationTimer:
    """Prints how long each step of preparing a member's data took, to the member's training log."""

    def __init__(self):
        import time
        self.clock = time.perf_counter
        self.start = self.last = self.clock()

    def __call__(self, step):
        now = self.clock()
        print(f'Preparation: {step} took {now - self.last:.1f} s ({now - self.start:.1f} s so far)', flush=True)
        self.last = now


# hipnn_order names the network: HIP-NN, HIP-NN-TS (l=1 or 2), or HIP-HOP-NN.
HIPNN_ORDERS = {'scalar': 'Hipnn', 'vector': 'HipnnVec', 'quadradic': 'HipnnQuad', 'hiphop': 'HipHopnn'}


def check_train_eval_fraction(n_train, fraction):
    """Raise if ``fraction_train_eval`` selects no training frames.

    HIPPYNN evaluates ``int(n_train * fraction)`` training frames each epoch, and fails with a bare IndexError
    when that is zero.

    Args:
        n_train (int): Frames in the training split.
        fraction (float): ``fraction_train_eval`` of the controller options.
    """
    fraction = float(fraction)
    if not 0 < fraction <= 1:
        raise ValueError(f'fraction_train_eval must be in (0, 1], got {fraction}')
    if int(n_train * fraction) < 1:
        raise ValueError(f'fraction_train_eval {fraction} selects none of the {n_train} training frames; label more '
                         f'frames before training, or raise fraction_train_eval')


def _hipnn_network_class(networks, hipnn_order):
    name = HIPNN_ORDERS.get(str(hipnn_order).lower())
    if name is None:
        raise RuntimeError(f'Unrecognized hipnn_order {hipnn_order!r}; use one of {sorted(HIPNN_ORDERS)}.')
    return getattr(networks, name)


def train_HIPNN_model(model_dir,
                      h5_train_dir,
                      energy_key,
                      coordinates_key,
                      species_key,
                      charges_key=None,
                      dipole_key=None,
                      quadrupole_key=None, 
                      network_params=None,
                      aca_params=None,
                      electrostatics_flag=False,
                      cell_key=None,
                      force_key=None,
                      hipnn_order = 'scalar',
                      first_is_interacting = False,
                      energy_mae_loss_weight = 1e2,
                      energy_rmse_loss_weight = 1e2,
                      total_energy_mae_loss_weight = 0,
                      total_energy_rmse_loss_weight = 0,
                      force_mae_loss_weight = 1.0,
                      force_rmse_loss_weight = 1.0,
                      charge_mae_loss_weight = 1.0,
                      charge_rmse_loss_weight = 1.0,
                      dipole_mae_loss_weight = 1.0,
                      dipole_rmse_loss_weight = 1.0,
                      quadrupole_mae_loss_weight = 1.0,
                      quadrupole_rmse_loss_weight = 1.0,
                      electrostatics_weight=0,
                      rbar_loss_weight = 1.0,
                      l2_reg_loss_weight = 1e-6,
                      pairwise_inference_parameters = None,
                      valid_size = .1,
                      test_size = .1,
                      plot_every = 50,
                      h5_test_dir = None,
                      learning_rate = 5e-4,
                      scheduler_options = {"max_batch_size":128,"patience":25,"factor":0.5},
                      controller_options = {"batch_size":64,"eval_batch_size":128,"max_epochs":1000,"termination_patience":55},
                      device_string = '0',
                      from_multiprocessing_nGPU = None,
                      build_lammps_pickle = False,
                      remove_high_energy_cut = None, 
                      remove_high_energy_std = None,
                      remove_high_forces_cut = None, 
                      remove_high_forces_std = None,
                      gpus_per_member = 1,
                      member_nodes = 1,
                      member_launcher = None,
                      h5_read_workers = None,
                      h5_read_max_inflight_bytes = None,
                      shared_training_data = None,
                      stream_final_evaluation = None,
                      shards = None,
                      record_ntk_training_split = False,
                      *,
                      stress_key=None,
                      stress_mae_loss_weight = 1e2,
                      stress_rmse_loss_weight = 1e2,
                      ):
    """Train one HIPPYNN model on the HDF5 data in a directory.

    Dataset keys must match the database names in ``properties_list``.

    Args:
        model_dir (str): Directory where the HIPPYNN model will reside.
        h5_train_dir (str): Directory containing the HDF5 training data.
        energy_key (str): Energy key inside the HDF5 dataset.
        coordinates_key (str): Coordinates key inside the HDF5 dataset.
        species_key (str): Species key inside the HDF5 dataset.
        charges_key (str): Per-atom charges key. If None, partial charges are not trained to.
        dipole_key (str): Molecular dipole key, in e·Å. If None, dipoles are not trained to.
        quadrupole_key (str): Molecular quadrupole key, in e·Å²; see :func:`packed_quadrupoles`. If None, quadrupoles
            are not trained to.
        network_params (dict): HIPPYNN network settings, including ``possible_species``, distance cutoffs,
            and ``n_interaction_layers``.
        aca_params (dict): Defines parameters for charge training.
        electrostatics_flag (bool): Whether electrostatics are trained with the energy and forces.
            If True, at least one of ``charges_key``, ``dipole_key``, or ``quadrupole_key`` must be set.
        cell_key (str): Cell key inside the HDF5 dataset. Leave as None if the data is not periodic; a periodic frame
            is then refused.
        force_key (str): Force key inside the HDF5 dataset. Leave as None to remove force training.
        stress_key (str): Stress key inside the HDF5 dataset, a periodic cell's stress in eV/Å³ in ASE's Voigt order
            and sign, ``(1/V) dE/dε``. Needs ``cell_key``. Leave as None to train without stress.
        record_ntk_training_split (bool): Save the exact training rows for explicit NTK basis preparation.
        hipnn_order (str): ``'scalar'`` (HIP-NN), ``'vector'`` or ``'quadradic'`` (HIP-NN-TS), or ``'hiphop'``
            (HIP-HOP-NN, which also reads ``l_max``, ``n_max`` and ``group_norm`` from ``network_params``).
        first_is_interacting (bool): Keep the interacting layers' energy readouts at their initial scale. Either way,
            the energy head keeps a per-species reference energy, fitted by linear regression on the training split
            and frozen, so the model predicts total energies.
        energy_mae_loss_weight (float): MAE per-atom energy loss weight.
        energy_rmse_loss_weight (float): RMSE per-atom energy loss weight.
        total_energy_mae_loss_weight (float): MAE total energy loss weight. Typically only one of
            ``energy_mae_loss_weight`` and this weight is used, and the other is set to 0.
        total_energy_rmse_loss_weight (float): RMSE total energy loss weight. Typically only one of
            ``energy_rmse_loss_weight`` and this weight is used, and the other is set to 0.
        force_mae_loss_weight (float): MAE force loss weight.
        force_rmse_loss_weight (float): RMSE force loss weight.
        stress_mae_loss_weight (float): MAE stress loss weight, applied to the error in eV/Å³.
        stress_rmse_loss_weight (float): RMSE stress loss weight, applied to the error in eV/Å³.
        charge_mae_loss_weight (float): MAE charge loss weight.
        charge_rmse_loss_weight (float): RMSE charge loss weight.
        dipole_mae_loss_weight (float): MAE dipole loss weight.
        dipole_rmse_loss_weight (float): RMSE dipole loss weight.
        quadrupole_mae_loss_weight (float): MAE quadrupole loss weight.
        quadrupole_rmse_loss_weight (float): RMSE quadrupole loss weight.
        electrostatics_weight (float): Not currently used.
        rbar_loss_weight (float): Weight of rbar in the loss.
        l2_reg_loss_weight (float): Weight of L2 regularization in the loss. Typically 1e-6.
        pairwise_inference_parameters (dict): Not currently used.
        valid_size (float): Fraction of all the cleaned frames reserved for validation.
        test_size (float): Fraction of all the cleaned frames reserved for testing, when ``h5_test_dir`` is None.
        plot_every (int): Generate plots every this many epochs.
        h5_test_dir (str): Optional directory containing a separate test set.
        learning_rate (float): Initial optimizer learning rate.
        scheduler_options (dict): Learning-rate scheduler settings.
        controller_options (dict): Training loop settings.
        device_string (str): GPU to use, or ``'from_multiprocessing'`` to choose one from the worker process.
        from_multiprocessing_nGPU (int): Number of GPUs to distribute over with ``'from_multiprocessing'``.
        gpus_per_member (int): GPUs this model trains on, with PyTorch Lightning data parallelism when
            above 1. The batch sizes are totals across them. Only the multi-node task supports more than 1.
        member_nodes (int): Nodes those GPUs are on, sharing them evenly. Above 1 needs ``member_launcher``.
        member_launcher (list): Command, as a list of words, that starts one process on each of the
            member's nodes, each seeing that node's GPUs, such as ``srun`` with one task per node. Each
            process gets its node number from the launcher; see ``hippynn.lightning.NODE_RANK_VARIABLES``.
        h5_read_workers (int): Processes that read each HDF5 file. ``None`` uses ``ALF_H5_READ_WORKERS``, or
            decides by the file's size. See ``alframework.tools.h5_parallel.workers_for``.
        shared_training_data (bool): With ``gpus_per_member`` above 1, the ranks on a node map one copy of the
            split arrays instead of each loading its own. ``None`` uses ``ALF_LIGHTNING_SHARED_DATA``.
        stream_final_evaluation (bool): With ``gpus_per_member`` above 1, the final test accumulates errors and
            histograms on each rank instead of gathering every prediction. ``None`` uses
            ``ALF_LIGHTNING_STREAM_FINAL``.
        build_lammps_pickle (bool): Save the trained member as ``lammps_model.pt`` in its directory, for LAMMPS's
            ``pair_style mliap unified``. Needs LAMMPS's Python ML-IAP package where the member trains.
        remove_high_energy_cut (float): Remove structures whose energy is farther than this, in either direction, from
            what their elements give; see :func:`remove_energy_outliers`. If None, this step is skipped.
        remove_high_energy_std (float): Remove structures whose energy is more than this many standard deviations
            from what their elements give, in either direction. If None, this step is skipped.
        remove_high_forces_cut (float): Remove structures with a force component farther than this from the mean.
            If None, this step is skipped.
        remove_high_forces_std (float): Remove structures with a force component more than this many standard
            deviations from the mean, in either direction. If None, this step is skipped.
    """
    ensemble_training.validated_member_nodes(member_nodes, gpus_per_member)
    if stress_key is not None and cell_key is None:
        raise ValueError(f'stress_key is {stress_key!r}, but cell_key is None; stress is trained on periodic cells, '
                         'so set cell_key to the cell dataset ("cell").')
    if type(record_ntk_training_split) is not bool:
        raise ValueError('record_ntk_training_split must be a boolean.')
    from alframework.tools.h5_parallel import read_budget_setting, read_workers_setting
    from alframework.ml_interfaces.hippynn.lightning import option_setting
    read_workers_setting(h5_read_workers)
    read_budget_setting(h5_read_max_inflight_bytes)
    option_setting(shared_training_data, 'shared_training_data')
    option_setting(stream_final_evaluation, 'stream_final_evaluation')
    #Import Torch and configure GPU.
    #This must occur after the subprocess fork!!!
    import torch
    device_cuda = _ensemble_member_device(device_string, from_multiprocessing_nGPU)
    if device_cuda != 'cpu':
        torch.cuda.set_device(device_cuda)
    
    import hippynn
    from hippynn import plotting
    from hippynn.graphs import inputs, networks, targets, physics, loss
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB
    from hippynn.experiment.assembly import assemble_for_training
    from hippynn.pretraining import hierarchical_energy_initialization
    from hippynn.experiment.controllers import RaiseBatchSizeOnPlateau, PatienceController
    from hippynn.experiment import SetupParams, setup_and_train
    from alframework.tools.label_arrays import print_arrays
    if build_lammps_pickle:
        from alframework.ml_interfaces.hippynn.mliap import hippynn_mliap_member
        try:
            import hippynn.interfaces.lammps_interface  # noqa: F401
        except (ImportError, OSError) as error:
            raise ImportError("build_lammps_pickle saves each member for LAMMPS, which needs LAMMPS's Python ML-IAP "
                              f"package where the member trains, but it can't be imported ({error}). Install it there, "
                              "or set it to false.") from error


    from alframework.tools.files import logged_output, working_directory
    with working_directory(model_dir):
        with logged_output("training_log.txt", "wt"):
            
            print("Training device: {}; CUDA_VISIBLE_DEVICES: {}".format(device_cuda, os.environ.get("CUDA_VISIBLE_DEVICES")))
            
            species = inputs.SpeciesNode(db_name=species_key)
            positions = inputs.PositionsNode(db_name=coordinates_key)
            
            network_class = _hipnn_network_class(networks, hipnn_order)
            if not(cell_key is None):
                cell = inputs.CellNode(db_name=cell_key)
                network = network_class("HIPNN", (species, positions, cell), module_kwargs=network_params, periodic=True)
            else:
                network = network_class("HIPNN", (species, positions), module_kwargs=network_params, periodic=False)
            print(electrostatics_flag)
            if not(electrostatics_flag): # Just the energy Nodes, i.e. standard HIPNN. 
                henergy = targets.HEnergyNode("node_HEnergy", network, first_is_interacting=False)
                sys_energy = henergy.system_energy
                sys_energy.db_name = energy_key
                
                en_peratom = physics.PerAtom("node_EperAtom", sys_energy)
                en_peratom.db_name = energy_key+"peratom"
                
                hierarchicality = henergy.hierarchicality
                hierarchicality = physics.PerAtom("RperAtom", hierarchicality)
                
                if not(force_key is None) and stress_key is None:
                    force = physics.GradientNode("node_forces", (sys_energy, positions), sign=-1)
                    force.db_name = force_key
                
                ### Energy Contribution to the Loss graph 
                mae_energy = loss.MAELoss.of_node(sys_energy)
                rmse_energy = root_mean_square_error(sys_energy)
                
                mae_energyperatom = loss.MAELoss.of_node(en_peratom)
                rmse_energyperatom = root_mean_square_error(en_peratom)
                
                rbar = loss.Mean.of_node(hierarchicality)            
                l2_reg = loss.l2reg(network) 
                ### 
              
            else : # For charge & energy training; we use the need 2 networks.  
                # The 'first' network is responsible for the electrostatic predictions. 
                hcharge = targets.HChargeNode("node_HCharge", network)
                atom_charges = hcharge.atom_charges
            
                if not(charges_key is None): # Partial charges to train to. 
                    atom_charges.db_name = charges_key
            
                system_charges = physics.AtomToMolSummer("node_sysCharges", atom_charges)

                if not(dipole_key is None): 
                    dipole = physics.DipoleNode("node_dipole", (hcharge, positions), db_name=dipole_key)
                
                if not(quadrupole_key is None): 
                    quadrupole = physics.QuadrupoleNode("node_quadrapole", (hcharge, positions), db_name=quadrupole_key)
        
                # Manually define indexers for Coulomb energy 
                # On the CPU: HIPPYNN keeps it as a plain attribute that Lightning doesn't move to each rank's
                # device, and a 0-dim CPU tensor mixes with tensors on any device.
                coulomb_r_max = torch.tensor(aca_params["r_coulomb_cut"])
                from hippynn.graphs.nodes import indexers, pairs
                enc, padidxer = indexers.acquire_encoding_padding(
                    species, 
                    species_set = network_params["possible_species"]
                )
                if cell_key is None:
                    pairfinder = pairs.OpenPairIndexer(
                        'OpenPairFinder',
                        (positions, enc, padidxer),
                        dist_hard_max=coulomb_r_max
                    )
                else:
                    # A periodic cell's Coulomb pairs include periodic images within r_coulomb_cut, as the
                    # short-range network's do, and as HIPPYNN's ASE and LAMMPS interfaces find them when the model
                    # runs. Open pairs would make the energy change when an atom moves by a lattice vector.
                    pairfinder = pairs.PeriodicPairIndexer(
                        'PeriodicPairFinder',
                        (positions, enc, padidxer, cell),
                        dist_hard_max=coulomb_r_max
                    )

                # Coulomb Screening with Combined energy. 
                from hippynn.layers.physics.coulomb import LocalDampingCosine, CombineScreenings, WolfScreening
                energy_conv = aca_params["coulomb_const"]
                
                # Handle different types of screnings
                if aca_params["screening_type"] == "Wolf":
                    charge_screening = CombineScreenings(
                        (LocalDampingCosine(alpha=network_params["dist_soft_max"]), WolfScreening(alpha=0.05))
                    )
                elif aca_params["screening_type"] == None:
                    charge_screening = (LocalDampingCosine(alpha=network_params["dist_soft_max"]))
                else: 
                    raise NotImplementedError("Only 'Wolf' or 'null' supported screening types.")
                    
                coulomb_energy = physics.ScreenedCoulombEnergyNode(
                    "node_cEnergy",
                    (atom_charges,
                        pairfinder.pair_dist, pairfinder.pair_first, pairfinder.pair_second,
                        padidxer.mol_index, padidxer.n_molecules),
                    energy_conv,
                    coulomb_r_max,
                    screening=charge_screening,
                )
                
                # Energy network. 
                network_energy = network_class("HIPNN", network.parents, module_kwargs=network_params,
                                               periodic=cell_key is not None)
            
                
                henergy = targets.HEnergyNode("node_HEnergy", network_energy, first_is_interacting=False)
                sys_energy = henergy.system_energy + coulomb_energy
                sys_energy.db_name = energy_key
                
                en_peratom = physics.PerAtom("node_EperAtom", sys_energy)
                en_peratom.db_name = energy_key+"peratom"
                
                hierarchicality = henergy.hierarchicality 
                hierarchicality = physics.PerAtom("RperAtom", hierarchicality)
                
                if not(force_key == None) and stress_key is None:
                    force = physics.GradientNode("node_forces", (sys_energy, positions), sign=-1)
                    force.db_name = force_key
                
                ### Contribution to the loss graph 
                mae_energy = loss.MAELoss.of_node(sys_energy)
                rmse_energy = root_mean_square_error(sys_energy)
                
                mae_energyperatom = loss.MAELoss.of_node(en_peratom)
                rmse_energyperatom = root_mean_square_error(en_peratom)
                
                rbar = loss.Mean.of_node(hierarchicality)            
                l2_reg = loss.l2reg(network) + loss.l2reg(network_energy) 
                ###

            
            if stress_key is not None:
                # HIPPYNN's strain derivative: positions and cell scaled by (1 + strain), with the energy differentiated
                # at zero strain, give the stress (1/det(cell)) dE/dε, ASE's sign in eV/Å³, and the forces.
                from hippynn.graphs import replace_node
                strain = physics.StrainInducer("node_strain", (positions, cell))
                replace_node(positions, strain.strained_coordinates)
                replace_node(cell, strain.strained_cell)
                derivatives = physics.StressForceNode("node_stress_forces", (sys_energy, strain.strain, positions, cell))
                force, stress = derivatives.forces, derivatives.stress
                if force_key is not None:
                    force.db_name = force_key
                stress.db_name = stress_key

            loss_energy = energy_mae_loss_weight * mae_energyperatom + \
                energy_rmse_loss_weight * rmse_energyperatom + \
                total_energy_mae_loss_weight * mae_energy + \
                total_energy_rmse_loss_weight * rmse_energy
            
            loss_regularization = rbar_loss_weight * rbar + \
                l2_reg_loss_weight * l2_reg
                
            loss_error = loss_energy
            validation_losses = {
                    "T-MAE": mae_energy,
                    "T-RMSE": rmse_energy,
                    "TperAtom-MAE": mae_energyperatom,
                    "TperAtom-RMSE": rmse_energyperatom,
                    "T-Hier": rbar,
                    "L2Reg": l2_reg,
                    "Loss-Regularization": loss_regularization,
                 }
            plots_to_make = (
                plotting.Hist2D.compare(sys_energy, saved=True),
                plotting.Hist2D.compare(en_peratom, saved=True),
            )
                        
            if not(force_key == None):
                mae_force = loss.MAELoss.of_node(force)
                rmse_force = root_mean_square_error(force)
                loss_force = force_mae_loss_weight * mae_force + \
                    force_rmse_loss_weight * rmse_force    
                loss_error = loss_error + loss_force 
                validation_losses.update({
                    "ForceMAE": mae_force,
                    "ForceRMSE": rmse_force,
                })
                plots_to_make = plots_to_make + \
                    (plotting.Hist2D.compare(force, saved=True),)
            if stress_key is not None:
                mae_stress = loss.MAELoss.of_node(stress)
                rmse_stress = root_mean_square_error(stress)
                loss_error = loss_error + stress_mae_loss_weight * mae_stress + stress_rmse_loss_weight * rmse_stress
                validation_losses.update({
                    "StressMAE": mae_stress,
                    "StressRMSE": rmse_stress,
                })
                plots_to_make = plots_to_make + (plotting.Hist2D.compare(stress, saved=True),)
            print(electrostatics_flag)
            if electrostatics_flag:
                if not(charges_key == None):
                    rmse_charge = root_mean_square_error(atom_charges)
                    mae_charge =  loss.MAELoss.of_node(atom_charges)
                    loss_charge = charge_rmse_loss_weight*rmse_charge + charge_mae_loss_weight*mae_charge
                    loss_error = loss_error + loss_charge
                    validation_losses.update({
                        "ChargeRMSE": rmse_charge,
                        "ChargeMAE": mae_charge,
                    })
                    plots_to_make = plots_to_make + (plotting.Hist2D.compare(atom_charges, saved=True),)
                    
                if not(dipole_key == None):
                    rmse_dipole = root_mean_square_error(dipole)
                    mae_dipole = loss.MAELoss.of_node(dipole)
                    loss_dipole = dipole_rmse_loss_weight*rmse_dipole + dipole_mae_loss_weight*mae_dipole
                    loss_error = loss_error + loss_dipole
                    validation_losses.update({
                        "DipoleRMSE": rmse_dipole,
                        "DipoleMAE": mae_dipole,
                    })
                    plots_to_make = plots_to_make + (plotting.Hist2D.compare(dipole, saved=True),)
                    
                if not(quadrupole_key == None):
                    rmse_quadrupole = root_mean_square_error(quadrupole)
                    mae_quadrapole = loss.MAELoss.of_node(quadrupole)
                    loss_quadrapole = quadrupole_rmse_loss_weight*rmse_quadrupole + quadrupole_mae_loss_weight*mae_quadrapole
                    loss_error = loss_error + loss_quadrapole
                    validation_losses.update({
                        "QuadrupoleRMSE": rmse_quadrupole,
                        "QuadrupoleMAE": mae_quadrapole,
                    })
                    plots_to_make = plots_to_make + (plotting.Hist2D.compare(quadrupole, saved=True),)
                
            # Final parts of the loss graph. 
            loss_train = loss_error + loss_regularization
            validation_losses.update({
                "Loss-Error": loss_error,
                "Loss": loss_train,
            })
    
            early_stopping_key = "Loss-Error"

            # Set up Plot maker 
            plots_to_make = plots_to_make + (plotting.SensitivityPlot(network.torch_module.sensitivity_layers[0], saved="sense_0.pdf"),)
            for n_int in range(1,network_params["n_interaction_layers"]):
                plots_to_make = plots_to_make +  (plotting.SensitivityPlot(network.torch_module.sensitivity_layers[n_int], saved="sense_%i.pdf"%n_int),)                
            
            if electrostatics_flag: 
                for n_int in range(0,network_params["n_interaction_layers"]): # Add sensitivity layers for the 'second' network. 
                    plots_to_make = plots_to_make +  (plotting.SensitivityPlot(network_energy.torch_module.sensitivity_layers[n_int], saved="sense_energy_%i.pdf"%n_int),)                
        
            plot_maker = plotting.PlotMaker(
                *plots_to_make,
                plot_every=plot_every
            )
            
            training_modules, db_info = assemble_for_training(loss_train, validation_losses, plot_maker=plot_maker)
            model, loss_module, model_evaluator= training_modules
        
            database_schema = dict(species_key=species_key, coordinates_key=coordinates_key,
                                   atom_keys=(coordinates_key, force_key, charges_key), read_workers=h5_read_workers,
                                   max_inflight_bytes=h5_read_max_inflight_bytes, stress_key=stress_key,
                                   cell_key=cell_key)
            prepared = _PreparationTimer()
            split_seed = int(np.random.randint(1e9))
            database = ALFPyAniDirectoryDB(directory=h5_train_dir,files=shards,allow_unfound=True,quiet=False,seed=split_seed,inputs=None,targets=None,
                                           record_frame_groups=record_ntk_training_split, **database_schema)
            prepared('reading the HDF5 data')
            
            #Ensure that species array is int64 for indexing
            arrays = database.arr_dict
            if record_ntk_training_split:
                original_indices = arrays['indices'].cpu().numpy().copy()

            arrays[species_key] = arrays[species_key].to(torch.int64)   # or .long()

            # A member with several GPUs on this node screens on all of them; one with a single GPU uses its own.
            local_gpus = gpus_per_member // member_nodes if device_cuda != 'cpu' else 1
            screen_devices = ([f'cuda:{index}' for index in range(min(local_gpus, torch.cuda.device_count()))]
                              if local_gpus > 1 else None)
            min_dists = training_minimum_distances(database.arr_dict, species_key, coordinates_key, cell_key,
                                                   device_cuda, devices=screen_devices)
            min_dists_flag = min_dists>network_params["dist_soft_min"]
            for curK in database.arr_dict.keys():
                database.arr_dict[curK] = database.arr_dict[curK][min_dists_flag]
            prepared('screening close atoms')
                
            n_atoms = (
              arrays[species_key]          # tensor
              .to(torch.bool)              # cast to bool
              .to(torch.int32)             # or .int() / .to(torch.int64) as you prefer
              .sum(dim=1)                  # sum along atom axis
             )

            if not( energy_key+"peratom" in list(arrays.keys())):
                arrays[energy_key+"peratom"] =  arrays[energy_key] / n_atoms

            for k, v in arrays.items():
                if v.dtype == torch.float64:
                    arrays[k] = v.to(torch.float32)

            database.inputs = db_info["inputs"]
            database.targets = db_info["targets"]

            if not(quadrupole_key == None) and electrostatics_flag:
                arrays[quadrupole_key] = packed_quadrupoles(arrays[quadrupole_key], quadrupole_key)
            if stress_key is not None:
                full_stress_targets(arrays, stress_key, cell_key)
    
            for key in list(arrays):
                if not(key in db_info['inputs']) and not(key in db_info['targets']) and not(key=='indices'):
                    del arrays[key]

            # Ensure that the "indices" array is unique and consecutive
            #num_samples = arrays[species_key].shape[0]
            #database.arr_dict["indices"] = torch.arange(num_samples, dtype=torch.int64)


            # Remove High energies and forces. 
            if force_key != None:
                database.remove_high_property(force_key, True, species_key=species_key, cut=remove_high_forces_cut, std_factor=remove_high_forces_std)
            remove_energy_outliers(database, energy_key, species_key, cut=remove_high_energy_cut,
                                   std_factor=remove_high_energy_std)


            prepared('converting and removing outliers')
            print("Array Shapes After Cleaning")
            print_arrays(database.arr_dict)
                        
            make_held_out_splits(database, valid_size=valid_size,
                                 test_size=0 if h5_test_dir is not None else test_size, seed=split_seed)
            if not(h5_test_dir == None):
                use_separate_test_set(database, h5_test_dir, db_info, database_schema, species_key, energy_key,
                                      quadrupole_key if electrostatics_flag else None, stress_key, cell_key)
            else:
                database.split_the_rest("train")
            if ensemble_training.validated_gpus_per_member(gpus_per_member) == 1:
                # HIPPYNN's own training loop scores a fraction of the training split each epoch.
                check_train_eval_fraction(len(database.splits['train']['indices']),
                                          controller_options.get('fraction_train_eval', 0.1))

            prepared('splitting')
            #Ensure that float arrays are float32
            for data_split in ["train","valid","test"]:
                database.splits[data_split][energy_key] = (database.splits[data_split][energy_key]).to(torch.float32)
                database.splits[data_split][energy_key + "peratom"] = database.splits[data_split][energy_key + "peratom"].to(torch.float32)
                database.splits[data_split][coordinates_key] = database.splits[data_split][coordinates_key].to(torch.float32)
                if not(force_key is None):
                    database.splits[data_split][force_key] = database.splits[data_split][force_key].to(torch.float32)

            training_modules.model.to(database.splits['train'][sys_energy.db_name].device)
            # The energy head keeps a per-species reference energy, fitted by linear regression on the training split
            # and frozen, so the saved model predicts total energies. first_is_interacting leaves the interacting
            # layers' readouts at their initial scale instead of shrinking them.
            hierarchical_energy_initialization(henergy, database, peratom=False, energy_name=energy_key,
                                               decay_factor=1.0 if first_is_interacting else 1e-2)
            
            prepared('E0 values and float32 splits')
            if record_ntk_training_split:
                from alframework.ml_interfaces.hippynn.ntk_basis import capture_training_split, write_training_split

                ntk_training_split = capture_training_split(database, original_indices, species_key=species_key,
                                                            coordinates_key=coordinates_key, cell_key=cell_key,
                                                            energy_key=energy_key, force_key=force_key)
            optimizer = torch.optim.Adam(training_modules.model.parameters(), lr=learning_rate)
            
            scheduler = RaiseBatchSizeOnPlateau(
                optimizer=optimizer,
                **scheduler_options
                )

            controller = PatienceController(
                optimizer=optimizer,
                scheduler=scheduler,
                stopping_key=early_stopping_key,
                **controller_options
                )
            experiment_params = SetupParams(controller=controller)

            print("Controller Options:")
            print(controller_options, "\n\n")

            print("Experiment Params:")
            print(experiment_params)

            # Counted before training: shared training data moves the split arrays out of the database.
            split_counts = {name: len(next(iter(arrays.values()))) for name, arrays in database.splits.items()
                            if arrays}
            # Parameters describing the training procedure.
            if ensemble_training.validated_gpus_per_member(gpus_per_member) > 1:
                from alframework.ml_interfaces.hippynn.lightning import train_data_parallel
                metric_tracker = train_data_parallel(training_modules, database, controller, n_devices=gpus_per_member,
                                                     accelerator='cpu' if device_cuda == 'cpu' else 'gpu',
                                                     seed=int(np.random.randint(2**31 - 1)), nodes=member_nodes,
                                                     launcher=member_launcher, shared_data=shared_training_data,
                                                     stream_final=stream_final_evaluation)
            else:
                metric_tracker = setup_and_train(
                    training_modules=training_modules,
                    database=database,
                    setup_params=experiment_params,
                )
            require_finite_parameters(training_modules.model)
            if record_ntk_training_split:
                write_training_split(ntk_training_split)
            # The same record an excited-state member writes, for run reports: metrics per split, per epoch,
            # and after the final test, with epoch times.
            write_json_atomic("training_summary.json", {
                **training_record(metric_tracker),
                "epochs": len(metric_tracker.epoch_times),
                "gpus_per_member": gpus_per_member,
                "member_nodes": member_nodes,
                "split_counts": split_counts,
            }, allow_nan=False)

            if build_lammps_pickle:
                # The saved best checkpoint, with the energy it was trained on, as ALF's LAMMPS engine loads it. LAMMPS
                # runs the file on a GPU if it was trained on one; without a GPU, HIPPYNN falls back to the CPU.
                torch.save(hippynn_mliap_member('.', device='cpu' if device_cuda == 'cpu' else 'cuda'),
                           "lammps_model.pt")

            
def _ensemble_member_device(device_string, n_gpus):
    """Return the Torch device for this training process.

    ``'from_multiprocessing'`` picks a local device from the pool worker's number, leaving the
    scheduler's visibility mask alone. ``'cuda:N'`` is a device already chosen for this process.
    Any other value is a mask for this process, as it always was.
    """
    if device_string.lower() == "from_multiprocessing":
        member = multiprocessing.current_process()._identity[-1] - 1
        return excited_training_device(device_string, member, n_gpus)
    if device_string.lower().startswith('cuda:') or device_string.lower() == 'cpu':
        return device_string
    os.environ["CUDA_VISIBLE_DEVICES"] = device_string
    return 'cuda:0'


def element_energies(numbers, energies, elements):
    """The energy of each of ``elements``, by a least-squares fit of ``energies`` to the compositions in ``numbers``
    (one padded row of atomic numbers per structure), and how many atoms of each element every structure has."""
    counts = np.column_stack([(numbers == element).sum(axis=1) for element in elements])
    return np.linalg.lstsq(counts, energies, rcond=None)[0], counts


def remove_energy_outliers(database, energy_key, species_key, cut=None, std_factor=None):
    """Move structures with outlying energies out of training: first those farther than ``cut`` from the reference,
    then those more than ``std_factor`` standard deviations from it.

    A total energy grows with the number of atoms, so with several compositions the reference is what each
    structure's elements give, from :func:`element_energies` fitted to the structures left at each step. For one
    composition that fit is the mean energy, which HIPPYNN's own filter uses.
    """
    import torch
    numbers = np.asarray(database.arr_dict[species_key])
    if (np.sort(numbers, axis=1) == np.sort(numbers[:1], axis=1)).all():
        database.remove_high_property(energy_key, False, species_key=species_key, cut=cut, std_factor=std_factor)
        return
    for threshold, standardized, split, reason in ((cut, False, 'cut', 'static cut'),
                                                   (std_factor, True, 'std_fac', 'std. factor')):
        if threshold is None:
            continue
        numbers = np.asarray(database.arr_dict[species_key])
        energies = np.asarray(database.arr_dict[energy_key], dtype=np.float64).reshape(-1)
        fitted, counts = element_energies(numbers, energies, np.unique(numbers[numbers > 0]))
        outliers = _property_outlier_mask(energies - counts @ fitted, np.ones(len(energies), dtype=bool), threshold,
                                          standardized=standardized)
        if outliers.any():
            print(f"Removed {outliers.sum()} outlier systems in variable {energy_key} due to {reason}, by the energy "
                  "left after a fit of one energy per element.")
            indices = np.asarray(database.arr_dict['indices'])[outliers]
            database.make_explicit_split(f'failed_{split}_{energy_key}', torch.as_tensor(indices))


def make_held_out_splits(database, *, valid_size, test_size, seed):
    """Split ``database``'s unsplit frames into ``valid`` and, unless ``test_size`` is 0, ``test`` splits.

    Each size is a fraction of all those frames (:func:`alframework.tools.splits.split_counts`), less any frame
    training needs for its elements. The caller puts the rest in ``train``, or uses :func:`use_separate_test_set`.
    """
    import torch
    from alframework.tools.splits import keep_elements_in_training, random_split
    indices = np.asarray(database.arr_dict['indices'])
    parts = random_split(len(indices), test_size=test_size, valid_size=valid_size, seed=seed)
    _, valid, test = keep_elements_in_training(parts, np.asarray(database.arr_dict[database.species_key]))
    for name, positions in (('test', test), ('valid', valid)):
        if len(positions):
            database.make_explicit_split(name, torch.as_tensor(indices[positions]))


def use_separate_test_set(database, h5_test_dir, db_info, database_schema, species_key, energy_key,
                          quadrupole_key=None, stress_key=None, cell_key=None):
    """Train on all of ``database`` after its validation split, and test on the shards in ``h5_test_dir``.

    The test arrays get the same form as the cleaned training arrays: int64 species, per-atom
    energy, float32 values, packed quadrupoles, full stress tensors, and only the model's inputs and targets.
    They aren't filtered, so the test set is measured as it is.
    """
    from alframework.tools.label_hdf5 import check_external_test_set
    # The directories, then the files: a symbolic or hard link to a training shard is the same data.
    if database.directory is not None:
        check_external_test_set(database.directory, h5_test_dir)
    check_external_test_set(database.files, h5_test_dir)
    import torch
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB
    database_test = ALFPyAniDirectoryDB(directory=h5_test_dir, allow_unfound=True, quiet=False,
                                        seed=np.random.randint(1e9), **db_info, **database_schema)
    arrays = database_test.arr_dict
    arrays[species_key] = torch.as_tensor(arrays[species_key]).to(torch.int64)
    if energy_key + 'peratom' not in arrays:
        n_atoms = arrays[species_key].to(torch.bool).to(torch.int32).sum(dim=1)
        arrays[energy_key + 'peratom'] = torch.as_tensor(arrays[energy_key]) / n_atoms
    for key, value in list(arrays.items()):
        value = torch.as_tensor(value)
        arrays[key] = value.to(torch.float32) if value.dtype == torch.float64 else value
    if quadrupole_key is not None:
        arrays[quadrupole_key] = packed_quadrupoles(arrays[quadrupole_key], quadrupole_key)
    if stress_key is not None:
        full_stress_targets(arrays, stress_key, cell_key)
    for key in list(arrays):
        if key not in db_info['inputs'] and key not in db_info['targets'] and key != 'indices':
            del arrays[key]
    database_test.split_the_rest("test")
    database.split_the_rest("train")
    database.splits['test'] = database_test.splits['test']
    return database_test


def packed_quadrupoles(quadrupoles, quadrupole_key):
    """The stored quadrupoles, ``(frames, 3, 3)`` or those nine numbers in a row, as the ``(frames, 6)`` HIPPYNN's
    ``QuadrupoleNode`` is compared with: XX, YY, ZZ, XY, XZ, YZ of the traceless tensor.

    HIPPYNN predicts ``sum q (r r - r²/3)``. A tensor stored with its trace, ``sum q r r`` as ORCA and Q-Chem print it,
    has the same traceless part.
    """
    import torch

    quadrupoles = torch.as_tensor(quadrupoles)
    if tuple(quadrupoles.shape[1:]) not in ((3, 3), (9,)):
        raise ValueError(f'quadrupole_key {quadrupole_key!r} must name a tensor stored as (frames, 3, 3), or its nine '
                         f'components as (frames, 9); the dataset has shape {tuple(quadrupoles.shape)}.')
    tensors = quadrupoles.reshape(-1, 3, 3)
    trace = tensors.diagonal(dim1=1, dim2=2).sum(dim=1)
    tensors = tensors - torch.eye(3, dtype=tensors.dtype, device=tensors.device) * trace[:, None, None] / 3
    return tensors[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def full_stress_targets(arrays, stress_key, cell_key):
    """Replace the stored stress, ``(frames, 6)`` in ASE's Voigt order, with the ``(frames, 3, 3)`` tensor HIPPYNN's
    ``StressForceNode`` predicts.

    HIPPYNN divides the strain derivative by ``det(cell)`` rather than the volume, so a left-handed cell would flip the
    sign of the predicted stress; such frames are refused.
    """
    import torch
    from ase.stress import voigt_6_to_full_3x3_stress

    stress = torch.as_tensor(arrays[stress_key])
    if tuple(stress.shape[1:]) != (6,):
        raise ValueError(f'stress_key {stress_key!r} must name a stress stored as (frames, 6), in ASE\'s Voigt order; '
                         f'the dataset has shape {tuple(stress.shape)}.')
    left = int((torch.det(torch.as_tensor(arrays[cell_key]).double()) <= 0).sum())
    if left:
        raise ValueError(f'{left} of {len(stress)} frames have a left-handed or singular {cell_key!r}, so HIPPYNN would '
                         f'predict their stress with the wrong sign; train stress_key {stress_key!r} only on '
                         'right-handed cells.')
    arrays[stress_key] = torch.as_tensor(voigt_6_to_full_3x3_stress(stress.cpu().numpy()), dtype=stress.dtype)


def train_HIPNN_model_wrapper(arg_dict):
    return(train_HIPNN_model(**arg_dict))


def _ground_state_member_params(ML_config, h5_dir, model_path, current_training_id, gpus_per_node, h5_test_dir=None):
    general_configuration = ML_config.copy()
    n_models = general_configuration.pop('n_models')
    if isinstance(n_models, bool) or not isinstance(n_models, int) or n_models < 1:
        raise ValueError('n_models must be a positive integer.')
    if h5_test_dir is not None:
        if general_configuration.get('h5_test_dir') not in (None, h5_test_dir):
            raise ValueError('Conflicting h5_test_dir in task arguments and ML_config.')
        general_configuration['h5_test_dir'] = h5_test_dir
    params_list = [general_configuration.copy() for i in range(n_models)]
    for i,cur_dict in enumerate(params_list):
        cur_dict['model_dir'] = ensemble_training.member_directory(model_path.format(current_training_id), i)
        cur_dict['h5_train_dir'] = h5_dir
        cur_dict['from_multiprocessing_nGPU'] = gpus_per_node
    return params_list


def _ground_state_shards(ML_config, h5_dir, h5_path, current_h5_id):
    from alframework.tools.label_hdf5 import ev_units
    energy, forces, stress = (ML_config.get(key) for key in ('energy_key', 'force_key', 'stress_key'))
    others = [ML_config.get(key) for key in ('charges_key', 'dipole_key', 'quadrupole_key')]
    return ensemble_training.training_shards(h5_dir, h5_path, current_h5_id, targets=[energy, forces, stress, *others],
                                             required=ev_units(energy, forces, stress))


def require_finite_parameters(model):
    """Raise unless every parameter of a trained ``model`` is finite. HIPPYNN keeps a first epoch whose loss is NaN as
    the best one and still reports training complete, so a member that diverged at once would otherwise count as
    complete."""
    import torch

    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError('Training produced nonfinite model parameters')


def _ground_state_member_complete(model_dir):
    with open(model_dir + '/training_log.txt','r') as handle:
        log = handle.read()
    return len(re.findall('Training complete', log)) == 1


def _ground_state_member_child(params):
    train_HIPNN_model_wrapper(params)
    return _ground_state_member_complete(params['model_dir'])


def _training_gpu_width(count, gpus_per_node):
    """How many of the ``count`` visible GPUs training members share: all, or ``gpus_per_node`` if fewer."""
    width = min(count, int(gpus_per_node)) if gpus_per_node else count
    if width < 1:
        raise ValueError('Training GPU count must be positive.')
    return width


def _single_node_training_devices(ML_config, gpus_per_node):
    requested = str(ML_config.get('device_string', 'from_multiprocessing'))
    if requested.lower() == 'cpu':
        return ['cpu']
    import torch
    from alframework.tools.gpu import _cuda_device
    count = torch.cuda.device_count()
    if count < 1:
        raise RuntimeError('No GPU is visible for ensemble training; set device_string to cpu for CPU training.')
    if requested in ('from_multiprocessing','cuda','None'):
        return [f'cuda:{i}' for i in range(_training_gpu_width(count, gpus_per_node))]
    # Explicit ordinals are relative to the scheduler's visibility; never rewrite its masks.
    devices = [_cuda_device(value, count, None, True) for value in requested.split(',')]
    if len(set(devices)) != len(devices):
        raise ValueError('Training device ordinals must be distinct.')
    return devices


def validate_ground_state_training_config(ML_config, master_config=None):
    """Check the split fractions, the declared label units, the stress settings and the external test set when ALF
    starts, rather than in every member after the data is read."""
    from alframework.tools.splits import check_split_fractions
    test_size = 0 if ML_config.get('h5_test_dir') is not None else ML_config.get('test_size', .1)
    check_split_fractions(ML_config.get('valid_size', .1), test_size)
    from alframework.tools.label_hdf5 import require_ev_labels
    stress_key = ML_config.get('stress_key')
    require_ev_labels(master_config, ML_config.get('energy_key', 'energy'), ML_config.get('force_key', 'forces'),
                      "HIPPYNN training, whose models ALF's calculators and engines read in eV, eV/Å and eV/Å³,",
                      stress_dataset=stress_key)
    if stress_key is not None:
        if ML_config.get('cell_key') is None:
            raise ValueError(f'stress_key is {stress_key!r}, but cell_key is not set; stress is trained on periodic '
                             'cells, so set cell_key to the cell dataset ("cell").')
        properties = (master_config or {}).get('properties_list')
        if properties is not None:
            from alframework.tools.label_validation import require_stored_stress
            require_stored_stress(properties, stress_key, 'stress_key')
    test_dir = ML_config.get('h5_test_dir') or (master_config or {}).get('h5_test_dir')
    h5_dir = (master_config or {}).get('h5_dir')
    if test_dir is not None:
        from alframework.tools.label_hdf5 import check_external_test_set, validate_test_set_units
        if not Path(test_dir).is_dir():
            raise ValueError(f'h5_test_dir not found: {test_dir}')
        if h5_dir is not None:
            check_external_test_set(h5_dir, test_dir)
        validate_test_set_units(test_dir, ML_config.get('energy_key', 'energy'), ML_config.get('force_key', 'forces'),
                                stress_key)


@alf_task('ML', declares=('h5_read_workers', 'h5_read_max_inflight_bytes'),
          validate_config=validate_ground_state_training_config)
def train_HIPPYNN_ensemble_task(ML_config,h5_dir,model_path,current_training_id,gpus_per_node,remove_existing=False,h5_test_dir=None,
                                h5_path=None,current_h5_id=None):
    """Train a ground-state ensemble on one node, one member per GPU.

    The coordinator passes ``h5_path`` and ``current_h5_id``, and training waits until every shard it
    stored is visible on this node, so a stale directory listing can't silently leave one out.
    """
    ensemble_training.single_gpu_members(ML_config)
    if remove_existing:
        raise ValueError('remove_existing=True is unsafe for ensemble training; use a fresh model directory.')
    shards = _ground_state_shards(ML_config, h5_dir, h5_path, current_h5_id)
    params_list = _ground_state_member_params(ML_config, h5_dir, model_path, current_training_id,
                                            gpus_per_node, h5_test_dir)
    for member in params_list:
        member['shards'] = shards
    devices = _single_node_training_devices(ML_config, gpus_per_node)
    completed = ensemble_training.run_members_in_slots(_ground_state_member_child, params_list, devices)
    from alframework.tools.label_sources import write_label_sources
    write_label_sources(model_path.format(current_training_id), shards=shards)
    return(completed, current_training_id)




def trained_energy_key(model):
    """The db_name of a member's system energy, as ALF's trainer named it.

    The trainer names the energy by ``energy_key`` (``"energy"`` by default) and adds ``<energy_key>peratom``, so a
    member trained with another key has exactly one output with that per-atom sibling.
    """
    names = [node.db_name for node in model.nodes_to_compute if node.db_name]
    if 'energy' in names:
        return 'energy'
    candidates = sorted({name for name in names if f'{name}peratom' in names})
    if len(candidates) != 1:
        raise ValueError(f"Can't tell which output of this HIPPYNN model is its energy (outputs: {names}); "
                         f"pass energy_key.")
    return candidates[0]


def warn_without_reference_energy(model, member_directory):
    """Warn if ``model`` is a ground-state member that ALF trained without its reference energies.

    Before ALF kept the per-species reference energies in the energy head, a member trained with
    ``first_is_interacting`` dropped them, so its energies are offset by a composition-dependent constant. Its
    forces are unaffected.
    """
    import warnings

    outputs = getattr(model, 'nodes_to_compute', None)
    if not outputs:
        return
    from hippynn.graphs import get_subgraph
    if any(node.name == 'node_HEnergy' and getattr(node.torch_module, 'first_is_interacting', False)
           for node in get_subgraph(outputs)):
        warnings.warn(f'The HIPPYNN member in {member_directory} was trained with first_is_interacting by an ALF '
                      f'version that dropped its per-species reference energies, so its energies are offset by a '
                      f'composition-dependent constant (its forces are not). Retrain it to get total energies.',
                      stacklevel=3)


def load_hippynn_checkpoint_model(member_directory):
    """The trained graph of one ``model-*`` member, from its ``best_checkpoint.pt``, on the CPU."""
    member_directory = os.path.abspath(member_directory)
    bundle = compat.load_checkpoint(os.path.join(member_directory, 'experiment_structure.pt'),
                                    os.path.join(member_directory, 'best_checkpoint.pt'), map_location="cpu")
    return bundle["training_modules"].model


def hippynn_ase_calculator(energy_node, device):
    """HIPPYNN's ASE calculator for ``energy_node``, in eV and float32, on ``device``."""
    import torch
    calc = compat.HippynnCalculator(energy_node, en_unit=units.eV)
    calc.to(torch.float32)
    calc.to(torch.device(device))
    return calc


def HIPNN_ASE_calculator(HIPNN_model_directory,energy_key=None,device="cuda:0"):
    """HIPPYNN's ASE calculator for one member. ``energy_key`` defaults to the key the member was trained with."""
    model = load_hippynn_checkpoint_model(HIPNN_model_directory)
    warn_without_reference_energy(model, HIPNN_model_directory)
    return hippynn_ase_calculator(model.unique_node_from_name(energy_key or trained_energy_key(model)), device)


def HIPNN_ASE_load_ensemble(HIPNN_ensemble_directory,device="cuda:0"):
    model_list = []
    # Sorted, so member order is deterministic and matches the batched loader.
    for cur_dir in sorted(glob.glob(HIPNN_ensemble_directory + '/model-*/')):
        model_list.append(HIPNN_ASE_calculator(cur_dir,device=device))
    return(model_list)


# ---------------------------------------------------------------------------------------------
# Batched ensemble inference for batched dynamics engines (sampler ``batched_calculator``).
#
# ``load_hippynn_batched_ensemble`` loads the ``model-*`` members written by
# ``train_HIPPYNN_ensemble_task`` and evaluates many structures of different sizes together:
# one padded forward pass per member. Evaluator contract (used by
# ``alframework.samplers.engines.torchsim.TorchSimEngine``):
#
#     energies, forces = evaluator.evaluate(numbers, positions, cells, pbc, counts)
#
# Inputs are packed (unpadded) torch tensors: ``numbers`` [atoms], ``positions`` [atoms, 3] in
# Angstrom, ``cells`` [systems, 3, 3] in ASE's row-vector convention, ``pbc`` [3] shared by the
# batch, and ``counts`` the atoms per system. Outputs are unbiased per-member ``energies``
# [models, systems] in eV and ``forces`` [models, atoms, 3] in eV/Angstrom, in input atom order.
# No UDD, well potential, or thresholds are applied.
#
# Molecular checkpoints evaluate nonperiodic systems. For fully periodic systems, both molecular
# and periodic-trained checkpoints are fed periodic pairs from outside the graph, as HIPPYNN's
# own ASE calculator does, so results match ``HIPNN_ASE_load_ensemble``. The pairs are shared by all members and
# kept, Verlet-style, until an atom has moved more than half of ``pair_skin`` (or the batch's atoms
# or cells change). Mixed periodicity is not supported. Members are loaded from absolute paths,
# without changing the working directory.
#
# ``hippynn_kernel`` selects HIPPYNN's custom kernels (process-wide). The default, ``"auto"``, is
# HIPPYNN's own: the fastest implementation available (Triton on ROCm, which also uses far less
# memory for batches than the pytorch kernels).
# ---------------------------------------------------------------------------------------------

def _validate_batched_options(options):
    if type(options.get("compile_networks", False)) is not bool:
        raise ValueError(f"compile_networks must be true or false, got {options['compile_networks']!r}.")
    if options.get("warn_low_distances") is not None and type(options["warn_low_distances"]) is not bool:
        raise ValueError(f"warn_low_distances must be true, false or null, got {options['warn_low_distances']!r}.")


def load_hippynn_batched_ensemble(model_directory, device="cuda:0", energy_key=None, force_key="forces",
                                  hippynn_kernel="auto", pair_skin=1.0, neighbor_backend="auto",
                                  compile_networks=False, warn_low_distances=None):
    """Load a HIPPYNN ensemble for batched evaluation (``batched_calculator`` loader).

    ``hippynn_kernel`` and ``pair_skin`` (Angstrom) can be set through the sampler's
    ``batched_calculator_options``. A zero ``pair_skin`` rebuilds the shared list at every evaluation.
    ``neighbor_backend`` names the search that builds the shared list, from ALF's batched neighbor searches
    (:func:`alframework.tools.geometry.neighbor_search`): ``"auto"`` (default) for the fastest on-device one
    installed, ALCHEMI's cell list on NVIDIA GPUs or else TorchSim's linked cell, and ASE without TorchSim;
    ``"ase"`` or ``"vesin"`` one system at a time on the CPU; or TorchSim's ``"torch_linked_cell"`` or
    ``"torch_n2"``, or ``"alchemiops"`` on NVIDIA GPUs, by name. Every one finds the same pairs. ``"auto"`` never
    uses Vesin, whose thread pool can hang a forked process at exit on systems that add exit hooks to every process.
    ``compile_networks=True`` compiles the members' networks with ``torch.compile`` at the first evaluation, which then
    takes longer. ``warn_low_distances`` controls the standard sensitivity layers' warning for this evaluator,
    independently of compilation. Its default, ``None``, follows HIPPYNN's setting.

    ``energy_key`` defaults to the key each member was trained with. Forces come from the output named
    ``force_key``, or, for a member without one, from the gradient of its energy.
    """
    return HippynnBatchedEnsemble(model_directory, device=device, energy_key=energy_key, force_key=force_key,
                                  hippynn_kernel=hippynn_kernel, pair_skin=pair_skin, neighbor_backend=neighbor_backend,
                                  compile_networks=compile_networks, warn_low_distances=warn_low_distances)


load_hippynn_batched_ensemble.validate_settings = _validate_batched_options


def _load_member(member_directory, device):
    # Absolute paths: no process-wide chdir, so concurrent loads in one process are safe.
    structure, state = compat.load_saved_tensors(os.path.join(member_directory, "experiment_structure.pt"),
                                                 os.path.join(member_directory, "best_model.pt"), map_location=device)
    model = structure["training_modules"].model
    model.load_state_dict(state)
    return _without_strain(model)


def _without_strain(model):
    """``model``, with the strain of stress training removed in place, so that its energy reads the positions and cell.

    A member trained on stress scales its positions and cell by a strain (HIPPYNN's ``StrainInducer``) that only
    training differentiates. The batched evaluator and the NTK adapters take their own derivatives, and copy the
    energy graph to replace its pair finder or to call it functionally, so they need the energy of the inputs
    themselves. (HIPPYNN's ASE and LAMMPS interfaces rebuild the graph from the energy and need nothing.) The
    member's stored strain derivatives (its trained force and stress outputs) can't be computed afterward;
    ``_forces`` takes the energy's gradient instead.
    """
    from hippynn.graphs import get_subgraph, replace_node
    from hippynn.graphs.nodes.physics import StrainInducer

    for node in get_subgraph(model.nodes_to_compute):
        if isinstance(node, StrainInducer):
            positions, cell = node.parents
            replace_node(node.strained_coordinates, positions)
            replace_node(node.strained_cell, cell)
    return model


def _target(model, key):
    matches = [node for node in model.nodes_to_compute if node.db_name == key]
    if len(matches) != 1:
        raise ValueError(f"HIPPYNN checkpoint must have exactly one output with db_name {key!r}.")
    return matches[0]


def _inference_gradient_node():
    """HIPPYNN's GradientNode without the graph of the gradient itself, which only training on forces differentiates
    and which takes several times the memory of the rest of an evaluation."""
    import torch
    from hippynn.graphs.nodes.physics import GradientNode
    from hippynn.layers.physics import Gradient

    class InferenceGradient(Gradient):
        def forward(self, energies, positions):
            return self.sign * torch.autograd.grad(energies.sum(), positions)[0]

    class InferenceGradientNode(GradientNode):
        auto_module_class = InferenceGradient

    return InferenceGradientNode


def _forces(model, energy, key):
    """Keep the member's named force output unless it is the standard negative position gradient or the
    strain derivative of stress training (see ``_without_strain``)."""
    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes import physics
    from hippynn.graphs.nodes.inputs import PositionsNode
    from hippynn.layers.physics import Gradient

    positions = None
    # Energy-only checkpoints can have several unnamed outputs, including regularization terms.
    if key is not None and any(node.db_name == key for node in model.nodes_to_compute):
        forces = _target(model, key)
        source = forces.parents[0] if forces.parents else None
        # A custom forward method or hook can change even an otherwise standard gradient.
        module = forces.torch_module if type(forces) is physics.GradientNode else None
        if (type(module) is Gradient and "forward" not in vars(module)
                and not module._forward_pre_hooks and not module._forward_hooks
                and forces.sign == module.sign == -1 and source is energy.main_output
                and isinstance(forces.parents[1], PositionsNode)):
            positions = forces.parents[1]
        elif not isinstance(source, physics.StressForceNode):
            return forces

    if positions is None:
        positions = find_unique_relative(energy, PositionsNode)
    return _inference_gradient_node()("alf_forces", (energy, positions), sign=-1)


# Graph inputs that carry externally found pairs, by name.
PAIR_INPUTS = ("pair_first", "pair_second", "pair_shifts")


def _padded_external_neighbor_indexer():
    """HIPPYNN's ExternalNeighborIndexer for a padded batch of several systems.

    HIPPYNN's own accepts one system, applies its cell to integer shifts and drops the pairs past the cutoff. Here
    the shifts are already Cartesian, each pair carrying its own system's cell, the indices count the batch's real
    atoms, and every pair given is within the cutoff (see ``_pairs_within``).
    """
    from hippynn.graphs.nodes.pairs import ExternalNeighborIndexer
    from hippynn.layers.pairs.indexing import ExternalNeighbors

    class PaddedExternalNeighbors(ExternalNeighbors):
        def forward(self, coordinates, real_atoms, shifts, cell, pair_first, pair_second):
            atom_coordinates = coordinates.reshape(-1, 3)[real_atoms]
            # The forces differentiate these gathers, and index_select's backward pass is cheaper than indexing's.
            paircoord = atom_coordinates.index_select(0, pair_second) - atom_coordinates.index_select(0, pair_first) \
                + shifts.to(coordinates.dtype)
            return paircoord.norm(dim=1), pair_first, pair_second, paircoord

    class PaddedExternalNeighborIndexer(ExternalNeighborIndexer):
        auto_module_class = PaddedExternalNeighbors

    return PaddedExternalNeighborIndexer


def _member_graph(model, energy_key, force_key, periodic):
    """Return (GraphModule computing energy and forces, pair cutoff or None).

    A periodic graph takes its pairs as inputs (``PAIR_INPUTS``), found within the returned cutoff.
    Nonperiodic graphs retain their own pair finders.
    """
    from hippynn.graphs import GraphModule, copy_subgraph, find_relatives, find_unique_relative, get_subgraph, \
        replace_node
    from hippynn.graphs.nodes.base import InputNode
    from hippynn.graphs.nodes.inputs import CellNode, PositionsNode, SpeciesNode
    from hippynn.graphs.nodes.pairs import PairFilter
    from hippynn.graphs.nodes.tags import AtomIndexer, PairIndexer

    energy = _target(model, energy_key or trained_energy_key(model))
    outputs = [energy, _forces(model, energy, force_key)]
    trained_cell = any(isinstance(node, CellNode) for node in model.input_nodes)
    if trained_cell and not periodic:
        raise ValueError("This HIPPYNN checkpoint was trained with a cell and requires fully periodic systems.")
    if not periodic:
        return GraphModule(list(model.input_nodes), outputs), None
    why = "Building a periodic batched HIPPYNN evaluator"
    # Match HIPPYNN's ASE conversion: periodic checkpoints can contain SparsePairIndexer (or other
    # PairIndexer subclasses), while molecular checkpoints contain OpenPairIndexer.
    pair_indexers = [node for node in get_subgraph(outputs) if isinstance(node, PairIndexer)]
    if not pair_indexers:
        return GraphModule(list(model.input_nodes), outputs), None
    outputs, subgraph = copy_subgraph(outputs, assume_inputed=pair_indexers)
    copied_pairs = find_relatives(outputs, lambda node: node in subgraph and isinstance(node, PairIndexer),
                                  why_desc=why)
    species = find_unique_relative(outputs, lambda node: node in subgraph and isinstance(node, SpeciesNode),
                                   why_desc=why)
    positions = find_unique_relative(outputs, lambda node: node in subgraph and isinstance(node, PositionsNode),
                                     why_desc=why)
    indexer = find_unique_relative(species, lambda node: node in subgraph and isinstance(node, AtomIndexer),
                                   why_desc=why)
    cutoff = max(pairs.dist_hard_max for pairs in copied_pairs)
    # Keep a copied cell input if another part of the energy/force graph still needs it. Pair-only
    # dependencies are pruned by copy_subgraph, just as in HIPPYNN's ASE graph conversion.
    cells = [node for node in subgraph if isinstance(node, CellNode)]
    cell = find_unique_relative(outputs, lambda node: node in cells, why_desc=why) if cells else \
        CellNode("cell", db_name="cell")
    first, second, shifts = (InputNode(name) for name in PAIR_INPUTS)
    external = _padded_external_neighbor_indexer()(
        "external_neighbors", (positions, indexer.real_atoms, shifts, cell, first, second), hard_dist_cutoff=cutoff)
    for pairs in copied_pairs:
        # As HIPPYNN's ASE calculator does: shorter cutoffs filter the longest one's pairs.
        replacement = external if pairs.dist_hard_max == cutoff else \
            PairFilter(pairs.name, (external,), dist_hard_max=pairs.dist_hard_max)
        replace_node(pairs, replacement, disconnect_old=True)
    # A member trained with electrostatics has its cutoff in a tensor, which equals no other member's as a dict key.
    return GraphModule([species, positions, cell, first, second, shifts], outputs), float(cutoff)


def _pairs_within(cutoff, positions, first, second, shifts):
    """The pairs of ``VerletPairs.get`` that are within ``cutoff`` at these positions."""
    import torch
    within = torch.nonzero((positions[second] - positions[first] + shifts).norm(dim=1) < cutoff).squeeze(1)
    return first[within], second[within], shifts[within]


class _PeriodicNeighbors(NamedTuple):
    """The pair arrays and the geometry that establishes their range of validity."""
    counts: tuple[int, ...]
    numbers: Any
    positions: Any
    cells: Any
    pairs: tuple
    close_pairs: tuple


class VerletPairs:
    """Periodic pairs of a packed batch within ``cutoff + skin``, shared by all members.

    The list is rebuilt when the batch's atoms, counts, or cells change, or once any atom has moved
    more than ``skin / 2`` since it was built; until then it still holds every pair within ``cutoff``.
    """

    def __init__(self, cutoff, skin, device, backend="auto"):
        if not skin >= 0:
            raise ValueError(f"pair_skin must be a non-negative distance; received {skin!r}.")
        self.cutoff, self.skin, self.device = float(cutoff), float(skin), device
        self.backend = backend
        self.builds = 0
        self._entry = None

    def get(self, numbers, positions, cells, counts):
        # Keep using the entry we checked, even if another sampler rebuilds the list.
        entry = self._entry
        if self.skin == 0 or not self._covers(entry, numbers, positions, cells, counts):
            entry = self._build(numbers, positions, cells, counts)
        return entry.pairs

    def minimum_distances(self, numbers, positions, cells, counts):
        """Each system's minimum interatomic distance, as ``geometry.batched_minimum_distances`` gives it, without
        another search. ``None`` when the list doesn't cover these atoms; only ``get`` rebuilds it."""
        from alframework.tools.geometry import SEARCH_RADIUS, shortest_pair_distances
        entry = self._entry
        if not self._covers(entry, numbers, positions, cells, counts):
            return None
        distances = shortest_pair_distances(positions.double(), *entry.close_pairs, len(counts))
        # Past this radius, a closer pair could be missing from the list.
        return distances.masked_fill(distances >= min(self.cutoff, SEARCH_RADIUS), float("inf"))

    def _covers(self, entry, numbers, positions, cells, counts):
        """Whether the list still holds every pair of these atoms within ``cutoff``."""
        import torch
        return (entry is not None and tuple(int(count) for count in counts) == entry.counts
                and torch.equal(numbers, entry.numbers) and torch.equal(cells, entry.cells)
                and bool((positions - entry.positions).norm(dim=1).max() <= 0.5 * self.skin))

    def _build(self, numbers, positions, cells, counts):
        import torch
        from alframework.tools.geometry import SEARCH_RADIUS, neighbor_search
        # The search ALF's batched code shares (alframework.tools.geometry); "auto" without TorchSim uses ASE.
        search = neighbor_search(self.backend) or neighbor_search("ase")
        points, boxes = positions.detach().double(), cells.detach().double()
        system_idx = torch.repeat_interleave(torch.arange(len(counts), device=points.device),
                                             torch.as_tensor(counts, device=points.device))
        pbc = torch.ones((len(counts), 3), dtype=torch.bool, device=points.device)
        (first, second), systems, cell_shifts = search(points, boxes, pbc, self.cutoff + self.skin, system_idx)
        shifts = torch.einsum("pi,pij->pj", cell_shifts.to(boxes.dtype), boxes[systems])
        pairs = (first.to(self.device, torch.long), second.to(self.device, torch.long),
                 shifts.to(self.device, torch.float32))
        # The few pairs that can come within SEARCH_RADIUS before the next rebuild, for minimum_distances.
        close = (points[second] - points[first] + shifts).norm(dim=1) < SEARCH_RADIUS + self.skin
        close_pairs = (first[close], second[close], shifts[close], systems[close])
        # A failed allocation leaves the previous list and its geometry intact.
        entry = _PeriodicNeighbors(tuple(int(count) for count in counts), numbers.detach().clone(),
                                   positions.detach().clone(), cells.detach().clone(), pairs, close_pairs)
        self._entry = entry
        self.builds += 1
        return entry


class HippynnBatchedEnsemble:
    """Padded batched evaluation of HIPPYNN ensemble members on one device.

    Members are evaluated one after another, in ``model-*`` directory order, each on the
    whole batch. (``hippynn.graphs.make_ensemble`` does not preserve member order.) Periodic
    neighbors are built once per batch rebuild (see ``VerletPairs``), and members with the same
    cutoff share one selection of them per evaluation.
    """

    def __init__(self, model_directory, device="cuda:0", energy_key=None, force_key="forces",
                 hippynn_kernel="auto", pair_skin=1.0, neighbor_backend="auto", compile_networks=False,
                 warn_low_distances=None, *, _member=None):
        _validate_batched_options(dict(compile_networks=compile_networks, warn_low_distances=warn_low_distances))
        if _member is not None and (compile_networks or warn_low_distances is not None):
            raise ValueError("compile_networks and warn_low_distances require a privately loaded ensemble.")
        import torch
        if compile_networks and not (callable(getattr(torch.nn.Module, "compile", None))
                                     and callable(getattr(getattr(torch, "compiler", None), "disable", None))):
            raise RuntimeError("compile_networks needs PyTorch with Module.compile and torch.compiler.disable. "
                               "Set compile_networks to false or update PyTorch.")
        with compat.kernel_lock:
            compat.select_kernels(hippynn_kernel)
        self.compile_networks = compile_networks
        self._compiled_networks = set()
        self.pair_skin = pair_skin
        from alframework.tools.geometry import neighbor_search
        neighbor_search(neighbor_backend)  # check the name, and that its library is installed, now
        self.neighbor_backend = neighbor_backend
        self.pairs = None  # VerletPairs, once a periodic graph is built
        self.device = torch.device(device)
        self.energy_key, self.force_key = energy_key, force_key
        if _member is None:
            directories = sorted(glob.glob(os.path.join(str(model_directory), "model-*/")))
            if not directories:
                raise ValueError(f"No model-* members in {model_directory}.")
            # Forces need no parameter gradients, and without them an evaluation keeps fewer arrays.
            self._members = [_load_member(directory, self.device).requires_grad_(False) for directory in directories]
            for directory, member in zip(directories, self._members):
                warn_without_reference_energy(member, directory)
                if warn_low_distances is not None:
                    compat.set_distance_warning(member, warn_low_distances)
        else:
            self._members = [_member.to(self.device)]
        self.n_models = len(self._members)
        self._species_mask = compat.species_mask(*self._members)
        self._graphs = {}

    def _member_graphs(self, periodic):
        if periodic not in self._graphs:
            from hippynn.graphs.nodes.inputs import CellNode, PositionsNode, SpeciesNode
            from hippynn.networks.hipnn import Hipnn
            graphs = []
            for model in self._members:
                graph, cutoff = _member_graph(model, self.energy_key, self.force_key, periodic)
                graph.to(self.device)
                graph.eval()
                if self.compile_networks:
                    # Only the networks: the number of real atoms, found around them, depends on the data. Members of
                    # one architecture share the compiled code, and dynamic shapes keep it as the batch changes.
                    networks = [module for module in graph.modules() if isinstance(module, Hipnn)]
                    if not networks:
                        raise ValueError("compile_networks needs members with a HIP-NN network; set it to false.")
                    for network in networks:
                        # Periodic and molecular graphs can share the same network.
                        if network not in self._compiled_networks:
                            network.compile(dynamic=True)
                            self._compiled_networks.add(network)
                kinds = []
                for node in graph.input_nodes:
                    kind = node.name if node.name in PAIR_INPUTS else next(
                        name for cls, name in ((SpeciesNode, "species"), (PositionsNode, "positions"),
                                               (CellNode, "cell")) if isinstance(node, cls))
                    kinds.append(kind)
                graphs.append((graph, kinds, cutoff))
            cutoffs = [cutoff for _, _, cutoff in graphs if cutoff is not None]
            if cutoffs:
                self.pairs = VerletPairs(max(cutoffs), self.pair_skin, self.device, self.neighbor_backend)
            self._graphs[periodic] = graphs
        return self._graphs[periodic]

    def evaluate(self, numbers, positions, cells, pbc, counts, *, required_periodic=None):
        import torch
        if pbc is None:
            raise ValueError("Supply the periodic boundary flags for the HIPPYNN batch.")
        numbers = numbers.to(self.device, torch.long)
        periodic = compat.validate_species(numbers, self._species_mask, pbc, required_periodic=required_periodic)
        counts_tensor = torch.as_tensor(counts, device=self.device)
        n_systems, max_atoms = len(counts), int(max(counts))
        mask = torch.arange(max_atoms, device=self.device).unsqueeze(0) < counts_tensor.unsqueeze(1)
        species = torch.zeros((n_systems, max_atoms), dtype=torch.long, device=self.device)
        coordinates = torch.zeros((n_systems, max_atoms, 3), dtype=torch.float32, device=self.device)
        single_positions = positions.detach().to(self.device, torch.float32)
        species[mask] = numbers
        coordinates[mask] = single_positions
        values = {"species": species, "cell": cells.detach().to(self.device, torch.float32)}
        with compat.kernel_lock:
            graphs = self._member_graphs(periodic)
        pairs = {None: ()}  # by cutoff
        cutoffs = {cutoff for _, _, cutoff in graphs} - {None}
        if cutoffs:
            listed = self.pairs.get(numbers, positions.detach().to(self.device),
                                    cells.detach().to(self.device), counts)
            pairs.update({cutoff: _pairs_within(cutoff, single_positions, *listed) for cutoff in cutoffs})
        energies, forces = [], []
        kernels = compat.keep_kernels_uncompiled() if self.compile_networks else compat.kernel_lock
        with kernels, torch.enable_grad():
            for graph, kinds, cutoff in graphs:
                values.update(zip(PAIR_INPUTS, pairs[cutoff]))
                # Forces are autograd derivatives with respect to the coordinates input.
                values["positions"] = coordinates.clone().requires_grad_(True)
                energy, force = graph(*(values[kind] for kind in kinds))
                energies.append(energy.detach().reshape(n_systems))
                forces.append(force.detach().reshape(n_systems, max_atoms, 3)[mask])
        return torch.stack(energies), torch.stack(forces)

    def minimum_distances(self, numbers, positions, cells, counts):
        """Each fully periodic system's minimum interatomic distance from the members' shared pair list, or ``None``
        when there is no list that covers these atoms (see ``VerletPairs.minimum_distances``)."""
        if self.pairs is None:
            return None
        return self.pairs.minimum_distances(numbers.to(self.device), positions.detach().to(self.device),
                                            cells.detach().to(self.device), counts)


def _member_composition(directory):
    """Read a member's composition or supported elements from its small file.

    Older models only recorded composition in the training summary.
    """
    composition = directory / 'member_composition.json'
    if composition.exists():
        return json.loads(composition.read_text())
    return json.loads((directory / 'training_summary.json').read_text())['data']


def load_hippynn_excited_state_ensemble(model_directory, device, properties_list, hippynn_kernel="auto"):
    """Load molecular state heads in physical eV and eV/Angstrom units."""
    return HippynnExcitedStateEnsemble(model_directory, device, properties_list, hippynn_kernel)


class HippynnExcitedStateEnsemble:
    """Ordered member/state/system predictions; packed forces keep caller atom order."""

    def __init__(self, model_directory, device, properties_list, hippynn_kernel="auto"):
        import torch
        from hippynn.graphs import GraphModule
        from hippynn.graphs.nodes.inputs import SpeciesNode, PositionsNode
        self.state_table = validate_excited_state_training_properties(properties_list)
        self.n_states = len(self.state_table)
        self.device = torch.device(device)
        with compat.kernel_lock:
            compat.select_kernels(hippynn_kernel)
        self.hippynn_kernel = hippynn_kernel
        self._graphs = []
        self._composition = None
        self._mixed = None
        self._scales = []
        for row in self.state_table:
            scales = [float(properties_list[row[key]][2]) if len(properties_list[row[key]]) > 2 else 1.
                      for key in ('energy_key', 'force_key')]
            if any(not math.isfinite(s) or s <= 0 for s in scales):
                raise ValueError('Excited-state inference requires finite positive property scales')
            self._scales.append(scales)
        directories = sorted(Path(model_directory).glob('model-*/'))
        if not directories:
            raise ValueError(f'No model-* members in {model_directory}')
        for directory in directories:
            metadata = _member_composition(directory)
            composition = sorted(metadata['atomic_numbers'])
            mixed = metadata.get('mixed_molecules', False)
            if self._composition is not None and (self._composition != composition or mixed != self._mixed):
                raise ValueError('Ensemble members disagree on molecular composition')
            self._composition = composition
            self._mixed = mixed
            model = _load_member(str(directory.resolve()), self.device)
            outputs = [_target(model, row[key]) for key in ('energy_db_name', 'force_db_name')
                       for row in self.state_table]
            kinds = []
            for node in model.input_nodes:
                if isinstance(node, SpeciesNode):
                    kinds.append('species')
                elif isinstance(node, PositionsNode):
                    kinds.append('positions')
                else:
                    raise ValueError('Excited-state inference supports nonperiodic species/positions graphs only')
            graph = GraphModule(model.input_nodes, outputs).to(self.device)
            graph.eval()
            self._graphs.append((graph, kinds))
        self.n_models = len(self._graphs)
        # Runtime inputs must already match this composition. Check it against the graphs once.
        compat.validate_species(torch.as_tensor(self._composition, device=self.device, dtype=torch.long),
                                compat.species_mask(*(graph for graph, _ in self._graphs)))

    def evaluate_states(self, numbers, positions, cells, pbc, counts):
        """Return tensors E[M,K,S], F[M,K,atoms,3], without changing input order."""
        import torch
        if bool(torch.as_tensor(pbc).any()):
            raise ValueError('Excited-state inference supports nonperiodic molecules only')
        if not counts or min(counts) < 1:
            raise ValueError('Excited-state inference requires nonempty molecules')
        if not self._mixed and any(int(n) != len(self._composition) for n in counts):
            raise ValueError('Excited-state inference requires the trained molecular composition')
        numbers = torch.as_tensor(numbers, device=self.device, dtype=torch.long)
        positions = torch.as_tensor(positions, device=self.device)
        if numbers.shape != (sum(counts),) or positions.shape != (sum(counts), 3):
            raise ValueError('Invalid packed species/positions shape')
        if not bool(torch.isfinite(positions).all()):
            raise ValueError('Nonfinite molecular positions')
        if self._mixed and not bool(torch.isin(numbers, torch.as_tensor(self._composition, device=self.device)).all()):
            raise ValueError('Molecule contains elements absent from training')
        if not self._mixed and any(sorted(row) != self._composition
                                   for row in numbers.reshape(len(counts), counts[0]).cpu().tolist()):
            raise ValueError('Molecule differs from trained composition')
        batch, width = len(counts), max(counts)
        mask = torch.arange(width, device=self.device)[None, :] < torch.as_tensor(counts, device=self.device)[:, None]
        species = torch.zeros((batch, width), dtype=torch.long, device=self.device)
        species[mask] = numbers
        energies, forces = [], []
        for graph, kinds in self._graphs:
            dtype = next(p.dtype for p in graph.parameters() if p.is_floating_point())
            coordinates = torch.zeros((batch, width, 3), dtype=dtype, device=self.device)
            coordinates[mask] = positions.detach().to(dtype)
            values = dict(species=species, positions=coordinates.requires_grad_(True))
            with compat.kernel_lock, torch.enable_grad():
                outputs = graph(*(values[k] for k in kinds))
            energy = torch.stack([outputs[k].reshape(batch) / self._scales[k][0]
                                  for k in range(self.n_states)])
            force = torch.stack([outputs[self.n_states+k].reshape(batch, width, 3)[mask] / self._scales[k][1]
                                 for k in range(self.n_states)])
            if not bool(torch.isfinite(energy).all() and torch.isfinite(force).all()):
                raise FloatingPointError('Nonfinite excited-state prediction')
            energies.append(energy.detach()); forces.append(force.detach())
        return torch.stack(energies), torch.stack(forces)

    def predict_states(self, atoms_list):
        """Return state_energies[M,K,S] and a list of state_forces[M,K,atoms_i,3]."""
        import torch
        from alframework.tools.atom_order import validated_atom_ids
        if not atoms_list:
            raise ValueError('State prediction requires at least one molecule')
        for atoms in atoms_list:
            if TOPOLOGY_ATOM_IDS in atoms.arrays:
                validated_atom_ids(atoms.arrays[TOPOLOGY_ATOM_IDS], len(atoms))
        counts = [len(a) for a in atoms_list]
        energies, forces = self.evaluate_states(
            torch.as_tensor(np.concatenate([a.numbers for a in atoms_list])),
            torch.as_tensor(np.concatenate([a.positions for a in atoms_list])),
            None, np.stack([a.pbc for a in atoms_list]), counts)
        offsets = np.cumsum([0, *counts])
        return dict(state_energies=energies.cpu().numpy(),
                    state_forces=[forces[:, :, start:end].cpu().numpy()
                                  for start, end in zip(offsets[:-1], offsets[1:])])


# Multi-state molecular training. Ground-state entry points above are unchanged.

def validate_excited_state_training_properties(
    properties_list: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Validate flattened state targets and their HDF5 storage schemas."""

    state_table = derive_state_property_table(
        dict(properties_list or {}),
        require_forces=True,
    )
    database_names: list[str] = []
    for row in state_table:
        energy_schema = properties_list[str(row["energy_key"])]
        force_schema = properties_list[str(row["force_key"])]
        if len(energy_schema) < 2 or str(energy_schema[1]).lower() != "system":
            raise ValueError(
                f"{row['energy_key']} must be a system property in "
                "properties_list."
            )
        if len(force_schema) < 2 or str(force_schema[1]).lower() != "atomic":
            raise ValueError(
                f"{row['force_key']} must be an atomic property in "
                "properties_list."
            )
        database_names.extend(
            [str(row["energy_db_name"]), str(row["force_db_name"])]
        )
    gap_table = derive_gap_property_table(properties_list)
    database_names.extend(str(row["gap_db_name"]) for row in gap_table)
    if any(not name for name in database_names):
        raise ValueError("Excited-state HDF5 database names cannot be empty.")
    if len(database_names) != len(set(database_names)):
        raise ValueError(
            "Every excited-state energy, force, and gap requires a unique "
            "HDF5 database name."
        )
    return state_table


def validate_excited_state_training_config(
    ML_config: dict[str, Any],
    properties_list: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Validate the supported multi-state training contract."""

    config = dict(ML_config or {})
    from alframework.ml_interfaces.hippynn.lightning import option_setting
    for option in ("shared_training_data", "stream_final_evaluation"):
        option_setting(config.get(option), option)
    state_table = validate_excited_state_training_properties(properties_list)
    n_models = int(config.get("n_models", 0))
    if n_models < 1:
        raise ValueError("n_models must be a positive integer.")

    cell_key = config.get("cell_key")
    if cell_key not in {None, "None"}:
        raise ValueError(
            "Excited-state HIPPYNN training currently supports only "
            "nonperiodic data; cell_key must be null."
        )
    if config.get("stress_key") is not None:
        raise ValueError(
            f"stress_key is {config['stress_key']!r}, but excited-state HIPPYNN training supports only "
            "nonperiodic data, which has no stress; remove stress_key."
        )
    if not bool(config.get("train_forces", True)):
        raise ValueError(
            "Excited-state HIPPYNN training requires train_forces=true."
        )
    if not bool(config.get("export_force_gradients", True)):
        raise ValueError(
            "Excited-state checkpoints require export_force_gradients=true "
            "so every F# node is available to sampling."
        )

    from alframework.tools.splits import split_settings
    split_settings(config.get("split"), len(state_table))

    gap_config = config.get("gap_targets")
    if gap_config is not None and not isinstance(gap_config, dict):
        raise TypeError("gap_targets must be a dictionary when provided.")
    gap_options = dict(gap_config or {})
    gap_enabled = bool(gap_options.get("enabled", False))
    gap_mode = str(gap_options.get("mode", "derived")).strip().lower()
    if gap_mode != "derived":
        raise ValueError(
            "gap_targets.mode must be 'derived'; independent gap heads are "
            "not supported."
        )
    gap_weight = float(gap_options.get("weight", 1.0))
    if not np.isfinite(gap_weight) or gap_weight < 0:
        raise ValueError("gap_targets.weight must be finite and nonnegative.")
    configured_gaps = derive_gap_property_table(
        properties_list,
        gap_config=gap_options,
        require_properties=gap_enabled,
    )
    if gap_enabled and not configured_gaps:
        raise ValueError(
            "Enabled gap targets require at least one dE# property in "
            "properties_list."
        )

    exports = config.get("exports")
    if exports is not None:
        if not isinstance(exports, dict):
            raise TypeError("exports must be a dictionary when provided.")
        if bool(exports.get("csv", False)):
            raise ValueError(
                "CSV prediction export is not supported by the isolated "
                "excited-state trainer; PDF and PNG plots are supported."
            )

    network_choice = int(config.get("network_choice", 1))
    if network_choice not in {0, 1}:
        raise ValueError(
            "network_choice must be 0 (HipNN) or 1 (HipHopNN)."
        )
    if str(config.get("optimizer", "AdamW")).lower() != "adamw":
        raise ValueError(
            "The isolated excited-state trainer currently supports "
            "optimizer='AdamW' only."
        )
    if config.get('hippynn_kernel', 'auto') not in {'pytorch', 'auto', 'numba', 'cupy', 'triton', 'sparse'}:
        raise ValueError('hippynn_kernel must name a supported HIPPYNN kernel implementation')
    if config.get("n_atoms") is not None and int(config["n_atoms"]) < 1:
        raise ValueError("n_atoms must be positive when configured.")
    if type(config.get('mixed_molecules', False)) is not bool:
        raise ValueError('mixed_molecules must be a boolean.')
    if config.get('mixed_molecules') and (config.get('n_atoms') is not None or config.get('first_is_interacting')):
        raise ValueError('Mixed-molecule training needs variable atom counts and first_is_interacting=false.')

    for key in (
        "batch_size",
        "eval_batch_size",
        "max_epochs",
        "termination_patience",
        "plot_frequency",
    ):
        if int(config.get(key, 1)) < 1:
            raise ValueError(f"{key} must be a positive integer.")

    valid_size = float(config.get("valid_size", 0.1))
    test_size = float(config.get("test_size", 0.1))
    if (
        not np.isfinite(valid_size)
        or not np.isfinite(test_size)
        or valid_size <= 0
        or test_size <= 0
        or valid_size + test_size >= 1
    ):
        raise ValueError(
            "valid_size and test_size must be finite, positive, and sum to "
            "less than one."
        )

    for key in (
        "energy_weight",
        "force_weight",
        "l2_weight",
        "learning_rate",
    ):
        value = float(config.get(key, 1.0 if key != "l2_weight" else 2.0e-5))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    if float(config.get("learning_rate", 5.0e-4)) <= 0:
        raise ValueError("learning_rate must be positive.")
    for key in (
        "remove_high_energy_cut",
        "remove_high_energy_std",
        "remove_high_forces_cut",
        "remove_high_forces_std",
    ):
        if config.get(key) is None:
            continue
        value = float(config[key])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative or null.")

    return state_table


def _h5_shards(h5_train_dir: str) -> list[str]:
    from alframework.tools.label_hdf5 import discover_label_shards
    paths = discover_label_shards(h5_train_dir)
    if not paths:
        raise FileNotFoundError(
            f"No ALF HDF5 shards were found in {str(h5_train_dir)!r}."
        )
    return paths


def load_excited_state_h5_arrays(h5_train_dir, properties_list, *, coordinates_key='coordinates',
                                species_key='species', configured_n_atoms=None,
                                configured_possible_species=None, return_database=False, seed=0, shards=None,
                                read_workers=None, max_inflight_bytes=None, mixed_molecules=False):
    """Load explicit multi-state schemas through the shared restartable reader.

    HDF5 values already include properties_list unit conversions; do not apply
    those conversions again. Identity-aware reading is opt-in to this path.
    """
    states = validate_excited_state_training_properties(properties_list)
    gaps = derive_gap_property_table(properties_list)
    paths = _h5_shards(h5_train_dir) if shards is None else shards
    targets = [row[key] for row in states for key in ('energy_db_name', 'force_db_name')]
    targets += [row['gap_db_name'] for row in gaps]
    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB
    database = ALFPyAniDirectoryDB(
        str(Path(paths[0]).parent), files=[str(Path(p).resolve()) for p in paths],
        inputs=[species_key, coordinates_key], targets=targets,
        coordinates_key=coordinates_key, species_key=species_key,
        atom_keys=[row['force_db_name'] for row in states],
        excited_state_properties=properties_list, seed=seed, quiet=True, mixed_molecules=mixed_molecules,
        read_workers=read_workers, max_inflight_bytes=max_inflight_bytes,
    )
    arrays = {key: value.numpy() for key, value in database.arr_dict.items()}
    species = arrays[species_key]
    if not mixed_molecules:
        if not np.all(species == species[0]):
            raise ValueError('Excited-state training requires one exact atomic-number sequence')
        if np.any(species <= 0):
            raise ValueError('Species must be positive atomic numbers')
    n_atoms = species.shape[1]
    if mixed_molecules and configured_n_atoms is not None:
        raise ValueError('n_atoms can only be configured for a fixed-size excited-state dataset')
    if configured_n_atoms is not None and int(configured_n_atoms) != n_atoms:
        raise ValueError(f'Configured n_atoms={configured_n_atoms} does not match HDF5 atom count {n_atoms}')
    elements = set(np.unique(species).tolist()) - {0}
    possible = list(configured_possible_species) if configured_possible_species is not None else [0, *sorted(elements)]
    if not possible or possible[0] != 0 or len(possible) != len(set(possible)) or min(possible) < 0:
        raise ValueError('possible_species must begin with padding species 0 and contain unique nonnegative integers')
    if not elements.issubset(possible):
        raise ValueError('possible_species is missing atomic numbers present in HDF5')
    summary = dict(n_structures=len(species), n_atoms=n_atoms,
                   atomic_numbers=sorted(elements) if mixed_molecules else species[0].tolist(),
                   possible_species=possible, state_table=states, gap_table=gaps,
                   frames=database.alf_frame_manifest,
                   files=[dict(path=str(Path(p).resolve()), sha256=cached_sha256(p)) for p in paths])
    if mixed_molecules:
        summary['mixed_molecules'] = True
    if return_database:
        return arrays, summary, database
    # Keep bookkeeping indices outside the public numerical target contract.
    return {key: value for key, value in arrays.items() if key != 'indices'}, summary


def excited_training_device(device_string, model_id, gpus_per_node):
    """Select visible local ordinals without rewriting scheduler masks."""
    if str(device_string).lower() == 'cpu':
        return 'cpu'
    import torch
    count = torch.cuda.device_count()
    if count < 1:
        raise RuntimeError('No GPU is available within the training worker visibility')
    requested = str(device_string)
    if requested in {'from_multiprocessing', 'cuda', 'None'}:
        requested = f'cuda:{int(model_id) % _training_gpu_width(count, gpus_per_node)}'
    from alframework.tools.gpu import _cuda_device
    return _cuda_device(requested, count, None, True)


def _minimum_structure_distances(coordinates: np.ndarray) -> np.ndarray:
    """Return the shortest nonperiodic pair distance in every structure (all its atoms are real)."""
    from alframework.tools.geometry import padded_minimum_distances

    coordinates = np.asarray(coordinates)
    return padded_minimum_distances(coordinates, np.ones(coordinates.shape[:2], dtype=bool))


def _property_outlier_mask(
    values: np.ndarray,
    active: np.ndarray,
    threshold: float | None,
    *,
    standardized: bool,
) -> np.ndarray:
    """Apply the HIPPYNN trainer's centered componentwise outlier formula."""

    failures = np.zeros(active.shape, dtype=bool)
    if threshold is None or not np.any(active):
        return failures
    selected = np.asarray(values, dtype=np.float64)[active]
    mean = float(np.mean(selected))
    if standardized:
        flattened = selected.reshape(-1)
        if flattened.size < 2:
            return failures
        deviation_scale = float(np.std(flattened, ddof=1))
        if not np.isfinite(deviation_scale) or deviation_scale == 0.0:
            return failures
        element_failures = (
            np.abs(selected - mean) / deviation_scale > float(threshold)
        )
    else:
        element_failures = np.abs(selected - mean) > float(threshold)
    structure_failures = np.any(
        element_failures.reshape(selected.shape[0], -1),
        axis=1,
    )
    failures[np.flatnonzero(active)] = structure_failures
    return failures


def _mask_training_arrays(
    arrays: dict[str, np.ndarray],
    keep: np.ndarray,
) -> dict[str, np.ndarray]:
    count = int(keep.shape[0])
    filtered: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.shape[0] != count:
            raise ValueError(
                f"Training array {key!r} has {array.shape[0]} structures; "
                f"expected {count}."
            )
        filtered[key] = array[keep]
    return filtered


def filter_excited_state_training_arrays(
    arrays: dict[str, np.ndarray],
    state_table: list[dict[str, Any]],
    *,
    coordinates_key: str,
    dist_soft_min: float,
    remove_high_energy_cut: float | None = None,
    remove_high_energy_std: float | None = None,
    remove_high_forces_cut: float | None = None,
    remove_high_forces_std: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Filter fixed-composition multi-state arrays before data splitting.

    Multi-state masks are computed from a common survivor pool and unioned,
    making the result independent of state order. The one-state path follows
    the ground-state trainer's filtering order, first forces and then energies.
    """

    coordinates = np.asarray(arrays[coordinates_key], dtype=np.float64)
    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError(
            f"{coordinates_key} must have shape [structures, atoms, 3]."
        )
    count = int(coordinates.shape[0])
    minimum_distance = float(dist_soft_min)
    if not np.isfinite(minimum_distance) or minimum_distance < 0:
        raise ValueError("network_params.dist_soft_min must be nonnegative.")
    options = {
        "remove_high_energy_cut": remove_high_energy_cut,
        "remove_high_energy_std": remove_high_energy_std,
        "remove_high_forces_cut": remove_high_forces_cut,
        "remove_high_forces_std": remove_high_forces_std,
    }
    for key, value in options.items():
        if value is not None and (
            not np.isfinite(float(value)) or float(value) < 0
        ):
            raise ValueError(f"{key} must be finite and nonnegative or null.")

    active = _minimum_structure_distances(coordinates) > minimum_distance
    summary: dict[str, Any] = {
        "initial_structures": count,
        "dist_soft_min": minimum_distance,
        "removed_min_distance": int(count - np.count_nonzero(active)),
        "static_cut_failures": {},
        "standard_deviation_failures": {},
    }
    energy_names = [str(row["energy_db_name"]) for row in state_table]
    force_names = [str(row["force_db_name"]) for row in state_table]
    # Failure counts per property, and structures removed, for the cuts (False) and the std filters (True).
    phases = {False: "static_cut_failures", True: "standard_deviation_failures"}
    removed = {False: 0, True: 0}

    def failures_of(name, threshold, standardized):
        failures = _property_outlier_mask(arrays[name], active, threshold, standardized=standardized)
        summary[phases[standardized]][name] = int(np.count_nonzero(failures))
        return failures

    if len(state_table) == 1:
        # Match the ground-state trainer by applying the absolute cutoff before the
        # standard deviation cutoff for each property, recomputing statistics after each removal.
        for name, threshold, standardized in (
            (force_names[0], remove_high_forces_cut, False),
            (force_names[0], remove_high_forces_std, True),
            (energy_names[0], remove_high_energy_cut, False),
            (energy_names[0], remove_high_energy_std, True),
        ):
            failures = failures_of(name, threshold, standardized)
            removed[standardized] += int(np.count_nonzero(failures))
            active &= ~failures
    else:
        # Every state is tested against the same survivors and the union is removed, so state order doesn't matter.
        for standardized, force_threshold, energy_threshold in (
            (False, remove_high_forces_cut, remove_high_energy_cut),
            (True, remove_high_forces_std, remove_high_energy_std),
        ):
            union = np.zeros(count, dtype=bool)
            for name, threshold in (*((name, force_threshold) for name in force_names),
                                    *((name, energy_threshold) for name in energy_names)):
                union |= failures_of(name, threshold, standardized)
            removed[standardized] = int(np.count_nonzero(union & active))
            active &= ~union

    summary["removed_static_cut_union"] = removed[False]
    summary["removed_standard_deviation_union"] = removed[True]
    summary["final_structures"] = int(np.count_nonzero(active))
    summary["per_state_failures"] = {
        str(int(row["state"])): {
            kind: {short: int(summary[phases[standardized]].get(str(row[column]), 0))
                   for short, standardized in (("static_cut", False), ("standard_deviation", True))}
            for kind, column in (("energy", "energy_db_name"), ("forces", "force_db_name"))
        }
        for row in state_table
    }
    filtered = _mask_training_arrays(arrays, active)
    return filtered, summary


def validate_filtered_split_capacity(
    structure_count: int,
    *,
    test_size: float,
    valid_size: float,
) -> None:
    """Fail before HIPPYNN attempts to create an empty data split."""

    from alframework.tools.splits import split_counts

    count = int(structure_count)
    if count < 3:
        raise ValueError(
            "Excited-state filtering left too few structures for nonempty "
            f"train/valid/test splits: {count} survivors, and the splits need 3."
        )
    split_counts(count, test_size=test_size, valid_size=valid_size)


def filter_mixed_excited_state_arrays(arrays, state_table, frames, *, species_key, **options):
    """Apply distance and outlier screens to each molecule's unpadded data."""
    groups = {}
    for index, frame in enumerate(frames):
        groups.setdefault(frame[MOLECULE_ID], []).append(index)
    atom_keys = [species_key, options['coordinates_key'],
                 *(row['force_db_name'] for row in state_table)]
    keep = np.zeros(len(frames), dtype=bool)
    reports = {}
    for identity, indices in groups.items():
        subset = {key: value[indices] for key, value in arrays.items()}
        numbers = subset[species_key]
        if not np.all(numbers == numbers[0]):
            raise ValueError(f'{identity}: molecule_id has inconsistent species across frames')
        width = int(np.count_nonzero(numbers[0]))
        for key in atom_keys:
            subset[key] = subset[key][:, :width]
        subset['indices'] = np.asarray(indices)
        retained, reports[identity] = filter_excited_state_training_arrays(subset, state_table, **options)
        keep[retained['indices']] = True
    return _mask_training_arrays(arrays, keep), {
        'input_count': len(frames), 'retained_count': int(keep.sum()), 'by_molecule': reports,
    }


def _initialize_shared_elemental_energies(energy_outputs, train, species_key, possible_species, properties):
    import torch

    elements = possible_species[1:]
    scales = [float(properties[row['energy_key']][2]) if len(properties[row['energy_key']]) > 2 else 1.
              for row, _ in energy_outputs]
    if any(not np.isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError('Mixed-molecule elemental references require positive finite energy conversion factors')
    ground_key = energy_outputs[0][0]['energy_db_name']
    energies = train[ground_key].cpu().numpy().reshape(-1).astype(np.float64) / scales[0]
    offsets, _ = element_energies(train[species_key].cpu().numpy(), energies, elements)
    for (_, output), scale in zip(energy_outputs, scales):
        weight = output.parents[0].torch_module.layers[0].weight
        with torch.no_grad():
            weight.copy_(torch.as_tensor(offsets * scale, device=weight.device, dtype=weight.dtype))
        weight.requires_grad_(False)
    return dict(zip(elements, offsets.tolist()))


def compose_excited_state_loss(
    energy_error_terms: list[tuple[Any, Any]],
    force_error_terms: list[tuple[Any, Any]],
    l2_term: Any,
    *,
    gap_error_terms: list[tuple[Any, Any]] | None = None,
    n_atoms: int,
    energy_weight: float,
    force_weight: float,
    gap_weight: float = 1.0,
    l2_weight: float,
) -> Any:
    """Combine multi-state energy, force and gap losses with L2 regularization."""

    if not energy_error_terms:
        raise ValueError("At least one state-energy loss term is required.")
    atom_count = int(n_atoms)
    if atom_count < 1:
        raise ValueError("n_atoms must be positive.")
    total = sum(
        float(energy_weight) * (rmse + mae)
        for rmse, mae in energy_error_terms
    )
    force_normalizer = math.sqrt(3.0 * float(atom_count))
    total = total + sum(
        float(force_weight) * (rmse + mae) / force_normalizer
        for rmse, mae in force_error_terms
    )
    total = total + sum(
        float(gap_weight) * (rmse + mae)
        for rmse, mae in (gap_error_terms or [])
    )
    return total + float(l2_weight) * l2_term


def _build_shared_network(
    species_node: Any,
    positions_node: Any,
    *,
    network_choice: int,
    network_params: dict[str, Any],
    cell_node: Any = None,
) -> Any:
    """The network the state heads share, periodic if ``cell_node`` is given."""
    from hippynn.graphs import networks

    parents = (species_node, positions_node) + (() if cell_node is None else (cell_node,))
    if int(network_choice) == 0:
        return networks.Hipnn(
            "excited_state_HipNN",
            parents,
            module_kwargs=dict(network_params),
            periodic=cell_node is not None,
        )
    if int(network_choice) == 1:
        return networks.HipHopnn(
            "excited_state_HipHopNN",
            parents,
            module_kwargs=dict(network_params),
            periodic=cell_node is not None,
        )
    raise ValueError("network_choice must be 0 (HipNN) or 1 (HipHopNN).")


def build_excited_state_training_graph(
    network: Any,
    positions_node: Any,
    state_table: list[dict[str, Any]],
    *,
    gap_table: list[dict[str, Any]] | None = None,
    n_atoms: int,
    energy_weight: float,
    force_weight: float,
    gap_weight: float = 1.0,
    l2_weight: float,
    first_is_interacting: bool = False,
    mixed_molecules: bool = False,
) -> tuple[
    list[tuple[dict[str, Any], Any]],
    list[tuple[dict[str, Any], Any]],
    Any,
    dict[str, Any],
]:
    """Attach state heads/gradients and construct the shared training loss."""

    from hippynn.graphs import loss, physics, targets

    if mixed_molecules and first_is_interacting:
        raise ValueError('Mixed-molecule training requires first_is_interacting=false for shared elemental energies')

    energy_outputs: list[tuple[dict[str, Any], Any]] = []
    force_outputs: list[tuple[dict[str, Any], Any]] = []
    gap_outputs: list[tuple[dict[str, Any], Any]] = []
    energy_error_terms: list[tuple[Any, Any]] = []
    force_error_terms: list[tuple[Any, Any]] = []
    gap_error_terms: list[tuple[Any, Any]] = []
    validation_losses: dict[str, Any] = {}
    for row in state_table:
        state = int(row["state"])
        energy_head = targets.HEnergyNode(
            f"state_{state}_energy_head",
            network,
            first_is_interacting=bool(first_is_interacting),
        )
        energy_output = energy_head.system_energy
        energy_output.db_name = str(row["energy_db_name"])
        force_output = physics.GradientNode(
            f"state_{state}_force_gradient",
            (energy_output, positions_node),
            sign=-1,
            db_name=str(row["force_db_name"]),
        )
        energy_outputs.append((row, energy_output))
        force_outputs.append((row, force_output))

        energy_rmse = root_mean_square_error(energy_output)
        energy_mae = loss.MAELoss.of_node(energy_output)
        # These losses reindex padded forces through the species node, so they
        # compare real atoms only for both fixed and mixed-size batches.
        force_rmse = root_mean_square_error(force_output)
        force_mae = loss.MAELoss.of_node(force_output)
        energy_error_terms.append((energy_rmse, energy_mae))
        force_error_terms.append((force_rmse, force_mae))
        validation_losses[f"E{state}_RMSE"] = energy_rmse
        validation_losses[f"E{state}_MAE"] = energy_mae
        validation_losses[f"F{state}_RMSE"] = force_rmse
        validation_losses[f"F{state}_MAE"] = force_mae

    energy_by_state = {
        int(row["state"]): output for row, output in energy_outputs
    }
    for row in gap_table or []:
        gap_key = str(row["gap_key"])
        gap_output = (
            energy_by_state[int(row["upper_state"])]
            - energy_by_state[int(row["lower_state"])]
        )
        gap_output.name = f"derived_{gap_key}"
        gap_output.db_name = str(row["gap_db_name"])
        gap_outputs.append((row, gap_output))
        gap_rmse = root_mean_square_error(gap_output)
        gap_mae = loss.MAELoss.of_node(gap_output)
        gap_error_terms.append((gap_rmse, gap_mae))
        validation_losses[f"{gap_key}_RMSE"] = gap_rmse
        validation_losses[f"{gap_key}_MAE"] = gap_mae

    l2_term = loss.l2reg(network)
    total_loss = compose_excited_state_loss(
        energy_error_terms,
        force_error_terms,
        l2_term,
        gap_error_terms=gap_error_terms,
        n_atoms=1 if mixed_molecules else n_atoms,
        energy_weight=energy_weight,
        force_weight=force_weight,
        gap_weight=gap_weight,
        l2_weight=l2_weight,
    )
    validation_losses["L2"] = l2_term
    validation_losses["Loss"] = total_loss
    return (
        energy_outputs,
        force_outputs,
        total_loss,
        validation_losses,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _finite(value: Any) -> Any:
    """``value`` with every non-finite float replaced by ``None``, so it can be written as strict JSON."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def training_record(metric_tracker) -> dict[str, Any]:
    """What a member's hippynn metric tracker says about its training, for ``training_summary.json``.

    ``metric``: the best value of each metric on each split; ``final_metric``: each split's metrics for the
    best model, from the final test; ``epoch_metric``: each epoch's metrics, in order; ``epoch_seconds``: each
    epoch's wall time; ``average_epoch_time``. Non-finite values are written as ``null``.
    """
    epoch_seconds = [float(seconds) for seconds in metric_tracker.epoch_times]
    return _finite(_json_safe({
        "metric": metric_tracker.best_metric_values,
        "final_metric": metric_tracker.other_metric_values.get("FinalTraining", {}),
        "epoch_metric": metric_tracker.epoch_metric_values,
        "epoch_seconds": epoch_seconds,
        "average_epoch_time": float(np.average(epoch_seconds)) if epoch_seconds else None,
    }))


def model_member_seed(ML_config: dict[str, Any], model_id: int) -> int:
    """Return the deterministic seed assigned to an ensemble member."""

    return int(ML_config.get("random_seed", 114514)) + int(model_id)


def train_single_excited_state_model(
    *,
    model_id: int,
    model_dir: str,
    h5_train_dir: str,
    properties_list: dict[str, list[Any]],
    ML_config: dict[str, Any],
    from_multiprocessing_nGPU: int | None = None,
    shards=None,
) -> dict[str, Any]:
    """Train one shared-trunk multi-state HIPPYNN model member."""

    config = dict(ML_config or {})
    state_table = validate_excited_state_training_config(
        config,
        properties_list,
    )
    gap_options = dict(config.get("gap_targets") or {})
    gap_table = _excited_state_gap_table(config, properties_list)
    selected_device = excited_training_device(config.get('device_string', 'from_multiprocessing'),
                                                model_id, from_multiprocessing_nGPU)
    recorded_device = {key: os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES')}

    # Torch and HIPPYNN must be imported only after the child selects its GPU.
    import torch
    import hippynn
    from hippynn import plotting
    from hippynn.experiment import SetupParams, setup_training, train_model
    from hippynn.experiment.controllers import (
        PatienceController,
        RaiseBatchSizeOnPlateau,
    )
    from hippynn.graphs import inputs

    # HIPPYNN's own default: the fastest kernels available here. An explicit choice is used as given;
    # never silently retry with another.
    active_kernel = compat.select_kernels(config.get('hippynn_kernel', 'auto'))

    device = torch.device(selected_device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(int(config.get('torch_threads', 1)))
    seed = model_member_seed(config, model_id)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_default_dtype(torch.float32)
    hippynn.settings.WARN_LOW_DISTANCES = False
    hippynn.settings.TRANSPARENT_PLOT = True

    coordinates_key = str(config.get("coordinates_key", "coordinates"))
    species_key = str(config.get("species_key", "species"))
    network_params = dict(config.get("network_params") or {})
    configured_n_atoms = config.get("n_atoms")
    configured_species = network_params.get("possible_species")
    mixed_molecules = bool(config.get("mixed_molecules", False))
    arrays, data_summary, database = load_excited_state_h5_arrays(
        h5_train_dir,
        properties_list,
        coordinates_key=coordinates_key,
        species_key=species_key,
        configured_n_atoms=(
            None if configured_n_atoms is None else int(configured_n_atoms)
        ),
        configured_possible_species=configured_species, return_database=True, seed=seed,
        shards=shards,
        read_workers=config.get('h5_read_workers'), max_inflight_bytes=config.get('h5_read_max_inflight_bytes'),
        mixed_molecules=mixed_molecules,
    )
    if "dist_soft_min" not in network_params:
        raise ValueError(
            "network_params.dist_soft_min is required for production-style "
            "excited-state training filtering."
        )
    filtering_options = dict(
        coordinates_key=coordinates_key,
        dist_soft_min=float(network_params["dist_soft_min"]),
        remove_high_energy_cut=config.get("remove_high_energy_cut"),
        remove_high_energy_std=config.get("remove_high_energy_std"),
        remove_high_forces_cut=config.get("remove_high_forces_cut"),
        remove_high_forces_std=config.get("remove_high_forces_std"),
    )
    if mixed_molecules:
        arrays, filtering_summary = filter_mixed_excited_state_arrays(
            arrays, state_table, data_summary['frames'], species_key=species_key, **filtering_options)
    else:
        arrays, filtering_summary = filter_excited_state_training_arrays(arrays, state_table, **filtering_options)
    validate_filtered_split_capacity(
        int(arrays[coordinates_key].shape[0]),
        test_size=float(config.get("test_size", 0.1)),
        valid_size=float(config.get("valid_size", 0.1)),
    )
    data_summary["n_structures_before_filtering"] = int(
        data_summary["n_structures"]
    )
    data_summary["n_structures"] = int(
        arrays[coordinates_key].shape[0]
    )
    data_summary["filtering"] = filtering_summary
    network_params["possible_species"] = data_summary["possible_species"]
    n_atoms = int(data_summary["n_atoms"])

    model_root = Path(model_dir).expanduser().resolve()
    if model_root.exists() and any(model_root.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite nonempty model directory {model_root}."
        )
    model_root.mkdir(parents=True, exist_ok=True)

    from alframework.tools.files import logged_output, working_directory
    with working_directory(str(model_root)):
        with logged_output("training_log.txt", "wt"):
            print(f"Model ID: {int(model_id)}")
            print(f"Model seed: {seed}")
            print(f"CUDA_VISIBLE_DEVICES: {recorded_device}")
            print(f"Training device: {device}")
            print("Training filters:")
            print(json.dumps(filtering_summary, indent=2))

            species_node = inputs.SpeciesNode(db_name=species_key)
            positions_node = inputs.PositionsNode(db_name=coordinates_key)
            positions_node.requires_grad = True
            network = _build_shared_network(
                species_node,
                positions_node,
                network_choice=int(config.get("network_choice", 1)),
                network_params=network_params,
            )

            plotters: list[Any] = []
            exports = dict(config.get("exports") or {})
            export_pdf = bool(exports.get("pdf", True))
            export_png = bool(exports.get("png", False))
            (
                energy_outputs,
                force_outputs,
                total_loss,
                validation_losses,
            ) = build_excited_state_training_graph(
                network,
                positions_node,
                state_table,
                gap_table=gap_table,
                n_atoms=n_atoms,
                energy_weight=float(config.get("energy_weight", 1.0)),
                force_weight=float(config.get("force_weight", 1.0)),
                gap_weight=float(gap_options.get("weight", 1.0)),
                l2_weight=float(config.get("l2_weight", 2.0e-5)),
                first_is_interacting=bool(
                    config.get("first_is_interacting", False)
                ),
                mixed_molecules=mixed_molecules,
            )

            # HIPPYNN writes each plot under plot_dir/<epoch or stage>/<split>/; a bare file name keeps those levels.
            plot_dir = model_root / str(
                exports.get("output_subdir", "plots")
            )
            if export_pdf or export_png:
                plot_dir.mkdir(parents=True, exist_ok=True)
            for row, output in energy_outputs:
                if export_pdf:
                    plotters.append(
                        plotting.Hist2D.compare(
                            output,
                            saved=f"{str(row['energy_key'])}.pdf",
                            shown=False,
                        )
                    )
                if export_png:
                    plotters.append(
                        plotting.Hist2D.compare(
                            output,
                            saved=f"{str(row['energy_key'])}.png",
                            shown=False,
                        )
                    )
            for row, output in force_outputs:
                if export_pdf:
                    plotters.append(
                        plotting.Hist2D.compare(
                            output,
                            saved=f"{str(row['force_key'])}.pdf",
                            shown=False,
                        )
                    )
                if export_png:
                    plotters.append(
                        plotting.Hist2D.compare(
                            output,
                            saved=f"{str(row['force_key'])}.png",
                            shown=False,
                        )
                    )
            plot_maker = (
                plotting.PlotMaker(
                    *plotters,
                    plot_every=int(config.get("plot_frequency", 50)),
                    save_dir=str(plot_dir),
                )
                if plotters
                else None
            )

            training_modules, db_info = hippynn.experiment.assemble_for_training(
                total_loss,
                validation_losses,
                plot_maker=plot_maker,
            )
            database.inputs, database.targets = db_info['inputs'], db_info['targets']
            database.arr_dict = {key: torch.as_tensor(value) for key, value in arrays.items()}
            from alframework.tools.splits import (frame_gaps, gap_stratified_split, keep_elements_in_training,
                                                  random_split, split_settings)
            split = split_settings(config.get('split'), len(state_table))
            test_size, valid_size = float(config.get('test_size', .1)), float(config.get('valid_size', .1))
            retained = arrays['indices'].tolist()
            database.restarter.args = (database.directory, database.inputs, database.targets)
            database.restarter.kwargs.update(retained_indices=retained)
            if split['method'] == 'gap_stratified':
                energies = {int(row['state']): arrays[str(row['energy_db_name'])].reshape(-1) for row in state_table}
                parts = gap_stratified_split(frame_gaps(energies, split['pairs']), test_size=test_size,
                                             valid_size=valid_size, bins=split['bins'], seed=seed)
                if min(len(part) for part in parts) < 1:
                    raise ValueError('The gap-stratified split left an empty train, valid, or test set; use fewer bins '
                                     'or more data.')
            else:
                parts = random_split(len(retained), test_size=test_size, valid_size=valid_size, seed=seed)
            _, valid_positions, test_positions = keep_elements_in_training(parts, np.asarray(arrays[species_key]))
            # Explicit indices, so a checkpoint restart replays this split exactly.
            database.apply_split_indices({'test': arrays['indices'][test_positions],
                                          'valid': arrays['indices'][valid_positions]})
            split_indices = {name: split_part['indices'].tolist() for name, split_part in database.splits.items()}
            if ensemble_training.validated_gpus_per_member(config.get('gpus_per_member', 1)) == 1:
                # HIPPYNN's own training loop scores a fraction of the training split each epoch.
                check_train_eval_fraction(len(split_indices['train']),
                                          (config.get('controller_options') or {}).get(
                                              'fraction_train_eval', config.get('fraction_train_eval', .1)))
            manifest = dict(files=data_summary['files'], frames=data_summary['frames'],
                            retained_indices=retained, splits=split_indices, split_method=split,
                            filtered_indices=sorted(set(range(data_summary['n_structures_before_filtering'])) - set(retained)))
            if mixed_molecules:
                manifest['mixed_molecules'] = True
                manifest['elemental_energies_eV'] = _initialize_shared_elemental_energies(
                    energy_outputs, database.splits['train'], species_key,
                    network_params['possible_species'], properties_list)
            write_json_atomic('training_input_manifest.json', manifest)
            initial_parameters = [p.detach().clone() for p in training_modules.model.parameters()]

            optimizer = torch.optim.AdamW(
                training_modules.model.parameters(),
                lr=float(config.get("learning_rate", 5.0e-4)),
            )
            scheduler = RaiseBatchSizeOnPlateau(
                optimizer=optimizer,
                **dict(
                    config.get("scheduler_options")
                    or {
                        "max_batch_size": 128,
                        "patience": 15,
                        "factor": 0.5,
                    }
                ),
            )
            controller_options = dict(config.get("controller_options") or {})
            controller_options.setdefault(
                "batch_size",
                int(config.get("batch_size", 64)),
            )
            controller_options.setdefault(
                "eval_batch_size",
                int(config.get("eval_batch_size", 128)),
            )
            controller_options.setdefault(
                "max_epochs",
                int(config.get("max_epochs", 1000)),
            )
            controller_options.setdefault(
                "termination_patience",
                int(config.get("termination_patience", 55)),
            )
            controller_options.setdefault(
                "fraction_train_eval",
                float(config.get("fraction_train_eval", 0.1)),
            )
            controller = PatienceController(
                optimizer=optimizer,
                scheduler=scheduler,
                stopping_key="Loss",
                **controller_options,
            )
            gpus_per_member = ensemble_training.validated_gpus_per_member(config.get('gpus_per_member', 1))
            if gpus_per_member > 1:
                from alframework.ml_interfaces.hippynn.lightning import train_data_parallel
                metric_tracker = train_data_parallel(training_modules, database, controller,
                                                     hippynn_kernel=active_kernel,
                                                     n_devices=gpus_per_member, seed=seed,
                                                     accelerator='cpu' if device.type == 'cpu' else 'gpu',
                                                     nodes=config.get('member_nodes', 1),
                                                     launcher=config.get('member_launcher'),
                                                     shared_data=config.get('shared_training_data'),
                                                     stream_final=config.get('stream_final_evaluation'))
            else:
                setup_params = SetupParams(
                    controller=controller,
                    device=device,
                )
                training_modules, controller, metric_tracker = setup_training(
                    training_modules=training_modules,
                    setup_params=setup_params,
                )
                metric_tracker = train_model(
                    training_modules,
                    database,
                    controller,
                    metric_tracker,
                    callbacks=None,
                    batch_callbacks=None,
                )
            require_finite_parameters(training_modules.model)

            summary = {
                "model_id": int(model_id),
                "seed": seed,
                "device": str(device),
                "gpus_per_member": gpus_per_member,
                "hippynn_kernel": active_kernel,
                "cuda_visible_devices": recorded_device,
                "state_table": state_table,
                "gap_table": gap_table,
                "gap_targets": {
                    "enabled": bool(gap_table),
                    "weight": float(gap_options.get("weight", 1.0)),
                    "mode": "derived",
                },
                "data": data_summary,
                **training_record(metric_tracker),
                "epochs": int(controller.current_epoch),
                "parameters_changed": any(not torch.equal(before.cpu(), after.detach().cpu())
                                          for before, after in zip(initial_parameters, training_modules.model.parameters())),
                "split_counts": {key: len(values) for key, values in split_indices.items()},
            }
            Path("training_summary.json").write_text(
                json.dumps(_json_safe(summary), indent=2, allow_nan=False),
                encoding="utf-8",
            )
            composition = {"atomic_numbers": data_summary["atomic_numbers"]}
            if mixed_molecules:
                composition['mixed_molecules'] = True
            Path("member_composition.json").write_text(
                json.dumps(composition) + "\n",
                encoding="utf-8",
            )

    return {
        "model_id": int(model_id),
        "model_dir": str(model_root),
        "device": recorded_device,
        "seed": seed,
    }


def _excited_state_training_worker(
    arg_dict: dict[str, Any],
) -> dict[str, Any]:
    try:
        payload = train_single_excited_state_model(**arg_dict)
        return {"ok": True, "payload": payload}
    except Exception as exc:
        return {
            "ok": False,
            "payload": {
                "model_id": int(arg_dict["model_id"]),
                "model_dir": str(arg_dict["model_dir"]),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        }


def _training_complete(model_dir: str) -> bool:
    log_path = Path(model_dir) / "training_log.txt"
    return (
        log_path.exists()
        and "Training complete" in log_path.read_text(encoding="utf-8")
    )


def _validate_completed_member(directory, state_table, gap_table=None):
    """Reload one member using an absolute checkpoint path, without changing cwd."""
    keys = [row[key] for row in state_table for key in ('energy_db_name', 'force_db_name')]
    keys += [row['gap_db_name'] for row in (gap_table or [])]
    model = _load_member(Path(directory).resolve(), 'cpu')
    for key in keys:
        _target(model, key)


def _validate_completed_ensemble(ensemble_dir, state_table, gap_table=None):
    members = sorted(Path(ensemble_dir).glob('model-*'))
    if not members:
        raise RuntimeError('No completed HIPPYNN model members were found')
    for directory in members:
        _validate_completed_member(directory, state_table, gap_table)


def _excited_state_gap_table(config, properties_list):
    gap_options = dict(config.get("gap_targets") or {})
    return (
        derive_gap_property_table(
            properties_list,
            gap_config=gap_options,
            require_properties=True,
        )
        if bool(gap_options.get("enabled", False))
        else []
    )


def _excited_state_targets(states, gaps):
    return [name for state in states for name in (state['energy_db_name'], state['force_db_name'])] + [
        gap['gap_db_name'] for gap in gaps]


def _excited_state_member_params(config, h5_dir, ensemble_dir, gpus_per_node, properties_list, shards):
    return [
        {
            "model_id": model_id,
            "model_dir": ensemble_training.member_directory(ensemble_dir, model_id),
            "h5_train_dir": str(h5_dir),
            "shards": shards,
            "properties_list": dict(properties_list),
            "ML_config": config,
            "from_multiprocessing_nGPU": (
                int(gpus_per_node) if int(gpus_per_node) > 0 else None
            ),
        }
        for model_id in range(int(config["n_models"]))
    ]


def _excited_state_member_child(params):
    """Train one excited-state member on the device its slot gives it, and judge it."""
    params = dict(params)
    device = params.pop('device_string', None)
    if device is not None:
        params['ML_config'] = dict(params['ML_config'], device_string=device)
    return _excited_state_member_complete(_excited_state_training_worker(params))


def _excited_state_member_complete(result: dict[str, Any]) -> bool:
    """Judge one member from its worker's result, and write down why if it failed."""
    payload = result["payload"]
    model_dir = Path(payload["model_dir"]).expanduser().resolve()
    if bool(result["ok"]):
        member_complete = _training_complete(str(model_dir))
        if not member_complete:
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "training_error.json").write_text(
                json.dumps(
                    {
                        "model_id": int(payload["model_id"]),
                        "model_dir": str(model_dir),
                        "error_type": "IncompleteTrainingError",
                        "error": (
                            "HIPPYNN returned without a single "
                            "'Training complete' marker."
                        ),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return member_complete
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "training_error.json").write_text(
        json.dumps(_json_safe(payload), indent=2),
        encoding="utf-8",
    )
    return False


def train_excited_state_ensemble(
    *,
    ML_config: dict[str, Any],
    h5_dir: str,
    model_path: str,
    current_training_id: int,
    gpus_per_node: int,
    properties_list: dict[str, list[Any]],
) -> tuple[list[bool], int]:
    """Train all model members and preserve ALF's promotion contract."""

    config = dict(ML_config or {})
    state_table = validate_excited_state_training_config(
        config,
        properties_list,
    )
    gap_table = _excited_state_gap_table(config, properties_list)
    ensemble_dir = model_path.format(int(current_training_id))
    shards = ensemble_training.training_shards(h5_dir, targets=_excited_state_targets(state_table, gap_table))
    params_list = _excited_state_member_params(config, h5_dir, ensemble_dir, gpus_per_node, properties_list, shards)

    root = Path(ensemble_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty ensemble directory {root}')
    # Each member in a child of its own, one at a time per device, as ground-state members run: a member that
    # dies (an out-of-memory kill, a CUDA abort) loses only itself.
    devices = _single_node_training_devices(config, int(gpus_per_node))
    completed = ensemble_training.run_members_in_slots(_excited_state_member_child, params_list, devices)
    from alframework.tools.label_sources import write_label_sources
    write_label_sources(ensemble_dir, shards=shards)

    if all(completed):
        try:
            _validate_completed_ensemble(ensemble_dir, state_table, gap_table)
        except Exception as exc:
            completed = [False for _ in completed]
            ensemble_root = Path(ensemble_dir).expanduser().resolve()
            ensemble_root.mkdir(parents=True, exist_ok=True)
            (ensemble_root / "training_error.json").write_text(
                json.dumps(
                    {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return completed, int(current_training_id)


def validate_excited_state_startup_config(ML_config, master_config):
    """Check an excited-state training configuration against ``properties_list`` when ALF starts, rather than when
    the first ensemble trains."""
    validate_excited_state_training_config(ML_config, master_config["properties_list"])


def validate_excited_state_task_options(
    *,
    remove_existing: bool,
    h5_test_dir: str | None,
) -> None:
    """Reject task options that would delete or silently ignore data."""

    if bool(remove_existing):
        raise ValueError(
            "remove_existing=True is not supported because this trainer will "
            "not delete or overwrite model data."
        )
    if h5_test_dir is not None:
        raise ValueError(
            "h5_test_dir is not supported by the isolated excited-state "
            "trainer; use valid_size and test_size splits."
        )


@alf_task('ML', declares=('h5_read_workers', 'h5_read_max_inflight_bytes'),
          validate_config=validate_excited_state_startup_config)
def train_excited_state_HIPPYNN_ensemble_task(
    ML_config,
    h5_dir,
    model_path,
    current_training_id,
    gpus_per_node,
    properties_list,
    remove_existing=False,
    h5_test_dir=None,
    h5_path=None,
    current_h5_id=None,
):
    """Parsl entry point for isolated multi-state HIPPYNN ensembles.

    The coordinator passes ``h5_path`` and ``current_h5_id``, and training waits until every shard it
    stored is visible on this node, so a stale directory listing can't silently leave one out.
    """

    validate_excited_state_task_options(
        remove_existing=remove_existing,
        h5_test_dir=h5_test_dir,
    )
    ensemble_training.single_gpu_members(ML_config)
    ensemble_training.wait_for_shards(ensemble_training.expected_shards(h5_path, current_h5_id))
    return train_excited_state_ensemble(
        ML_config=dict(ML_config or {}),
        h5_dir=str(h5_dir),
        model_path=str(model_path),
        current_training_id=int(current_training_id),
        gpus_per_node=int(gpus_per_node),
        properties_list=dict(properties_list or {}),
    )


# ---------------------------------------------------------------------------------------------
# Multi-node training. One app per member lets ``alf_ML_executor`` place members on any number of
# nodes. Select these tasks with ``ML_task``; the tasks above stay the single-node default.
# ---------------------------------------------------------------------------------------------


def _train_ground_state_member(arg_dict, attempt):
    """Run in a fresh child process: choose this worker's GPU, then train one member. The child inherits its
    worker's huge-page setting, applied by the timed task that starts it."""
    arg_dict = dict(arg_dict)
    device = ensemble_training.member_device(arg_dict.get('device_string', 'from_multiprocessing'),
                                             arg_dict.get('from_multiprocessing_nGPU'),
                                             arg_dict.get('gpus_per_member', 1))
    arg_dict['device_string'] = device
    with ensemble_training.member_placement(arg_dict['model_dir'], attempt, device) as record:
        train_HIPNN_model(**arg_dict)
        record['completed'] = _ground_state_member_complete(arg_dict['model_dir'])
    return record['completed']


def _train_excited_state_member(arg_dict, attempt):
    """Run in a fresh child process: choose this worker's GPU, train one member, then reload it. The child
    inherits its worker's huge-page setting, applied by the timed task that starts it."""
    config = dict(arg_dict['ML_config'])
    device = ensemble_training.member_device(config.get('device_string', 'from_multiprocessing'),
                                             arg_dict.get('from_multiprocessing_nGPU'),
                                             config.get('gpus_per_member', 1))
    config['device_string'] = device
    arg_dict = dict(arg_dict, ML_config=config)
    with ensemble_training.member_placement(arg_dict['model_dir'], attempt, device) as record:
        result = _excited_state_training_worker(arg_dict)
        record['completed'] = _excited_state_member_complete(result)
        if record['completed']:
            state_table = validate_excited_state_training_config(config, arg_dict['properties_list'])
            gap_table = _excited_state_gap_table(config, arg_dict['properties_list'])
            try:
                _validate_completed_member(arg_dict['model_dir'], state_table, gap_table)
            except Exception as exc:
                record['completed'] = False
                (Path(arg_dict['model_dir']) / 'training_error.json').write_text(
                    json.dumps({'error_type': type(exc).__name__, 'error': str(exc),
                                'traceback': traceback.format_exc()}, indent=2), encoding='utf-8')
    return record['completed']


@alf_task('ML')
def _ground_state_member_task(arg_dict, shards, attempt):
    from alframework.ml_interfaces.hippynn import interface as hippynn_interface
    from alframework.tools import ensemble_training
    ensemble_training.wait_for_shards(shards)
    return ensemble_training.run_member_in_child(hippynn_interface._train_ground_state_member, arg_dict, attempt)


@alf_task('ML')
def _excited_state_member_task(arg_dict, shards, attempt):
    from alframework.ml_interfaces.hippynn import interface as hippynn_interface
    from alframework.tools import ensemble_training
    ensemble_training.wait_for_shards(shards)
    return ensemble_training.run_member_in_child(hippynn_interface._train_excited_state_member, arg_dict, attempt)


def _member_layout(ML_config):
    """The device, GPUs per member and nodes per member the multi-node tasks train with (preflight checks them)."""
    return (ML_config.get('device_string', 'from_multiprocessing'), ML_config.get('gpus_per_member', 1),
            ML_config.get('member_nodes', 1))


@alf_join_task('ML', declares=('shared_training_data', 'stream_final_evaluation', 'h5_read_workers',
                                 'h5_read_max_inflight_bytes'), member_layout=_member_layout,
               validate_config=validate_ground_state_training_config)
def train_HIPPYNN_ensemble_multinode_task(ML_config, h5_dir, model_path, current_training_id, gpus_per_node,
                                          member_retries=1, h5_path=None, current_h5_id=None):
    """Train a ground-state ensemble with one app per member, so it can span any number of nodes.

    This body runs on the coordinator and doesn't train. The ML interfaces guide covers the Parsl setup.
    """
    params_list = _ground_state_member_params(ML_config, h5_dir, model_path, current_training_id, gpus_per_node)
    shards = _ground_state_shards(ML_config, h5_dir, h5_path, current_h5_id)
    for member in params_list:
        member['shards'] = shards
    from alframework.tools.label_sources import write_label_sources
    return ensemble_training.train_ensemble_across_nodes(
        lambda member, attempt: _ground_state_member_task(params_list[member], shards, attempt),
        len(params_list), model_path.format(current_training_id), current_training_id, gpus_per_node,
        ML_config.get('device_string', 'from_multiprocessing'), member_retries, configured_executor('ML'),
        finish=lambda: write_label_sources(model_path.format(current_training_id), shards=shards),
        gpus_per_member=ML_config.get('gpus_per_member', 1),
        member_nodes=ML_config.get('member_nodes', 1))


@alf_join_task('ML', declares=('shared_training_data', 'stream_final_evaluation', 'h5_read_workers',
                                 'h5_read_max_inflight_bytes'), member_layout=_member_layout,
                validate_config=validate_excited_state_startup_config)
def train_excited_state_HIPPYNN_ensemble_multinode_task(ML_config, h5_dir, model_path, current_training_id,
                                                        gpus_per_node, properties_list, remove_existing=False,
                                                        h5_test_dir=None, member_retries=1, h5_path=None,
                                                        current_h5_id=None):
    """Train an excited-state ensemble with one app per member, so it can span any number of nodes.

    This body runs on the coordinator and doesn't train. The ML interfaces guide covers the Parsl setup.
    """
    validate_excited_state_task_options(remove_existing=remove_existing, h5_test_dir=h5_test_dir)
    config = dict(ML_config or {})
    properties_list = dict(properties_list or {})
    # A bad configuration fails here, rather than once per member and attempt.
    states = validate_excited_state_training_config(config, properties_list)
    gaps = _excited_state_gap_table(config, properties_list)
    ensemble_dir = model_path.format(int(current_training_id))
    root = Path(ensemble_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty ensemble directory {root}')
    shards = ensemble_training.training_shards(h5_dir, h5_path, current_h5_id,
                                               targets=_excited_state_targets(states, gaps))
    params_list = _excited_state_member_params(config, h5_dir, ensemble_dir, gpus_per_node, properties_list, shards)
    from alframework.tools.label_sources import write_label_sources
    return ensemble_training.train_ensemble_across_nodes(
        lambda member, attempt: _excited_state_member_task(params_list[member], shards, attempt),
        len(params_list), ensemble_dir, int(current_training_id), gpus_per_node,
        config.get('device_string', 'from_multiprocessing'), member_retries, configured_executor('ML'),
        finish=lambda: write_label_sources(ensemble_dir, shards=shards),
        gpus_per_member=config.get('gpus_per_member', 1),
        member_nodes=config.get('member_nodes', 1))
