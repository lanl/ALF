"""Label structures with a foundation model, such as MACE or UMA, in place of QM.

A teacher is a pretrained checkpoint as its authors publish it; a model ALF has fine-tuned is used directly,
not as a teacher. A teacher whose task was trained only on non-periodic structures (UMA's ``omol``) refuses
periodic ones unless ``teacher.allow_periodic`` is true.

Select ``teacher_batch_task`` (with ``"batching": {"mode": "native"}``) or ``teacher_task`` as the
``QM_task``, and describe the teacher in the QM configuration's ``teacher`` block::

    {"teacher": {"loader": "alframework.qm_interfaces.teacher_interface.load_mace_teacher",
                 "name": "mace-mp-0-small", "checkpoint": "/models/mace-mp-0-small.model",
                 "dtype": "float64"},
     "batching": {"mode": "native", "batch_size": 32}}

A loader is called as ``loader(settings, device)`` and returns a teacher: an object with
``evaluate(atoms_list)`` returning energies in eV and forces in eV/Å, in input order, plus
``package``, ``supported_numbers`` (or ``None``), ``supports_charge_spin``, and optionally
``supports_periodic`` (``True`` if absent). Labels count as
converged when they are finite.

A teacher labels stress, in eV/Å³ in ASE's Voigt order and sign, only if its loader declares
``supports_stress = True``, as the MACE and UMA loaders do. When ``properties_list`` asks for stress, the loader
gets ``settings["compute_stress"]`` true, and ``evaluate`` returns each periodic structure's stress as a third
list. Every labeled molecule records the teacher as its
``label_source``, which storage writes onto the HDF5 shard; see :mod:`alframework.tools.label_sources`.
"""
import functools
import json
import math
import threading
from importlib import metadata, util
from pathlib import Path

import numpy as np
from alframework.tools.config import integer, load_module_from_string
from alframework.tools.files import cached_sha256, resolve_path
from alframework.tools.label_sources import LABEL_SOURCE
from alframework.tools.molecules import checked_state
from alframework.tools.tasks import alf_task

TEACHER_PROPERTIES = {"energy": "system", "forces": "atomic", "stress": "system"}
DTYPES = ("float32", "float64")
_TEACHERS = {}
# Models such as MACE keep state between calls, so a process uses its teacher from one thread at a time.
_LOCK = threading.RLock()



def teacher_settings(QM_config, master_directory=None):
    """Return the validated ``teacher`` block, with the checkpoint as an absolute path."""
    block = (QM_config or {}).get("teacher")
    if not isinstance(block, dict):
        raise ValueError("Teacher labeling needs a 'teacher' block in the QM configuration.")
    settings = dict(block)
    for key in ("loader", "checkpoint"):
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"teacher.{key} must name a {'loader function' if key == 'loader' else 'local file'}.")
    settings["checkpoint"] = str(resolve_path(settings["checkpoint"], master_directory))
    settings.setdefault("name", Path(settings["checkpoint"]).stem)
    settings.setdefault("dtype", "float64")
    if settings["dtype"] not in DTYPES:
        raise ValueError(f"teacher.dtype must be one of {DTYPES}, not {settings['dtype']!r}.")
    for key in ("allow_mixed_labels", "allow_periodic"):
        if not isinstance(settings.setdefault(key, False), bool):
            raise ValueError(f"teacher.{key} must be true or false.")
    if not isinstance(settings.setdefault("options", {}), dict):
        raise ValueError("teacher.options must be a dictionary.")
    # Not a setting: label_with_teacher sets it from properties_list.
    settings["compute_stress"] = False
    return settings


def _identity(source):
    """What must match, with the head, for two labels to come from the same teacher."""
    return (source.get("checkpoint_sha256"), source.get("task"), source.get("loader"))


def _head(source):
    """The model head ``options.head`` names in a label source or in teacher settings, or ``None``."""
    return (source.get("options") or {}).get("head")


def teacher_label_settings(QM_config, master_config=None):
    """The teacher's label settings (:mod:`alframework.tools.label_settings`): its checkpoint hash, task, loader and
    head, so a restart or a reload can't switch teachers within one run. With ``allow_mixed_labels`` the run may mix
    labelers, and records that instead.

    The head has its own key: a run recorded without one is checked against its shards' label sources instead
    (:func:`_refuse_mixed_labels`)."""
    from alframework.tools.label_settings import LABELER, MIXED

    settings = teacher_settings(QM_config, (master_config or {}).get("master_directory"))
    if settings["allow_mixed_labels"]:
        return {LABELER: MIXED}, {LABELER}
    identity = dict(zip(("checkpoint_sha256", "task", "loader"),
                        (cached_sha256(settings["checkpoint"]), settings.get("task"), settings["loader"])))
    return {"teacher": identity, "teacher_head": _head(settings)}, {"teacher", "teacher_head"}


def validate_teacher_config(QM_config, master_config=None):
    """Check a teacher configuration when ALF starts, so that a mistake doesn't fail every task.

    Args:
        QM_config (dict): The QM configuration, with its ``teacher`` block.
        master_config (dict): For ``properties_list``, ``master_directory``, and ``h5_dir``.

    """
    master_config = master_config or {}
    settings = teacher_settings(QM_config, master_config.get("master_directory"))
    if not Path(settings["checkpoint"]).is_file():
        raise ValueError(f"Teacher checkpoint not found: {settings['checkpoint']}")
    loader = load_module_from_string(settings["loader"])
    check = getattr(loader, "validate_settings", None)
    if check is not None:
        check(settings)
    properties = master_config.get("properties_list")
    if properties is not None:
        _validate_properties(properties)
        if _stress_requested(settings, properties) and not getattr(loader, "supports_stress", False):
            raise ValueError(f"properties_list asks for stress, but teacher.loader {settings['loader']!r} doesn't "
                             "declare supports_stress; use a loader that does, such as load_mace_teacher or "
                             "load_uma_teacher, or drop stress from properties_list.")
    h5_dir = master_config.get("h5_dir")
    if h5_dir and not settings["allow_mixed_labels"]:
        _refuse_mixed_labels(settings, h5_dir)


def _stress_requested(settings, properties):
    """Whether the run stores stress, which ``properties_list`` decides. ``teacher.options.compute_stress``, which the
    MACE and UMA TorchSim models take, may compute stress the run doesn't store, but can't turn off stress it does."""
    option = settings["options"].get("compute_stress")
    if option is not None and not isinstance(option, bool):
        raise ValueError(f"teacher.options.compute_stress must be true or false, not {option!r}.")
    requested = "stress" in (properties or {})
    if requested and option is False:
        raise ValueError("teacher.options.compute_stress is false, but properties_list asks for stress; remove "
                         "teacher.options.compute_stress, which properties_list sets, or drop stress from "
                         "properties_list.")
    return requested


def _model_options(settings):
    """``teacher.options`` for a TorchSim model, which computes stress if the run stores it or the options ask."""
    return {**settings["options"],
            "compute_stress": bool(settings["options"].get("compute_stress")) or settings["compute_stress"]}


def _validate_properties(properties):
    if "energy" not in properties:
        raise ValueError("Teacher labeling needs an 'energy' entry in properties_list.")
    for key, spec in properties.items():
        if key not in TEACHER_PROPERTIES:
            raise ValueError(f"A teacher labels only {sorted(TEACHER_PROPERTIES)}, not {key!r}.")
        if str(spec[1]).lower() != TEACHER_PROPERTIES[key]:
            raise ValueError(f"properties_list[{key!r}] must be '{TEACHER_PROPERTIES[key]}'.")
        if float(spec[2]) != 1.0:
            raise ValueError(f"properties_list[{key!r}] has unit factor {spec[2]}, but teachers give eV, eV/Å and "
                             "eV/Å³, so it must be 1.0. A factor copied from a QM configuration would rescale every "
                             "label.")


def _refuse_mixed_labels(settings, h5_dir):
    from alframework.tools.label_hdf5 import discover_label_shards
    from alframework.tools.label_sources import read_label_sources
    from alframework.tools.restarts import shard_frames

    expected = (cached_sha256(settings["checkpoint"]), settings.get("task"), settings["loader"])
    # The head a source's options stand for, where the loader can tell: naming a model's default head changes nothing.
    resolve = getattr(load_module_from_string(settings["loader"]), "resolve_head", lambda settings, head: head)
    head = resolve(settings, _head(settings))
    for path in discover_label_shards(h5_dir):
        sources = read_label_sources(path)
        if not sources and not shard_frames(path):
            continue  # A store in which no label converged holds nothing to mix with.
        if not sources or any(_identity(source) != expected for source in sources):
            found = ("labels with no source recorded, such as legacy QM labels" if not sources
                     else "labels from another source, such as QM or another teacher")
            raise ValueError(f"{path} holds {found}, so a student would train on mixed reference levels. "
                             "Use a new h5_dir, or set teacher.allow_mixed_labels to true.")
        heads = [resolve(settings, _head(source)) for source in sources]
        stored = next((other for other in heads if other != head), head)
        if stored != head:
            stored, current = ("the teacher's default head" if name is None else f"the teacher's head {name!r}"
                               for name in (stored, head))
            raise ValueError(f"{path} holds labels from {stored}, but this configuration uses {current}, which may be "
                             "another level of theory. Set teacher.options.head to the stored labels' head, use a new "
                             "h5_dir, or set teacher.allow_mixed_labels to true.")


def _device(settings, gpus_per_node):
    if settings.get("device"):
        return str(settings["device"])
    from alframework.tools.gpu import sampling_device
    return sampling_device({}, gpus_per_node)


def load_teacher(settings, device):
    """Return this worker's teacher for these settings and this version of its checkpoint, loading it the first
    time. A checkpoint replaced at the same path is loaded again, so the model and its recorded hash agree."""
    checkpoint_sha256 = cached_sha256(settings["checkpoint"])
    key = json.dumps(settings, sort_keys=True) + "|" + device + "|" + checkpoint_sha256
    if key not in _TEACHERS:
        _TEACHERS.clear()  # Hold one teacher per worker, so a changed setting frees the old one's memory.
        teacher = load_module_from_string(settings["loader"])(settings, device)
        teacher.label_source = {
            "teacher": settings["name"], "loader": settings["loader"], "package": teacher.package,
            "package_version": _version(teacher.package), "checkpoint": settings["checkpoint"],
            "checkpoint_sha256": checkpoint_sha256, "task": settings.get("task"),
            "dtype": settings["dtype"], "adapter": type(teacher).__name__,
            "units": {"energy": "eV", "forces": "eV/Å",
                      **({"stress": "eV/Å³"} if settings["compute_stress"] else {})},
            "charge_spin": "from molecule metadata 'charge' and 'mult'; defaults 0 and 1",
            "allow_periodic": settings["allow_periodic"], "options": settings["options"],
        }
        _TEACHERS[key] = teacher
    return _TEACHERS[key]


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


class TorchSimTeacher:
    """Evaluate a batch in one forward pass of a TorchSim model; with ``stress``, also its stress, which the model
    must compute."""

    adapter = "torchsim"

    def __init__(self, model, package, supported_numbers=None, supports_charge_spin=False, supports_periodic=True,
                 stress=False):
        self.model, self.package, self.stress = model, package, stress
        self.supported_numbers = None if supported_numbers is None else {int(z) for z in supported_numbers}
        self.supports_charge_spin, self.supports_periodic = supports_charge_spin, supports_periodic

    def evaluate(self, atoms_list):
        import torch_sim as ts

        extras = {"system_extras_map": {"charge": "charge", "spin": "spin"}} if self.supports_charge_spin else {}
        state = ts.io.atoms_to_state(list(atoms_list), device=self.model.device, dtype=self.model.dtype, **extras)
        output = self.model(state)
        energies = output["energy"].detach().cpu().double().numpy().reshape(-1)
        forces = output["forces"].detach().cpu().double().numpy()
        ends = np.cumsum([len(atoms) for atoms in atoms_list])
        if not self.stress:
            return list(energies), np.split(forces, ends[:-1])
        from ase.stress import full_3x3_to_voigt_6_stress

        # TorchSim gives each system's 3x3 stress.
        stresses = full_3x3_to_voigt_6_stress(output["stress"].detach().cpu().double().numpy())
        return list(energies), np.split(forces, ends[:-1]), list(stresses)


class AseTeacher:
    """Evaluate one structure at a time with an ASE calculator; with ``stress``, also its stress."""

    adapter = "ase"

    def __init__(self, calculator, package, supported_numbers=None, supports_charge_spin=False, supports_periodic=True,
                 stress=False):
        self.calculator, self.package, self.stress = calculator, package, stress
        self.supported_numbers = None if supported_numbers is None else {int(z) for z in supported_numbers}
        self.supports_charge_spin, self.supports_periodic = supports_charge_spin, supports_periodic

    def evaluate(self, atoms_list):
        energies, forces, stresses = [], [], []
        for atoms in atoms_list:
            atoms = atoms.copy()
            # ASE's cache compares geometry but not atoms.info, where a structure's charge and spin go: a result
            # for one state must never answer for another at the same geometry.
            self.calculator.reset()
            atoms.calc = self.calculator
            energies.append(float(atoms.get_potential_energy()))
            forces.append(np.asarray(atoms.get_forces(), dtype=float))
            if self.stress:
                stresses.append(np.asarray(atoms.get_stress(), dtype=float))
        return (energies, forces, stresses) if self.stress else (energies, forces)


def _torch_dtype(settings):
    import torch
    return torch.float64 if settings["dtype"] == "float64" else torch.float32


def load_mace_teacher(settings, device):
    """A MACE model, through MACE's own TorchSim interface. MACE models assume neutral singlets. ``options.head``
    picks the head of a model that has several."""
    _refuse_mace_task(settings)
    import torch
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model = MaceTorchSimModel(settings["checkpoint"], device=torch.device(device), dtype=_torch_dtype(settings),
                              compute_forces=True, **_model_options(settings))
    _require_mace_head(settings, getattr(model.model, "heads", None))
    return TorchSimTeacher(model, "mace-torch", supported_numbers=model.z_table.zs, stress=settings["compute_stress"])


load_mace_teacher.supports_stress = True


def _refuse_mace_task(settings):
    if settings.get("task") is not None:
        raise ValueError(f"teacher.task is {settings['task']!r}, but a MACE teacher takes no task. Remove it, and "
                         "name the head of a model that has several in teacher.options.head.")


def _require_mace_head(settings, heads):
    """Refuse a model with several heads, each trained on another level of theory, unless the settings name one."""
    head = _head(settings)
    if head is not None and (isinstance(head, bool) or not isinstance(head, (str, int))):
        raise ValueError(f"teacher.options.head must be a head's name or index, not {head!r}.")
    if not heads:
        return
    if head is None and len(heads) > 1:
        raise ValueError(f"The MACE model {settings['checkpoint']} has several heads, {list(heads)}, each trained on a "
                         "different level of theory. Name one in teacher.options.head. Labels made without naming one "
                         f"came from {_default_mace_head(heads)!r}.")
    if (isinstance(head, str) and head not in heads) or (isinstance(head, int) and not 0 <= head < len(heads)):
        raise ValueError(f"teacher.options.head is {head!r}, but the MACE model {settings['checkpoint']} has the heads "
                         f"{list(heads)}.")


def _default_mace_head(heads):
    """The head MACE uses when none is named: one called "default", or else the first."""
    return next((head for head in heads if head.lower() == "default"), heads[0])


@functools.lru_cache(maxsize=1)
def _read_mace_heads(checkpoint, sha256):
    if util.find_spec("mace") is None or util.find_spec("torch") is None:
        return None
    import torch
    try:
        return tuple(getattr(torch.load(checkpoint, map_location="cpu", weights_only=False), "heads", None) or ())
    except Exception:  # The worker that loads the model reports what is wrong with it.
        return None


def _mace_heads(settings):
    """The heads of the checkpoint, or ``None`` where MACE isn't installed, as on some coordinators."""
    return _read_mace_heads(settings["checkpoint"], cached_sha256(settings["checkpoint"]))


def _check_mace_settings(settings):
    """At startup, where MACE is installed; otherwise each worker checks the head as it loads the model."""
    _refuse_mace_task(settings)
    _require_mace_head(settings, _mace_heads(settings))


def _resolve_mace_head(settings, head):
    """The name of the head that ``head``, a name, an index or ``None``, picks, or ``head`` if the heads are unknown."""
    heads = _mace_heads(settings)
    if not heads:
        return head
    return _default_mace_head(heads) if head is None else heads[head] if isinstance(head, int) else head


load_mace_teacher.validate_settings = _check_mace_settings
load_mace_teacher.resolve_head = _resolve_mace_head


def load_uma_teacher(settings, device):
    """A UMA model, through fairchem's own TorchSim interface. ``task`` picks the UMA head."""
    load_uma_teacher.validate_settings(settings)
    import torch
    from fairchem.core.calculate.torchsim_interface import FairChemModel

    model = FairChemModel(settings["checkpoint"], device=torch.device(device), dtype=_torch_dtype(settings),
                          task_name=settings["task"], **_model_options(settings))
    # Only the molecular task takes total charge and spin multiplicity.
    return TorchSimTeacher(model, "fairchem-core", supports_charge_spin=settings["task"] == "omol",
                           supports_periodic=uma_task_supports_periodic(settings["task"]),
                           stress=settings["compute_stress"])


load_uma_teacher.supports_stress = True


def uma_task_supports_periodic(task):
    """Whether a UMA task was trained on periodic structures. fairchem's ``omol`` data are all aperiodic."""
    return task != "omol"


def _require_task(settings):
    if not isinstance(settings.get("task"), str) or not settings["task"]:
        raise ValueError("A UMA teacher needs teacher.task, such as 'omol' for molecules or 'omat' for materials. "
                         "There is no default, because each task is a different level of theory.")


load_uma_teacher.validate_settings = _require_task


def _fail(molecule, reason):
    molecule.set_converged_flag(False)
    molecule.update_metadata({"qm_error": reason})


def _unsupported(teacher, molecule, settings):
    atoms = molecule.get_atoms()
    if settings["compute_stress"] and not atoms.get_pbc().all():
        return ("properties_list asks for stress, which is defined for fully periodic cells, and this structure isn't "
                "one; label only periodic structures, or drop stress from properties_list")
    if atoms.get_pbc().any() and not getattr(teacher, "supports_periodic", True) and not settings["allow_periodic"]:
        return ("This teacher's task was trained on non-periodic structures, such as UMA's omol, but this structure "
                "is periodic. Set teacher.allow_periodic to true to label periodic structures anyway")
    if teacher.supported_numbers is not None:
        missing = sorted(set(atoms.get_atomic_numbers().tolist()) - teacher.supported_numbers)
        if missing:
            return f"Teacher has no parameters for atomic numbers {missing}"
    charge, mult = molecule.get_metadata().get("charge", 0), molecule.get_metadata().get("mult", 1)
    try:
        charge, mult = integer(charge, "charge"), integer(mult, "mult", minimum=1)
        # A teacher that takes the state gets it for a molecule only if its electrons allow it.
        if teacher.supports_charge_spin and not atoms.get_pbc().any():
            checked_state(atoms.numbers, charge, mult)
    except ValueError as error:
        return str(error)
    if not teacher.supports_charge_spin and (charge != 0 or mult != 1):
        return f"Teacher assumes neutral singlets, but this structure has charge {charge} and multiplicity {mult}"
    return None


def _atoms(molecule, teacher):
    """The structure the teacher labels: a copy without constraints, such as a builder's ``FixAtoms``, which belong
    to sampling. With them, ASE would zero fixed atoms' forces or add a restraint's energy to the label."""
    atoms = molecule.get_atoms().copy()
    atoms.set_constraint()
    if teacher.supports_charge_spin:
        atoms.info["charge"] = int(molecule.get_metadata().get("charge", 0))
        atoms.info["spin"] = int(molecule.get_metadata().get("mult", 1))
    return atoms


def _evaluate(teacher, molecules, stress=False, batch_error=None):
    """Label molecules, splitting a failing batch in half until each failure is isolated."""
    try:
        returned = teacher.evaluate([_atoms(molecule, teacher) for molecule in molecules])
    except Exception as exc:
        return _split(teacher, molecules, stress, batch_error, exc)
    # A loader's mistake, not a structure's: splitting the batch would only repeat it for every structure.
    if len(returned) != (3 if stress else 2):
        loader = getattr(teacher, "label_source", {}).get("loader", type(teacher).__name__)
        raise TypeError(f"teacher.loader {loader!r} built a teacher whose evaluate returned {len(returned)} lists; "
                        + ("with stress in properties_list, it must return energies, forces and stresses"
                           if stress else "it must return energies and forces, and stresses only when "
                           "settings['compute_stress'] is true") + ".")
    energies, forces = returned[:2]
    stresses = returned[2] if stress else [None] * len(molecules)
    if len(energies) != len(molecules) or len(forces) != len(molecules) or len(stresses) != len(molecules):
        # Pairing them up would leave the extra structures without a label or a reason.
        return _split(teacher, molecules, stress, batch_error,
                      ValueError(f"Teacher returned {len(energies)} energies, {len(forces)} forces and "
                                 f"{len(stresses)} stresses for {len(molecules)} structures"))
    for molecule, energy, force, stress_value in zip(molecules, energies, forces, stresses):
        energy, force = float(energy), np.asarray(force, dtype=float)
        result = {"energy": energy, "forces": force}
        valid = math.isfinite(energy) and np.isfinite(force).all() and force.shape == (len(molecule.get_atoms()), 3)
        if stress:
            result["stress"] = np.asarray(stress_value, dtype=float)
            valid = valid and result["stress"].shape == (6,) and np.isfinite(result["stress"]).all()
        molecule.store_results(result)
        if valid:
            molecule.set_converged_flag(True)
        else:
            _fail(molecule, "Teacher returned non-finite or misshapen results")
    return None


def _split(teacher, molecules, stress, batch_error, exc):
    """Record ``exc`` as a lone structure's failure, or label each half of a failed batch on its own."""
    _free_memory()
    if len(molecules) == 1:
        first = f" (batch error: {batch_error})" if batch_error else ""
        return _fail(molecules[0], f"{type(exc).__name__}: {exc}{first}")
    half = len(molecules) // 2
    for part in (molecules[:half], molecules[half:]):
        _evaluate(teacher, part, stress, batch_error or f"{type(exc).__name__}: {exc}")
    return None


def _free_memory():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def label_with_teacher(molecule_objects, QM_config, properties_list=None, gpus_per_node=None,
                       master_directory=None):
    """Label molecules with the configured teacher, returning them in input order.

    Args:
        molecule_objects (list): MoleculesObject instances to label.
        QM_config (dict): The QM configuration, with its ``teacher`` block.
        properties_list (dict): ALF's property table, checked against what a teacher provides.
        gpus_per_node (int): Caps automatic GPU choice, as for samplers.
        master_directory (str): Resolves a relative checkpoint path.

    Returns:
        (list): The same molecules, each labeled or marked unconverged with a ``qm_error``.
    """
    molecule_objects = list(molecule_objects)
    settings = teacher_settings(QM_config, master_directory)
    if properties_list is not None:
        _validate_properties(properties_list)
    # The loader builds its model to compute stress when the run stores it.
    settings["compute_stress"] = _stress_requested(settings, properties_list)
    with _LOCK:
        teacher = load_teacher(settings, _device(settings, gpus_per_node))
        groups = {}
        for molecule in molecule_objects:
            molecule.update_metadata({LABEL_SOURCE: teacher.label_source})
            reason = _unsupported(teacher, molecule, settings)
            if reason is not None:
                _fail(molecule, reason)
            else:
                groups.setdefault(tuple(bool(p) for p in molecule.get_atoms().get_pbc()), []).append(molecule)
        for group in groups.values():
            _evaluate(teacher, group, settings["compute_stress"])
    return molecule_objects


@alf_task('QM', validate_config=validate_teacher_config, label_settings=teacher_label_settings)
def teacher_task(molecule_object, QM_config, properties_list, gpus_per_node=None, master_directory=None):
    """Label one structure with the configured teacher. Also used by ``"mode": "sequential"`` batching."""
    return label_with_teacher([molecule_object], QM_config, properties_list, gpus_per_node, master_directory)[0]


@alf_task('QM', validate_config=validate_teacher_config, label_settings=teacher_label_settings)
def teacher_batch_task(molecule_objects, QM_config, properties_list, gpus_per_node=None, master_directory=None):
    """Label a batch with one forward pass of the configured teacher, for ``"mode": "native"`` batching."""
    return label_with_teacher(molecule_objects, QM_config, properties_list, gpus_per_node, master_directory)
