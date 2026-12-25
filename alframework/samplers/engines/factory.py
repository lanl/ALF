"""Construct a dynamics engine for the selected sampler backend.

``driver.engine`` names a built-in engine (``ase``, ``torchsim``, ``alchemi``, ``lammps``) or, for an engine of your
own, the import path of its class, such as ``"my_package.engines.MyEngine"``. An engine class takes the arguments
:func:`make_engine` passes, ``(atoms_list, models, dt, temperatures_K, rngs, calculator_options, device=...,
friction=...)``, and provides what the sampler calls: ``step``, ``observe``, ``atoms``, ``finish``,
``set_temperature``, ``scale_cell``, ``attach_trajectory`` and the per-trajectory ``steps`` counts (see
:class:`~alframework.samplers.engines.packed.PackedMLMDEngine`, which a packed engine can subclass, and
``alframework.testing.check_engine``). Set ``accepts_batched_calculator = True`` on a class that evaluates the
ensemble a ``batched_calculator`` loads; otherwise the sampler gives it the ``ase_calculator`` ensemble.

A class can also define:

- ``validate_settings(sampler_config, strategy)``, a static or class method that raises ``ValueError`` for sampler
  settings the engine doesn't support. The coordinator calls it before any task runs.
- ``validate_training(sampler_config, ML_config)``, a static or class method that raises ``ValueError`` for models
  the engine couldn't run once trained. The coordinator calls it at startup.
- ``load_models(model_directory, device, sampler_config)``, a static or class method that returns the ``models``
  argument in place of the ensemble that ``ase_calculator`` or ``batched_calculator`` loads.
- ``attach_directory(index, path)``, which the sampler calls for each trajectory before dynamics when ``meta_dir`` is
  set, with ``path`` the directory ``dynamics-<molecule id>`` in the task's metadata directory, for files the engine
  writes. The engine creates it if it writes there.
- ``close()``, which the sampler calls once after the last trajectory, also when sampling fails, to release
  resources such as a subprocess.

The class's module is imported on the coordinator to read these attributes, so it should import GPU libraries inside
the class.
"""

from alframework.samplers.engines.ase import ASEEngine
from alframework.tools.config import load_module_from_string

# Import paths of the built-in engines, so that their optional attributes can be read without constructing them.
BUILT_IN_ENGINES = {
    'ase': 'alframework.samplers.engines.ase.ASEEngine',
    'torchsim': 'alframework.samplers.engines.torchsim.TorchSimEngine',
    'alchemi': 'alframework.samplers.engines.alchemi.AlchemiEngine',
    'lammps': 'alframework.samplers.engines.lammps.LammpsEngine',
}


def engine_class(engine):
    """The engine class a built-in name or an import path names."""
    if engine in BUILT_IN_ENGINES:
        return load_module_from_string(BUILT_IN_ENGINES[engine])
    try:
        found = load_module_from_string(engine)
    except (ImportError, AttributeError, ValueError) as exc:
        raise ValueError(f'driver.engine {engine!r} could not be imported: {exc}') from exc
    if not isinstance(found, type):
        raise ValueError(f'driver.engine {engine!r} names {type(found).__name__}, not an engine class.')
    return found


def make_engine(engine, atoms_list, models, dt, temperatures_K, rngs, calculator_options=None, device=None, friction=0.02):
    """Construct the engine; optional GPU libraries are imported only when selected."""
    if engine == 'ase':
        return ASEEngine(atoms_list, models, dt, temperatures_K, rngs, calculator_options, friction=friction)
    if engine in BUILT_IN_ENGINES or (isinstance(engine, str) and '.' in engine):
        return engine_class(engine)(atoms_list, models, dt, temperatures_K, rngs, calculator_options,
                                    device=device or 'cpu', friction=friction)
    raise ValueError(f'Unsupported dynamics engine: {engine!r}.')
