"""The dynamics biases of ``MLMD_calculator_options``, shared by every engine.

``well_params`` is a spherical well: each atom farther than ``r_start`` from ``origin`` feels a constant inward
force ``force`` (eV/Angstrom), times its mass when ``mass_weighted`` (default), with energy ``force * depth``
(times the mass). For uncertainty-driven dynamics, add ``udd_bias_weight * sigma`` to the energy and its
negative gradient to the forces. Here sigma is the population standard deviation of total energies in eV.
Negative weights favor disagreement. At or below ``udd_bias_eps`` (default ``1e-12`` eV), only the bias force
is zeroed.

The functions take NumPy arrays or torch tensors and return the same kind, so the ASE calculator, the packed
engines and LAMMPS's ML-IAP ensemble apply the same formulas.
"""

from alframework.tools.config import finite_float

CALCULATOR_OPTIONS = ('well_params', 'udd_bias_weight', 'udd_bias_eps', 'debug_print')
WELL_PARAMS = ('r_start', 'force', 'origin', 'zero_properties', 'mass_weighted')


def udd_settings(weight, eps=1e-12, *, n_models=None, prefix=''):
    """Check the signed ensemble bias and its force threshold before dynamics."""
    if weight is not None:
        weight = finite_float(weight, prefix + 'udd_bias_weight')
    eps = finite_float(eps, prefix + 'udd_bias_eps', minimum=0, unit='in eV')
    if weight and n_models is not None and n_models < 2:
        raise ValueError(f'{prefix}udd_bias_weight={weight} needs at least two ensemble members to measure energy '
                         f'disagreement. Received {n_models}. Supply an ensemble or disable the bias.')
    return weight, eps


def configured_udd(options, *, legacy_weight=None, n_models=None):
    """Read the bias from MLMD_calculator_options, allowing the UDD task's legacy weight."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f'MLMD_calculator_options must be a dictionary or null. Received {options!r}.')
    weight = options.get('udd_bias_weight')
    if legacy_weight is not None:
        legacy_weight = finite_float(legacy_weight, 'udd_bias_weight')
        if weight is None:
            weight = legacy_weight
        elif weight != legacy_weight:
            raise ValueError(f'Top-level udd_bias_weight={legacy_weight} conflicts with '
                             f'MLMD_calculator_options.udd_bias_weight={weight!r}. Keep only the nested setting.')
    return udd_settings(weight, options.get('udd_bias_eps', 1e-12), n_models=n_models,
                        prefix='MLMD_calculator_options.')


def sampler_udd(config, *, allow_legacy=False, n_models=None):
    """Check weight placement before loading models, then check the ensemble size when known."""
    legacy = config.get('udd_bias_weight')
    if legacy is not None and not allow_legacy:
        raise ValueError(f'This sampler does not read top-level udd_bias_weight={legacy!r}. '
                         'Set MLMD_calculator_options.udd_bias_weight instead.')
    return configured_udd(config.get('MLMD_calculator_options'), legacy_weight=legacy, n_models=n_models)


def calculator_options(options, engine_name, *, n_models=None):
    """``MLMD_calculator_options`` checked for an engine: ``well_params`` (a dict or None), ``udd_bias_weight`` (a
    float or None) and ``udd_bias_eps``. ``debug_print`` is accepted and has no effect."""
    weight, eps = configured_udd(options, n_models=n_models)
    options = options or {}
    unknown = set(options) - set(CALCULATOR_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown MLMD_calculator_options for the {engine_name} engine: {sorted(unknown)}.')
    well = options.get('well_params')
    if well is not None:
        unknown = set(well) - set(WELL_PARAMS)
        if unknown:
            raise ValueError(f'Unknown well_params: {sorted(unknown)}.')
    return {'well_params': None if well is None else dict(well), 'udd_bias_weight': weight, 'udd_bias_eps': eps}


def _like(values, data):
    """``data`` as an array of the same kind, dtype and device as ``values``."""
    if hasattr(values, 'new_tensor'):
        return values.new_tensor(data)
    import numpy as np
    return np.asarray(data, dtype=values.dtype)


def well_atom_energies_forces(positions, masses, params):
    """Each atom's well energy (eV) and force (eV/Angstrom) at ``positions`` (n, 3) for ``well_params``."""
    relative = positions - _like(positions, params.get('origin', [0.0, 0.0, 0.0]))
    weights = masses if params.get('mass_weighted', True) else masses * 0 + 1
    distance = ((relative ** 2).sum(1)) ** 0.5
    depth = distance - params['r_start']
    outside = depth > 0
    # The direction at the origin is zero, including when the well radius is zero.
    unit = relative / (distance + (distance == 0))[:, None]
    energies = weights * depth * outside * params['force']
    forces = -(unit * (outside * weights * params['force'])[:, None])
    return energies, forces


def udd_coefficients(member_energies, weight, eps):
    """The uncertainty-driven-dynamics bias of an ensemble, as per-member coefficients.

    Args:
        member_energies: Each member's energy, shape (members, ...), such as one energy per system.
        weight (float): ``udd_bias_weight``.
        eps (float): ``udd_bias_eps``.

    Returns:
        ``(coefficients, energy_bias)``: the bias force (or the bias of any quantity linear in the energy, such as
        pair forces) is ``sum_k coefficients[k] * (F_k - mean F)``, and the energy bias is ``weight * sigma``, with
        ``sigma`` the members' population standard deviation. The coefficients are zero where ``sigma <= eps``.
    """
    count = member_energies.shape[0]
    deviations = member_energies - member_energies.mean(0)
    spread = ((deviations ** 2).mean(0)) ** 0.5
    active = spread > eps
    scale = weight * active / (count * (spread + ~active))
    return deviations * scale, weight * spread
