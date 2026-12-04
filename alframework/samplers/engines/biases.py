"""The dynamics biases of ``MLMD_calculator_options``, shared by every engine.

``well_params`` is a spherical well: each atom farther than ``r_start`` from ``origin`` feels a constant inward
force ``force`` (eV/Angstrom), times its mass when ``mass_weighted`` (default), with energy ``force * depth``
(times the mass). ``udd_bias_weight`` is uncertainty-driven dynamics: the energy gains ``weight * sigma``, the
members' energy spread, and the forces its gradient. ``udd_bias_eps`` (default ``1e-12``) is the spread at or below
which the bias force is zero.

The functions take NumPy arrays or torch tensors and return the same kind, so the ASE calculator, the packed
engines and LAMMPS's ML-IAP ensemble apply the same formulas.
"""

CALCULATOR_OPTIONS = ('well_params', 'udd_bias_weight', 'udd_bias_eps', 'debug_print')
WELL_PARAMS = ('r_start', 'force', 'origin', 'zero_properties', 'mass_weighted')


def calculator_options(options, engine_name):
    """``MLMD_calculator_options`` checked for an engine: ``well_params`` (a dict or None), ``udd_bias_weight`` (a
    float or None) and ``udd_bias_eps``. ``debug_print`` is accepted and has no effect."""
    options = dict(options or {})
    unknown = set(options) - set(CALCULATOR_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown MLMD_calculator_options for the {engine_name} engine: {sorted(unknown)}.')
    well = options.get('well_params')
    if well is not None:
        unknown = set(well) - set(WELL_PARAMS)
        if unknown:
            raise ValueError(f'Unknown well_params: {sorted(unknown)}.')
    return {'well_params': None if well is None else dict(well),
            'udd_bias_weight': options.get('udd_bias_weight'),
            'udd_bias_eps': float(options.get('udd_bias_eps', 1e-12))}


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
    # Atoms inside the well have no force; the offset only keeps the division finite at the origin.
    unit = relative / (distance + 1e-4 * (depth < 0))[:, None]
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
