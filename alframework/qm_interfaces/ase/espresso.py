"""ALF's checks and per-structure settings for ASE's Quantum ESPRESSO calculator (``pw.x``).

The generic task builds ``EspressoProfile`` from ``QM_run_command`` and ``profile`` (``pseudo_dir``), and this module
adds what each structure needs: forces and stress when they are requested, a k-point mesh from
``kpoint_spacing_A_inv``, and the structure's charge and multiplicity. ALF labels single points, so ``calculation``
must be ``scf``.

ASE reads ``pw.x``'s total energy, which with smearing is the free energy the forces are derivatives of, as both
``energy`` and ``free_energy``.
"""
from copy import deepcopy

from ase.data import chemical_symbols

from .kpoints import CELL_SPACING, checked_spacing, spacing_kpoints

KPOINT_SPACING = True
OPTIONS = {'input_data', 'pseudopotentials', 'kpts', 'koffset', 'kspacing'}
PROPERTIES = {'energy', 'free_energy', 'forces', 'stress'}
SECTIONS = {'control', 'system', 'electrons', 'ions', 'cell', 'fcp', 'rism'}


#: ``control`` settings that name files and directories or set output, not what ``pw.x`` computes.
EXECUTION_CONTROL = ('outdir', 'prefix', 'pseudo_dir', 'wfcdir', 'verbosity', 'disk_io', 'max_seconds', 'iprint',
                     'title')


def method_options(options):
    """``options`` without the ``control`` settings in :data:`EXECUTION_CONTROL`, given nested or flat."""
    input_data = deepcopy(options.get('input_data', {}))
    for key in EXECUTION_CONTROL:
        input_data.pop(key, None)
        nested = input_data.get('control')
        if isinstance(nested, dict):
            nested.pop(key, None)
    return {**options, 'input_data': input_data} if 'input_data' in options else options


def _setting(input_data, section, key):
    """A ``pw.x`` setting, given either inside its namelist section or flat, as ASE accepts both."""
    nested = input_data.get(section)
    if isinstance(nested, dict) and key in nested:
        return nested[key]
    return input_data.get(key)


def validate_config(options, command, properties=None):
    """Check Quantum ESPRESSO settings at coordinator startup, without running ``pw.x``."""
    unknown = set(options) - OPTIONS
    if unknown:
        raise ValueError(f'Unknown Quantum ESPRESSO options: {sorted(unknown)}. Put pw.x settings in input_data.')
    input_data = options.get('input_data', {})
    if not isinstance(input_data, dict):
        raise ValueError('input_data must be a dictionary of pw.x settings.')
    for section, value in input_data.items():
        if section.lower() in SECTIONS and not isinstance(value, dict):
            raise ValueError(f'input_data {section} must be a dictionary.')
    calculation = _setting(input_data, 'control', 'calculation')
    if calculation not in (None, 'scf'):
        raise ValueError("ALF labels single points, so input_data calculation must be 'scf'.")
    pseudopotentials = options.get('pseudopotentials')
    if (not isinstance(pseudopotentials, dict) or not pseudopotentials
            or any(symbol not in chemical_symbols[1:] for symbol in pseudopotentials)
            or any(not isinstance(name, str) or not name for name in pseudopotentials.values())):
        raise ValueError('pseudopotentials must map element symbols to pseudopotential file names.')
    if properties and set(properties) - PROPERTIES:
        raise ValueError(f'Quantum ESPRESSO gives {sorted(PROPERTIES)}, not '
                         f'{sorted(set(properties) - PROPERTIES)}.')


def options_for_structure(options, atoms, metadata, QM_config, properties):
    """The calculator options for one structure."""
    options = deepcopy(options)
    missing = set(atoms.get_chemical_symbols()) - set(options['pseudopotentials'])
    if missing:
        raise ValueError(f'pseudopotentials has no file for {sorted(missing)}.')
    if not atoms.cell.rank == 3:
        raise ValueError('Quantum ESPRESSO needs a full cell; give a nonperiodic structure a box with vacuum.')
    input_data = options.setdefault('input_data', {})
    control = input_data.setdefault('control', {})
    if 'forces' in properties:
        control['tprnfor'] = True
    if 'stress' in properties:
        control['tstress'] = True

    spacing = QM_config.get(CELL_SPACING)
    if spacing is not None:
        if any(options.get(key) is not None for key in ('kpts', 'kspacing')):
            raise ValueError(f'{CELL_SPACING} cannot be combined with kpts or kspacing.')
        if atoms.pbc.all():
            options['kpts'] = spacing_kpoints(atoms, CELL_SPACING, checked_spacing(spacing),
                                              metadata.get('vacuum_axes', ()))
            options['koffset'] = (0, 0, 0)  # Γ-centered.
        elif atoms.pbc.any():
            raise ValueError(f'{CELL_SPACING} needs a structure periodic in all directions, or in none.')
        # A structure periodic in no direction is a molecule in a box: ASE writes Γ-point sampling.

    system = input_data.setdefault('system', {})
    state = {}
    if 'charge' in atoms.info:
        state['tot_charge'] = atoms.info['charge']
    if atoms.info.get('mult', 1) != 1:
        state.update(nspin=2, tot_magnetization=atoms.info['mult'] - 1)
    for key, value in state.items():
        given = _setting(input_data, 'system', key)
        if given is not None and given != value:
            raise ValueError(f"The structure's charge and multiplicity set {key}, so input_data can't also set it.")
        system[key] = value
    return options


def labeled_state(options, atoms):
    """The charge and multiplicity ``pw.x`` labels a structure with, for the shard to store, as ORCA and Q-Chem
    record theirs: what the structure doesn't give itself, ``input_data`` sets, a charge from ``tot_charge`` and a
    multiplicity from ``tot_magnetization`` + 1. Without ``tot_magnetization`` no multiplicity is fixed, and none is
    recorded."""
    input_data = options.get('input_data', {})
    state = {}
    charge = _setting(input_data, 'system', 'tot_charge')
    if 'charge' not in atoms.info and charge is not None:
        if isinstance(charge, bool) or not float(charge).is_integer():
            raise ValueError(f'input_data tot_charge {charge!r} must be a whole number, so that the labels can record '
                             'it. Give each structure its own charge instead.')
        state['charge'] = int(charge)
    magnetization = _setting(input_data, 'system', 'tot_magnetization')
    if 'mult' not in atoms.info and magnetization is not None and magnetization > -10000:  # -10000: unset in pw.x
        if isinstance(magnetization, bool) or not float(magnetization).is_integer():
            raise ValueError(f'input_data tot_magnetization {magnetization!r} must be a whole number, so that the '
                             'labels can record the multiplicity. Give each structure its own mult instead.')
        state['mult'] = abs(int(magnetization)) + 1
    return state
