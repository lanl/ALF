"""ALF's checks and per-structure settings for ASE's Quantum ESPRESSO calculator (``pw.x``).

The generic task builds ``EspressoProfile`` from ``QM_run_command`` and ``profile`` (``pseudo_dir``), and this module
adds what each structure needs: forces and stress when they are requested, a k-point mesh from
``kpoint_spacing_A_inv``, and the structure's charge and multiplicity. ALF labels single points, so ``calculation``
must be ``scf``.

ASE reads ``pw.x``'s total energy, which with smearing is the free energy the forces are derivatives of, as both
``energy`` and ``free_energy``. ASE reads the last results in the output whether or not the SCF converged, and
discards the geometry it prints, so :func:`check_completed` checks both.

Hybrid functionals are refused. ``pw.x`` repeats the SCF around each update of the exact exchange and prints the final
energy on a line that starts with ``!!``, which ASE's reader doesn't recognize; ASE would return an inner SCF's energy.
"""
from copy import deepcopy
from pathlib import Path
import re

import numpy as np
from ase.calculators.calculator import CalculationFailed
from ase.data import chemical_symbols

from alframework.tools.config import finite_float

from .kpoints import CELL_SPACING, spacing_kpoints

KPOINT_SPACING = True
OPTIONS = {'input_data', 'pseudopotentials', 'kpts', 'koffset', 'kspacing'}
PROPERTIES = {'energy', 'free_energy', 'forces', 'stress'}
SECTIONS = {'control', 'system', 'electrons', 'ions', 'cell', 'fcp', 'rism'}


#: ``control`` settings that name files and directories or set output, not what ``pw.x`` computes.
EXECUTION_CONTROL = ('outdir', 'prefix', 'pseudo_dir', 'wfcdir', 'verbosity', 'disk_io', 'max_seconds', 'iprint',
                     'title')


#: ``input_dft`` names, and the terms of a sum such as ``sla+pw+hse+pbc``, that include exact exchange in ``pw.x``
#: (``Modules/funct.f90`` and ``XClib/qe_dft_list.f90`` in its source).
HYBRID_FUNCTIONALS = {
    'pbe0', 'b86bpbex', 'bhahlyp', 'bhandhlyp', 'hse', 'gaup', 'gaupbe', 'b3lyp', 'b3lyp-v1r', 'x3lyp', 'scan0', 'cam',
    'campbe', 'pbe-ah', 'pbesol-ah', 'vdw-df-cx0', 'vdw-df-cx0p', 'vdw-df-ahcx', 'vdw-df-c090', 'vdw-df2-0',
    'vdw-df2-br0', 'vdw-df2-ah', 'vdw-df2-ahbr', 'hf', 'oep', 'pb0x', 'b3lp', 'x3lp', 'sca0', 'ahcx', 'ahf2', 'ahpb',
    'ahps', 'ahbr'}


def _lower_names(settings, where='input_data'):
    """A copy of ``settings`` with lower-case section and setting names, which ``pw.x`` and ASE take in any case. ALF
    looks settings up, and adds its own, under the lower-case names."""
    lowered = {}
    for name, value in settings.items():
        key = name.lower()
        if key in lowered:
            raise ValueError(f'{where} gives {key!r} twice, in different letter case. Keep one.')
        lowered[key] = _lower_names(value, f'{where} {key}') if isinstance(value, dict) else deepcopy(value)
    return lowered


def method_options(options):
    """``options`` without the ``control`` settings in :data:`EXECUTION_CONTROL`, given nested or flat.

    The names of the two sections ALF adds settings to are recorded in lower case. ALF once dropped ``CONTROL`` and
    ``SYSTEM``, so a record that spells them so belongs to labels made without their settings."""
    input_data = {name.lower() if name.lower() in ('control', 'system') else name: value
                  for name, value in deepcopy(options.get('input_data', {})).items()}
    for key in EXECUTION_CONTROL:
        input_data.pop(key, None)
        nested = input_data.get('control')
        if isinstance(nested, dict):
            nested.pop(key, None)
    return {**options, 'input_data': input_data} if 'input_data' in options else options


#: ``pw.x``'s own default for ``tot_magnetization``, which fixes nothing.
UNSET_MAGNETIZATION = -10000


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
    input_data = _lower_names(input_data)
    for section, value in input_data.items():
        if section in SECTIONS and not isinstance(value, dict):
            raise ValueError(f'input_data {section} must be a dictionary.')
    calculation = _setting(input_data, 'control', 'calculation')
    if calculation not in (None, 'scf'):
        raise ValueError("ALF labels single points, so input_data calculation must be 'scf'.")
    functional = _setting(input_data, 'system', 'input_dft')
    if functional is not None and HYBRID_FUNCTIONALS & {str(functional).strip().lower(),
                                                        *re.split(r'[+\s]+', str(functional).lower())}:
        raise ValueError(f"ALF can't label with Quantum ESPRESSO's hybrid functionals, such as input_dft "
                         f"{functional!r}: ASE doesn't read the final energy pw.x prints for them. Use a functional "
                         'without exact exchange, or another code, such as VASP or PySCF.')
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
    input_data = options['input_data'] = _lower_names(options.get('input_data', {}))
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
            spacing = finite_float(spacing, CELL_SPACING, positive=True, unit='in 1/Å')
            options['kpts'] = spacing_kpoints(atoms, CELL_SPACING, spacing, metadata.get('vacuum_axes', ()))
            options['koffset'] = (0, 0, 0)  # Γ-centered.
        elif atoms.pbc.any():
            raise ValueError(f'{CELL_SPACING} needs a structure periodic in all directions, or in none.')
        # A structure periodic in no direction is a molecule in a box: ASE writes Γ-point sampling.

    system = input_data.setdefault('system', {})
    state = {}
    if 'charge' in atoms.info:
        state['tot_charge'] = ('charge', atoms.info['charge'])
    if 'mult' in atoms.info:
        state['tot_magnetization'] = ('mult', atoms.info['mult'] - 1)
        if atoms.info['mult'] != 1:  # A singlet runs without spin, unless input_data sets nspin 2.
            state['nspin'] = ('mult', 2)
    for key, (name, value) in state.items():
        given = _setting(input_data, 'system', key)
        if given is not None and given != value and not (key == 'tot_magnetization' and given <= UNSET_MAGNETIZATION):
            raise ValueError(f"The structure's {name} is {atoms.info[name]}, which sets {key} to {value}, so "
                             f"input_data can't set {key} to {given!r}. Remove it, or label structures without "
                             f'their own {name}.')
        if 'nspin' in state or key != 'tot_magnetization':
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
    if 'mult' not in atoms.info and magnetization is not None and magnetization > UNSET_MAGNETIZATION:
        if isinstance(magnetization, bool) or not float(magnetization).is_integer():
            raise ValueError(f'input_data tot_magnetization {magnetization!r} must be a whole number, so that the '
                             'labels can record the multiplicity. Give each structure its own mult instead.')
        state['mult'] = abs(int(magnetization)) + 1
    return state


#: Tolerances for comparing the structure ``pw.x`` printed with the one sent: fractional coordinates, which ``pw.x``
#: prints to seven decimals in alat units, and the cell, relative, since ``alat`` itself is printed to four.
FRACTION_TOLERANCE, CELL_TOLERANCE = 1e-5, 1e-4


def check_completed(calc, atoms):
    """Require one converged SCF on ``atoms``, in a run that finished.

    ``pw.x`` prints ``JOB DONE`` when it finishes, ``convergence has been achieved`` after each converged SCF and
    ``convergence NOT achieved`` after one that isn't; an ``scf`` run has one SCF. The structure it printed must be
    the one ALF sent: the same elements in the same order, the same cell, and the same positions, modulo the cell.
    """
    from ase.io import read

    path = Path(calc.directory, calc.template.outputname)
    text = path.read_text()
    if 'JOB DONE' not in text:
        raise CalculationFailed(f'{path} lacks JOB DONE: pw.x did not finish.')
    if 'EXX self-consistency reached' in text:
        raise CalculationFailed(f"{path} is for a hybrid functional, whose final energy ASE doesn't read. The "
                                'pseudopotentials or input_dft set it; use a functional without exact exchange.')
    if 'convergence NOT achieved' in text:
        raise CalculationFailed(f'{path}: the SCF did not converge.')
    converged = text.count('convergence has been achieved')
    if converged != 1:
        raise CalculationFailed(f'{path} holds {converged} SCF calculations; an scf label has one.')
    printed = read(path, format='espresso-out', index=-1)
    if printed.get_chemical_symbols() != atoms.get_chemical_symbols():
        raise CalculationFailed(f'{path} is for species {printed.get_chemical_symbols()}, not '
                                f'{atoms.get_chemical_symbols()}.')
    if not np.allclose(printed.cell.array, atoms.cell.array, rtol=CELL_TOLERANCE, atol=CELL_TOLERANCE):
        raise CalculationFailed(f'{path} is for another cell than the structure sent.')
    shift = printed.cell.scaled_positions(printed.positions) - atoms.cell.scaled_positions(atoms.positions)
    if np.abs(shift - np.round(shift)).max() > FRACTION_TOLERANCE:
        raise CalculationFailed(f'{path} is for other atomic positions than the structure sent.')
