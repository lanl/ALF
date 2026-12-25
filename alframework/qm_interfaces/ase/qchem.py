"""ALF's checks and settings for ASE's own Q-Chem calculator.

ALF labels single points, so only Q-Chem's single-point and force jobs are accepted. ASE writes the input and
reads the output: the SCF energy and the SCF gradient, so only methods whose energy is the SCF energy are accepted
(:func:`non_scf_method`). Q-Chem can rotate a molecule before it calculates, and prints forces in the frame it used, so
its output must be for the orientation ALF sent (:func:`require_input_frame`).
"""
from copy import deepcopy
from pathlib import Path
import re

import numpy as np
from ase.calculators.qchem import QChem

from alframework.tools.config import integer

from .generic import _state

JOB_TYPES = ('SP', 'FORCE')
# The multiplicity sets the spin state, so initial magnetic moments don't apply.
SPIN_FROM_MULTIPLICITY = True


#: Q-Chem ``method``, ``exchange`` or ``correlation`` values whose energy isn't the SCF energy: MP2 and its
#: variants, coupled cluster, configuration interaction beyond CIS, ADC, EOM, RPA, CASSCF, and double hybrids.
NON_SCF_METHODS = re.compile(r'(ri-|ri|scs-|sos-|mos-|ri-scs-|ri-sos-|o|lo)?mp\d.*|.*cc(sd|2|d|3).*|q?cisd.*'
                             r'|cis\(d\)|adc.*|eom-.*|rpa|casscf.*'
                             r'|.*(b2plyp|b2gpplyp|dsd-|xyg3|xdh|-dh|qidh|ptpss|pwpb95).*|.*-2(\(lp\))?|.*\(2\)',
                             re.IGNORECASE)


def non_scf_method(options):
    """Why ``options``, Q-Chem ``$rem`` settings, give an energy or gradient other than the SCF one, or ``None``."""
    options = {str(key).lower(): value for key, value in options.items()}
    for key in ('method', 'exchange', 'correlation'):
        value = options.get(key)
        if isinstance(value, str) and NON_SCF_METHODS.fullmatch(value.strip()):
            return (f"Q-Chem {key} {value!r} gives an energy other than the SCF energy, which is the energy and "
                    "gradient ALF reads; use a Hartree-Fock or DFT method.")
    if str(options.get('cis_state_deriv', 0)).strip() not in ('0', 'false', 'False'):
        return ('Q-Chem cis_state_deriv asks for an excited state\'s gradient, but ALF reads the SCF energy and '
                'gradient; leave it out.')
    return None


#: How far, in Å, a printed coordinate may be from the one sent. ASE writes six decimals.
FRAME_TOLERANCE = 1e-4


def require_input_frame(text, positions, same_origin=False):
    """Raise ``ValueError`` if Q-Chem output ``text`` is for another orientation than ``positions`` (Å).

    By default Q-Chem rotates a molecule to its standard nuclear orientation and moves it to the origin. It prints the
    coordinates it used, and its gradient and multipole moments are in that frame. Moving the molecule changes no
    force, so only ``same_origin``, for moments that depend on the origin, refuses that. Output without the
    coordinates is accepted, since it doesn't tell.
    """
    *_, printed = text.split('Standard Nuclear Orientation (Angstroms)')
    if printed == text:
        return
    table = ''.join(re.split(r'^ *-{10,} *$', printed, maxsplit=2, flags=re.MULTILINE)[1:2])  # Between two rules.
    rows = re.findall(r'^ *\d+ +[A-Za-z]+((?: +-?\d+\.\d+){3}) *$', table, re.MULTILINE)
    if len(rows) != len(positions):
        raise ValueError(f'Q-Chem printed the orientation of {len(rows)} atoms, not {len(positions)}.')
    shift = np.array([row.split() for row in rows], dtype=float) - positions
    rotated = np.abs(shift - shift.mean(axis=0)).max() > FRAME_TOLERANCE
    if rotated or (same_origin and np.abs(shift).max() > FRAME_TOLERANCE):
        raise ValueError(f'Q-Chem {"rotated" if rotated else "moved"} the molecule, so its forces and moments are not '
                         'for the structure ALF sent. Add NO_REORIENT TRUE to the $rem settings. Where your Q-Chem '
                         'version lacks it, use SYM_IGNORE TRUE (Q-Chem 5 and 6.0) or POINT_GROUP_SYMMETRY FALSE.')


def check_completed(calc, atoms):
    """Require forces for the orientation ALF sent. ASE writes only ``SYM_IGNORE``, which newer versions replace."""
    if 'forces' in calc.results:
        require_input_frame(Path(calc.directory, f'{calc.prefix}.out').read_text(), atoms.positions)


#: Options that set how Q-Chem runs, not what it computes.
EXECUTION_OPTIONS = ('np', 'nt')


def method_options(options):
    """``options`` without the parallel settings, which don't change a label."""
    return {key: value for key, value in options.items() if key not in EXECUTION_OPTIONS}


def validate_config(options, command, properties=None):
    """Check Q-Chem settings at coordinator startup, without running Q-Chem."""
    integer(options.get('charge', 0), 'charge')
    integer(options.get('multiplicity', 1), 'multiplicity', minimum=1)
    for key in ('np', 'nt'):
        integer(options.get(key, 1), key, minimum=1)
    reason = non_scf_method(options)
    if reason is not None:
        raise ValueError(reason)
    jobtype = options.get('jobtype')
    if jobtype is None:
        return  # ASE chooses FORCE when forces are requested.
    if str(jobtype).upper() not in JOB_TYPES:
        raise ValueError('ASE Q-Chem supports jobtype SP or FORCE only.')
    if properties and 'forces' in properties and str(jobtype).upper() != 'FORCE':
        raise ValueError('Q-Chem forces require jobtype FORCE (or leave jobtype out).')


def create_calculator(atoms, directory, options, command):
    """ASE's Q-Chem calculator for one label, with the molecule's charge and multiplicity."""
    options = deepcopy(options)
    charge, mult = _state(atoms, options.get('charge', 0), options.get('multiplicity', 1))
    options.update(charge=charge, multiplicity=mult)
    calc = QChem(atoms=atoms, directory=directory, command=command, **options)
    # ASE's constructor rebuilds the command to add its CPU flags; a configured command is used as written.
    if command is not None:
        calc.command = command
    calc.metadata = {'qm_backend': 'qchem', 'charge': charge, 'mult': mult}
    return calc
