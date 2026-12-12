"""ALF's checks and settings for ASE's own Q-Chem calculator.

ALF labels single points, so only Q-Chem's single-point and force jobs are accepted. ASE writes the input and
reads the output: the SCF energy and the SCF gradient, so only methods whose energy is the SCF energy are accepted
(:func:`non_scf_method`).
"""
from copy import deepcopy
import re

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
