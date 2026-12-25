"""Labeling with ASE's VASP calculator.

:func:`VASP_ase_calculator_task` applies ALF's own VASP settings to each structure. In ``ase_calculator_task`` and
``ase_workflow_task``, ``input`` goes to ASE's ``Vasp`` as it is, and :func:`create_calculator` records the charge and
multiplicity it runs.
"""
import json
import re

import numpy as np

from alframework.tools.config import finite_float, integer
from alframework.tools.geometry import periodic_gaps
from alframework.tools.label_sources import LABEL_SOURCE
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task
from .generic import (STATE_KEYS, ase_label_source, configured_moments, fresh_scratch_directory, molecule_directory,
                      set_element_moments)
from .kpoints import CELL_SPACING as _CELL_SPACING, spacing_kpoints


_SLAB_SPACING = 'slab_kspacing_A_inv'


def _kpoint_spacing(config):
    """The one per-structure mesh setting in use, and its value, or ``(None, None)``."""
    chosen = [name for name in (_CELL_SPACING, _SLAB_SPACING) if config.get(name) is not None]
    if len(chosen) > 1:
        raise ValueError(f'{chosen[0]} cannot be combined with {chosen[1]}.')
    if not chosen:
        return None, None
    setting, = chosen
    spacing = finite_float(config[setting], setting, positive=True, unit='in 1/Å')
    options = config['input']
    if any(options.get(key) is not None for key in ('kpts', 'kspacing')):
        raise ValueError(f'{setting} cannot be combined with input.kpts or input.kspacing.')
    if options.get('gamma') is False:
        raise ValueError(f'{setting} requires a Gamma-centered mesh.')
    return setting, spacing


def validate_vasp_config(QM_config, master_config=None):
    """Check optional per-structure VASP settings at startup, and that the labels match those already stored."""
    _require_single_point(QM_config)
    _require_stress_tensor(QM_config, (master_config or {}).get('properties_list'))
    _check_configured_state(QM_config)
    _initial_moments(QM_config)
    _kpoint_spacing(QM_config)
    _slab_dipole_enabled(QM_config)
    _molecule_dipole_enabled(QM_config)
    from alframework.tools import label_settings
    try:
        label_settings.check(master_config, *vasp_label_settings(QM_config))
    except ValueError as error:
        if 'vasp_molecule_dipole_correction' not in str(error):
            raise
        raise ValueError(f'{error} For VASP, set molecule_dipole_correction: false matches labels without the '
                         'correction, such as those from ALF main, and true corrects molecules in a box '
                         'from now on.') from None


def vasp_label_settings(QM_config):
    """The settings that change what a VASP label means: whether molecules in a box get IDIPOL=4, whether slabs get
    the slab dipole correction, the per-structure k-point spacing policy (the setting and its value, not the
    mesh it gives each structure), the spin and charge tags in ``input`` with any ``initial_magnetic_moments``, and
    its other tags but those that set parallelization, start-up and output (``vasp_method``).

    The molecule correction counts as set explicitly when ``molecule_dipole_correction`` is given, or when the input
    sets its own dipole tags: it's on by default, unlike ALF main. The slab correction, the spacing, the electronic
    state and the method always count as explicit, since their defaults (off, no spacing, VASP's own) are what main
    did."""
    setting, spacing = _kpoint_spacing(QM_config)
    moments = _initial_moments(QM_config)
    settings = {'vasp_molecule_dipole_correction': _molecule_dipole_enabled(QM_config),
                'vasp_slab_dipole_correction': _slab_dipole_enabled(QM_config),
                'vasp_kpoint_spacing': None if setting is None else {setting: spacing},
                'vasp_electronic_state': {key: QM_config['input'][key] for key in _STATE_TAGS
                                          if QM_config['input'].get(key) is not None}
                | ({} if moments is None else {'initial_magnetic_moments': moments}),
                'vasp_method': json.loads(json.dumps(
                    {key: value for key, value in QM_config['input'].items()
                     if key.lower() not in _EXECUTION_TAGS + _STATE_TAGS}, sort_keys=True, default=str))}
    explicit = {'vasp_slab_dipole_correction', 'vasp_kpoint_spacing', 'vasp_electronic_state', 'vasp_method'}
    if (QM_config.get('molecule_dipole_correction') is not None
            or any(QM_config['input'].get(key) is not None for key in _DIPOLE_TAGS)):
        explicit.add('vasp_molecule_dipole_correction')
    return settings, explicit


_DIPOLE_TAGS = ('ldipol', 'idipol', 'dipol')
#: ``input`` tags that set parallelization, start-up and output, not what VASP computes; every other tag goes in
#: ``vasp_method``.
_EXECUTION_TAGS = ('ncore', 'npar', 'kpar', 'lplane', 'nsim', 'nblock', 'kblock', 'lscalapack', 'lscalu', 'istart',
                   'lwave', 'lcharg', 'lvtot', 'lvhar', 'laechg', 'lelf', 'lorbit', 'nwrite')
#: The ``input`` tags that set the electronic state every structure without its own charge or multiplicity gets.
_STATE_TAGS = ('ispin', 'nupdown', 'nelect', 'charge', 'magmom')


def _molecule_dipole_enabled(config):
    """Whether molecules in a box get IDIPOL=4: on by default, unless the input sets its own dipole tags."""
    own_tags = any(config['input'].get(key) is not None for key in _DIPOLE_TAGS)
    enabled = config.get('molecule_dipole_correction')
    if enabled is None:
        return not own_tags
    if type(enabled) is not bool:
        raise ValueError('molecule_dipole_correction must be Boolean.')
    if enabled and own_tags:
        raise ValueError('molecule_dipole_correction sets LDIPOL, IDIPOL and DIPOL automatically.')
    return enabled


def _centered_in_box(atoms):
    """A copy of a nonperiodic structure with its center of mass at the middle of its cell, where IDIPOL=4
    centers the correction. The labels don't change: energies and forces don't depend on where the molecule is."""
    cell = atoms.cell
    if cell.rank != 3:
        raise ValueError('molecule_dipole_correction needs a full cell around each nonperiodic structure.')
    centered = atoms.copy()
    centered.positions += cell.array.sum(axis=0) / 2 - atoms.get_center_of_mass()
    scaled = centered.get_scaled_positions(wrap=False)
    if (scaled <= 0).any() or (scaled >= 1).any():
        raise ValueError("The structure doesn't fit inside its cell around the middle; molecule_dipole_correction "
                         'needs vacuum around the whole molecule.')
    return centered


def _require_single_point(config):
    """Refuse ionic motion: ALF stores each label on the geometry it gave VASP, so the energy and forces must be
    that geometry's. VASP moves the ions when ``nsw`` > 0 unless ``ibrion`` is -1; with ``ibrion`` unset it runs
    molecular dynamics."""
    options = config['input']
    nsw, ibrion = options.get('nsw'), options.get('ibrion')
    if nsw is not None and int(nsw) > 0 and (ibrion is None or int(ibrion) != -1):
        raise ValueError(f'VASP input nsw={nsw} with ibrion={ibrion} moves the ions, but ALF stores each label on '
                         'the geometry it was given. Set nsw to 0, or ibrion to -1, for a single point.')


def _require_stress_tensor(config, properties):
    """Refuse an input for which VASP computes no full stress tensor when ``properties_list`` asks for stress. VASP
    computes it for ``isif`` 2 or more, and only the trace for 1; ``isif`` defaults to 0 with ``ibrion`` 0 or
    ``lhfcalc``, and to 2 otherwise."""
    if 'stress' not in (properties or {}):
        return
    options = config['input']
    isif, ibrion, lhfcalc = options.get('isif'), options.get('ibrion'), options.get('lhfcalc')
    if isif is not None and int(isif) < 2:
        raise ValueError(f'properties_list asks for stress, but VASP input isif={isif} computes '
                         f'{"only its trace" if int(isif) == 1 else "none"}; set isif to 2 for the full stress '
                         'tensor at a fixed cell, or drop stress from properties_list.')
    hybrid = lhfcalc is True or str(lhfcalc).strip('.').lower() in ('true', 't')
    if isif is None and (hybrid or (ibrion is not None and int(ibrion) == 0)):
        raise ValueError(f'properties_list asks for stress, but VASP input {"lhfcalc" if hybrid else "ibrion=0"} '
                         'makes isif default to 0, which computes no stress; set isif to 2 in input, or drop '
                         'stress from properties_list.')


def _periodic_for_vasp(atoms):
    """The atoms VASP calculates: a structure periodic in no direction, such as a molecule or quantum dot in a box,
    as a periodic copy of its box, since VASP is always periodic and ASE refuses nonperiodic atoms. The stored
    structure keeps its own ``pbc``."""
    if atoms.pbc.all():
        return atoms
    if atoms.pbc.any():
        raise ValueError(f'VASP labels structures periodic in all directions or in none, not pbc='
                         f'{atoms.pbc.tolist()}; give the structure a full cell and make it periodic in all '
                         'directions, with vacuum along the others.')
    if atoms.cell.rank != 3:
        raise ValueError('VASP labels a nonperiodic structure in its box: give the structure a full cell with vacuum '
                         'on every side.')
    atoms = atoms.copy()
    atoms.pbc = True
    return atoms


def _initial_moments(config):
    """``initial_magnetic_moments``, which need a spin-polarized run."""
    moments = configured_moments(config, config['input'])
    if moments is not None and config['input'].get('ispin') == 1:
        raise ValueError('initial_magnetic_moments needs a spin-polarized run, but input.ispin is 1; set it to 2 or '
                         'remove one of them.')
    return moments


def _slab_dipole_enabled(config):
    enabled = config.get('slab_dipole_correction', False)
    if type(enabled) is not bool:
        raise ValueError('slab_dipole_correction must be Boolean.')
    if enabled:
        options = config['input']
        if any(options.get(key) is not None for key in _DIPOLE_TAGS):
            raise ValueError('slab_dipole_correction sets LDIPOL, IDIPOL and DIPOL automatically.')
        if options.get('nelect') is not None or any(
                options.get(key) not in (None, 0) for key in ('charge', 'net_charge')):
            raise ValueError('slab_dipole_correction requires neutral slabs and cannot override electron counts.')
    return enabled


def _slab_dipole_center(atoms, metadata):
    cell = atoms.cell
    if (metadata.get('vacuum_axes') != ['c'] or not atoms.pbc.all()
            or not np.isfinite(cell.array).all() or cell.volume == 0
            or not np.allclose(cell.angles()[:2], 90, rtol=0, atol=1e-5)):
        raise ValueError('slab_dipole_correction requires a periodic slab with its vacuum along perpendicular c.')
    heights = atoms.get_scaled_positions(wrap=True)[:, 2]
    ordered, gaps = periodic_gaps(heights, 1)
    gap = np.argmax(gaps)
    # Measure positions from the middle of the vacuum so a wrapped slab stays contiguous.
    origin = ordered[gap] + gaps[gap] / 2
    center = origin + np.average((heights - origin) % 1, weights=atoms.get_masses())
    return [0.5, 0.5, float(center % 1)]


def _require_cubic_cell_for_charge(atoms, inputs):
    """Refuse a charged structure VASP would stop on: LDIPOL corrects charged cells only when they are cubic
    (https://www.vasp.at/wiki/index.php/LDIPOL)."""
    charge = inputs.get('charge') or 0
    lengths, angles = np.split(atoms.cell.cellpar(), 2)
    if not charge or not inputs.get('ldipol') or (np.allclose(lengths, lengths[0], rtol=1e-5)
                                                  and np.allclose(angles, 90, rtol=0, atol=1e-3)):
        return
    raise ValueError(f'VASP stops on LDIPOL for a structure with a charge of {int(charge):+d} unless its cell is '
                     f'cubic, and this cell has edges of {", ".join(f"{length:g}" for length in lengths)} Å and angles of '
                     f'{", ".join(f"{angle:g}" for angle in angles)}°. Give charged structures a cubic box, or turn '
                     'the correction off with molecule_dipole_correction: false (or by leaving ldipol out of input).')


def _spacing_kpoints(atoms, setting, spacing, vacuum_axes):
    if setting == _CELL_SPACING and not atoms.pbc.any():
        return [1, 1, 1]  # A molecule in a box has no dispersion to sample.
    return spacing_kpoints(atoms, setting, spacing, vacuum_axes, perpendicular_c=setting == _SLAB_SPACING)


def _molecule_dipole_applies(atoms, qm_config):
    return _molecule_dipole_enabled(qm_config) and not atoms.pbc.any()


def vasp_input_for_structure(atoms, qm_config, metadata):
    """Apply the labeler's per-structure spin, charge, reciprocal mesh and dipole settings."""
    inputs = qm_config['input'].copy()
    setting, spacing = _kpoint_spacing(qm_config)
    if _molecule_dipole_applies(atoms, qm_config):
        inputs.update(ldipol=True, idipol=4, dipol=[0.5, 0.5, 0.5])
    mult = integer(metadata.get('mult', 1), 'mult', minimum=1)
    if mult == 1 and 'mult' in metadata and _nupdown(inputs) not in (None, 0):
        raise ValueError(f"A structure with multiplicity 1 can't use VASP nupdown {inputs['nupdown']}")
    if mult != 1:
        # A structure's own multiplicity fixes its spin, as in ALF's other labelers.
        if inputs.get('ispin') == 1:
            raise ValueError(f"A structure with multiplicity {mult} can't use VASP ispin 1")
        if _nupdown(inputs) not in (None, mult - 1):
            raise ValueError(f"A structure with multiplicity {mult} can't also set VASP nupdown to another value")
        inputs.update(ispin=2, nupdown=mult - 1)
    if 'charge' in metadata:
        # A structure's own charge takes precedence over the configured one, as in ALF's other labelers.
        if inputs.get('nelect') is not None:
            raise ValueError("A structure with its own charge can't also set VASP nelect")
        if inputs.get('net_charge') is not None:
            # ASE gives net_charge the opposite sign of charge, and 3.29 no longer reads it.
            raise ValueError("A structure with its own charge can't also set the deprecated VASP net_charge")
        inputs['charge'] = integer(metadata['charge'], 'charge')
    _require_cubic_cell_for_charge(atoms, inputs)
    if 'quantum_dot_builder' in metadata:
        if (qm_config.get(_SLAB_SPACING) is not None or _slab_dipole_enabled(qm_config)
                or inputs.get('idipol') in (1, 2, 3)):
            raise ValueError('Quantum dots require Γ-only sampling and cannot use slab-specific VASP settings')
        if inputs.get('kspacing') is not None or inputs.get('gamma') is False:
            raise ValueError('Quantum dots require an explicit Γ-only VASP mesh')
        for mesh in (inputs.get('kpts'), metadata.get('kpoints')):
            if mesh is not None and not np.array_equal(mesh, [1, 1, 1]):
                raise ValueError('Quantum dots require a Γ-only 1 × 1 × 1 VASP mesh')
        return dict(inputs, kpts=[1, 1, 1], gamma=True)
    if spacing is not None:
        if 'kpoints' in metadata:
            raise ValueError(f'{setting} cannot be combined with molecule metadata kpoints.')
        vacuum_axes = ('c',) if setting == _SLAB_SPACING else metadata.get('vacuum_axes', ())
        inputs.update(kpts=_spacing_kpoints(atoms, setting, spacing, vacuum_axes), gamma=True)
    elif 'kpoints' in metadata:
        inputs['kpts'] = metadata['kpoints']
    if _slab_dipole_enabled(qm_config) and 'surface_builder' in metadata:
        if inputs.get('charge'):
            raise ValueError('slab_dipole_correction requires neutral slabs, but this one has charge '
                             f'{inputs["charge"]}. Label charged slabs without the correction, in a separate run.')
        inputs.update(ldipol=True, idipol=3, dipol=_slab_dipole_center(atoms, metadata))
    return inputs


def _nupdown(inputs):
    """The unpaired electrons ``nupdown`` fixes, or None where it's unset or VASP's own default of -1."""
    return None if inputs.get('nupdown') == -1 else inputs.get('nupdown')


def _check_configured_state(QM_config):
    """Refuse an ``input`` charge or ``nupdown`` that no stored charge or multiplicity could describe."""
    inputs = QM_config['input']
    if inputs.get('charge') is not None:
        integer(inputs['charge'], 'input.charge')
    nupdown = _nupdown(inputs)
    if nupdown is not None and (isinstance(nupdown, bool) or not float(nupdown).is_integer() or nupdown < 0):
        raise ValueError(f'input.nupdown {nupdown!r} must be a nonnegative whole number, so that the labels can '
                         'record the multiplicity VASP ran (nupdown + 1). Give each structure its own mult instead.')


def vasp_state(calc, inputs, metadata):
    """The charge and multiplicity VASP labeled a structure with, for the shard to store, as ORCA and Q-Chem record
    theirs: what the structure's metadata doesn't give, ``inputs`` set. A charge comes from ``charge``, or from
    ``nelect`` against the neutral count of the POTCARs, and a multiplicity from ``nupdown``. Without ``nupdown``,
    an ``ispin: 2`` run fixes no multiplicity, and none is recorded."""
    state = {}
    if 'charge' not in metadata:
        if inputs.get('charge') is not None:
            state['charge'] = integer(inputs['charge'], 'input.charge')
        elif inputs.get('nelect') is not None:
            charge = calc.default_nelect_from_ppp() - inputs['nelect']
            if not float(charge).is_integer():
                raise ValueError(f'input.nelect {inputs["nelect"]!r} gives a charge of {charge:g}, which a label '
                                 'cannot record; give a whole number of electrons.')
            state['charge'] = int(charge)
    if 'mult' not in metadata and _nupdown(inputs) is not None:
        state['mult'] = int(inputs['nupdown']) + 1
    return state


def validate_config(options, command, properties=None):
    """Check ``input`` of a generic or workflow task at startup, for
    :func:`~alframework.qm_interfaces.ase.generic._configuration`."""
    _check_configured_state({'input': options})


def create_calculator(atoms, directory, options, command):
    """ASE's ``Vasp`` for a generic or workflow task, with the state it runs in ``metadata``, which the label keeps.

    ``input`` alone sets that state, so a structure with a charge or multiplicity of its own is refused unless
    ``input`` runs the same one. A structure with multiplicity 1 may run without ``nupdown``, which leaves the
    multiplicity to VASP.
    """
    from ase.calculators.vasp import Vasp

    calc = Vasp(atoms=atoms, directory=directory, **options, **({} if command is None else {'command': command}))
    if options.get('nelect') is not None:
        calc.initialize(atoms)  # Finds the POTCARs, whose electron count nelect is compared with.
    state = vasp_state(calc, options, {})
    own = {key: atoms.info[key] for key in STATE_KEYS if key in atoms.info}
    for key, name, tag, default in (('charge', 'charge', 'charge', 0), ('mult', 'multiplicity', 'nupdown', 1)):
        if key in own and own[key] != state.get(key, default):
            runs = f'runs {name} {state[key]}' if key in state else f'sets no {tag}'
            raise ValueError(f'The structure has {name} {own[key]}, but the VASP input {runs}. Change {tag} in input '
                             "to match, or label with VASP_ase_calculator_task, which gives VASP each structure's "
                             'own charge and multiplicity.')
    calc.metadata = {**own, **state}
    return calc


@alf_task('QM', validate_config=validate_vasp_config, label_settings=vasp_label_settings)
def VASP_ase_calculator_task(molecule_object, QM_config, QM_scratch_dir, properties_list):
    """ASE VASP calculator based on the parameters in qm_config.json.

    Args:
        molecule_object (MoleculesObject): An object from the class MoleculesObject.
        QM_config (dict): The QM configuration: ``QM_run_command``, the VASP calculator's ``input`` settings,
                          and optional ``initial_magnetic_moments``, ``kpoint_spacing_A_inv``,
                          ``slab_dipole_correction`` and ``molecule_dipole_correction``.
        QM_scratch_dir (str): Directory under which each molecule gets its own calculation directory.
        properties_list (dict): Dict whose keys are the properties that we would like ASE to extract from the OUTCAR
                                file and that will be stored in the database.

    Returns:
        (MoleculesObject): A MoleculesObject containing the results of the QM calculations.

    """
    from ase.calculators.vasp import Vasp as calc_class

    assert isinstance(molecule_object, MoleculesObject), 'molecule_object must be an instance of MoleculesObject'

    command = QM_config['QM_run_command']
    directory = molecule_directory(molecule_object, QM_scratch_dir)
    properties = list(properties_list.keys())
    atoms = molecule_object.get_atoms()

    metadata = molecule_object.get_metadata()
    calc_input = vasp_input_for_structure(atoms, QM_config, metadata)
    molecule_dipole = _molecule_dipole_applies(atoms, QM_config)
    if molecule_dipole:
        atoms = _centered_in_box(atoms)
    atoms = _periodic_for_vasp(atoms)
    if metadata.get('fixed_substrate_indices') and calc_input.get('nsw') in (None, 0):
        # Fixed layers constrain sampling. A static label includes the forces on those sites.
        atoms = atoms.copy()
        atoms.set_constraint()
    moments = _initial_moments(QM_config)
    if moments is not None:
        atoms = atoms.copy()
        set_element_moments(atoms, moments)
    # An earlier attempt's OUTCAR would pass for this structure's if VASP failed without an error.
    fresh_scratch_directory(directory)
    calc = calc_class(directory=directory, command=command, **calc_input)

    # Run the calculation
    calc.calculate(atoms=atoms, properties=properties)

    molecule_object.store_results(calc.results)

    convergedre = re.compile('aborting loop because EDIFF is reached')
    with open(directory + '/OUTCAR','r') as handle:
        txt = handle.read()
    if len(convergedre.findall(txt)) == 1:
        source = ase_label_source('VASP_ase_calculator_task', 'ase.calculators.vasp.Vasp', QM_config['input'],
                                  moments)
        setting, spacing = _kpoint_spacing(QM_config)
        if spacing is not None:
            source[setting] = spacing
        if _slab_dipole_enabled(QM_config) and 'surface_builder' in metadata:  # Where it applied, as below.
            source['slab_dipole_correction'] = True
        if molecule_dipole:  # Recorded where it applied, so periodic labels keep their source.
            source['molecule_dipole_correction'] = True
        molecule_object.update_metadata({LABEL_SOURCE: source, **vasp_state(calc, calc_input, metadata)})
        molecule_object.set_converged_flag(True)
    else:
        molecule_object.set_converged_flag(False)

    return molecule_object
