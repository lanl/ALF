"""Structure inputs and ligand placement shared by the surface and quantum dot builders.

``read_geometry`` reads a bulk, slab or dot file with its charge declarations, and ``check_neutral`` checks them.
An adsorbate entry names its geometry (``load_adsorbate`` reads a file or embeds a SMILES string), its anchor atoms
and where it may bind. ``prepare_adsorbates`` validates the entries and the composition settings,
``draw_composition`` picks the molecules for one structure, and ``sample_adsorbate`` orients one molecule over a
site and lifts it along the surface normal until it clears the substrate. ``place_ligands`` arranges a whole
composition over curved substrates, the quantum dot and the nanotube.

Placement keeps atoms of different molecules at least their summed covalent radii plus a gap apart. That bound
lets nonbonded hydrogens come within a bond length of each other, so placement also keeps ``vdw_clearance``, a
fraction of the pair's summed van der Waals radii (0.5 unless a config sets it; 0 turns it off) that every pair
except a ligand's anchor and the substrate must clear. A placement that breaks it is drawn again rather than lifted
further, so anchor bonds keep their length.

Retries would favor the anchors and orientations that clear most easily, so a ligand keeps the anchor of its first
attempt through its retries, and its tilt from the site normal is drawn from weighted bins (``tilt_bins``): by
default half near upright and half over the hemisphere, since an anchor whose own hydrogens or chain face the
substrate when upright rarely clears the van der Waals floor. A single ``max_tilt_deg`` is one bin and draws as it
always has.
"""

import hashlib
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from ase.data.vdw_alvarez import vdw_radii as _ALVAREZ_RADII
from ase.geometry import find_mic
from ase.io import read
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from alframework.tools.files import file_key


_CHARGE_TOLERANCE = 1e-6
_BOND_FORMATS = {'.mol', '.mdl', '.sdf'}


def source_key(filename, master_directory):
    if not isinstance(filename, str) or not filename:
        raise ValueError('Expected a local geometry filename')
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = Path(master_directory or '.') / path
    return file_key(path)


@dataclass(frozen=True)
class Geometry:
    atoms: Atoms
    charges: tuple = ()


@dataclass(frozen=True)
class AdsorbateInput:
    source_kind: str
    source: str
    atoms: Atoms
    anchor_count: int
    charge_sources: tuple
    force_field: str | None = None


def _validate_atoms(atoms, label):
    if not len(atoms) or not np.isfinite(atoms.positions).all() or (atoms.numbers <= 0).any():
        raise ValueError(f'{label}: expected nonempty, finite atomic geometry')


@lru_cache(maxsize=32)
def read_geometry(source, *, preserve_tags=False):
    filename = source[0]
    try:
        images = read(filename, index=':', parallel=False)
    except Exception as exc:
        raise ValueError(f'{filename}: could not read geometry: {exc}') from exc
    if len(images) != 1:
        raise ValueError(f'{filename}: expected exactly one structure')
    atoms = images[0]
    _validate_atoms(atoms, filename)
    for occupancies in atoms.info.get('occupancy', {}).values():
        if len(occupancies) != 1 or not np.isclose(next(iter(occupancies.values())), 1.0):
            raise ValueError(f'{filename}: partial occupancies require an ordered input geometry')

    charges = [(f'file:{name}', atoms.info[name]) for name in ('charge', 'total_charge') if name in atoms.info]
    if atoms.has('initial_charges'):
        initial = atoms.get_initial_charges()
        if not np.isfinite(initial).all():
            raise ValueError(f'{filename}: initial_charges must be finite')
        charges.append(('file:initial_charges', initial.sum()))
    # Carry only geometry to the builder, with selected charge declarations alongside it.
    clean = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
    if preserve_tags and atoms.has('tags'):
        clean.set_tags(atoms.get_tags())
    return Geometry(clean, tuple(charges))


def check_neutral(charges, config, key, label):
    """Check all available charge declarations, returning their provenance."""
    if key in config:
        charges = (*charges, (f'config:{key}', config[key]))
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value)
           for _, value in charges):
        raise ValueError(f'{label}: charge declarations must be finite numbers')
    values = [value for _, value in charges]
    if values and max(values) - min(values) > _CHARGE_TOLERANCE:
        raise ValueError(f'{label}: conflicting charge declarations: {dict(charges)}')
    if any(abs(value) > _CHARGE_TOLERANCE for value in values):
        raise ValueError(f'{label}: nonzero net charge is not supported: {dict(charges)}')
    return tuple(name for name, _ in charges)


def _molecule_distances(atoms, label):
    _validate_atoms(atoms, label)
    if atoms.pbc.any():
        raise ValueError(f'{label}: adsorbate must be a nonperiodic molecule')
    radii = covalent_radii[atoms.numbers]
    contact = radii[:, None] + radii
    distances = atoms.get_all_distances()
    if np.triu(distances < 0.65 * contact, k=1).any():
        raise ValueError(f'{label}: adsorbate contains overlapping atoms')
    return distances, contact


@lru_cache(maxsize=32)
def _coordinate_molecule(source):
    geometry = read_geometry(source)
    distances, contact = _molecule_distances(geometry.atoms, source[0])
    bonds = csr_matrix(np.triu(distances <= 1.25 * contact, k=1))
    if connected_components(bonds, directed=False, return_labels=False) != 1:
        raise ValueError(f'{source[0]}: adsorbate has disconnected fragments')
    return geometry


def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError("SMILES and MOL/SDF adsorbates need RDKit. Install ALF with 'pip install .[topology]'.") from exc
    return Chem, AllChem


def _check_bond_graph(molecule, chem, label):
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError(f'{label}: could not parse a nonempty molecule')
    if len(chem.GetMolFrags(molecule)) != 1:
        raise ValueError(f'{label}: adsorbate has disconnected fragments')


def _rdkit_geometry(molecule, chem, label):
    if molecule.GetNumConformers() != 1:
        raise ValueError(f'{label}: expected exactly one molecular geometry')
    atoms = Atoms(numbers=[atom.GetAtomicNum() for atom in molecule.GetAtoms()],
                  positions=molecule.GetConformer().GetPositions())
    distances, contact = _molecule_distances(atoms, label)
    for bond in molecule.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if distances[i, j] > 1.5 * contact[i, j]:
            raise ValueError(f'{label}: bond {i}–{j} is too long for an intact adsorbate')
    return Geometry(atoms, (('rdkit:formal_charge', int(chem.GetFormalCharge(molecule))),))


@lru_cache(maxsize=32)
def _bond_file_molecule(source):
    filename = source[0]
    chem, _ = _rdkit()
    try:
        if Path(filename).suffix.lower() == '.sdf':
            supplier = chem.SDMolSupplier(filename, removeHs=False)
            if len(supplier) != 1:
                raise ValueError('expected exactly one structure')
            molecule = supplier[0]
        else:
            molecule = chem.MolFromMolFile(filename, removeHs=False)
    except Exception as exc:
        raise ValueError(f'{filename}: could not read molecular geometry: {exc}') from exc
    _check_bond_graph(molecule, chem, filename)
    geometry = _rdkit_geometry(molecule, chem, filename)
    try:
        declarations = tuple((f'file:{name}', float(molecule.GetProp(name)))
                             for name in ('charge', 'total_charge') if molecule.HasProp(name))
    except ValueError as exc:
        raise ValueError(f'{filename}: charge declarations must be finite numbers') from exc
    return Geometry(geometry.atoms, (*geometry.charges, *declarations))


@lru_cache(maxsize=32)
def _smiles_molecule(smiles, seed, relax):
    chem, all_chem = _rdkit()
    label = f'SMILES {smiles!r}'
    options = chem.SmilesParserParams()
    options.removeHs = False
    try:
        molecule = chem.MolFromSmiles(smiles, options)
    except Exception as exc:
        raise ValueError(f'{label}: could not parse molecule: {exc}') from exc
    _check_bond_graph(molecule, chem, label)
    # Reject charged species before embedding, including isolated ions.
    check_neutral((('rdkit:formal_charge', chem.GetFormalCharge(molecule)),), {}, 'charge', label)
    anchor_count = molecule.GetNumAtoms()
    try:
        molecule = chem.AddHs(molecule)
        parameters = all_chem.ETKDGv3()
        digest = hashlib.sha256(f'{seed}|{smiles}'.encode()).digest()
        parameters.randomSeed = int.from_bytes(digest[:4], 'big') % (2**31 - 1)
        parameters.numThreads = 1
        result = all_chem.EmbedMolecule(molecule, parameters)
    except Exception as exc:
        raise ValueError(f'{label}: RDKit could not generate a conformer: {exc}') from exc
    if result < 0:
        raise ValueError(f'{label}: RDKit could not generate a conformer')
    force_field = _relax_conformer(molecule, all_chem, label) if relax else None
    return _rdkit_geometry(molecule, chem, label), anchor_count, force_field


def _relax_conformer(molecule, all_chem, label):
    if all_chem.MMFFHasAllMoleculeParams(molecule):
        name, optimize = 'MMFF94', all_chem.MMFFOptimizeMolecule
    elif all_chem.UFFHasAllMoleculeParams(molecule):
        name, optimize = 'UFF', all_chem.UFFOptimizeMolecule
    else:
        raise ValueError(f'{label}: neither MMFF94 nor UFF has parameters for this conformer')
    try:
        status = optimize(molecule, maxIters=500)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f'{label}: {name} optimization failed: {exc}') from exc
    if status != 0:
        raise ValueError(f'{label}: {name} optimization did not converge (status {status})')
    return name


def load_adsorbate(entry, master_directory, seed):
    if ('file' in entry) == ('smiles' in entry):
        raise ValueError('Each adsorbate must specify exactly one of file and smiles')
    relax = entry.get('relax_smiles', False)
    if type(relax) is not bool or (relax and 'smiles' not in entry):
        raise ValueError('relax_smiles must be Boolean and can only enable optimization for a SMILES adsorbate')
    force_field = None
    if 'smiles' in entry:
        smiles = entry['smiles']
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError('adsorbate smiles must be a nonempty string')
        geometry, anchor_count, force_field = _smiles_molecule(smiles, seed, relax)
        label = f'SMILES {smiles!r}'
        kind, name = 'smiles', smiles
    else:
        source = source_key(entry['file'], master_directory)
        label = source[0]
        reader = _bond_file_molecule if Path(label).suffix.lower() in _BOND_FORMATS else _coordinate_molecule
        geometry = reader(source)
        anchor_count = len(geometry.atoms)
        kind, name = 'file', label
    sources = check_neutral(geometry.charges, entry, 'charge', label)
    return AdsorbateInput(kind, name, geometry.atoms, anchor_count, sources, force_field)


# --- Placement -------------------------------------------------------------------------------------

_IN_PLANE = (True, True, False)

SITE_TYPES = ('ontop', 'bridge', 'hollow')
LENGTH_TOLERANCE = 1e-8
DEFAULT_PLACEMENT_ATTEMPTS = 24
DEFAULT_ARRANGEMENT_ATTEMPTS = 8
# On a dot or a tube, a ligand binds atop one exposed atom unless its entry asks for other sites.
LIGAND_DEFAULTS = {'mode': 'binding_sites', 'site_types': ['ontop']}

def checked_length(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f'{name} must be a finite {"nonnegative" if allow_zero else "positive"} number')
    return float(value)

#: The ``vdw_clearance`` of a config that doesn't set it: the fraction of their summed van der Waals radii that atoms
#: on different molecules keep apart.
DEFAULT_VDW_CLEARANCE = 0.5

def vdw_clearance(value, name='vdw_clearance'):
    """The validated fraction of summed van der Waals radii that nonbonded atom pairs clear: the default when unset,
    or None for 0, which keeps the covalent clearances alone."""
    if value is None:
        return DEFAULT_VDW_CLEARANCE
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a number from 0 to 1, where 0 keeps only the covalent clearances, '
                         f'not {value!r}')
    return float(value) or None

#: The largest tabulated van der Waals radius, in Å: how far a ``vdw_clearance`` check can reach.
MAX_VDW_RADIUS = float(np.nanmax(_ALVAREZ_RADII))

def _vdw_radii(numbers):
    """Alvarez's van der Waals radii (Dalton Trans. 2013, as ASE tabulates them) of ``numbers``, in Å."""
    radii = _ALVAREZ_RADII[numbers]
    if not np.isfinite(radii).all():
        missing = sorted({chemical_symbols[number] for number in np.asarray(numbers)[~np.isfinite(radii)]})
        raise ValueError(f'vdw_clearance needs van der Waals radii, which ASE does not tabulate for {missing}; '
                         'set vdw_clearance to 0 for structures with these elements')
    return radii

def pair_clearance(first, second, gap, vdw=None):
    """How far apart, in Å, atoms of atomic numbers ``first`` and ``second`` (broadcast together) on different
    molecules keep: their summed covalent radii plus ``gap``, and at least ``vdw`` times their summed van der Waals
    radii when ``vdw`` is set."""
    clearance = covalent_radii[first] + covalent_radii[second] + gap
    if vdw is not None:
        clearance = np.maximum(clearance, vdw * (_vdw_radii(first) + _vdw_radii(second)))
    return clearance

def positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value

@dataclass(frozen=True)
class Placement:
    geometry: AdsorbateInput
    anchors: tuple
    mode: str
    site_types: tuple
    tilt_bins: tuple
    gap: float
    surface_elements: tuple
    lateral_offset: float
    additional_height: float

@dataclass(frozen=True)
class AdsorbateSampling:
    min_count: int
    max_count: int
    mode: str


@dataclass(frozen=True)
class SiteFractionSampling:
    fraction: float | tuple[float, float]
    mode: str


#: The tilt bins of an adsorbate entry that sets neither ``tilt_bins`` nor ``max_tilt_deg``, as (max_tilt_deg, weight)
#: pairs: half the draws within 15 degrees of the site normal, half anywhere over the upper hemisphere.
DEFAULT_TILT_BINS = ((15.0, 1.0), (90.0, 1.0))

def _tilt(value, name):
    tilt = checked_length(value, name, allow_zero=True)
    if tilt > 90:
        raise ValueError(f'{name} must not exceed 90 degrees, not {value!r}')
    return tilt

def tilt_bins(entry):
    """An adsorbate entry's validated tilt bins, as (max_tilt_deg, weight) pairs. ``max_tilt_deg`` alone is one
    bin, and an entry with neither ``max_tilt_deg`` nor ``tilt_bins`` takes :data:`DEFAULT_TILT_BINS`."""
    if 'tilt_bins' not in entry:
        if 'max_tilt_deg' not in entry:
            return DEFAULT_TILT_BINS
        return ((_tilt(entry['max_tilt_deg'], 'max_tilt_deg'), 1.0),)
    if 'max_tilt_deg' in entry:
        raise ValueError('An adsorbate entry sets max_tilt_deg or tilt_bins, not both; max_tilt_deg is one bin.')
    bins = entry['tilt_bins']
    if not isinstance(bins, list) or not bins:
        raise ValueError(f'tilt_bins must be a nonempty list of {{"max_tilt_deg": ..., "weight": ...}} objects, '
                         f'not {bins!r}')
    parsed = []
    for index, item in enumerate(bins):
        if not isinstance(item, dict) or 'max_tilt_deg' not in item or set(item) - {'max_tilt_deg', 'weight'}:
            raise ValueError(f'tilt_bins[{index}] must be an object with max_tilt_deg and an optional weight, '
                             f'not {item!r}')
        parsed.append((_tilt(item['max_tilt_deg'], f'tilt_bins[{index}].max_tilt_deg'),
                       checked_length(item.get('weight', 1), f'tilt_bins[{index}].weight')))
    return tuple(parsed)

def prepare_placement(entry, master_directory, seed):
    geometry = load_adsorbate(entry, master_directory, seed)
    label = geometry.source
    if 'anchor_elements' in entry:
        if 'anchor_indices' in entry:
            raise ValueError(f'{label}: specify only one of anchor_indices and anchor_elements')
        anchor_elements = entry['anchor_elements']
        if (not isinstance(anchor_elements, (list, tuple)) or not anchor_elements
                or any(not isinstance(symbol, str) or symbol not in atomic_numbers or symbol == 'X'
                       for symbol in anchor_elements)):
            raise ValueError(f'{label}: anchor_elements must be a nonempty list of chemical element symbols')
        symbols = geometry.atoms.get_chemical_symbols()[:geometry.anchor_count]
        anchors = [index for index, symbol in enumerate(symbols) if symbol in anchor_elements]
        if not anchors:
            raise ValueError(f'{label}: no input atoms match anchor_elements {list(anchor_elements)}')
    else:
        anchors = entry.get('anchor_indices', [])
        if (not isinstance(anchors, (list, tuple)) or not anchors
                or any(type(index) is not int or not 0 <= index < geometry.anchor_count for index in anchors)):
            raise ValueError(f'{label}: supply anchor_elements or set anchor_indices to valid zero-based input atom indices')
    mode = entry.get('mode', 'random')
    if mode not in ('random', 'binding_sites'):
        raise ValueError('Adsorbate mode must be random or binding_sites')
    kinds = tuple(entry.get('site_types', SITE_TYPES))
    if mode == 'binding_sites' and (not kinds or any(kind not in SITE_TYPES for kind in kinds)):
        raise ValueError('site_types must select from ontop, bridge, and hollow')
    bins = tilt_bins(entry)
    gap = checked_length(entry.get('gap_A', 0.1), 'gap_A', allow_zero=True)
    elements = entry.get('surface_elements', [])
    if (not isinstance(elements, (list, tuple))
            or any(not isinstance(symbol, str) or symbol not in atomic_numbers or symbol == 'X'
                   for symbol in elements)):
        raise ValueError(f'{label}: surface_elements must be a list of chemical element symbols')
    lateral_offset = checked_length(entry.get('max_lateral_offset_A', 0), 'max_lateral_offset_A', allow_zero=True)
    additional_height = checked_length(entry.get('max_additional_height_A', 0), 'max_additional_height_A', allow_zero=True)
    return Placement(geometry, tuple(anchors), mode, kinds, bins, gap, tuple(elements),
                      lateral_offset, additional_height)

def composition_settings(entries, sampling):
    if any('count' in entry for entry in entries):
        if sampling is not None:
            raise ValueError('adsorbate_sampling cannot be combined with explicit adsorbate counts')
        if not all('count' in entry for entry in entries):
            raise ValueError('Set count on every adsorbate entry when requesting a fixed composition')
        return tuple(positive_integer(entry['count'], 'adsorbate count') for entry in entries), None
    if sampling is None:
        return None, None
    if not isinstance(sampling, dict) or set(sampling) - {'min_count', 'max_count', 'site_fraction', 'mode'}:
        raise ValueError('adsorbate_sampling must specify max_count or site_fraction, with optional mode')
    if not entries:
        raise ValueError('adsorbate_sampling needs a nonempty adsorbates list')
    mode = sampling.get('mode', 'any')
    if mode not in ('same', 'any'):
        raise ValueError('adsorbate_sampling.mode must be same or any')
    if 'site_fraction' in sampling:
        if 'min_count' in sampling or 'max_count' in sampling:
            raise ValueError('adsorbate_sampling.site_fraction cannot be combined with min_count or max_count')
        value = sampling['site_fraction']
        values = value if isinstance(value, (list, tuple)) else (value, value)
        if (len(values) != 2
                or any(isinstance(bound, bool) or not isinstance(bound, (int, float))
                       or not 0 <= bound <= 1 for bound in values)
                or values[0] > values[1]):
            raise ValueError('adsorbate_sampling.site_fraction must be a finite number in [0, 1] or two ordered bounds')
        lower, upper = map(float, values)
        return None, SiteFractionSampling((lower, upper) if isinstance(value, (list, tuple)) else lower, mode)
    minimum = sampling.get('min_count', 1)
    maximum = positive_integer(sampling.get('max_count'), 'adsorbate_sampling.max_count')
    if type(minimum) is not int or not 0 <= minimum <= maximum:
        raise ValueError('adsorbate_sampling.min_count must be an integer from zero through max_count')
    return None, AdsorbateSampling(minimum, maximum, mode)

def prepare_adsorbates(config, master_directory, seed, *, defaults=None):
    """The validated adsorbate placements and composition settings; ``defaults`` fills unset entry options."""
    entries = config.get('adsorbates', [])
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError('adsorbates must be a list of objects')
    counts, sampling = composition_settings(entries, config.get('adsorbate_sampling'))
    entries = [{**(defaults or {}), **entry} for entry in entries]
    placements = tuple(prepare_placement(entry, master_directory, seed) for entry in entries)
    if isinstance(sampling, SiteFractionSampling):
        if any(placement.mode != 'binding_sites' or placement.site_types != ('ontop',) for placement in placements):
            raise ValueError('site_fraction requires binding_sites mode with site_types=["ontop"]')
        if len({frozenset(placement.surface_elements) for placement in placements}) != 1:
            raise ValueError('site_fraction requires the same surface_elements for every adsorbate')
    return placements, counts, sampling


def reserved_adsorbate_atoms(adsorbates, counts, sampling):
    if isinstance(sampling, SiteFractionSampling):
        # Site fractions resolve on the selected substrate and check the exact total before placement.
        return 0
    sizes = [len(placement.geometry.atoms) for placement in adsorbates]
    if counts is not None:
        return sum(count * size for count, size in zip(counts, sizes))
    return max(sizes, default=0) * (sampling.max_count if sampling else 1)

def draw_composition(adsorbates, counts, sampling, rng):
    if counts is not None:
        return [index for index, count in enumerate(counts) for _ in range(count)]
    if sampling is None:
        return [int(rng.integers(len(adsorbates)))] if adsorbates else []
    count = int(rng.integers(sampling.min_count, sampling.max_count + 1))
    return _draw_ligands(adsorbates, count, sampling.mode, rng)


def _draw_ligands(adsorbates, count, mode, rng):
    if count == 0:
        return []
    if mode == 'same':
        return [int(rng.integers(len(adsorbates)))] * count
    return rng.integers(len(adsorbates), size=count).tolist()


def eligible_surface_atoms(atoms, exposed, surface_elements):
    if not surface_elements:
        return exposed
    return exposed & np.isin(atoms.numbers, [atomic_numbers[element] for element in surface_elements])


def draw_site_composition(adsorbates, sampling, eligible_sites, substrate_atoms, max_atoms, rng):
    """Resolve fractional coverage on the selected substrate before attempting to pack ligands."""
    fraction = sampling.fraction
    coverage = {}
    if isinstance(fraction, tuple):
        lower, upper = fraction
        coverage['fraction_range'] = [lower, upper]
        fraction = lower if lower == upper else float(rng.uniform(lower, upper))
    if fraction > 0 and eligible_sites == 0:
        raise ValueError(f'site_fraction={fraction:g} has no eligible exposed atop sites matching '
                         f'surface_elements={list(adsorbates[0].surface_elements)}')

    count = int((Decimal(str(fraction)) * eligible_sites).to_integral_value(rounding=ROUND_HALF_UP))
    composition = _draw_ligands(adsorbates, count, sampling.mode, rng)
    total = substrate_atoms + sum(len(adsorbates[index].geometry.atoms) for index in composition)
    if max_atoms is not None and total > max_atoms:
        raise ValueError(f'site_fraction requires {total} atoms for {count} ligands on {eligible_sites} eligible sites '
                         f'with {substrate_atoms} substrate atoms, exceeding max_atoms={max_atoms}')
    # The placement routines either return the full composition or raise an error.
    coverage.update(requested_fraction=fraction, eligible_sites=eligible_sites, requested_count=count,
                    placed_count=count, achieved_fraction=count / eligible_sites if eligible_sites else None)
    return composition, coverage


def charge_metadata(sources):
    return dict(net=0, assumed=not sources, sources=list(sources))

def oriented_adsorbate(geometry, anchor, bins, rng):
    """``geometry`` with ``anchor`` at the origin and its anchor-to-centroid axis along z, spun about z and tilted
    from it uniformly over the directions within one bin's max_tilt_deg; the bin is drawn by weight when there are
    several. Returns the adsorbate and its tilt in degrees."""
    adsorbate = geometry.copy()
    adsorbate.translate(-adsorbate.positions[anchor].copy())
    tilt = 0.0
    if len(adsorbate) > 1:
        vector = adsorbate.positions.mean(axis=0)
        if np.linalg.norm(vector) < 1e-8:
            vector = adsorbate.positions[np.argmax(np.linalg.norm(adsorbate.positions, axis=1))]
        if np.linalg.norm(vector) < 1e-8:
            raise ValueError('Adsorbate atoms coincide at the binding anchor')
        adsorbate.rotate(vector, 'z')
        adsorbate.rotate(rng.uniform(0, 360), 'z')
        # One bin draws nothing here, so a single max_tilt_deg keeps the random stream it always had.
        max_tilt = bins[0][0] if len(bins) == 1 else bins[_draw_bin(bins, rng)][0]
        tilt = float(np.degrees(np.arccos(rng.uniform(np.cos(np.radians(max_tilt)), 1))))
        azimuth = rng.uniform(0, 2 * np.pi)
        adsorbate.rotate(tilt, (np.cos(azimuth), np.sin(azimuth), 0))
    return adsorbate, tilt

def _draw_bin(bins, rng):
    weights = np.array([weight for _, weight in bins])
    return int(rng.choice(len(bins), p=weights / weights.sum()))

def place_adsorbate(slab, adsorbate, site, gap, normal=None):
    adsorbate.translate(site)
    differences = adsorbate.positions[:, None, :] - slab.positions
    if normal is None:
        axial = differences[:, :, 2]
        lateral = differences.copy()
        lateral[:, :, 2] = 0
        distances = find_mic(lateral.reshape(-1, 3), slab.cell, pbc=_IN_PLANE)[1].reshape(lateral.shape[:2])
        normal = np.array([0., 0., 1.])
    else:
        axial = differences @ normal
        distances = np.linalg.norm(differences - axial[:, :, None] * normal, axis=-1)
    radii = covalent_radii[adsorbate.numbers, None] + covalent_radii[slab.numbers]
    needed_z2 = (radii + gap) ** 2 - distances ** 2
    close = needed_z2 > 0
    # Lift the whole molecule along the surface normal without distorting internal bonds.
    lift = np.max(np.sqrt(needed_z2[close]) - axial[close], initial=gap)
    adsorbate.translate(lift * normal)
    adsorbate.set_tags(np.full(len(adsorbate), 2))
    return adsorbate

def sample_adsorbate(slab, entry, kind, site, rng, atom_start, normal=None, anchor=None):
    """One placement of ``entry`` at ``site``: its anchor (drawn from the eligible ones unless given), orientation,
    lift and metadata. A caller retrying one ligand passes the anchor of its first attempt, so the ligand keeps it."""
    geometry = entry.geometry
    location = site.copy()
    offset = height = None
    if entry.lateral_offset:
        azimuth = rng.uniform(0, 2 * np.pi)
        offset = entry.lateral_offset * np.sqrt(rng.random()) * np.array([np.cos(azimuth), np.sin(azimuth)])
        if normal is None:
            location[:2] += offset
        else:
            tangent = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
            tangent /= np.linalg.norm(tangent)
            location += offset[0] * tangent + offset[1] * np.cross(normal, tangent)
    if anchor is None:
        anchor = int(rng.choice(entry.anchors))
    adsorbate, tilt = oriented_adsorbate(geometry.atoms, anchor, entry.tilt_bins, rng)
    if normal is not None:
        adsorbate.rotate('z', normal)
    place_adsorbate(slab, adsorbate, location, entry.gap, normal)
    if entry.additional_height:
        height = rng.uniform(0, entry.additional_height)
        if normal is None:
            adsorbate.positions[:, 2] += height
        else:
            adsorbate.translate(height * normal)
    metadata = {f'adsorbate_{geometry.source_kind}': geometry.source,
                'adsorbate_charge': charge_metadata(geometry.charge_sources),
                'mode': entry.mode, 'site_type': kind, 'site': site.tolist(),
                'anchor_index': anchor, 'anchor_atom_index': atom_start + anchor, 'tilt_deg': tilt}
    if geometry.force_field is not None:
        metadata['adsorbate_force_field'] = geometry.force_field
    if offset is not None:
        metadata['lateral_offset_A'] = offset.tolist()
    if height is not None:
        metadata['additional_height_A'] = float(height)
    return adsorbate, metadata

def adsorbates_clash(adsorbate, placed, gap, pbc=_IN_PLANE, *, vdw=None, bonded=()):
    """Whether an atom of ``adsorbate`` comes too close to one of ``placed``.

    Pairs keep their summed covalent radii plus ``gap`` apart and, when ``vdw`` is set, that fraction of their
    summed van der Waals radii as well. Adsorbate atoms listed in ``bonded`` (an anchor, against the substrate it
    binds) keep only the covalent clearance.
    """
    if not len(placed):
        return False
    vectors = adsorbate.positions[:, None, :] - placed.positions
    if np.any(pbc):
        distances = find_mic(vectors.reshape(-1, 3), placed.cell, pbc=pbc)[1].reshape(vectors.shape[:2])
    else:
        distances = np.linalg.norm(vectors, axis=-1)
    first, second = adsorbate.numbers[:, None], placed.numbers[None, :]
    clearance = pair_clearance(first, second, gap, vdw)
    if vdw is not None and len(bonded):
        rows = list(bonded)
        clearance[rows] = pair_clearance(first, second, gap)[rows]
    return bool(np.any(distances < clearance - LENGTH_TOLERANCE))


def _with_images(atoms, shifts):
    """``atoms`` followed by a copy translated by each of ``shifts``."""
    combined = atoms.copy()
    for shift in shifts:
        image = atoms.copy()
        image.translate(shift)
        combined += image
    return combined


def place_ligands(substrate, placements, sites, composition, rng, *, gap, tries, arrangements, period=None,
                  vdw=None, failures=None):
    """``substrate`` with the ``composition`` of ligands placed, and their records; None if no arrangement fits.

    ``sites[index]`` is the site mesh of ``placements[index]`` and its named binding sites, or None for random
    points. A mesh's ``random(rng)`` and each named site give ``(kind, site atoms, point, outward normal)``. Each
    arrangement places the ligands in a random order, a named site holding one ligand, and starts again from the
    bare substrate when a ligand finds no clear site in ``tries`` attempts.

    ``period`` is the lattice vector along which the substrate repeats, if any (a periodic tube's c). Each ligand
    then clears the substrate's and the other ligands' periodic images, and its own.

    ``vdw`` is the ``vdw_clearance``, or None to keep only the covalent clearances.

    A ligand keeps the anchor of its first attempt through its ``tries``, so an entry's eligible anchors appear in
    the proportions drawn. ``failures``, a :class:`collections.Counter`, counts each (entry index, anchor) whose
    ligand found no clear site; :func:`failing_anchor` names the most frequent one.
    """
    shifts = []
    if period is not None:
        period = np.asarray(period, dtype=float)
        span = max((np.ptp(placements[index].geometry.atoms.positions, axis=0).max() for index in set(composition)),
                   default=0.)
        # Enough images to reach any atom a ligand of that span, tilted along the axis, could touch.
        contact = 2 * covalent_radii.max() + gap
        if vdw is not None:
            contact = max(contact, 2 * vdw * MAX_VDW_RADIUS)
        reach = int(np.ceil((span + contact) / np.linalg.norm(period)))
        shifts = [k * period for k in range(-reach, reach + 1) if k]
    neighborhood = _with_images(substrate, shifts)
    for _ in range(arrangements):
        combined, records, used = substrate.copy(), [], set()
        for index in rng.permutation(composition):
            placement = placements[index]
            mesh, named = sites[index]
            available = None if named is None else [site for site in named if site[:2] not in used]
            if available == []:
                break
            existing = _with_images(combined[len(substrate):], shifts)
            anchor = None
            for _ in range(tries):
                kind, members, point, normal = (mesh.random(rng) if available is None
                                                else available[rng.integers(len(available))])
                start = len(combined)
                ligand, record = sample_adsorbate(neighborhood, placement, kind, point, rng, start, normal, anchor)
                anchor = record['anchor_index']
                if (adsorbates_clash(ligand, neighborhood, placement.gap, pbc=False, vdw=vdw,
                                     bonded=(record['anchor_index'],))
                        or adsorbates_clash(ligand, existing, gap, pbc=False, vdw=vdw)
                        or (shifts and adsorbates_clash(ligand, _with_images(ligand, shifts)[len(ligand):], gap,
                                                        pbc=False, vdw=vdw))):
                    continue
                combined += ligand
                record.update(atom_indices=list(range(start, len(combined))), site_atom_indices=list(members),
                              outward_normal=normal.tolist())
                records.append(record)
                if available is not None:
                    used.add((kind, members))
                break
            else:
                if failures is not None:
                    failures[index, anchor] += 1
                break
        if len(records) == len(composition):
            return combined, records
    return None

def failing_anchor(placements, failures):
    """A clause for a could-not-place message naming the ligand anchor that most often found no clear site, or an
    empty string when ``failures`` counted none."""
    if not failures:
        return ''
    (index, anchor), _ = failures.most_common(1)[0]
    geometry = placements[index].geometry
    return f'; most often, {geometry.source} anchored at atom {anchor} ({geometry.atoms[anchor].symbol}) found no site'
