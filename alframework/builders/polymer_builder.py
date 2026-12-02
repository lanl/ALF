"""Build amorphous periodic boxes, or finite clusters, of polymer chains from repeat-unit SMILES.

A repeat unit is a SMILES string with two attachment points, ``[*]``: the first is the head, the second the tail.
A chain of N repeats joins each unit's tail atom to the next unit's head atom, and caps the two free ends with
hydrogen or with a cap SMILES that has one ``[*]``. A copolymer lists several units, arranged in each chain at
random, alternating or in blocks. Chains must be neutral and closed-shell. RDKit embeds each chain in a random
coiled conformation
(stereocenters the SMILES leaves unspecified come out random, so chains are atactic), and optionally relaxes it
with a force field. The chains are then packed into a cubic periodic box sized for a density drawn from
``density_g_cm3``, with no atoms closer than ``min_dist_A`` across chains or between a chain and its own periodic
images (see :func:`pack`).

The chains keep their shapes while they are packed, so they can't interpenetrate as they do in a liquid, and
packing works up to roughly half a typical polymer density. Build at such a density and let the sampler's density
schedule (``end_dens``) compress the box during MD.

With ``periodic`` false, the chains are instead treated as one molecule: they are packed the same way but without
periodic images, so ``density_g_cm3`` sets how tightly they are drawn together, and the cluster is centered in a
cell with ``vacuum_A`` of vacuum between it and its images, for codes that need a cell. A single chain is simply
centered.

With ``cluster``, the builder cuts a finite cluster out of the periodic box, as OPoly26 cuts its clusters from
polymer cells (see :func:`cut_cluster`): whole repeat units around a drawn one, up to an atom budget, with each cut
bond capped with hydrogen.
"""
import hashlib

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, covalent_radii
from ase.geometry import find_mic
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

_KEYS = {'polymers', 'chains', 'density_g_cm3', 'min_dist_A', 'relax', 'seed', 'max_atoms', 'sweeps',
         'conformers', 'periodic', 'vacuum_A', 'cluster'}
_POLYMER_KEYS = {'repeat_unit', 'units', 'sequence', 'fractions', 'repeats', 'caps', 'weight', 'name'}
_SEQUENCES = ('random', 'alternating', 'block')
_CLUSTER_KEYS = {'atoms'}
# OPoly26's cluster sizes, caps included.
_DEFAULT_CLUSTER_ATOMS = (150, 200, 300)
# An RDKit atom property: the atom's repeat unit along its chain.
_UNIT = 'alf_unit'
_AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660


def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as error:
        raise ImportError('The polymer builder needs RDKit: install ALF with the topology extra.') from error
    return Chem, AllChem


def _integer_range(value, name):
    pair = value if isinstance(value, (list, tuple)) else [value, value]
    if (len(pair) != 2 or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in pair)
            or pair[0] > pair[1]):
        raise ValueError(f'{name} must be a positive integer or a [low, high] pair of them.')
    return int(pair[0]), int(pair[1])


def _float_range(value, name):
    pair = value if isinstance(value, (list, tuple)) else [value, value]
    if (len(pair) != 2 or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not item > 0
                              for item in pair) or pair[0] > pair[1]):
        raise ValueError(f'{name} must be a positive number or a [low, high] pair of them.')
    return float(pair[0]), float(pair[1])


def _integer_value(value, name):
    if isinstance(value, (list, tuple)):
        raise ValueError(f'{name} takes one value, not a range.')
    return _integer_range(value, name)[0]


def _float_value(value, name):
    if isinstance(value, (list, tuple)):
        raise ValueError(f'{name} takes one value, not a range.')
    return _float_range(value, name)[0]


def _wrapped(positions, box):
    """``positions`` wrapped into ``[0, box)``. ``np.mod`` of a tiny negative coordinate is ``box`` itself, which
    ``cKDTree(boxsize=box)`` refuses."""
    wrapped = np.mod(positions, box)
    wrapped[wrapped >= box] = 0.0
    return wrapped


def _attachments(molecule, count, what):
    """The dummy atoms of ``molecule`` in SMILES order, each with its one neighbor and bond type."""
    dummies = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != count or any(atom.GetDegree() != 1 for atom in dummies):
        raise ValueError(f'{what} needs exactly {count} [*] attachment point(s), each bonded to one atom.')
    return [(atom.GetIdx(), atom.GetNeighbors()[0].GetIdx(),
             molecule.GetBondBetweenAtoms(atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()).GetBondType())
            for atom in dummies]


def _join(chain, chain_dummy, part, part_dummy):
    """Bond ``chain`` and ``part`` where their dummies were, and drop both dummies."""
    Chem, _ = _rdkit()
    anchor_a = chain.GetAtomWithIdx(chain_dummy).GetNeighbors()[0].GetIdx()
    anchor_b = part.GetAtomWithIdx(part_dummy).GetNeighbors()[0].GetIdx()
    order = chain.GetBondBetweenAtoms(chain_dummy, anchor_a).GetBondType()
    offset = chain.GetNumAtoms()
    combined = Chem.RWMol(Chem.CombineMols(chain, part))
    combined.AddBond(anchor_a, anchor_b + offset, order)
    for index in sorted([chain_dummy, part_dummy + offset], reverse=True):
        combined.RemoveAtom(index)
    return combined.GetMol()


def _tag_dummies(molecule, labels):
    """Mark each dummy with a label, so it can be found again after atoms are renumbered."""
    for atom, label in zip([atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0], labels):
        atom.SetProp('alf_end', label)
    return molecule


def _tag_unit(molecule, position):
    """Mark every atom of a repeat-unit copy with its position along the chain."""
    for atom in molecule.GetAtoms():
        atom.SetIntProp(_UNIT, position)
    return molecule


def chain_units(molecule):
    """Each atom's repeat unit, and the bonds joining units, of a chain from :func:`chain_of`.

    Hydrogens and cap atoms belong to the unit of the atom they hang from. Returns the unit of every atom, in atom
    order, and ``(atom, atom, bond order)`` for each bond between two units.
    """
    units = [atom.GetIntProp(_UNIT) if atom.HasProp(_UNIT) else None for atom in molecule.GetAtoms()]
    pending = [index for index, unit in enumerate(units) if unit is not None]
    while pending:  # Spread each unit to the untagged atoms hanging from it: hydrogens, then whole caps.
        index = pending.pop()
        for neighbor in molecule.GetAtomWithIdx(index).GetNeighbors():
            if units[neighbor.GetIdx()] is None:
                units[neighbor.GetIdx()] = units[index]
                pending.append(neighbor.GetIdx())
    links = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondTypeAsDouble())
             for bond in molecule.GetBonds() if units[bond.GetBeginAtomIdx()] != units[bond.GetEndAtomIdx()]]
    return np.array(units, dtype=int), links


def _dummy(molecule, label):
    found = [atom.GetIdx() for atom in molecule.GetAtoms()
             if atom.GetAtomicNum() == 0 and atom.HasProp('alf_end') and atom.GetProp('alf_end') == label]
    return found[-1]


def oligomer(repeat_unit, repeats, caps=(None, None)):
    """An RDKit molecule of ``repeats`` copies of one unit with both ends capped, hydrogens included."""
    return chain_of([repeat_unit] * repeats, caps)


def chain_of(units, caps=(None, None)):
    """An RDKit molecule of ``units``, repeat-unit SMILES joined head to tail in order, with both ends capped and
    hydrogens included."""
    Chem, _ = _rdkit()
    parsed = {}
    for smiles in units:
        if smiles not in parsed:
            unit = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            if unit is None:
                raise ValueError(f'repeat unit {smiles!r} is not valid SMILES.')
            _attachments(unit, 2, 'Each repeat unit')
            parsed[smiles] = unit
    chain = _tag_dummies(_tag_unit(Chem.Mol(parsed[units[0]]), 0), ['head', 'tail'])
    for position, smiles in enumerate(units[1:], start=1):
        part = _tag_dummies(_tag_unit(Chem.Mol(parsed[smiles]), position), ['next_head', 'next_tail'])
        chain = _join(chain, _dummy(chain, 'tail'), part, _dummy(part, 'next_head'))
        for atom in chain.GetAtoms():
            if atom.HasProp('alf_end') and atom.GetProp('alf_end') == 'next_tail':
                atom.SetProp('alf_end', 'tail')
    for end, cap in zip(('head', 'tail'), caps):
        if cap is None:
            editable = Chem.RWMol(chain)
            editable.GetAtomWithIdx(_dummy(chain, end)).SetAtomicNum(1)
            chain = editable.GetMol()
            continue
        cap_molecule = Chem.MolFromSmiles(cap) if isinstance(cap, str) else None
        if cap_molecule is None:
            raise ValueError(f'cap {cap!r} is not valid SMILES.')
        _attachments(cap_molecule, 1, 'Each cap')
        cap_molecule = _tag_dummies(cap_molecule, ['cap'])
        chain = _join(chain, _dummy(chain, end), cap_molecule, _dummy(cap_molecule, 'cap'))
    chain = Chem.RemoveHs(chain)
    Chem.SanitizeMol(chain)
    # ALF labels each box as neutral and closed-shell, so the chains must be.
    kinds = ', '.join(dict.fromkeys(units))
    charge = Chem.GetFormalCharge(chain)
    if charge:
        raise ValueError(f'A chain of {kinds} has net charge {charge:+d}; the polymer builder builds neutral '
                         'chains, so neutralize the repeat units or caps.')
    if any(atom.GetNumRadicalElectrons() for atom in chain.GetAtoms()):
        raise ValueError(f'A chain of {kinds} has unpaired electrons; give every atom its full valence.')
    return Chem.AddHs(chain)


def embed(molecule, seed, relax=True, conformers=1):
    """Random conformations of ``molecule`` as ASE atoms, most compact (smallest radius of gyration) first."""
    Chem, AllChem = _rdkit()
    molecule = Chem.Mol(molecule)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = int(seed) % 2**31
    parameters.useRandomCoords = True
    ids = list(AllChem.EmbedMultipleConfs(molecule, conformers, parameters))
    if not ids:
        raise ValueError(f'RDKit could not embed {Chem.MolToSmiles(Chem.RemoveHs(molecule))}.')
    if relax:
        if AllChem.MMFFHasAllMoleculeParams(molecule):
            AllChem.MMFFOptimizeMoleculeConfs(molecule, maxIters=500)
        else:
            AllChem.UFFOptimizeMoleculeConfs(molecule, maxIters=500)
    numbers = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    shapes = [Atoms(numbers=numbers, positions=molecule.GetConformer(i).GetPositions()) for i in ids]
    return sorted(shapes, key=lambda atoms: np.sqrt(((atoms.positions - atoms.positions.mean(axis=0)) ** 2)
                                                     .sum(axis=1).mean()))


def _clashes(chains, box, min_dist, periodic=True):
    """How many close contacts each chain has: with other chains, and, in a periodic box, with its own periodic
    images."""
    positions = np.vstack([chain for chain in chains])
    owners = np.repeat(np.arange(len(chains)), [len(chain) for chain in chains])
    if periodic:
        tree = cKDTree(_wrapped(positions, box), boxsize=box)
    else:
        tree = cKDTree(positions)
    pairs = tree.query_pairs(min_dist, output_type='ndarray')
    if not len(pairs):
        return np.zeros(len(chains), dtype=int)
    i, j = pairs.T
    same = owners[i] == owners[j]
    if not periodic:
        return np.bincount(np.concatenate([owners[i][~same], owners[j][~same]]), minlength=len(chains))
    # Within a chain, a close pair whose direct distance is longer is a contact with a periodic image.
    image = same & (np.linalg.norm(positions[i] - positions[j], axis=1) > min_dist + 1e-9)
    close = ~same | image
    return np.bincount(np.concatenate([owners[i][close], owners[j][close]]), minlength=len(chains))


def _settle(shapes, chosen, rotations, centers, box, min_dist, rng, sweeps, periodic=True):
    """Move and rotate clashing chains until none clash, or give up after ``sweeps``."""
    def place(k):
        local = shapes[k][chosen[k]]
        return rotations[k].apply(local - local.mean(axis=0)) + centers[k]

    chains = [place(k) for k in range(len(shapes))]
    counts = _clashes(chains, box, min_dist, periodic)
    for _ in range(sweeps):
        if not counts.any():
            return True
        for k in np.flatnonzero(counts):
            old = (chosen[k], rotations[k], centers[k].copy(), chains[k])
            if rng.random() < 0.1:
                chosen[k] = int(rng.integers(len(shapes[k])))
            rotations[k] = Rotation.from_rotvec(rng.normal(scale=0.3, size=3)) * rotations[k]
            centers[k] = centers[k] + rng.normal(scale=0.5, size=3)
            chains[k] = place(k)
            trial = _clashes(chains, box, min_dist, periodic)
            if trial.sum() <= counts.sum():
                counts = trial
            else:
                chosen[k], rotations[k], centers[k], chains[k] = old
    return not counts.any()


def pack(chains, density, min_dist, rng, sweeps=200, periodic=True, vacuum_A=10.0):
    """Place ``chains`` in a cubic periodic box of the given density (g/cm³) with no contacts closer than
    ``min_dist``.

    Each chain is a list of conformations, most compact first. The chains start at random positions and
    orientations in a box eight times larger by volume, and the box shrinks in steps of 5% in length; after
    each step, chains that clash are moved and rotated, or swapped for another of their conformations, until
    none clash.

    With ``periodic`` false, only contacts between different chains count, the box only confines the chains'
    centers, and the result is a finite cluster: whole chains, centered in a cell with ``vacuum_A`` of vacuum
    between the cluster and its images, and no periodic boundaries.
    """
    shapes = [[shape.positions for shape in (chain if isinstance(chain, list) else [chain])] for chain in chains]
    numbers = [(chain if isinstance(chain, list) else [chain])[0].numbers for chain in chains]
    mass = sum(atomic_masses[chain_numbers].sum() for chain_numbers in numbers)
    target = (mass * _AMU_PER_A3_TO_G_PER_CM3 / density) ** (1 / 3)
    box = 2 * target
    chosen = [0] * len(shapes)
    rotations = [Rotation.random(random_state=int(rng.integers(2**32))) for _ in shapes]
    centers = [rng.uniform(0, box, 3) for _ in shapes]
    while True:
        if not _settle(shapes, chosen, rotations, centers, box, min_dist, rng, sweeps, periodic):
            reached = mass * _AMU_PER_A3_TO_G_PER_CM3 / box ** 3
            raise ValueError(f'Could not pack the chains beyond {reached:.3g} g/cm³ toward {density:.3g} g/cm³; '
                             'lower density_g_cm3 or min_dist_A, or use shorter chains.')
        if box <= target:
            break
        new = max(target, 0.95 * box)
        centers = [center * new / box for center in centers]
        box = new
    positions = np.vstack([rotations[k].apply(shapes[k][chosen[k]] - shapes[k][chosen[k]].mean(axis=0)) + centers[k]
                           for k in range(len(shapes))])
    if not periodic:
        cluster = Atoms(numbers=np.concatenate(numbers), positions=positions, pbc=False)
        cluster.center(vacuum=float(vacuum_A) / 2)
        return cluster
    return Atoms(numbers=np.concatenate(numbers), positions=_wrapped(positions, box), cell=[box] * 3, pbc=True)


def cut_cluster(box, units, links, budget, rng, vacuum_A=10.0):
    """Cut a finite cluster of whole repeat units out of a periodic ``box``, as OPoly26 cuts its clusters.

    ``units`` gives each atom's repeat unit, numbered across the box, and ``links`` the ``(atom, atom)`` bonds joining
    two units. A seed unit is drawn with ``rng``; units join in order of their centers' distance from it while the
    cluster, with a hydrogen capping each bond it cuts, stays within ``budget`` atoms, and stop early at a unit that
    would reach past half the box, where the shell would meet units it already holds at a nearer image. Caps sit
    along the cut bond at the X–H covalent length. The cluster is returned nonperiodic, centered with ``vacuum_A``
    between it and its images, with a record of the cut, whose ``stopped_by`` says which limit ended it.
    """
    cell, pbc = box.cell, box.pbc
    positions = box.get_positions()
    members = [np.flatnonzero(units == unit) for unit in range(int(units.max()) + 1)]
    whole, centers = [], []
    for atoms in members:  # each unit unwrapped around its first atom
        offsets, _ = find_mic(positions[atoms] - positions[atoms[0]], cell, pbc)
        whole.append(positions[atoms[0]] + offsets)
        centers.append(whole[-1].mean(axis=0))
    seed = int(rng.integers(len(members)))
    toward, distances = find_mic(np.array(centers) - centers[seed], cell, pbc)  # from the seed, nearest image
    widths = box.cell.volume / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    half = widths.min() / 2
    # How far each unit's atoms reach from the seed's center, at the image nearest the seed.
    reaches = [np.linalg.norm(whole[unit] - centers[unit] + toward[unit], axis=1).max() for unit in range(len(members))]
    if reaches[seed] > half:
        raise ValueError(f'A repeat unit reaches {reaches[seed]:.1f} Å from its center, more than half the '
                         f'{widths.min():.1f} Å box; build a larger box with more chains or repeats.')
    neighbors = [[] for _ in members]
    for first, second in links:
        neighbors[units[first]].append((first, second))
        neighbors[units[second]].append((second, first))
    kept, count, caps, stopped_by = [], 0, 0, 'every unit'
    chosen = set()
    for unit in np.argsort(distances, kind='stable'):
        joined = sum(1 if units[other] in chosen else 0 for _, other in neighbors[unit])
        added_caps = len(neighbors[unit]) - 2 * joined  # its open bonds, less the caps it replaces
        if count + len(members[unit]) + caps + added_caps > budget:
            stopped_by = 'budget'
            break
        if reaches[unit] > half:
            stopped_by = 'box'
            break
        kept.append(int(unit))
        chosen.add(int(unit))
        count += len(members[unit])
        caps += added_caps
    if not kept:
        raise ValueError(f'A cluster of at most {budget} atoms can\'t hold one repeat unit and its caps; raise '
                         'cluster.atoms.')
    numbers, placed = [], []
    for unit in kept:  # each unit at its image nearest the seed
        numbers.append(box.numbers[members[unit]])
        placed.append(whole[unit] - centers[unit] + centers[seed] + toward[unit])
    numbers, placed = list(np.concatenate(numbers)), list(np.vstack(placed))
    where = {}
    start = 0
    for unit in kept:
        for offset, atom in enumerate(members[unit]):
            where[int(atom)] = start + offset
        start += len(members[unit])
    for unit in kept:
        for atom, other in neighbors[unit]:
            bond, _ = find_mic(positions[other] - positions[atom], cell, pbc)
            if units[other] in chosen:
                # Both units kept: the bond between them must join the images the cluster placed.
                if not np.allclose(placed[where[int(other)]] - placed[where[int(atom)]], bond, atol=1e-6):
                    raise ValueError('The cluster would split a bond between two of its units across the box; '
                                     'build a larger box with more chains or repeats.')
                continue
            length = covalent_radii[box.numbers[atom]] + covalent_radii[1]
            numbers.append(1)
            placed.append(placed[where[int(atom)]] + bond / np.linalg.norm(bond) * length)
    cluster = Atoms(numbers=numbers, positions=placed, pbc=False)
    cluster.center(vacuum=float(vacuum_A) / 2)
    return cluster, {'seed_unit': seed, 'units': len(kept), 'caps': caps, 'atoms': len(cluster), 'budget': budget,
                     'stopped_by': stopped_by}


def _cluster_atoms(value):
    """The atom budgets a cluster draws from."""
    if not isinstance(value, dict) or set(value) - _CLUSTER_KEYS:
        raise ValueError(f'cluster must be an object with {sorted(_CLUSTER_KEYS)}.')
    budgets = value.get('atoms', list(_DEFAULT_CLUSTER_ATOMS))
    budgets = budgets if isinstance(budgets, list) else [budgets]
    if not budgets or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in budgets):
        raise ValueError('cluster.atoms must be a positive integer or a list of them: the most atoms a cluster may '
                         'have, caps included.')
    return budgets


def _polymers(value):
    if not isinstance(value, list) or not value:
        raise ValueError('polymers must list at least one polymer.')
    polymers = []
    for entry in value:
        if (not isinstance(entry, dict) or set(entry) - _POLYMER_KEYS
                or ('repeat_unit' in entry) == ('units' in entry)):
            raise ValueError('Each polymer needs repeat_unit, or units for a copolymer, and may give '
                             f'{sorted(_POLYMER_KEYS - {"repeat_unit", "units"})}.')
        units, sequence, fractions = _composition(entry)
        caps = entry.get('caps', [None, None])
        if not isinstance(caps, (list, tuple)) or len(caps) != 2:
            raise ValueError('caps must give the head cap and the tail cap; null means hydrogen.')
        weight = entry.get('weight', 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not weight > 0:
            raise ValueError('weight must be a positive number.')
        polymers.append(dict(units=units, sequence=sequence, fractions=fractions,
                             repeats=_integer_range(entry.get('repeats', 10), 'repeats'), caps=tuple(caps),
                             weight=float(weight), name=entry.get('name', '-co-'.join(units))))
    return polymers


def _composition(entry):
    """A polymer's repeat units, how a chain arranges them, and each unit's share."""
    if 'repeat_unit' in entry:
        if set(entry) & {'sequence', 'fractions'}:
            raise ValueError('sequence and fractions apply to copolymers, which list units.')
        return [entry['repeat_unit']], 'random', np.ones(1)
    units = entry['units']
    if (not isinstance(units, list) or len(units) < 2 or any(not isinstance(unit, str) for unit in units)
            or len(set(units)) != len(units)):
        raise ValueError('units must list two or more different repeat-unit SMILES.')
    sequence = entry.get('sequence', 'random')
    if sequence not in _SEQUENCES:
        raise ValueError(f'sequence must be one of {list(_SEQUENCES)}.')
    if 'fractions' not in entry:
        return units, sequence, np.full(len(units), 1 / len(units))
    if sequence == 'alternating':
        raise ValueError('An alternating copolymer uses each unit in turn, so it takes no fractions.')
    fractions = entry['fractions']
    if (not isinstance(fractions, list) or len(fractions) != len(units)
            or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not item > 0 for item in fractions)):
        raise ValueError('fractions must give a positive share for each unit.')
    fractions = np.array(fractions, dtype=float)
    return units, sequence, fractions / fractions.sum()


def chain_sequence(polymer, repeats, rng):
    """The index into ``polymer['units']`` of each unit along a chain of ``repeats`` units."""
    count = len(polymer['units'])
    if count == 1:
        return [0] * repeats
    if polymer['sequence'] == 'alternating':
        return [index % count for index in range(repeats)]
    if polymer['sequence'] == 'random':
        return [int(index) for index in rng.choice(count, size=repeats, p=polymer['fractions'])]
    # Blocks, in the listed order, sized by the largest-remainder rounding of each unit's share.
    shares = polymer['fractions'] * repeats
    sizes = np.floor(shares).astype(int)
    for index in np.argsort(sizes - shares)[:repeats - sizes.sum()]:
        sizes[index] += 1
    return [index for index, size in enumerate(sizes) for _ in range(size)]


def build_polymer_box(moleculeid, builder_config):
    unknown = set(builder_config) - _KEYS
    if unknown:
        raise ValueError(f'Unknown polymer builder settings: {sorted(unknown)}.')
    seed = builder_config.get('seed', 0)
    if type(seed) is not int:
        raise ValueError('seed must be an integer.')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}|{moleculeid}'.encode()).digest()[:16], 'big'))
    polymers = _polymers(builder_config.get('polymers'))
    low, high = _integer_range(builder_config.get('chains', 1), 'chains')
    density_low, density_high = _float_range(builder_config.get('density_g_cm3', 0.5), 'density_g_cm3')
    min_dist = _float_value(builder_config.get('min_dist_A', 1.8), 'min_dist_A')
    relax = builder_config.get('relax', True)
    if not isinstance(relax, bool):
        raise ValueError('relax must be true or false.')
    sweeps = _integer_value(builder_config.get('sweeps', 200), 'sweeps')
    conformers = _integer_value(builder_config.get('conformers', 8), 'conformers')
    periodic = builder_config.get('periodic', True)
    if not isinstance(periodic, bool):
        raise ValueError('periodic must be true or false.')
    budgets = _cluster_atoms(builder_config['cluster']) if 'cluster' in builder_config else None
    if budgets is not None and not periodic:
        raise ValueError('cluster cuts its cluster from a periodic box; leave periodic unset or true.')
    if periodic and budgets is None and 'vacuum_A' in builder_config:
        raise ValueError('vacuum_A applies to finite clusters and cut clusters; set periodic to false, or give '
                         'cluster.')
    vacuum = builder_config.get('vacuum_A', 10.0)
    if isinstance(vacuum, bool) or not isinstance(vacuum, (int, float)) or not vacuum >= 0:
        raise ValueError('vacuum_A must be a number of at least 0.')

    weights = np.array([polymer['weight'] for polymer in polymers])
    chains, report, units, links = [], [], [], []
    for _ in range(int(rng.integers(low, high + 1))):
        polymer = polymers[int(rng.choice(len(polymers), p=weights / weights.sum()))]
        repeats = int(rng.integers(polymer['repeats'][0], polymer['repeats'][1] + 1))
        sequence = chain_sequence(polymer, repeats, rng)
        molecule = chain_of([polymer['units'][index] for index in sequence], polymer['caps'])
        if budgets is not None:
            chain_unit, chain_links = chain_units(molecule)
            if any(order != 1.0 for _, _, order in chain_links):
                raise ValueError(f'cluster caps each bond it cuts with one hydrogen, so repeat units must join by '
                                 f'single bonds; {polymer["name"]} joins its units by a multiple bond.')
            atom_offset = sum(len(shapes[0]) for shapes in chains)
            unit_offset = int(units[-1].max()) + 1 if units else 0
            units.append(chain_unit + unit_offset)
            links.extend((first + atom_offset, second + atom_offset) for first, second, _ in chain_links)
        shapes = embed(molecule, rng.integers(2**31), relax, conformers)
        chains.append(shapes)
        entry = {'polymer': polymer['name'], 'repeats': repeats, 'atoms': len(shapes[0])}
        if len(polymer['units']) > 1:
            entry['sequence'] = sequence  # Indices into the polymer's units.
        report.append(entry)
    total = sum(len(shapes[0]) for shapes in chains)
    maximum = builder_config.get('max_atoms')
    if maximum is not None and total > maximum:
        raise ValueError(f'The chains have {total} atoms, more than max_atoms ({maximum}).')
    density = float(rng.uniform(density_low, density_high))
    box = pack(chains, density, min_dist, rng, sweeps, periodic, vacuum)
    if budgets is not None:
        budget = int(budgets[int(rng.integers(len(budgets)))])
        cluster, record = cut_cluster(box, np.concatenate(units), links, budget, rng, vacuum)
        molecule = MoleculesObject(cluster, moleculeid)
        molecule.update_metadata({'polymer_builder': {'chains': report, 'density_g_cm3': density, 'periodic': False,
                                                      'box_A': float(box.cell[0, 0]), 'cluster': record},
                                  'vacuum_axes': ['a', 'b', 'c']})
        return molecule
    molecule = MoleculesObject(box, moleculeid)
    if periodic:
        molecule.update_metadata({'polymer_builder': {'chains': report, 'density_g_cm3': density, 'periodic': True,
                                                      'box_A': float(box.cell[0, 0])}})
    else:
        molecule.update_metadata({'polymer_builder': {'chains': report, 'density_g_cm3': density, 'periodic': False},
                                  'vacuum_axes': ['a', 'b', 'c']})
    return molecule


@alf_task('builder')
def polymer_builder_task(moleculeid, builder_config):
    """Build a periodic box, or a finite cluster, of polymer chains through ALF's standard builder interface."""
    return build_polymer_box(moleculeid, builder_config)
