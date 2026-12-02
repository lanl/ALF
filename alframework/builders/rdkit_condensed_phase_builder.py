"""Pack molecules built from SMILES with RDKit into periodic boxes.

The same molecule ID and ``seed`` always give the same box, and every solute set must be neutral and every solvent
neutral, so each box is neutral.
"""
import hashlib

import numpy as np

from ase import Atoms
from ase.data import chemical_symbols

from alframework.tools.config import build_input_dict
from alframework.tools.label_validation import system_checker
from alframework.tools.molecules import MoleculesObject
from alframework.builders.builders import condensed_phase_builder
from alframework.tools.tasks import alf_task


def _rdkit():
    """RDKit's ``Chem``, ``AllChem`` and ``Geometry``, imported when a box is built, so ALF imports without it."""
    try:
        from rdkit import Chem, Geometry
        from rdkit.Chem import AllChem
    except ImportError as error:
        raise ImportError('The SMILES builder needs RDKit: install ALF with the topology extra.') from error
    return Chem, AllChem, Geometry


#def ASEfromSMILES(SMILES):
#    ps = AllChem.ETKDGv2()
#    ps.useRandomCoords = True 
#    m = Chem.MolFromSmiles(SMILES)
#    m = Chem.AddHs(m)
#    specString=''
#    for a in m.GetAtoms():
#        specString = specString + chemical_symbols[a.GetAtomicNum()]
#    AllChem.EmbedMolecule(m,ps)
#    positions = m.GetConformer().GetPositions()
#    aseAtoms = Atoms(specString,positions=positions)
#    return(aseAtoms)

# Ideal directions around a center with five neighbors (trigonal bipyramid) or six (octahedron).
_POLYHEDRA = {
    5: np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [-0.5, -np.sqrt(3) / 2, 0]]),
    6: np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]),
}
# A bond angle smaller than this is a failed embedding; three-membered rings have angles of 60°.
_MIN_ANGLE_DEG = 50.0
# Atoms three or more bonds apart closer than this fraction of their covalent radii's sum clash.
_CLASH_FRACTION = 0.75
_EMBED_ATTEMPTS = 10


def _rotation(source, target):
    """The rotation matrix that turns unit vector ``source`` onto unit vector ``target``."""
    axis = np.cross(source, target)
    sine, cosine = np.linalg.norm(axis), float(np.dot(source, target))
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3)
        perpendicular = np.cross(source, [1.0, 0.0, 0.0] if abs(source[0]) < 0.9 else [0.0, 1.0, 0.0])
        perpendicular /= np.linalg.norm(perpendicular)
        return 2 * np.outer(perpendicular, perpendicular) - np.eye(3)
    axis = axis / sine
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sine * cross + (1 - cosine) * cross @ cross


def regularize_hypervalent(molecule, positions):
    """Put the neighbors of every atom with five or six neighbors on an ideal trigonal bipyramid or octahedron.

    RDKit's embedding has no geometry for these centers (PF6-, SF6, PF5), so it leaves neighbors about 1 Å apart.
    The ideal polyhedron is oriented by the embedded first two bonds and keeps the embedded bond lengths; each
    neighbor's side group turns with it. A center in a ring is left as embedded, for the geometry check to judge.
    """
    from scipy.optimize import linear_sum_assignment

    positions = np.array(positions, dtype=float)
    for atom in molecule.GetAtoms():
        neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
        if len(neighbors) not in _POLYHEDRA or atom.IsInRing():
            continue
        center = positions[atom.GetIdx()]
        bonds = positions[neighbors] - center
        lengths = np.linalg.norm(bonds, axis=1)
        directions = bonds / lengths[:, None]
        first = directions[0]
        second = directions[1] - np.dot(directions[1], first) * first
        second /= np.linalg.norm(second)
        frame = np.array([second, np.cross(first, second), first])  # rows: x, y, z, with z along the first bond
        ideal = _POLYHEDRA[len(neighbors)] @ frame
        rows, columns = linear_sum_assignment(-directions @ ideal.T)
        for row, column in zip(rows, columns):
            neighbor = neighbors[row]
            branch = _branch(molecule, atom.GetIdx(), neighbor)
            turn = _rotation(directions[row], ideal[column])
            positions[branch] = (positions[branch] - center) @ turn.T + center
    return positions


def _branch(molecule, center, start):
    """The atoms reached from ``start`` without passing through ``center``."""
    seen, pending = {start}, [start]
    while pending:
        for neighbor in molecule.GetAtomWithIdx(pending.pop()).GetNeighbors():
            index = neighbor.GetIdx()
            if index != center and index not in seen:
                seen.add(index)
                pending.append(index)
    return sorted(seen)


def embedding_problem(molecule, positions):
    """Why an embedded geometry is unphysical: a bond angle under 50°, or a clash between atoms three or more bonds
    apart. ``None`` when it is sound."""
    from ase.data import covalent_radii

    positions = np.asarray(positions, dtype=float)
    for atom in molecule.GetAtoms():
        neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
        center = positions[atom.GetIdx()]
        for k, first in enumerate(neighbors):
            for second in neighbors[k + 1:]:
                a, b = positions[first] - center, positions[second] - center
                angle = np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
                if angle < _MIN_ANGLE_DEG:
                    return f'a {angle:.0f}° bond angle at atom {atom.GetIdx()} ({atom.GetSymbol()})'
    Chem, _, _ = _rdkit()
    topological = Chem.GetDistanceMatrix(molecule)
    numbers = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    for first in range(len(numbers)):
        for second in range(first + 1, len(numbers)):
            if topological[first, second] >= 3:
                distance = np.linalg.norm(positions[first] - positions[second])
                if distance < _CLASH_FRACTION * (covalent_radii[numbers[first]] + covalent_radii[numbers[second]]):
                    return f'atoms {first} and {second}, {distance:.2f} Å apart'
    return None


def ASEfromSMILES(SMILES,elongate=False,maxD=300,dD=10,random_seed=-1):
    #elongate can either be False, True, or number indicies
    # random_seed seeds RDKit's embedding; -1 leaves it unseeded.
    Chem, AllChem, Geometry = _rdkit()
    m = Chem.MolFromSmiles(SMILES)
    m = Chem.AddHs(m)
    mLen = len(m.GetAtoms())
    specString=''
    for a in m.GetAtoms():
        specString = specString + chemical_symbols[a.GetAtomicNum()]
    # Five- and six-coordinate centers are set on their ideal polyhedra, and an embedding that still has a crushed
    # angle or a clash is retried with another seed before the molecule is refused.
    for attempt in range(_EMBED_ATTEMPTS):
        seed = int(random_seed) if int(random_seed) < 0 else (int(random_seed) + 7919 * attempt) % 2**31
        AllChem.EmbedMolecule(m,useRandomCoords=True,ETversion=2,maxAttempts=5,randomSeed=seed)
        positions = regularize_hypervalent(m, m.GetConformer().GetPositions())
        problem = embedding_problem(m, positions)
        if problem is None:
            break
    else:
        raise ValueError(f'RDKit could not embed {SMILES} without {problem} after {_EMBED_ATTEMPTS} attempts; '
                         'give the molecule as a geometry file with a file-based builder.')
    if elongate!=False:
        try: 
            for curD in np.arange(dD,maxD,dD):
                coordMap={0:Geometry.Point3D(0,0,0),mLen-1:Geometry.Point3D(float(curD),0,0)}
                AllChem.EmbedMolecule(m,ETversion=2,coordMap=coordMap,randomSeed=int(random_seed))
                positions = m.GetConformer().GetPositions()
        except:
            print("Failed at {:.1f} distance".format(float(curD)))
    aseAtoms = Atoms(specString,positions=positions)
    return(aseAtoms)

def formal_charge(smiles):
    """The net formal charge of a SMILES string."""
    Chem, _, _ = _rdkit()
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if molecule is None:
        raise ValueError(f'{smiles!r} is not valid SMILES.')
    return Chem.GetFormalCharge(molecule)


def check_neutral(solute_molecule_options, solvent_molecules):
    """Refuse charged solvents, and solute sets whose charges don't add up to zero.

    Solvents are drawn at random, so only neutral ones keep every box neutral; ions go in solute sets, each set
    neutral as a whole.
    """
    charged = {smiles: formal_charge(smiles) for smiles in solvent_molecules}
    charged = {smiles: charge for smiles, charge in charged.items() if charge}
    if charged:
        raise ValueError(f'Solvents must be neutral, but {charged} carry net charges; list ions in '
                         'solute_molecule_options, in sets that are neutral as a whole.')
    for solutes in solute_molecule_options:
        total = sum(formal_charge(smiles) for smiles in solutes)
        if total:
            raise ValueError(f'The solute set {list(solutes)} has net charge {total:+d}; each set must be neutral.')


@alf_task('builder')
def rdkit_condensed_phase_builder_task(moleculeid,builder_config,cell_range,Rrange,solute_molecule_options,solvent_molecules):
    """
    Elements in  builder parameters
        molecule_library_path: path to library of molecular fragments to read in
        solute_molecule_options: listof lists detailing sets of solutes
        solvent_molecules: list or dictionary of solvent molecules. If dictionary, corresponding value is relative weight of solvent
        cell_range: 3X2 list with x, y, and z ranges for cell size 
        Rrange: density range
        min_dist: minimum contact distance between fragments
        max_patience: How many attempts to  make before giving up on build
        center_first_molecule: Boolian,  if true first solute is centered in box and not rotated (useful for large molecules)
        shake: Distance to displace initial configurations
        print_attempt: Boolian,controls printing (set to False)
        seed: Integer (default 0); with the molecule ID, it sets every random choice, so the same ID gives the same box

    Returns:
        MoleculesObject: Periodic packed geometry with its molecule id and density metadata.
    """
    
    seed = builder_config.get('seed', 0)
    if type(seed) is not int:
        raise ValueError('seed must be an integer.')
    check_neutral(solute_molecule_options, solvent_molecules)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}|{moleculeid}'.encode()).digest()[:16], 'big'))

    cell_shape = [rng.uniform(dim[0],dim[1]) for dim in cell_range]
    
    empty_system = MoleculesObject(Atoms(cell=cell_shape, pbc=True), moleculeid)
        
    # Packing consumes the list of solutes; do not mutate the reusable configuration.
    solute_molecules = list(solute_molecule_options[int(rng.integers(len(solute_molecule_options)))])
    
    molecule_library = {}
    for curSMILES in dict.fromkeys(solute_molecules + list(solvent_molecules)):
        molecule_library[curSMILES] = ASEfromSMILES(curSMILES, random_seed=int(rng.integers(2**31)))
    
    input_parameters = build_input_dict(condensed_phase_builder,[{"start_system":empty_system,"molecule_library":molecule_library,"solute_molecules":solute_molecules,"solvent_molecules":solvent_molecules,"density":rng.uniform(Rrange[0],Rrange[1]),"rng":rng},builder_config])
    system = condensed_phase_builder(**input_parameters)
    system_checker(system)
    return(system)
