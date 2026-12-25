"""Test oligomer assembly from repeat-unit SMILES, packing into periodic boxes or finite clusters,
and cutting clusters of whole repeat units from periodic boxes."""
import numpy as np
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402
from ase.data import atomic_masses  # noqa: E402

from alframework.builders.polymer_builder import (  # noqa: E402
    build_polymer_box, chain_of, chain_units, cut_cluster, embed, oligomer, pack)


def smiles(molecule):
    return Chem.MolToSmiles(Chem.RemoveHs(molecule))


@pytest.mark.parametrize("unit,repeats,caps,expected", [
    ("[*]CC[*]", 3, (None, None), "CCCCCC"),
    ("[*]CC(c1ccccc1)[*]", 2, (None, None), "CC(CCc1ccccc1)c1ccccc1"),  # Head to tail.
    ("[*]OCC[*]", 2, ("[*]C", "[*]O"), "COCCOCCO"),
])
def test_polymer_builder_joins_repeat_units_head_to_tail(unit, repeats, caps, expected):
    assert smiles(oligomer(unit, repeats, caps)) == Chem.MolToSmiles(Chem.MolFromSmiles(expected))


@pytest.mark.science
@pytest.mark.parametrize("units,caps,expected", [
    # Beta-1,4 glucose units, as in cellulose. The inverted center gives the alpha-1,4 units of amylose.
    (["[*]O[C@H]1[C@H](O)[C@@H](O)[C@H]([*])O[C@@H]1CO"] * 2, ("[*]C", "[*]OC"),
     "CO[C@H]1[C@H](O)[C@@H](O)[C@H](O[C@H]2[C@H](O)[C@@H](O)[C@H](OC)O[C@@H]2CO)O[C@@H]1CO"),
    (["[*]C[C@](C)([*])c1ccccc1"] * 2, ("[*]C", "[*]CC"), "CC[C@](C)(C[C@](C)(CC)c1ccccc1)c1ccccc1"),
    (["[*:1]C[C@H](C)C[C@H]([*:2])C"] * 2, ("[*]C", "[*]C"), "CC[C@H](C)C[C@H](C[C@H](C)C[C@H](C)C)C"),
    (["[*]c1ccc(/C=C/[*])cc1"] * 3, ("[*]C", "[*]C"), "Cc1ccc(/C=C/c2ccc(/C=C/c3ccc(/C=C/C)cc3)cc2)cc1"),
    (["[*]C/C=C\\[*]"] * 2, ("[*]C", "[*]C"), "CC/C=C\\C/C=C\\C"),
    (["[*]/C=C/[*]", "[*]/C=C\\[*]"], ("[*]C", "[*]C"), "C/C=C/C=C\\C"),
], ids=["cellulose", "quaternary", "numbered-attachments", "trans-vinylene", "cis", "trans-then-cis"])
def test_polymer_builder_keeps_the_stereochemistry_written_next_to_an_attachment(units, caps, expected):
    """The expected chains are written out by hand. The conformer has the same stereochemistry as the chain."""
    chain = chain_of(units, caps)
    assert smiles(chain) == Chem.MolToSmiles(Chem.MolFromSmiles(expected))
    [atoms] = embed(chain, seed=1)
    built = Chem.Mol(chain)
    built.RemoveAllConformers()
    conformer = Chem.Conformer(len(atoms))
    for index, position in enumerate(atoms.positions.tolist()):
        conformer.SetAtomPosition(index, position)
    built.AddConformer(conformer)
    Chem.AssignStereochemistryFrom3D(built)
    assert smiles(built) == smiles(chain)


@pytest.mark.parametrize("unit,caps,message", [
    ("CC[*]", (None, None), "exactly 2 \\[\\*\\]"),
    ("[*]CC[*]", ("C", None), "exactly 1 \\[\\*\\]"),
    ("[*]C(C[*]", (None, None), "not valid SMILES"),
    ("[*]CC(C(=O)[O-])[*]", (None, None), "net charge -2"),
    ("[*]CC[*]", ("[*][N+](C)(C)C", None), "net charge \\+1"),
    ("[*]C[CH][*]", (None, None), "unpaired electrons"),
    ("[*]CC(C(=O)[O-])([NH3+])[*]", (None, None), None),  # A zwitterion is neutral.
])
def test_polymer_builder_refuses_bad_repeat_units_and_caps(unit, caps, message):
    if message is None:
        oligomer(unit, 2, caps)
        return
    with pytest.raises(ValueError, match=message):
        oligomer(unit, 2, caps)


CONFIG = {"polymers": [{"repeat_unit": "[*]CC(C)[*]", "repeats": [3, 4]}], "chains": 4,
          "density_g_cm3": [0.4, 0.5], "min_dist_A": 1.7, "conformers": 2, "seed": 7}


def test_polymer_builder_packs_chains_without_close_contacts():
    molecule = build_polymer_box("box-1", CONFIG)
    atoms, report = molecule.atoms, molecule.metadata["polymer_builder"]
    assert atoms.pbc.all() and len(report["chains"]) == 4
    assert len(atoms) == sum(chain["atoms"] for chain in report["chains"])
    assert all(chain["repeats"] in (3, 4) for chain in report["chains"])
    density = atomic_masses[atoms.numbers].sum() * 1.66053906660 / atoms.get_volume()
    assert density == pytest.approx(report["density_g_cm3"]) and 0.4 <= density <= 0.5
    # Bonded neighbors are closer than min_dist_A, so check contacts between chains only.
    owners = np.repeat(np.arange(4), [chain["atoms"] for chain in report["chains"]])
    distances = atoms.get_all_distances(mic=True)
    assert distances[owners[:, None] != owners[None, :]].min() >= 1.7


@pytest.mark.parametrize("periodic", [True, False])
def test_polymer_builder_draws_the_same_box_for_the_same_id(periodic):
    config = dict(CONFIG, periodic=periodic)
    first, again = build_polymer_box("box-2", config), build_polymer_box("box-2", config)
    np.testing.assert_array_equal(first.atoms.positions, again.atoms.positions)


def test_polymer_builder_builds_a_finite_chain_in_vacuum():
    molecule = build_polymer_box("chain-1", dict(CONFIG, chains=1, periodic=False, vacuum_A=8.0))
    atoms, metadata = molecule.atoms, molecule.metadata
    assert not atoms.pbc.any() and metadata["vacuum_axes"] == ["a", "b", "c"]
    assert metadata["polymer_builder"]["periodic"] is False and "box_A" not in metadata["polymer_builder"]
    assert len(atoms) == metadata["polymer_builder"]["chains"][0]["atoms"]
    lengths = atoms.cell.lengths()
    assert atoms.positions.min() == pytest.approx(4.0)
    np.testing.assert_allclose(lengths - atoms.positions.max(axis=0), 4.0)


def test_polymer_builder_packs_finite_chains_without_close_contacts():
    molecule = build_polymer_box("cluster-1", dict(CONFIG, periodic=False))
    atoms, report = molecule.atoms, molecule.metadata["polymer_builder"]
    assert not atoms.pbc.any() and len(report["chains"]) == 4
    owners = np.repeat(np.arange(4), [chain["atoms"] for chain in report["chains"]])
    distances = atoms.get_all_distances()
    assert distances[owners[:, None] != owners[None, :]].min() >= 1.7
    # Chains stay whole: every atom has a neighbor of its own chain within bonding distance.
    np.fill_diagonal(distances, np.inf)
    own = np.where(owners[:, None] == owners[None, :], distances, np.inf)
    assert own.min(axis=1).max() < 1.6


def test_polymer_builder_mixes_polymers_by_weight():
    config = dict(CONFIG, polymers=[{"repeat_unit": "[*]CC[*]", "repeats": 3, "name": "a"},
                                    {"repeat_unit": "[*]OCC[*]", "repeats": 2, "name": "b", "weight": 2.0}],
                  chains=6, density_g_cm3=0.3)
    names = {chain["polymer"] for i in range(3)
             for chain in build_polymer_box(f"mix-{i}", config).metadata["polymer_builder"]["chains"]}
    assert names == {"a", "b"}


def test_polymer_builder_says_how_far_it_packed():
    chains = [oligomer("[*]CC(C)[*]", 6)] * 2
    from alframework.builders.polymer_builder import embed
    shapes = [embed(chain, seed, conformers=1) for seed, chain in enumerate(chains)]
    with pytest.raises(ValueError, match="Could not pack the chains beyond"):
        pack(shapes, 3.0, 1.7, np.random.default_rng(0), sweeps=5)


@pytest.mark.parametrize("change,message", [
    ({"temperature": 300}, "Unknown polymer builder settings"),
    ({"polymers": []}, "at least one polymer"),
    ({"polymers": [{"repeats": 3}]}, "needs repeat_unit"),
    ({"chains": 0}, "positive integer"),
    ({"density_g_cm3": [0.6, 0.4]}, "density_g_cm3 must list its low value first"),
    ({"min_dist_A": [1.6, 2.0]}, "min_dist_A must be a finite positive number"),
    ({"sweeps": [100, 200]}, "sweeps must be a positive integer"),
    ({"conformers": [4, 8]}, "conformers must be a positive integer"),
    ({"max_atoms": 10}, "more than max_atoms"),
    ({"periodic": "no"}, "periodic must be true or false"),
    ({"vacuum_A": 5.0}, "vacuum_A applies to finite clusters"),
    ({"periodic": False, "vacuum_A": -1.0}, "vacuum_A must be a number"),
    ({"cluster": {"atoms": 40}, "periodic": False}, "cuts its cluster from a periodic box"),
    ({"cluster": {"atoms": 0}}, "cluster.atoms must be a positive integer"),
    ({"cluster": {"atoms": [40, 1.5]}}, "cluster.atoms must be a positive integer"),
    ({"cluster": {"size": 40}}, "cluster must be an object"),
    ({"cluster": {"atoms": 2}}, "can't hold one repeat unit"),
    ({"cluster": {"atoms": 40}, "polymers": [{"repeat_unit": "[*]=CC=[*]", "repeats": 3}]}, "single bonds"),
])
def test_polymer_builder_refuses_bad_settings(change, message):
    with pytest.raises(ValueError, match=message):
        build_polymer_box("bad", dict(CONFIG, **change))


def test_polymer_builder_wraps_a_coordinate_just_below_zero_into_the_box():
    from alframework.builders.polymer_builder import _clashes, _wrapped

    box = 10.0
    assert np.mod(-1e-17, box) == box, "the case np.mod alone gets wrong"
    wrapped = _wrapped(np.array([[-1e-17, 5.0, 9.999]]), box)
    assert (wrapped >= 0).all() and (wrapped < box).all()
    chains = [np.array([[-1e-17, 1.0, 1.0]]), np.array([[5.0, 5.0, 5.0]])]
    assert _clashes(chains, box, 1.8).tolist() == [0, 0]


def copolymer(sequence, **extra):
    return dict({"units": ["[*]CC[*]", "[*]OCC[*]"], "sequence": sequence}, **extra)


@pytest.mark.parametrize("polymer,repeats,expected", [
    (copolymer("alternating"), 5, [0, 1, 0, 1, 0]),
    (copolymer("block", fractions=[3, 1]), 8, [0] * 6 + [1] * 2),
    (copolymer("block", fractions=[1, 1, 1], units=["[*]CC[*]", "[*]OCC[*]", "[*]CC(C)[*]"]), 7,
     [0, 0, 0, 1, 1, 2, 2]),
])
def test_polymer_builder_arranges_copolymer_units(polymer, repeats, expected):
    from alframework.builders.polymer_builder import _polymers, chain_sequence

    parsed, = _polymers([polymer])
    sequence = chain_sequence(parsed, repeats, np.random.default_rng(0))
    assert sequence == expected
    joined = chain_of([parsed["units"][index] for index in sequence])
    explicit = "".join(["CC", "OCC", "CC(C)"][index] for index in sequence)
    assert smiles(joined) == Chem.MolToSmiles(Chem.MolFromSmiles(explicit))


def test_polymer_builder_draws_random_copolymers_by_fraction():
    from alframework.builders.polymer_builder import _polymers, chain_sequence

    parsed, = _polymers([copolymer("random", fractions=[0.8, 0.2])])
    sequence = chain_sequence(parsed, 2000, np.random.default_rng(1))
    assert np.mean(np.array(sequence) == 0) == pytest.approx(0.8, abs=0.03)


def test_polymer_builder_records_each_copolymer_chain_s_sequence():
    config = dict(CONFIG, polymers=[copolymer("random", repeats=[4, 6], name="EO-co-E")], chains=3)
    molecule = build_polymer_box("copolymer-1", config)
    chains = molecule.metadata["polymer_builder"]["chains"]
    oxygens = sum(chain["sequence"].count(1) for chain in chains)
    assert all(len(chain["sequence"]) == chain["repeats"] for chain in chains)
    assert (molecule.atoms.numbers == 8).sum() == oxygens
    again = build_polymer_box("copolymer-1", config)
    assert again.metadata["polymer_builder"]["chains"] == chains


@pytest.mark.parametrize("polymer,message", [
    ({"repeat_unit": "[*]CC[*]", "units": ["[*]CC[*]", "[*]OCC[*]"]}, "needs repeat_unit, or units"),
    ({"units": ["[*]CC[*]"]}, "two or more different"),
    ({"units": ["[*]CC[*]", "[*]CC[*]"]}, "two or more different"),
    ({"repeat_unit": "[*]CC[*]", "sequence": "block"}, "apply to copolymers"),
    (copolymer("gradient"), "sequence must be one of"),
    (copolymer("alternating", fractions=[1, 1]), "takes no fractions"),
    (copolymer("random", fractions=[1.0]), "a positive share for each unit"),
    (copolymer("block", fractions=[1, 0]), "a positive share for each unit"),
])
def test_polymer_builder_refuses_bad_copolymers(polymer, message):
    from alframework.builders.polymer_builder import _polymers

    with pytest.raises(ValueError, match=message):
        _polymers([polymer])


def test_polymer_builder_records_each_atom_s_repeat_unit():
    chain = chain_of(["[*]OCC[*]", "[*]CC(C)[*]", "[*]OCC[*]"], ("[*]C", None))
    units, links = chain_units(chain)
    heavy = {unit: sorted(atom.GetSymbol() for atom, owner in zip(chain.GetAtoms(), units, strict=True)
                          if owner == unit and atom.GetAtomicNum() > 1) for unit in range(3)}
    # The methyl cap belongs to the first unit, and the tail's hydrogen cap to the last.
    assert heavy == {0: ["C", "C", "C", "O"], 1: ["C", "C", "C"], 2: ["C", "C", "O"]}
    hydrogens = [owner for atom, owner in zip(chain.GetAtoms(), units, strict=True) if atom.GetAtomicNum() == 1]
    assert [hydrogens.count(unit) for unit in range(3)] == [7, 6, 5]
    assert sorted((units[first], units[second], order) for first, second, order in links) == [
        (0, 1, 1.0), (1, 2, 1.0)]
    # Hydrogens hang from an atom of their own unit.
    for atom, owner in zip(chain.GetAtoms(), units, strict=True):
        if atom.GetAtomicNum() == 1:
            assert units[atom.GetNeighbors()[0].GetIdx()] == owner


CLUSTERS = {"polymers": [{"repeat_unit": "[*]CC[*]", "repeats": [5, 6]},
                         {"repeat_unit": "[*]OCC[*]", "repeats": [4, 5], "caps": ["[*]C", None]}],
            "chains": 7, "density_g_cm3": [0.4, 0.45], "min_dist_A": 1.7, "conformers": 2, "seed": 3,
            "cluster": {"atoms": [40, 60]}, "vacuum_A": 6.0}
VALENCE = {1: 1, 6: 4, 8: 2}


@pytest.mark.slow
def test_polymer_builder_cuts_clusters_of_whole_capped_units():
    from ase.data import covalent_radii
    from ase.neighborlist import natural_cutoffs, neighbor_list

    budgets = set()
    for index in range(6):
        molecule = build_polymer_box(f"cut-{index}", CLUSTERS)
        atoms, metadata = molecule.atoms, molecule.metadata
        record = metadata["polymer_builder"]["cluster"]
        budgets.add(record["budget"])
        assert not atoms.pbc.any() and metadata["vacuum_axes"] == ["a", "b", "c"]
        assert len(atoms) == record["atoms"] <= record["budget"] and record["units"] >= 1
        assert record["stopped_by"] in ("budget", "box")
        assert metadata["polymer_builder"]["periodic"] is False and metadata["polymer_builder"]["box_A"] > 0
        # Whole units with every cut bond capped: each atom has its full valence, and no bond is stretched.
        first, second, distances = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=1.2))
        neighbors = np.bincount(first, minlength=len(atoms))
        assert all(neighbors[atom] == VALENCE[number] for atom, number in enumerate(atoms.numbers))
        assert distances.max() < 1.6 and atoms.numbers.sum() % 2 == 0
        # Caps sit at the X-H covalent length; the embedded hydrogens are close to it.
        hydrogen = atoms.numbers[first] == 1
        expected = covalent_radii[atoms.numbers[second[hydrogen]]] + covalent_radii[1]
        np.testing.assert_allclose(distances[hydrogen], expected, atol=0.06)
        assert atoms.positions.min() == pytest.approx(3.0)
    assert budgets == {40, 60}
    first, again = build_polymer_box("cut-0", CLUSTERS).atoms, build_polymer_box("cut-0", CLUSTERS).atoms
    np.testing.assert_array_equal(first.positions, again.positions)
    other = build_polymer_box("cut-1", CLUSTERS).atoms
    assert len(other) != len(first) or not np.allclose(other.positions, first.positions)


def test_polymer_builder_cuts_across_the_box_edge():
    from ase import Atoms

    # One ten-unit chain, shifted so that it wraps across the edge of the box.
    chain = oligomer("[*]CC[*]", 10)
    units, links = chain_units(chain)
    atoms = embed(chain, 1, conformers=1)[0]
    positions = atoms.positions - atoms.positions.mean(axis=0)
    box = Atoms(numbers=atoms.numbers, positions=np.mod(positions + 2.0, 40.0), cell=[40.0] * 3, pbc=True)
    links = [(first, second) for first, second, _ in links]
    for seed in range(4):
        cluster, record = cut_cluster(box, units, links, 26, np.random.default_rng(seed), 6.0)
        kept = record["atoms"] - record["caps"]  # middle units have 6 atoms, end units 7
        assert record["units"] >= 3 and len(cluster) == record["atoms"] <= 26 and 6 * record["units"] <= kept
        assert record["caps"] in (1, 2) and not cluster.pbc.any()
        assert np.ptp(cluster.positions, axis=0).max() < 10.0  # one piece, not split across the box


@pytest.mark.slow
def test_polymer_builder_cuts_a_cluster_from_the_example_configuration():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "structure_builders" / "polymer_cluster_builder.json"
    config = json.loads(path.read_text())
    molecule = build_polymer_box("preview-0", config)
    record = molecule.metadata["polymer_builder"]["cluster"]
    assert record["budget"] in config["cluster"]["atoms"] and len(molecule.atoms) <= record["budget"]


def test_polymer_builder_stops_a_cluster_at_half_the_box():
    from ase.neighborlist import natural_cutoffs, neighbor_list

    molecule = build_polymer_box("cut-wide", dict(CLUSTERS, cluster={"atoms": 10000}))
    atoms, record = molecule.atoms, molecule.metadata["polymer_builder"]["cluster"]
    assert record["stopped_by"] == "box" and len(atoms) < 10000
    first, _, distances = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=1.2))
    neighbors = np.bincount(first, minlength=len(atoms))
    assert all(neighbors[atom] == VALENCE[number] for atom, number in enumerate(atoms.numbers))
    assert distances.max() < 1.6
