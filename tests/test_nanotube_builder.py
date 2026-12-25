"""The nanotube builder: rolling 2D sheets into periodic and finite tubes, checked against ASE's own nanotubes, and
the substitutions, vacancies and ligands it adds to them."""
from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from ase.build import graphene, molecule, mx2, nanotube
from ase.data import covalent_radii
from ase.io import write
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from alframework.builders.nanotube_builder import build_nanotube, honeycomb_sheet, nanotube_builder_task, roll
from alframework.tools.capabilities import validate_task_config
from alframework.tools.surface_screen import anomaly_check_settings, prepare_surface_anomaly_check
from tests.helpers.clearance import assert_vdw_clearance

GRAPHENE = {"honeycomb": {"elements": ["C", "C"], "bond_A": 1.42}}


def radii(tube):
    center = tube.cell.lengths()[:2] / 2
    return np.linalg.norm(tube.positions[:, :2] - center, axis=1)


@pytest.mark.science
@pytest.mark.parametrize("n,m", [(6, 0), (5, 5), (6, 4)])
def test_nanotube_builder_rolls_a_honeycomb_like_ase(n, m):
    tube, _, geometry = roll(honeycomb_sheet(["C", "C"], 1.42), n, m, 1)
    reference = nanotube(n, m, length=1, bond=1.42)
    assert len(tube) == len(reference)
    assert geometry["radius_A"] == pytest.approx(geometry["circumference_A"] / (2 * np.pi))
    np.testing.assert_allclose(radii(tube), geometry["radius_A"], atol=1e-8)
    assert geometry["repeat_length_A"] == pytest.approx(reference.cell[2, 2])
    distances = tube.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1.3  # No atoms doubled up where the sheet closes on itself.


@pytest.mark.science
@pytest.mark.parametrize("n,m", [(6, 6), (6, 0), (8, 4)])
def test_nanotube_builder_reads_chiral_indices_alike_for_a_120_degree_sheet_file(tmp_path, n, m):
    """(6, 6) is armchair and (6, 0) zigzag, as in ASE's nanotubes, though ASE's graphene has its vectors at 120
    degrees."""
    sheet = graphene(a=1.42 * np.sqrt(3), vacuum=5)
    assert sheet.cell.angles()[2] == pytest.approx(120)
    write(tmp_path / "graphene.extxyz", sheet)
    built = build_nanotube("tube-1", {"sheet_file": "graphene.extxyz", "chirality": [[n, m]], "length_A": 1.0},
                           str(tmp_path))
    report, reference = built.metadata["nanotube_builder"], nanotube(n, m, length=1, bond=1.42)
    assert (report["chirality"], report["repeats"], len(built.atoms)) == ([n, m], 1, len(reference))
    assert report["repeat_length_A"] == pytest.approx(reference.cell[2, 2])
    assert report["radius_A"] == pytest.approx(1.42 * np.sqrt(3 * (n**2 + n * m + m**2)) / (2 * np.pi))


@pytest.mark.parametrize("sheet, circumference", [
    (Atoms("Cu2", cell=[3.6, 3.6, 10.0], pbc=[True, True, False], positions=[[0, 0, 5], [1.8, 1.8, 5]]),
     3.6 * np.hypot(8, 4)),
    (honeycomb_sheet(["B", "N"], 1.45), 1.45 * np.sqrt(3 * (8**2 + 8 * 4 + 4**2))),
], ids=["square", "hexagonal-60"])
def test_nanotube_builder_rolls_other_sheet_files_along_their_own_vectors(tmp_path, sheet, circumference):
    write(tmp_path / "sheet.extxyz", sheet)
    built = build_nanotube("tube-1", {"sheet_file": "sheet.extxyz", "chirality": [[8, 4]]}, str(tmp_path))
    assert built.metadata["nanotube_builder"]["circumference_A"] == pytest.approx(circumference)


def test_nanotube_builder_keeps_a_layered_sheet_s_thickness():
    flat = mx2("MoS2", a=3.18, thickness=3.19, vacuum=5)
    sheet = Atoms(flat.numbers, positions=flat.positions, cell=flat.cell, pbc=[True, True, False])
    tube, _, geometry = roll(sheet, 8, 8, 2)
    symbols = np.array(tube.get_chemical_symbols())
    assert (symbols == "S").sum() == 2 * (symbols == "Mo").sum()
    r = radii(tube)
    np.testing.assert_allclose(r[symbols == "Mo"], geometry["radius_A"], atol=1e-8)
    assert sorted({round(value - geometry["radius_A"], 3) for value in r[symbols == "S"]}) == [-1.595, 1.595]


def test_nanotube_builder_periodic_tube_repeats_along_c():
    molecule = build_nanotube("tube-1", dict(GRAPHENE, chirality=[[5, 5]], length_A=[7.0, 7.0], vacuum_A=8.0))
    tube, report = molecule.atoms, molecule.metadata["nanotube_builder"]
    assert tube.pbc.all() and molecule.metadata["vacuum_axes"] == ["a", "b"]
    assert report["repeats"] == 3 and tube.cell[2, 2] == pytest.approx(3 * report["repeat_length_A"])
    assert tube.cell[0, 0] == pytest.approx(2 * report["radius_A"] + 8.0)
    distances = tube.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1.3


def test_nanotube_builder_terminates_every_cut_bond_of_a_finite_tube():
    config = dict(GRAPHENE, chirality=[[6, 0]], length_A=8.0, periodic=False,
                  termination={"element": "H", "bond_A": 1.09})
    molecule = build_nanotube("tube-2", config)
    tube = molecule.atoms
    assert not tube.pbc.any() and molecule.metadata["vacuum_axes"] == ["a", "b", "c"]
    hydrogens = np.flatnonzero(tube.numbers == 1)
    assert len(hydrogens) == molecule.metadata["nanotube_builder"]["terminated_bonds"] == 12  # Six per zigzag end.
    carbons = np.flatnonzero(tube.numbers == 6)
    to_carbon = tube.get_all_distances()[np.ix_(hydrogens, carbons)]
    np.testing.assert_allclose(to_carbon.min(axis=1), 1.09)
    open_ended = build_nanotube("tube-2", dict(config, termination=None)).atoms
    assert len(open_ended) == len(carbons) and 1 not in open_ended.numbers


@pytest.mark.parametrize("n,m", [(5, 5), (6, 4)])
def test_nanotube_builder_drops_dangling_end_atoms_before_capping(n, m):
    config = dict(GRAPHENE, chirality=[[n, m]], length_A=8.0, periodic=False,
                  termination={"element": "H", "bond_A": 1.09})
    molecule = build_nanotube("tube-5", config)
    tube, report = molecule.atoms, molecule.metadata["nanotube_builder"]
    assert report["dropped_atoms"] > 0
    carbons, hydrogens = tube.numbers == 6, tube.numbers == 1
    distances = tube.get_all_distances()
    np.fill_diagonal(distances, np.inf)
    # Each cap bonds to one carbon, and every carbon ends with three neighbors.
    assert (distances[np.ix_(hydrogens, carbons)] < 1.2).sum(axis=1).tolist() == [1] * hydrogens.sum()
    assert set((distances[carbons] < 1.6).sum(axis=1)) == {3}


def _mos2_sheet():
    flat = mx2("MoS2", a=3.18, thickness=3.19, vacuum=5)
    return Atoms(flat.numbers, positions=flat.positions, cell=flat.cell, pbc=[True, True, False])


def test_nanotube_builder_rejoins_a_layer_wrapped_across_c(tmp_path):
    sheet = _mos2_sheet()
    wrapped = sheet.copy()
    wrapped.positions[:, 2] -= wrapped.positions[:, 2].min() + 0.5  # One S layer below z = 0.
    wrapped.pbc = True
    wrapped.wrap()
    write(tmp_path / "flat.extxyz", sheet)
    write(tmp_path / "wrapped.extxyz", wrapped)
    flat, rejoined = (build_nanotube("tube-6", {"sheet_file": name, "chirality": [[8, 0]]}, str(tmp_path)).atoms
                      for name in ("flat.extxyz", "wrapped.extxyz"))
    np.testing.assert_allclose(np.sort(radii(rejoined)), np.sort(radii(flat)), atol=1e-8)


@pytest.mark.parametrize("n,message", [(3, "inner layer"), (4, "closer than min_dist_A")])
def test_nanotube_builder_refuses_a_tube_too_narrow_for_its_sheet(tmp_path, n, message):
    write(tmp_path / "sheet.extxyz", _mos2_sheet())
    with pytest.raises(ValueError, match=message):
        build_nanotube("tube-7", {"sheet_file": "sheet.extxyz", "chirality": [[n, 0]]}, str(tmp_path))


def test_nanotube_builder_checks_contacts_after_shaking():
    config = dict(GRAPHENE, chirality=[[6, 6]], length_A=5.0, seed=0)
    assert build_nanotube("tube-8", config)  # Unshaken, its 1.42 Å bonds clear the default min_dist_A.
    with pytest.raises(ValueError, match="closer than min_dist_A.*or a smaller shake"):
        build_nanotube("tube-8", dict(config, shake=0.5))


def test_nanotube_builder_reads_a_sheet_file_from_the_run_directory(tmp_path):
    write(tmp_path / "sheet.extxyz", honeycomb_sheet(["B", "N"], 1.45))
    molecule = build_nanotube("tube-3", {"sheet_file": "sheet.extxyz", "chirality": [[4, 4]]}, str(tmp_path))
    assert molecule.atoms.get_chemical_formula() in ("B16N16", "B24N24", "B32N32")
    assert set(molecule.atoms.get_chemical_symbols()) == {"B", "N"}


def test_nanotube_builder_draws_the_same_tube_for_the_same_id():
    config = dict(GRAPHENE, chirality=[[6, 0], [5, 5], [8, 2]], length_A=[5.0, 20.0], shake=0.01, seed=3)
    first, again = build_nanotube("tube-4", config), build_nanotube("tube-4", config)
    np.testing.assert_array_equal(first.atoms.positions, again.atoms.positions)
    drawn = {tuple(build_nanotube(f"tube-{i}", config).metadata["nanotube_builder"]["chirality"]) for i in range(20)}
    assert len(drawn) > 1


@pytest.mark.parametrize("config,message", [
    (dict(GRAPHENE, sheet_file="x.extxyz", chirality=[[5, 5]]), "either sheet_file or honeycomb"),
    (dict(GRAPHENE, chirality=[[0, 0]]), "not both zero"),
    (dict(GRAPHENE, chirality=[[5, -1]]), "nonnegative"),
    (dict(GRAPHENE, chirality=[[5, 5]], radius=3), "Unknown nanotube builder settings"),
    (dict(GRAPHENE, chirality=[[5, 5]], termination={"element": "H"}), "set periodic to false"),
    (dict(GRAPHENE, chirality=[[10, 10]], max_atoms=20), "more than max_atoms"),
    (dict(GRAPHENE, chirality=[[5, 5]], max_atoms="300"), "max_atoms must be a positive integer"),
    ({"honeycomb": {"elements": ["C"], "bond_A": 1.42}, "chirality": [[5, 5]]}, "two element symbols"),
    (dict(GRAPHENE, chirality=[[6, 0]], periodic=False, termination={"element": "H", "length": 1.1}),
     "termination must be null, or an object with element"),
    (dict(GRAPHENE, chirality=[[6, 0]], vacancies=[{"element": "C", "region": "surface", "count": 1}]),
     "Unknown vacancy settings: region"),
    (dict(GRAPHENE, chirality=[[6, 0]], substitutions=[{"element": "C", "substitute": "Xx", "count": 1}]),
     "needs a substitute element"),
    (dict(GRAPHENE, chirality=[[6, 0]], substitutions=[{"element": "C", "count": 1}]), "needs a substitute element"),
    (dict(GRAPHENE, chirality=[[6, 0]], charge=0.5), "charge must be an integer"),
])
def test_nanotube_builder_refuses_bad_settings(config, message):
    with pytest.raises(ValueError, match=message):
        build_nanotube("bad", config)


# --- Substitutions and vacancies ---------------------------------------------------------------

TUBE = dict(GRAPHENE, chirality=[[8, 0]], length_A=12.0)


def bonded(atoms):
    """Each atom's bonded neighbors, within 1.2 times the summed covalent radii."""
    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.2))
    neighbors = [set() for _ in atoms]
    for a, b in zip(i, j, strict=True):
        neighbors[a].add(int(b))
    return neighbors


def axial(atoms):
    """Positions measured from the tube's axis, so tubes in cells of different widths compare."""
    return atoms.positions - [*(atoms.cell.lengths()[:2] / 2), 0]


def test_nanotube_builder_substitutes_the_drawn_count_of_heteroatoms():
    pristine = build_nanotube("dope", TUBE).atoms
    doped = build_nanotube("dope", dict(TUBE, substitutions=[{"element": "C", "substitute": "N", "count": 3}]))
    atoms, report = doped.atoms, doped.metadata["nanotube_builder"]
    assert Counter(atoms.get_chemical_symbols()) == {"C": len(pristine) - 3, "N": 3}
    substituted = sorted(record["atom_index"] for record in report["substitutions"])
    assert substituted == np.flatnonzero(atoms.numbers == 7).tolist()
    np.testing.assert_allclose(atoms.positions, pristine.positions)


def test_nanotube_builder_substitution_count_range_draws_every_count():
    config = dict(TUBE, substitutions=[{"element": "C", "substitute": "B", "min_count": 0, "max_count": 2}])
    counts = {len(build_nanotube(f"dope-{i}", config).metadata["nanotube_builder"]["substitutions"])
              for i in range(30)}
    assert counts == {0, 1, 2}


def test_nanotube_builder_vacancies_keep_min_coordination_and_one_piece():
    config = dict(TUBE, vacancies=[{"element": "C", "count": 4}])
    for i in range(5):
        atoms = build_nanotube(f"vacancy-{i}", config).atoms
        neighbors = bonded(atoms)
        assert len(atoms) == len(build_nanotube(f"vacancy-{i}", TUBE).atoms) - 4
        assert min(map(len, neighbors)) >= 2
        pairs = [(a, b) for a, near in enumerate(neighbors) for b in near]
        graph = csr_matrix((np.ones(len(pairs)), tuple(zip(*pairs))), shape=(len(atoms), len(atoms)))
        assert connected_components(graph, directed=False, return_labels=False) == 1


def test_nanotube_builder_refuses_more_vacancies_than_keep_coordination():
    with pytest.raises(ValueError, match="Only [0-9]+ of 40 C vacancies leave every remaining atom"):
        build_nanotube("vacancy", dict(GRAPHENE, chirality=[[6, 0]], length_A=8.0,
                                       vacancies=[{"element": "C", "count": 40}]))


def test_nanotube_builder_vacancies_skip_substituted_sites():
    config = dict(TUBE, substitutions=[{"element": "C", "substitute": "N", "count": 2}],
                  vacancies=[{"element": "N", "count": 1}])
    with pytest.raises(ValueError, match="Only 0 of 1 N vacancies"):
        build_nanotube("vacancy", config)


def matched(holed, pristine):
    """Each atom of ``holed`` as an index of ``pristine``, the same tube before its vacancies, which may shift it."""
    reference, positions = axial(pristine), axial(holed)
    for candidate in reference:
        shifted = positions + [0, 0, candidate[2] - positions[0, 2]]
        distances = np.linalg.norm(shifted[:, None] - reference, axis=-1)
        if (distances.min(axis=1) < 1e-6).all():
            return distances.argmin(axis=1)
    raise AssertionError('the tube with vacancies is not part of the pristine tube')


def test_nanotube_builder_caps_only_the_cut_bonds_that_remain():
    finite = dict(GRAPHENE, chirality=[[6, 0]], length_A=8.0, periodic=False, termination={"element": "H"})
    removed_caps = set()
    for i in range(12):
        pristine = build_nanotube(f"end-{i}", finite).atoms
        holed = build_nanotube(f"end-{i}", dict(finite, vacancies=[{"element": "C", "count": 3}]))
        atoms = holed.atoms
        carbons, hydrogens = atoms.numbers == 6, atoms.numbers == 1
        distances = atoms.get_all_distances()
        assert (distances[np.ix_(hydrogens, carbons)] < 1.2).sum(axis=1).tolist() == [1] * hydrogens.sum()
        assert hydrogens.sum() == holed.metadata["nanotube_builder"]["terminated_bonds"]
        # The same ID rolls the same tube: every cap of a carbon that remains is still there, and no other.
        kept = matched(atoms, pristine)
        parents = np.flatnonzero(pristine.numbers == 6)
        caps = np.flatnonzero(pristine.numbers == 1)
        parent_of = parents[np.argmin(pristine.get_all_distances()[np.ix_(caps, parents)], axis=1)]
        expected = caps[np.isin(parent_of, kept)]
        assert sorted(kept[hydrogens]) == sorted(expected)
        removed_caps.add(len(caps) - len(expected))
    assert max(removed_caps) > 0  # Some draws took an end atom.


def test_nanotube_builder_records_a_possible_multiplicity():
    config = dict(TUBE, substitutions=[{"element": "C", "substitute": "N", "count": 1}])
    assert "charge" not in build_nanotube("state", config).metadata
    doped = build_nanotube("state", dict(config, mult=2))
    assert (doped.metadata["charge"], doped.metadata["mult"]) == (0, 2)
    with pytest.raises(ValueError, match="Multiplicity 1 is impossible"):
        build_nanotube("state", dict(config, mult=1))


# --- Ligands ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ligand_file(tmp_path_factory):
    """Methylamine as a coordinate file, so the ligand tests need no RDKit."""
    directory = tmp_path_factory.mktemp("ligand")
    write(directory / "methylamine.xyz", molecule("H3CNH2"))
    return directory


def methylamine(**options):
    return dict(file="methylamine.xyz", anchor_elements=["N"], **options)


def ligand_groups(tube):
    return [record["atom_indices"] for record in tube.metadata["nanotube_builder"]["adsorbates"]]


def radial(atoms, indices):
    return np.linalg.norm(axial(atoms)[indices, :2], axis=1)


@pytest.fixture(scope="module")
def decorated(ligand_file):
    """Methylamines on the boron of short periodic BN tubes, crowded enough to meet their periodic images."""
    config = {"honeycomb": {"elements": ["B", "N"], "bond_A": 1.45}, "chirality": [[6, 0]], "length_A": 4.0,
              "vacuum_A": 8.0, "adsorbates": [methylamine(surface_elements=["B"])],
              "adsorbate_sampling": {"min_count": 2, "max_count": 3}}
    return [build_nanotube(f"ligand-{i}", config, str(ligand_file)) for i in range(6)]


def test_nanotube_builder_ligands_bind_through_their_anchor_atop_the_requested_element(decorated):
    for tube in decorated:
        atoms = tube.atoms
        wall = np.flatnonzero(atoms.get_tags() != 2)
        for record in tube.metadata["nanotube_builder"]["adsorbates"]:
            site, = record["site_atom_indices"]
            assert atoms[site].symbol == "B" and atoms.get_tags()[site] == 1
            assert atoms[record["anchor_atom_index"]].symbol == "N"
            assert wall[np.argmin(atoms.get_distances(record["anchor_atom_index"], wall, mic=True))] == site


def test_nanotube_builder_ligands_point_away_from_the_axis(decorated):
    for tube in decorated:
        atoms = tube.atoms
        outer = radial(atoms, np.flatnonzero(atoms.get_tags() != 2)).max()
        for group in ligand_groups(tube):
            assert radial(atoms, group).mean() > outer


def test_nanotube_builder_ligands_clear_the_tube_each_other_and_their_images(decorated):
    for tube in decorated:
        atoms = tube.atoms
        group = np.full(len(atoms), -1)
        for k, indices in enumerate(ligand_groups(tube)):
            group[indices] = k
        radii = covalent_radii[atoms.numbers]
        contact = radii[:, None] + radii
        distances = atoms.get_all_distances(mic=True)
        other = (group[:, None] != group) & ((group[:, None] >= 0) | (group >= 0))
        assert (distances[other] >= contact[other] - 1e-8).all()
        # Each ligand also clears its own image one cell along the axis.
        for indices in ligand_groups(tube):
            positions = atoms.positions[indices]
            gaps = np.linalg.norm(positions[:, None] - (positions + atoms.cell[2]), axis=-1)
            assert (gaps >= contact[np.ix_(indices, indices)] - 1e-8).all()


SHORT_BN_TUBE = {"honeycomb": {"elements": ["B", "N"], "bond_A": 1.45}, "chirality": [[6, 0]], "length_A": 4.0,
                 "vacuum_A": 8.0}


def test_nanotube_builder_keeps_ligands_their_images_and_the_wall_a_vdw_clearance_apart_by_default(ligand_file):
    assert "vdw_clearance" not in build_nanotube("bare", SHORT_BN_TUBE).metadata["nanotube_builder"]
    # One repeat along the axis, so each ligand also meets its own periodic images.
    config = dict(SHORT_BN_TUBE, adsorbates=[methylamine(surface_elements=["B"])],
                  adsorbate_sampling={"min_count": 2, "max_count": 3})
    for index in range(6):
        tube = build_nanotube(f"ligand-{index}", config, str(ligand_file))
        report = tube.metadata["nanotube_builder"]
        anchor = assert_vdw_clearance(tube.atoms, report["adsorbates"], 0.5)
        assert anchor < 0.5  # The anchor keeps its covalent bond, closer than the clearance.
        assert report["vdw_clearance"] == 0.5


@pytest.mark.parametrize("value", [-0.1, 1.5, True, "0.5", float("nan")])
def test_nanotube_builder_refuses_a_vdw_clearance_outside_zero_to_one(ligand_file, value):
    config = dict(SHORT_BN_TUBE, adsorbates=[methylamine()], vdw_clearance=value)
    with pytest.raises(ValueError, match=r"vdw_clearance must be a number from 0 to 1, .* not"):
        build_nanotube("tube", config, str(ligand_file))


def test_nanotube_builder_task_checks_its_settings_at_startup(ligand_file):
    master = {"master_directory": str(ligand_file)}
    config = dict(SHORT_BN_TUBE, adsorbates=[methylamine()])
    validate_task_config(nanotube_builder_task, config, master)
    with pytest.raises(ValueError, match=r"vdw_clearance must be a number .*, not 2"):
        validate_task_config(nanotube_builder_task, dict(config, vdw_clearance=2), master)
    with pytest.raises(ValueError, match=r"Unknown nanotube builder settings: \['chiralty'\]"):
        validate_task_config(nanotube_builder_task, dict(config, chiralty=[[6, 0]]), master)


def test_nanotube_builder_names_vdw_clearance_when_ligands_do_not_fit(ligand_file):
    # More ligands than the twelve boron sites of one repeat.
    config = dict(SHORT_BN_TUBE, adsorbates=[methylamine(surface_elements=["B"], count=13)], vdw_clearance=0.5)
    with pytest.raises(ValueError, match=r"or lower vdw_clearance \(0\.5\)"):
        build_nanotube("tube", config, str(ligand_file))


def test_nanotube_builder_ligands_keep_the_vacuum_around_the_tube(decorated):
    for tube in decorated:
        atoms = tube.atoms
        assert atoms.cell[0, 0] == pytest.approx(2 * radial(atoms, np.arange(len(atoms))).max() + 8.0)


def test_nanotube_builder_tags_mark_wall_and_ligand_atoms(decorated):
    for tube in decorated:
        tags = tube.atoms.get_tags()
        assert np.flatnonzero(tags == 2).tolist() == sorted(i for group in ligand_groups(tube) for i in group)
        assert set(tags[tags != 2]) == {1}  # A single-layer wall is all exposed.


@pytest.mark.parametrize("kind,size", [("bridge", 2), ("hollow", 3)])
def test_nanotube_builder_bridge_and_hollow_sites_join_neighboring_atoms(ligand_file, kind, size):
    config = dict(TUBE, adsorbates=[methylamine(site_types=[kind], count=3)])
    for i in range(4):
        tube = build_nanotube(f"site-{i}", config, str(ligand_file))
        neighbors = bonded(tube.atoms)
        for record in tube.metadata["nanotube_builder"]["adsorbates"]:
            members = record["site_atom_indices"]
            assert record["site_type"] == kind and len(members) == size
            assert all(a == b or b in neighbors[a] or neighbors[a] & neighbors[b] for a in members for b in members)


def test_nanotube_builder_exposes_only_the_outer_layer_of_a_thick_sheet(tmp_path):
    write(tmp_path / "sheet.extxyz", _mos2_sheet())
    write(tmp_path / "methylamine.xyz", molecule("H3CNH2"))
    tube = build_nanotube("thick", {"sheet_file": "sheet.extxyz", "chirality": [[8, 8]],
                                    "adsorbates": [methylamine(count=2)]}, str(tmp_path))
    atoms = tube.atoms
    wall = np.flatnonzero(atoms.get_tags() != 2)
    r, exposed = radial(atoms, wall), atoms.get_tags()[wall] == 1
    assert set(atoms[wall[exposed]].get_chemical_symbols()) == {"S"}
    assert r[exposed].min() > r[~exposed].max()
    assert all(atoms.get_tags()[record["site_atom_indices"][0]] == 1
               for record in tube.metadata["nanotube_builder"]["adsorbates"])


def test_nanotube_builder_site_fraction_counts_exposed_atoms_left_after_vacancies(ligand_file):
    config = dict(TUBE, vacancies=[{"element": "C", "count": 2}], adsorbates=[methylamine()],
                  adsorbate_sampling={"site_fraction": 0.1})
    tube = build_nanotube("coverage", config, str(ligand_file))
    coverage = tube.metadata["nanotube_builder"]["site_coverage"]
    assert coverage["eligible_sites"] == len(build_nanotube("coverage", TUBE).atoms) - 2
    assert len(ligand_groups(tube)) == coverage["placed_count"] == round(0.1 * coverage["eligible_sites"])


def test_nanotube_builder_without_ligands_keeps_the_same_tube_and_defects(ligand_file):
    config = dict(TUBE, substitutions=[{"element": "C", "substitute": "N", "count": 2}],
                  vacancies=[{"element": "C", "max_count": 2}], adsorbates=[methylamine(count=3)])
    for i in range(4):
        capped = build_nanotube(f"twin-{i}", config, str(ligand_file))
        bare = build_nanotube(f"twin-{i}", dict(config, decorate=False), str(ligand_file))
        tube = capped.atoms[capped.atoms.get_tags() != 2]
        tube.cell = capped.atoms.cell
        assert tube.get_chemical_formula() == bare.atoms.get_chemical_formula()
        np.testing.assert_allclose(axial(tube), axial(bare.atoms), atol=1e-8)
        assert (capped.metadata["nanotube_builder"]["substitutions"]
                == bare.metadata["nanotube_builder"]["substitutions"])


def test_nanotube_builder_ligands_pass_the_sampler_anomaly_check(decorated):
    settings = anomaly_check_settings({"anomaly_check": {"enabled": True}})
    for tube in decorated:
        check = prepare_surface_anomaly_check(tube, settings)
        assert check is not None
        assert check.inspect(tube.atoms, 0, 0.)["surface_reject_reason"] is None
