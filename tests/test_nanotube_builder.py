"""The nanotube builder: rolling 2D sheets into periodic and finite tubes, checked against ASE's own nanotubes."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import mx2, nanotube
from ase.io import write

from alframework.builders.nanotube_builder import build_nanotube, honeycomb_sheet, roll

GRAPHENE = {"honeycomb": {"elements": ["C", "C"], "bond_A": 1.42}}


def radii(tube):
    center = tube.cell.lengths()[:2] / 2
    return np.linalg.norm(tube.positions[:, :2] - center, axis=1)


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
    flat, rejoined = (build_nanotube("tube-6", {"sheet_file": name, "chirality": [[8, 8]]}, str(tmp_path)).atoms
                      for name in ("flat.extxyz", "wrapped.extxyz"))
    np.testing.assert_allclose(np.sort(radii(rejoined)), np.sort(radii(flat)), atol=1e-8)


@pytest.mark.parametrize("n,message", [(3, "inner layer"), (4, "closer than min_dist_A")])
def test_nanotube_builder_refuses_a_tube_too_narrow_for_its_sheet(tmp_path, n, message):
    write(tmp_path / "sheet.extxyz", _mos2_sheet())
    with pytest.raises(ValueError, match=message):
        build_nanotube("tube-7", {"sheet_file": "sheet.extxyz", "chirality": [[n, n]]}, str(tmp_path))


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
    ({"honeycomb": {"elements": ["C"], "bond_A": 1.42}, "chirality": [[5, 5]]}, "two element symbols"),
])
def test_nanotube_builder_refuses_bad_settings(config, message):
    with pytest.raises(ValueError, match=message):
        build_nanotube("bad", config)
