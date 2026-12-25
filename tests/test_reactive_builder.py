"""The reactive builder's rattle setting, a boolean or the strings true and false, and its random choices."""

import numpy as np
import pytest
from ase import Atoms
from parsl.app.errors import RemoteExceptionWrapper

from alframework.builders import reactive_builder as reactive

LIBRARY = dict(N_reactions=1, molecule_library_dir="unused", r_files="r", ts_files="ts", p_files="p")


@pytest.mark.parametrize("flag,rattled", [(False, False), ("false", False), (True, True), (" True ", True)])
def test_rattle_follows_the_flag_and_the_reaction_metadata_is_kept(monkeypatch, flag, rattled):
    monkeypatch.setattr(reactive.ase.io, "read", lambda *args, **kwargs: Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]))
    result = reactive.load_reactive_task.func("reaction-0", dict(LIBRARY), rattle=flag)
    if isinstance(result, RemoteExceptionWrapper):
        result.reraise()
    moved = [not np.array_equal(result.metadata[name].positions, [[0, 0, 0], [0, 0, 0.74]])
             for name in ("reactant", "ts", "product")]
    assert moved == [rattled] * 3, "reactant, transition state and product"
    assert result.get_moleculeid() == "reaction-0"
    assert {"reactant", "ts", "product", "index_mol"} <= set(result.metadata)


@pytest.mark.parametrize("flag", [None, 1, "sometimes", ""])
def test_any_other_rattle_value_fails_before_reading_files(flag):
    result = reactive.load_reactive_task.func("reaction-0", {}, rattle=flag)
    with pytest.raises(ValueError, match="rattle"):
        result.reraise()


def built_reaction(moleculeid, **config):
    result = reactive.load_reactive_task.func(moleculeid, LIBRARY | config)
    if isinstance(result, RemoteExceptionWrapper):
        result.reraise()
    return result


@pytest.fixture
def reactions(monkeypatch):
    """Four reactions of 200 atoms at rest. The file name and reaction set the element."""
    elements = {"r": 1, "ts": 11, "p": 21}
    monkeypatch.setattr(reactive.ase.io, "read", lambda path, index: Atoms(
        numbers=[elements[path.rsplit("/", 1)[1]] + index] * 200, positions=np.zeros((200, 3))))
    return dict(N_reactions="4")  # The example's spelling.


def test_every_build_and_every_structure_of_a_reaction_is_displaced_differently(reactions):
    built = [built_reaction(f"mol-boot-{n:010d}", **reactions) for n in range(60)]
    displacements = [molecule.metadata[name].positions for molecule in built for name in ("reactant", "ts", "product")]
    assert len({array.tobytes() for array in displacements}) == 180
    assert np.std(displacements) == pytest.approx(0.001, rel=0.02)
    # All four reactions, and each one's reactant, transition state and product, are drawn.
    assert {int(molecule.get_atoms().numbers[0]) for molecule in built} == {
        first + index for first in (1, 11, 21) for index in range(4)}


def test_the_displacement_size_is_a_standard_deviation_in_angstroms(reactions):
    built = [built_reaction(f"mol-boot-{n:010d}", rattle_stdev_A=0.05, **reactions) for n in range(20)]
    assert np.std([molecule.get_atoms().positions for molecule in built]) == pytest.approx(0.05, rel=0.03)


def test_the_seed_and_molecule_id_reproduce_a_reaction_structure(reactions):
    first, again, other = (built_reaction("mol-0002-0000000007", seed=seed, **reactions).get_atoms().positions
                           for seed in (5, 5, 6))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("setting, value, reason", [("rattle_stdev_A", -0.01, "rattle_stdev_A must be"),
                                                    ("rattle_stdev_A", "0.01", "rattle_stdev_A must be"),
                                                    ("rattle", "sometimes", "rattle must be"),
                                                    ("seed", 1.5, "seed must be an integer")])
def test_a_bad_reactive_setting_fails_the_configuration_check(setting, value, reason):
    with pytest.raises(ValueError, match=reason):
        reactive.load_reactive_task.func.validate_config(LIBRARY | {setting: value}, {})
