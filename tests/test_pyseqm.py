"""PySEQM labeling: native batching for ground states and CIS excited states.

Most tests use a fake solver. One runs real PySEQM, to catch a release that changes what ALF calls, and skips
without it.
"""

import multiprocessing as mp
import os
import time

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import pyseqm_interface as pyseqm
from alframework.tools.labeling_coordinator import LabelingCoordinator
from alframework.tools.molecules import MoleculesObject

# Not heaviest-first, so the adapter must sort and restore the atom order. Sorting and restoring are different
# permutations here, so using one for the other shows; with only one or two swaps, as in WATER, they are the same.
METHANOL = Atoms(
    "HHCOHH",
    positions=[
        [-0.36, 1.03, 0.0],
        [-0.36, -0.51, 0.89],
        [0.0, 0.0, 0.0],
        [1.43, 0.0, 0.0],
        [-0.36, -0.51, -0.89],
        [1.75, 0.9, 0.0],
    ],
)
WATER = Atoms("HOH", positions=[[0.96, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.24, 0.93, 0.0]])
# Radicals: the hydroxyl with its hydrogen first, and a methyl with three different bonds.
HYDROXYL = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.97, 0.1, 0.0]])
METHYL = Atoms("HCHH", positions=[[1.08, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.56, 0.95, 0.0], [-0.52, -0.92, 0.1]])
QM_CONFIG = {"method": "AM1", "scf_eps": 1e-8, "device": "cpu"}


def molecules(*atoms_list):
    return [MoleculesObject(atoms.copy(), f"mol-{index}") for index, atoms in enumerate(atoms_list)]


def test_packing_sorts_atoms_reversibly():
    coordinates, species, orders = pyseqm.pack_molecules(molecules(METHANOL, WATER))
    assert species.tolist() == [[8, 6, 1, 1, 1, 1], [8, 1, 1, 0, 0, 0]]
    np.testing.assert_allclose(coordinates[1, 3:], 0.0)
    for atoms, sorted_xyz, order in zip((METHANOL, WATER), coordinates, orders, strict=True):
        np.testing.assert_allclose(pyseqm.restore_atom_order(sorted_xyz, order), atoms.get_positions())


def test_periodic_inputs_are_rejected():
    periodic = WATER.copy()
    periodic.set_cell(np.eye(3) * 8.0)
    periodic.set_pbc(True)
    with pytest.raises(ValueError, match="periodic"):
        pyseqm.pack_molecules(molecules(periodic))


def test_ground_state_labeler_rejects_excited_settings():
    with pytest.raises(ValueError, match="ground states"):
        pyseqm.pyseqm_parameters({"pyseqm_parameters": {"excited_states": {"n_states": 2}}})


#: Stand-in forces are an atom's own coordinates plus its atomic number weighted differently on x, y and z, so
#: every atom and axis has its own value and a label restored to the wrong atom or axis shows.
AXES = np.array([1.0, 10.0, 100.0])


def encoded_forces(coordinates, species):
    """The stand-in forces for PySEQM's sorted, padded batch."""
    return np.asarray(coordinates, float) + species[..., None] * AXES


def expected_forces(atoms):
    return atoms.get_positions() + atoms.numbers[:, None] * AXES


def fake_runner(converged=None, fail_when=None):
    calls = []

    def run(coordinates, species, parameters, device, charges, mult):
        calls.append(len(coordinates))
        if fail_when is not None and fail_when(len(coordinates), species):
            raise RuntimeError("batched solve failed")
        forces = encoded_forces(coordinates, species)
        flags = np.ones(len(coordinates), bool) if converged is None else np.asarray(converged)
        return -species.sum(axis=1).astype(float), forces, flags

    return run, calls


def test_unconverged_molecule_keeps_the_others():
    run, _ = fake_runner(converged=[True, False])
    labeled = pyseqm.label_pyseqm_batch(molecules(METHANOL, WATER), QM_CONFIG, runner=run)
    assert [mol.get_moleculeid() for mol in labeled] == ["mol-0", "mol-1"]
    assert [mol.check_convergence() for mol in labeled] == [True, False]
    assert "did not converge" in labeled[1].get_metadata()["qm_error"]
    np.testing.assert_allclose(labeled[0].get_results()["forces"], expected_forces(METHANOL))


def test_failed_batch_retries_one_at_a_time():
    # The batched call fails, as does any call containing water alone.
    run, calls = fake_runner(fail_when=lambda n, species: n > 1 or species[0, 0] == 8 and species[0, 1] == 1)
    labeled = pyseqm.label_pyseqm_batch(molecules(METHANOL, WATER), QM_CONFIG, runner=run)
    assert calls == [2, 1, 1]
    assert [mol.check_convergence() for mol in labeled] == [True, False]
    assert "batch error" in labeled[1].get_metadata()["qm_error"]


def _recording_runner():
    seen = []
    run, _ = fake_runner()

    def recording(coordinates, species, parameters, device, charges, mult):
        seen.append((parameters.get("UHF"), mult.tolist()))
        return run(coordinates, species, parameters, device, charges, mult)

    return recording, seen


def test_pyseqm_labels_each_structure_restricted_or_unrestricted_by_its_own_multiplicity():
    """PySEQM ignores mult without UHF, so an open-shell structure runs unrestricted; a singlet runs restricted
    whatever its batch holds, as it does alone and when a failed batch is retried one structure at a time."""
    recording, seen = _recording_runner()
    triplet, singlet = molecules(WATER, METHANOL)
    triplet.update_metadata({"mult": 3})
    labeled = pyseqm.label_pyseqm_batch([triplet, singlet], QM_CONFIG, runner=recording)
    assert all(molecule.check_convergence() for molecule in labeled)
    pyseqm.label_pyseqm_batch(molecules(METHANOL), QM_CONFIG, runner=recording)
    assert seen == [(True, [3.0]), (None, [1.0]), (None, [1.0])]
    seen.clear()
    pyseqm.label_pyseqm_batch([triplet, singlet], dict(QM_CONFIG, pyseqm_parameters={"UHF": True}),
                              runner=recording)
    assert seen == [(True, [3.0, 1.0])]


def test_pyseqm_fails_an_open_shell_structure_that_UHF_false_would_label_as_a_singlet():
    recording, seen = _recording_runner()
    triplet, singlet = molecules(WATER, METHANOL)
    triplet.update_metadata({"mult": 3})
    labeled = pyseqm.label_pyseqm_batch([triplet, singlet], dict(QM_CONFIG, pyseqm_parameters={"UHF": False}),
                                        runner=recording)
    assert [molecule.check_convergence() for molecule in labeled] == [False, True]
    assert "pyseqm_parameters sets UHF false" in labeled[0].get_metadata()["qm_error"]
    assert seen == [(False, [1.0])]


@pytest.mark.parametrize("config, singlet, triplet", [
    ({}, [2], None),  # None: left to PySEQM's own default.
    ({"scf_converger": [0, 0.2]}, [0, 0.2], [0, 0.2]),
    ({"pyseqm_parameters": {"scf_converger": [2]}}, [2], [2]),
    ({"pyseqm_parameters": {"UHF": True}}, None, None),
], ids=["default", "configured", "configured-in-parameters", "all-unrestricted"])
def test_pyseqm_chooses_the_converger_of_an_unrestricted_solve_itself(config, singlet, triplet):
    """ALF's default, Pulay DIIS, is one PySEQM refuses for unrestricted solves. A configured one is passed on."""
    used = {}
    run, _ = fake_runner()

    def recording(coordinates, species, parameters, device, charges, mult):
        used.update(dict.fromkeys(mult.tolist(), parameters.get("scf_converger")))
        return run(coordinates, species, parameters, device, charges, mult)

    open_shell, closed_shell = molecules(WATER, METHANOL)
    open_shell.update_metadata({"mult": 3})
    pyseqm.label_pyseqm_batch([open_shell, closed_shell], {"method": "AM1", **config}, runner=recording)
    assert used == {1.0: singlet, 3.0: triplet}


@pytest.mark.parametrize("charge, mult, reason", [
    (0, 2, "Multiplicity 2 is impossible with 10 electrons"),
    (0, 0, "mult must be a positive integer; received 0"),
    (0, True, "mult must be a positive integer; received True"),
    (0.5, 2.5, "charge must be an integer; received 0.5"),  # The two fractions cancel in a parity check.
    ("1", 2, "charge must be an integer; received '1'"),
], ids=["impossible_mult", "zero_mult", "boolean_mult", "fractional_state", "string_charge"])
def test_pyseqm_refuses_only_the_structure_with_an_invalid_charge_or_multiplicity(charge, mult, reason):
    """Only the valid singlet reaches the solver, even when the first structure has malformed metadata."""
    recording, seen = _recording_runner()
    water, methanol = molecules(WATER, METHANOL)
    water.update_metadata({"charge": charge, "mult": mult})
    labeled = pyseqm.label_pyseqm_batch([water, methanol], QM_CONFIG, runner=recording)
    assert [molecule.check_convergence() for molecule in labeled] == [False, True]
    assert reason in labeled[0].get_metadata()["qm_error"]
    assert seen == [(None, [1.0])]


def test_a_periodic_molecule_keeps_its_ground_state_batch_mates():
    run, _ = fake_runner()
    periodic = WATER.copy()
    periodic.set_cell(np.eye(3) * 8.0)
    periodic.set_pbc(True)
    labeled = pyseqm.label_pyseqm_batch(molecules(METHANOL, periodic), QM_CONFIG, runner=run)
    assert [mol.check_convergence() for mol in labeled] == [True, False]
    assert "periodic" in labeled[1].get_metadata()["qm_error"]


def test_a_missing_convergence_flag_is_an_error_not_non_convergence():
    from types import SimpleNamespace

    with pytest.raises(RuntimeError, match="omitted required convergence flag notconverged"):
        pyseqm._flag(SimpleNamespace(), "notconverged", 2)


@pytest.fixture(scope="module")
def seqm():
    return pytest.importorskip("seqm.ElectronicStructure")


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.real_qm(backend="pyseqm")
def test_batch_matches_individual_runs(seqm):
    """Singlets run restricted and the two radicals unrestricted, each with ALF's default settings."""
    structures = [METHANOL, WATER, HYDROXYL, METHANOL, METHYL]

    def labeled(*indices):
        chosen = molecules(*(structures[index] for index in indices))
        for molecule, index in zip(chosen, indices):
            molecule.update_metadata({"mult": 2 if index in (2, 4) else 1})
        return pyseqm.label_pyseqm_batch(chosen, QM_CONFIG)

    batch = labeled(*range(5))
    singles = [labeled(index)[0] for index in range(5)]
    assert len(batch) == 5 and all(mol.check_convergence() for mol in batch + singles)
    for batched, single in zip(batch, singles, strict=True):
        assert batched.get_results()["energy"] == pytest.approx(single.get_results()["energy"], abs=1e-6)
        np.testing.assert_allclose(batched.get_results()["forces"], single.get_results()["forces"], atol=1e-5)
    assert [mol.get_results()["forces"].shape for mol in batch] == [(6, 3), (3, 3), (2, 3), (6, 3), (4, 3)]


def test_ground_state_task_works_with_native_batching():
    assert LabelingCoordinator(pyseqm.pyseqm_task, "pyseqm", {"batching": {"mode": "native", "batch_size": 2}}).batched


PROPS = {
    **{f"E{i}": [f"e{i}", "system", 1.0] for i in range(4)},
    **{f"F{i}": [f"f{i}", "atomic", 1.0] for i in range(4)},
    "dE01": ["gap01", "system", 1.0],
}


def fake(coordinates, species, parameters, device):
    assert parameters["excited_states"] == {"method": "cis", "n_states": 3, "tolerance": 1e-8}
    energy = -species.sum(axis=1)[:, None] + np.arange(4)[None, :]
    force = np.stack([encoded_forces(coordinates, species) + 1000.0 * state for state in range(4)], axis=1)
    return energy, force, np.ones(len(species), bool)


def fail_batch(coordinates, species, parameters, device):
    if len(species) > 1 or np.max(coordinates) > 10:
        raise RuntimeError("failed batch or water")
    return fake(coordinates, species, parameters, device)


def sleep_child(*args):
    time.sleep(20)


def crash_child(*args):
    os._exit(3)


def test_cis_labels_keep_atom_order():
    permuted = METHANOL[[2, 1, 0, 3, 4, 5]]
    labeled = pyseqm.label_pyseqm_excited_batch(
        molecules(METHANOL, permuted), {"energy_offset_eV": 2.0}, PROPS, runner=fake
    )
    for mol, atoms in zip(labeled, (METHANOL, permuted), strict=True):
        assert mol.check_convergence()
        assert mol.get_results()["E0"] == -sum(atoms.numbers) - 2
        assert mol.get_results()["dE01"] == 1
        for state in range(4):
            np.testing.assert_allclose(mol.get_results()[f"F{state}"], expected_forces(atoms) + 1000.0 * state)
        assert mol.get_metadata()["qm_backend_width"] == 2
        assert mol.get_metadata()["qm_solve_widths"] == [2]


def test_failed_cis_batch_retries_one_at_a_time():
    bad = METHANOL.copy()
    bad.positions[0, 0] = 20.0
    output = pyseqm.label_pyseqm_excited_batch(molecules(METHANOL, bad), {}, PROPS, runner=fail_batch)
    assert [m.check_convergence() for m in output] == [True, False]
    assert output[0].get_metadata()["qm_backend_width"] == 1
    assert output[0].get_metadata()["qm_solve_widths"] == [2, 1, 1]
    assert output[0].get_metadata()["qm_retry_count"] == 2
    assert output[0].get_metadata()["qm_failed_ids"] == ["mol-1"]
    assert output[1].get_results() == {}


@pytest.mark.parametrize("problem", ["nonfinite", "unconverged", "shape"])
def test_invalid_results_cannot_pass(problem):
    def runner(*args):
        energy, force, ok = fake(*args)
        if problem == "nonfinite":
            force[1, 2, 0, 0] = np.nan
        if problem == "unconverged":
            ok[1] = False
        if problem == "shape":
            energy = energy[:, :-1]
        return energy, force, ok

    out = pyseqm.label_pyseqm_excited_batch(molecules(METHANOL, METHANOL), {}, PROPS, runner=runner)
    assert not out[1].check_convergence()
    if problem != "shape":
        assert out[0].check_convergence()


def test_periodic_molecule_keeps_the_others():
    a = WATER.copy()
    a.pbc = True
    out = pyseqm.label_pyseqm_excited_batch(molecules(METHANOL, a), {}, PROPS, runner=fake)
    assert [m.check_convergence() for m in out] == [True, False]


@pytest.mark.parametrize(
    "config, reason",
    [
        ({"method": "PM3"}, "AM1/CIS"),
        ({"timeout_seconds": 0}, "finite and positive"),
        ({"charge": 1}, "neutral"),
        ({"cis_tol": float("nan")}, "finite and positive"),
    ],
    ids=["other_method", "zero_timeout", "charged", "nan_tolerance"],
)
def test_unsupported_settings_fail_with_a_reason(config, reason):
    out = pyseqm.label_pyseqm_excited_batch(molecules(WATER), config, PROPS, runner=fake)
    assert not out[0].check_convergence()
    assert reason in out[0].get_metadata()["qm_error"]


@pytest.mark.slow
@pytest.mark.parametrize("runner, match", [(sleep_child, "exceeded"), (crash_child, "without results")])
def test_stuck_or_crashed_cis_solver_is_cleaned_up(runner, match):
    before = {p.pid for p in mp.active_children()}
    with pytest.raises((TimeoutError, RuntimeError), match=match):
        pyseqm.run_pyseqm_cis_isolated(
            np.zeros((1, 3, 3)),
            np.ones((1, 3)),
            {},
            "cpu",
            timeout=0.15 if runner is sleep_child else 10,
            runner=runner,
        )
    assert {p.pid for p in mp.active_children()} == before


@pytest.mark.slow
def test_cis_solver_process_returns_its_results():
    params = {"excited_states": {"method": "cis", "n_states": 3, "tolerance": 1e-8}}
    xyz, numbers, _ = pyseqm.pack_molecules(molecules(WATER))
    energy, force, ok = pyseqm.run_pyseqm_cis_isolated(xyz, numbers, params, "cpu", 10, fake)
    assert energy.shape == (1, 4)
    assert force.shape == (1, 4, 3, 3)
    assert ok.tolist() == [True]


def test_cis_tasks_work_with_the_labeling_coordinator():
    single = LabelingCoordinator(
        pyseqm.pyseqm_excited_state_task, "single", {"batching": {"mode": "sequential", "batch_size": 2}}
    )
    batch = LabelingCoordinator(
        pyseqm.pyseqm_excited_state_batch_task, "batch", {"batching": {"mode": "native", "batch_size": 2}}
    )
    assert single.batched and batch.batched


def test_mixed_cis_molecules_return_in_submission_order():
    out = pyseqm.label_pyseqm_excited_batch(molecules(WATER, METHANOL, WATER, METHANOL), {}, PROPS, runner=fake)
    assert [m.get_moleculeid() for m in out] == ["mol-0", "mol-1", "mol-2", "mol-3"]
    assert all(m.check_convergence() and m.get_metadata()["qm_backend_width"] == 2 for m in out)
    assert out[0].get_metadata()["qm_solve_widths"] == [2, 2]
    assert out[0].get_metadata()["qm_retry_count"] == 0
    assert out[0].get_metadata()["qm_compatibility_groups"] == [["mol-0", "mol-2"], ["mol-1", "mol-3"]]


GROUND_PROPS = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}


def test_excited_task_with_only_the_ground_state_runs_a_ground_state_solve(monkeypatch):
    """With only E0/F0 requested, the state-aware task runs PySEQM's ground-state solve, not CIS."""
    calls = []

    def ground(coordinates, species, parameters, device="cpu", charges=0, mult=1):
        calls.append(parameters)
        return -species.sum(axis=1).astype(float), encoded_forces(coordinates, species), np.ones(len(species), bool)

    monkeypatch.setattr(pyseqm, "run_pyseqm", ground)
    monkeypatch.setattr(pyseqm, "run_pyseqm_cis_isolated", lambda *a, **k: pytest.fail("CIS must not run"))
    out = pyseqm.label_pyseqm_excited_batch(molecules(METHANOL, METHANOL), {"energy_offset_eV": 1.0}, GROUND_PROPS)
    assert all(m.check_convergence() for m in out)
    assert "excited_states" not in calls[0] and calls[0]["method"] == "AM1"
    for mol in out:
        assert set(mol.get_results()) == {"E0", "F0"}
        assert mol.get_results()["E0"] == -sum(METHANOL.numbers) - 1
        np.testing.assert_allclose(mol.get_results()["F0"], expected_forces(METHANOL))
        assert mol.get_metadata()["qm_backend"] == "pyseqm" and mol.get_metadata()["qm_cis_converged"] is None


def test_excited_task_still_needs_contiguous_states():
    props = dict(GROUND_PROPS, E2=["e2", "system", 1.0], F2=["f2", "atomic", 1.0])
    out = pyseqm.label_pyseqm_excited_batch(molecules(WATER), {}, props, runner=fake)
    assert not out[0].check_convergence() and "contiguous" in out[0].get_metadata()["qm_error"]


def test_ground_state_solve_that_does_not_converge_is_not_stored(monkeypatch):
    def ground(coordinates, species, parameters, device="cpu", charges=0, mult=1):
        return -species.sum(axis=1).astype(float), np.ones(coordinates.shape), np.array([True, False])

    monkeypatch.setattr(pyseqm, "run_pyseqm", ground)
    out = pyseqm.label_pyseqm_excited_batch(molecules(METHANOL, METHANOL), {}, GROUND_PROPS)
    assert [m.check_convergence() for m in out] == [True, False]
    assert out[1].get_results() == {}
