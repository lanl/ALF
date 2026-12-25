"""MLIAPEnsemble: the ensemble of ML-IAP Unified models that the LAMMPS engine gives LAMMPS.

Stand-in members write known numbers through the two write paths the model packages use (assigning ``eatoms`` on the
CPU, or copying into a tensor view of it under KOKKOS) into a stand-in for LAMMPS's ``MLIAPData``, so these tests need
neither LAMMPS nor a model package. One test gives the ensemble untrained HIPPYNN members, whichever HIPPYNN is
installed, on ranks without local atoms.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alframework.ml_interfaces.mliap import MLIAPEnsemble  # noqa: E402
from tests.helpers.mliap import KokkosRankWithoutLocalAtoms, RankWithoutLocalAtoms, hippynn_member  # noqa: E402


class CPUData:
    """What LAMMPS's CPU ML-IAP coupling gives a model: write-only eatoms and update_pair_forces."""

    def __init__(self):
        self.ntotal = self.nlocal = self.nlistatoms = 2
        self.npairs = 2
        self.pair_i, self.pair_j = np.array([0, 1], dtype=np.int32), np.array([1, 0], dtype=np.int32)
        self.f = np.zeros((2, 3))
        self.written = {}

    def __setattr__(self, name, value):
        if name in ("eatoms", "energy"):
            self.__dict__.setdefault("written", {})[name] = value
        else:
            object.__setattr__(self, name, value)

    def update_pair_forces(self, fij):
        self.written["pair_forces"] = np.array(fij)


class KokkosData:
    """What the KOKKOS coupling gives: a tensor view of eatoms, update_pair_forces_cpu, and ghost exchanges."""

    def __init__(self):
        self.ntotal = self.nlocal = self.nlistatoms = 2
        self.npairs = 2
        self.f = torch.zeros((2, 3), dtype=torch.float64)
        self.eatoms = torch.zeros(2, dtype=torch.float64)
        self.energy = None
        self.exchanged = 0
        self.written = {}

    def update_pair_forces_cpu(self, fij):
        self.written["pair_forces"] = fij.clone()

    def forward_exchange(self, *args):
        self.exchanged += 1


KokkosData.__module__ = "mliap_unified_couple_kokkos"


class Member:
    """Writes the given atom energies and pair forces, choosing its write path as the model packages do."""

    element_types = ["H", "O"]
    rcutfac = 2.0
    nparams = 3

    def __init__(self, atom_energies, pair_forces, charges=None):
        self.atom_energies = np.array(atom_energies, dtype=float)
        self.pair_forces = np.array(pair_forces, dtype=float)
        self.atom_property_values = {} if charges is None else {"charges": torch.tensor(charges)[:, None]}
        self.saw_kokkos = None
        self.fails = False

    def reported_pair_forces(self, data):
        return self.pair_forces

    def compute_forces(self, data):
        if self.fails:
            raise RuntimeError("member evaluation failed")
        if data.nlistatoms == 0:  # This member writes nothing without local atoms.
            return
        self.saw_kokkos = "kokkos" in data.__class__.__module__.lower()
        if hasattr(data, "forward_exchange"):
            data.forward_exchange()
        if self.saw_kokkos:
            torch.as_tensor(data.eatoms).copy_(torch.tensor(self.atom_energies))
            data.energy = float(self.atom_energies.sum())
            data.update_pair_forces_cpu(torch.tensor(self.reported_pair_forces(data)))
        else:
            data.eatoms = self.atom_energies
            data.energy = float(self.atom_energies.sum())
            data.update_pair_forces(self.reported_pair_forces(data))


def members(kind=Member):
    return [kind([1.0, 2.0], [[1.0, 0, 0], [0, 1.0, 0]], charges=[0.5, -0.5]),
            kind([3.0, 6.0], [[3.0, 0, 0], [0, 3.0, 0]], charges=[0.7, -0.7])]


@pytest.mark.parametrize("data", [CPUData, KokkosData], ids=["cpu", "kokkos"])
def test_mliap_ensemble_gives_lammps_the_member_mean(data):
    data = data()
    ensemble, received = MLIAPEnsemble(members()), []
    ensemble.atom_property_callback = lambda values, written_to: received.append(written_to)
    ensemble.compute_forces(data)
    eatoms = data.eatoms if isinstance(data, KokkosData) else data.written["eatoms"]
    np.testing.assert_allclose(np.asarray(eatoms), [2.0, 4.0])
    energy = data.energy if isinstance(data, KokkosData) else data.written["energy"]
    assert energy == pytest.approx(6.0)
    np.testing.assert_allclose(np.asarray(data.written["pair_forces"]), [[2.0, 0, 0], [0, 2.0, 0]])
    values = {name: value.numpy().reshape(-1) for name, value in ensemble.atom_property_values.items()}
    np.testing.assert_allclose(values["atom_energy_std"], [1.0, 2.0])
    np.testing.assert_allclose(values["charges"], [0.6, -0.6])
    np.testing.assert_allclose(values["charges_std"], [0.1, 0.1])
    assert received == [data]
    assert all(member.saw_kokkos == isinstance(data, KokkosData) for member in ensemble.members)
    if isinstance(data, KokkosData):
        assert data.exchanged == 2, "each member's ghost exchange reaches LAMMPS"


class GhostNeighborData(CPUData):
    """CPU data with ghost neighbors: atom 2 is a ghost, and the second pair is centered on it.

    ``update_pair_forces`` applies pairs as LAMMPS releases do: all of them (stable 29Aug2024 to 22Jul2025 update 4),
    or only those centered on local atoms (22Jul2025 update 5 and 30Sep2026 onward).
    """

    def __init__(self, applies_ghost_pairs):
        super().__init__()
        self.ntotal = 3
        self.f = np.zeros((3, 3))
        self.pair_i = np.array([0, 2], dtype=np.int32)
        self.pair_j = np.array([1, 0], dtype=np.int32)
        self.applies_ghost_pairs = applies_ghost_pairs

    def update_pair_forces(self, fij):
        super().update_pair_forces(fij)
        for (i, j), force in zip(zip(self.pair_i, self.pair_j), np.asarray(fij), strict=True):
            if i < self.nlocal or self.applies_ghost_pairs:
                self.f[i] += force
                self.f[j] -= force


class GhostCorrectingMember(Member):
    """Adds the forces of ghost-centered pairs to ``data.f`` itself, through a tensor view, and also reports them."""

    def compute_forces(self, data):
        forces = torch.as_tensor(data.f)
        ghosts = data.pair_i >= data.nlocal
        fij = torch.as_tensor(self.pair_forces[ghosts])
        forces.index_add_(0, torch.as_tensor(data.pair_i[ghosts]), fij)
        forces.index_add_(0, torch.as_tensor(data.pair_j[ghosts]), -fij)
        super().compute_forces(data)


class GhostApplyingMember(GhostCorrectingMember):
    """Adds those forces to ``data.f`` itself and reports zero for their pairs."""

    def reported_pair_forces(self, data):
        return np.where((data.pair_i >= data.nlocal)[:, None], 0.0, self.pair_forces)


@pytest.mark.parametrize("applies_ghost_pairs", [False, True], ids=["lammps-skips", "lammps-applies"])
@pytest.mark.parametrize("weight, expected", [(None, 2.0), (-0.5, 1.5)], ids=["mean", "udd"])
@pytest.mark.parametrize("kinds", [
    (Member, Member), (GhostCorrectingMember, GhostCorrectingMember), (GhostApplyingMember, GhostApplyingMember),
    (Member, GhostApplyingMember),
], ids=["reported", "applied-and-reported", "applied", "mixed"])
def test_mliap_ensemble_applies_pairs_centered_on_ghost_atoms_once(applies_ghost_pairs, weight, expected, kinds):
    data = GhostNeighborData(applies_ghost_pairs)
    # Member energies are 3 and 9. A bias of -0.5 times their spread gives weights 0.75 and 0.25.
    ensemble = MLIAPEnsemble([members(kind)[k] for k, kind in enumerate(kinds)], udd_bias_weight=weight)
    for step in (1, 2):
        ensemble.compute_forces(data)
        # Pair (0, 1) gives +x on 0 and -x on 1; pair (2, 0) gives +y on ghost 2 and -y on 0, each once.
        np.testing.assert_allclose(
            data.f, step * np.array([[expected, -expected, 0], [-expected, 0, 0], [0, expected, 0]]))


@pytest.mark.parametrize("data", [CPUData, KokkosData], ids=["cpu", "kokkos"])
def test_mliap_failed_member_leaves_existing_lammps_forces_untouched(data):
    class FailingMember(Member):
        def compute_forces(self, data):
            data.f += 1.0
            raise RuntimeError("member evaluation failed")

    data = data()
    data.f[0, 1] = 7.0
    before = np.asarray(data.f).copy()
    with pytest.raises(RuntimeError, match="member evaluation failed"):
        MLIAPEnsemble(members(FailingMember)).compute_forces(data)
    np.testing.assert_array_equal(data.f, before)


@pytest.mark.parametrize("change, message", [("element_types", "element_types"), ("rcutfac", "cutoffs")])
def test_mliap_ensemble_refuses_members_that_disagree(change, message):
    first, second = members()
    setattr(second, change, ["O", "H"] if change == "element_types" else 2.5)
    with pytest.raises(ValueError, match=message):
        MLIAPEnsemble([first, second])


@pytest.mark.parametrize("weight, eps, count", [(np.nan, 0.0, 2), (0.5, -1.0, 2), (-0.5, 0.0, 1)])
def test_mliap_ensemble_refuses_invalid_udd_settings(weight, eps, count):
    with pytest.raises(ValueError, match="udd_bias|UDD"):
        MLIAPEnsemble(members()[:count], udd_bias_weight=weight, udd_bias_eps=eps)


class OtherRank:
    """MPI.COMM_WORLD whose allreduce adds another rank's member energies."""

    def __init__(self, energies):
        self.energies = np.asarray(energies, dtype=float)

    def allreduce(self, value):
        return value + self.energies


class RecordingRank(OtherRank):
    """OtherRank that also keeps what this rank sent."""

    def __init__(self, energies):
        super().__init__(energies)
        self.sent = []

    def allreduce(self, value):
        self.sent.append(np.array(value))
        return super().allreduce(value)


@pytest.mark.parametrize("data", [CPUData, KokkosData], ids=["cpu", "kokkos"])
@pytest.mark.parametrize("comm", [None, OtherRank([4.0, -2.0])], ids=["one-rank", "two-ranks"])
def test_mliap_ensemble_applies_the_udd_bias_of_the_other_engines(data, comm):
    from alframework.samplers.engines.biases import udd_coefficients

    data = data()
    ensemble = MLIAPEnsemble(members(), udd_bias_weight=0.5, udd_bias_eps=1e-12, comm=comm)
    ensemble.compute_forces(data)
    local = np.array([3.0, 9.0])  # Each member's energy on this rank.
    totals = local + (comm.energies if comm is not None else 0.0)
    coefficients, energy_bias = udd_coefficients(totals, 0.5, 1e-12)
    member_atoms = np.array([[1.0, 2.0], [3.0, 6.0]])
    member_pairs = np.array([[[1.0, 0, 0], [0, 1.0, 0]], [[3.0, 0, 0], [0, 3.0, 0]]])
    expected_atoms = member_atoms.mean(0) + coefficients @ (member_atoms - member_atoms.mean(0))
    expected_pairs = member_pairs.mean(0) + np.tensordot(coefficients, member_pairs - member_pairs.mean(0), axes=1)
    eatoms = data.eatoms if isinstance(data, KokkosData) else data.written["eatoms"]
    energy = data.energy if isinstance(data, KokkosData) else data.written["energy"]
    np.testing.assert_allclose(np.asarray(eatoms), expected_atoms)
    assert energy == pytest.approx(expected_atoms.sum())
    np.testing.assert_allclose(np.asarray(data.written["pair_forces"]), expected_pairs)
    if comm is None:
        # On one rank the energy gains the bias weight * sigma, as in the ASE and packed engines.
        assert energy == pytest.approx(local.mean() + energy_bias)
    # The reported spread is the members' own.
    np.testing.assert_allclose(ensemble.atom_property_values["atom_energy_std"].numpy(), [1.0, 2.0])


@pytest.mark.science
@pytest.mark.parametrize("data", [CPUData, KokkosData], ids=["cpu", "kokkos"])
@pytest.mark.parametrize("eps", [1.0, 2.0], ids=["at-threshold", "below-threshold"])
def test_mliap_preserves_the_udd_energy_across_ranks_when_the_force_bias_is_zero(data, eps):
    from alframework.samplers.engines._lammps_worker import check_consistency

    # The second rank reverses the energy ordering. Totals 11 and 9 eV give sigma=1 eV and
    # weight=-0.5 gives the first member 1/4 of the energy and the second 3/4 on both ranks.
    bias = dict(udd_bias_weight=-0.5, udd_bias_eps=eps)
    other = [Member([6.0, 2.0], np.zeros((2, 3))), Member([0.0, 0.0], np.zeros((2, 3)))]
    total, forces = 0.0, []
    for local, remote, expected in [(members(), [8.0, 0.0], [2.5, 5.0]), (other, [3.0, 9.0], [1.5, 0.5])]:
        rank = data()
        ensemble = MLIAPEnsemble(local, comm=OtherRank(remote), **bias)
        ensemble.compute_forces(rank)
        atoms = rank.eatoms if isinstance(rank, KokkosData) else rank.written["eatoms"]
        energy = rank.energy if isinstance(rank, KokkosData) else rank.written["energy"]
        np.testing.assert_allclose(np.asarray(atoms), expected)
        assert energy == pytest.approx(sum(expected))
        total += energy
        pairs = np.asarray(rank.written["pair_forces"])
        forces.extend(pairs - pairs[::-1])  # Pairs (0, 1) and (1, 0) on each rank.
    assert total == pytest.approx(9.5)
    member_forces = np.zeros((2, 4, 3))
    member_forces[:, :2] = [[[1.0, -1.0, 0], [-1.0, 1.0, 0]], [[3.0, -3.0, 0], [-3.0, 3.0, 0]]]
    np.testing.assert_allclose(forces, member_forces.mean(0))
    check_consistency(total, np.asarray(forces), {"energies": [11.0, 9.0], "forces": [member_forces]}, bias=bias)


@pytest.mark.parametrize("source", ["lammps_energy", "lammps_forces", "member_energy", "member_forces"])
def test_lammps_start_check_rejects_nonfinite_energies_and_forces(source):
    from alframework.samplers.engines._lammps_worker import check_consistency

    prediction = {"energies": [1.0, 3.0], "forces": [np.zeros((2, 1, 3))]}
    energy, forces = 2.0, np.zeros((1, 3))
    if source == "lammps_energy":
        energy = np.nan
    elif source == "lammps_forces":
        forces[0, 0] = np.nan
    elif source == "member_energy":
        prediction["energies"][1] = np.inf
    else:
        prediction["forces"][0][1, 0, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        check_consistency(energy, forces, prediction)


@pytest.mark.parametrize("second", ["no-local-atoms", "member-fails"])
def test_mliap_ensemble_keeps_no_atom_outputs_from_an_earlier_evaluation(second):
    """A rank without local atoms still joins the UDD sum, and neither it nor a failed member keeps the previous
    step's atom outputs."""
    comm = RecordingRank([1.0, 2.0])
    ensemble = MLIAPEnsemble(members(), udd_bias_weight=0.5, comm=comm)
    ensemble.compute_forces(CPUData())
    assert set(ensemble.atom_property_values) == {"atom_energy_std", "charges", "charges_std"}
    data = CPUData()
    if second == "no-local-atoms":
        data.nlocal = data.nlistatoms = 0
        ensemble.compute_forces(data)
        assert data.written == {"energy": 0.0}  # LAMMPS would otherwise keep this rank's last energy.
        np.testing.assert_array_equal(comm.sent[-1], [0.0, 0.0])
    else:
        ensemble.members[1].fails = True
        with pytest.raises(RuntimeError, match="member evaluation failed"):
            ensemble.compute_forces(data)
    assert ensemble.atom_property_values == {}


@pytest.mark.real_model
@pytest.mark.parametrize("ghosts", [False, True], ids=["no-atoms", "ghosts-only"])
@pytest.mark.parametrize("data", [RankWithoutLocalAtoms, KokkosRankWithoutLocalAtoms], ids=["plain", "kokkos"])
def test_mliap_ensemble_of_hippynn_members_on_a_rank_without_local_atoms(data, ghosts):
    """Whether HIPPYNN writes nothing there or a zero energy and, under KOKKOS, exchanges features and writes
    zero pair forces, the ensemble passes every exchange on, joins the UDD sum, and writes zero energy."""
    members = [hippynn_member(0), hippynn_member(1)]
    alone = data(ghosts)
    for member in members:  # The exchanges each member makes by itself, which the other ranks wait for.
        member.compute_forces(alone)
    assert bool(alone.exchanges) == (data is KokkosRankWithoutLocalAtoms)  # A missing one hangs a multi-rank run.
    comm = RecordingRank([1.0, 2.0])
    ensemble, received = MLIAPEnsemble(members, udd_bias_weight=0.5, comm=comm), []
    ensemble.atom_property_callback = lambda values, written_to: received.append(values)
    rank = data(ghosts)
    ensemble.compute_forces(rank)
    assert rank.exchanges == alone.exchanges
    np.testing.assert_array_equal(comm.sent[-1], [0.0, 0.0])
    assert rank.energy == 0.0
    assert all(fij.shape == (rank.npairs, 3) and not fij.any() for fij in rank.pair_forces)
    assert ensemble.atom_property_values == {} and received == []
