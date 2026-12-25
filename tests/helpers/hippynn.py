"""Small CPU-trained checkpoints for dependency and serialization regressions."""

from pathlib import Path


def train_cpu_ensemble(directory, members=2, *, periodic=False, interaction_layers=1):
    import h5py
    import numpy as np
    import torch
    from hippynn.experiment import SetupParams, setup_and_train
    from hippynn.experiment.assembly import assemble_for_training
    from hippynn.experiment.controllers import Controller
    from hippynn.graphs import inputs, loss, networks, physics, targets
    from hippynn.tools import active_directory

    from alframework.ml_interfaces.hippynn.interface import ALFPyAniDirectoryDB

    directory = Path(directory).resolve()
    data = directory / "training-data"
    data.mkdir(parents=True)
    rng = np.random.default_rng(29)
    coordinates = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    coordinates = coordinates[None] + rng.normal(0.0, 0.02, (12, 3, 3))
    with h5py.File(data / "data.h5", "w") as handle:
        group = handle.create_group("water")
        group["species"] = np.array(["O", "H", "H"], dtype="S")
        group["coordinates"] = coordinates
        group["energy"] = (coordinates**2).sum(axis=(1, 2))
        group["forces"] = -2 * coordinates
        if periodic:
            group["cell"] = np.tile(np.eye(3) * 8.0, (len(coordinates), 1, 1))

    reports = []
    for member in range(members):
        torch.manual_seed(member + 13)
        species = inputs.SpeciesNode(db_name="species")
        positions = inputs.PositionsNode(db_name="coordinates")
        parents = (species, positions)
        if periodic:
            parents += (inputs.CellNode(db_name="cell"),)
        network = (networks.HipnnVec if periodic else networks.Hipnn)(
            "hipnn",
            parents,
            periodic=periodic,
            module_kwargs=dict(
                possible_species=[0, 1, 8],
                n_features=4,
                n_sensitivities=4,
                dist_soft_min=0.5,
                dist_soft_max=3.0,
                dist_hard_max=3.5,
                n_interaction_layers=interaction_layers,
                n_atom_layers=1,
                sensitivity_type="inverse",
                resnet=True,
            ),
        )
        energy = targets.HEnergyNode("henergy", network).system_energy
        energy.db_name = "energy"
        forces = physics.GradientNode("forces", (energy, positions), sign=-1)
        forces.db_name = "forces"
        objective = loss.MSELoss.of_node(energy) + loss.MSELoss.of_node(forces)
        modules, info = assemble_for_training(objective, {"Loss": objective})
        initial = [p.detach().clone() for p in modules.model.parameters()]
        database = ALFPyAniDirectoryDB(str(data), seed=member, quiet=True, **info)
        database.make_random_split("valid", 0.2)
        database.make_random_split("test", 0.2)
        database.split_the_rest("train")
        controller = Controller(
            optimizer=torch.optim.Adam(modules.model.parameters(), lr=0.001),
            scheduler=None,
            batch_size=4,
            eval_batch_size=4,
            max_epochs=2,
            stopping_key="Loss",
            fraction_train_eval=1.0,
        )
        output = directory / f"model-{member:02d}"
        output.mkdir()
        with active_directory(str(output)):
            setup_and_train(modules, database, SetupParams(controller=controller, device="cpu"))
        assert any(not torch.equal(before, after)
                   for before, after in zip(initial, modules.model.parameters(), strict=True))
        reports.append(dict(member=output.name, epochs=controller.current_epoch))
    return reports


# A HIP-NN small enough to train in seconds on a CPU.
TINY_NETWORK = dict(possible_species=[0, 1, 8], n_features=4, n_sensitivities=4, n_interaction_layers=1,
                    n_atom_layers=1, dist_soft_min=0.4, dist_soft_max=2.0, dist_hard_max=3.0)


def write_water_shard(directory, frames=16, excited=False, charges=False, cell=None, energy_shift=0.0, stress=False,
                      hydroxyl=False):
    """Write ``directory/data.h5``: perturbed waters with quadratic energies plus ``energy_shift`` (eV), or two states
    when ``excited``, and per-atom ``charges`` when ``charges``, with their ``dipole`` (e·Å) and their ``quadrupole``
    (e·Å²), a 3x3 tensor that keeps its trace, as QM codes print it; with ``cell``, an edge length in angstroms, in
    that periodic cube, and with ``stress``, a Voigt ``stress`` near 1e-3 eV/Å³ in each frame. With ``hydroxyl``, a
    second group holds as many hydroxyls, with energies and forces alone."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(3)
    coordinates = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])[None]
    coordinates = coordinates + rng.normal(0.0, 0.02, (frames, 3, 3))
    energies = (coordinates**2).sum(axis=(1, 2)) + energy_shift
    directory.mkdir()
    with h5py.File(directory / "data.h5", "w") as handle:
        group = handle.create_group("water")
        group["species"] = np.array(["O", "H", "H"], dtype="S")
        group["coordinates"] = coordinates
        if excited:
            group["_id"] = np.array([f"frame-{i}" for i in range(frames)], dtype="S")
            group["topology_atom_ids"] = np.tile(np.arange(3), (frames, 1))
            for state in range(2):
                group[f"E{state}"] = energies + 0.1 * state
                group[f"F{state}"] = -2 * coordinates
        else:
            group["energy"] = energies
            group["forces"] = -2 * coordinates
        if charges:
            values = np.tile([-0.8, 0.4, 0.4], (frames, 1)) + rng.normal(0.0, 0.01, (frames, 3))
            group["charges"] = values
            group["dipole"] = np.einsum("fa,fai->fi", values, coordinates)
            group["quadrupole"] = np.einsum("fa,fai,faj->fij", values, coordinates, coordinates)
        if cell is not None:
            group["cell"] = np.tile(np.eye(3) * cell, (frames, 1, 1))
        if stress:
            group["stress"] = 1e-3 * (np.arange(1.0, 7.0) + rng.normal(0.0, 0.1, (frames, 6)))
        if hydroxyl:
            group = handle.create_group("hydroxyl")
            group["species"] = np.array(["O", "H"], dtype="S")
            group["coordinates"] = coordinates[:, :2]
            group["energy"] = (coordinates[:, :2]**2).sum(axis=(1, 2)) + energy_shift
            group["forces"] = -2 * coordinates[:, :2]


def train_tiny_member(directory, hipnn_order="scalar", epochs=3, fraction_train_eval=1.0, energy_key="energy",
                      electrostatics=False, cell=None, energy_shift=0.0, stress=False, hydroxyl=False, **options):
    """Train one tiny water member through ALF's ground-state trainer, on CPU, and return its directory.

    ``energy_shift`` (eV) is added to every training energy; ``options`` go to ``train_HIPNN_model``.
    With ``electrostatics``, the member also predicts charges (``charges``) and adds their screened Coulomb energy.
    With ``cell``, an edge length in Angstrom, the waters are in that periodic cube and the member is periodic.
    With ``stress`` as well, the member also trains on the shard's ``stress``. With ``hydroxyl``, it also trains on
    hydroxyls, so the frames have two sizes.
    """
    from alframework.ml_interfaces.hippynn import interface as ml

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_water_shard(directory / "data", charges=electrostatics, cell=cell, energy_shift=energy_shift, stress=stress,
                      hydroxyl=hydroxyl)
    if energy_key != "energy":
        import h5py
        with h5py.File(directory / "data" / "data.h5", "a") as handle:
            handle["water"].move("energy", energy_key)
    member = directory / "model-00"
    member.mkdir(parents=True)
    ml.train_HIPNN_model(str(member), str(directory / "data"), energy_key=energy_key, coordinates_key="coordinates",
                         species_key="species", force_key="forces", network_params=dict(TINY_NETWORK),
                         hipnn_order=hipnn_order, valid_size=0.25, test_size=0.25, plot_every=1000,
                         cell_key=None if cell is None else "cell", stress_key="stress" if stress else None,
                         # HIPPYNN scores 10% of the training split each epoch, which is nothing at this size.
                         controller_options=dict(batch_size=4, eval_batch_size=4, max_epochs=epochs,
                                                 termination_patience=10, fraction_train_eval=fraction_train_eval),
                         scheduler_options=dict(max_batch_size=8, patience=5, factor=0.5), device_string="cpu",
                         **(dict(electrostatics_flag=True, charges_key="charges",
                                 aca_params=dict(r_coulomb_cut=4.0, coulomb_const=14.399645, screening_type=None))
                            if electrostatics else {}), **options)
    return member
