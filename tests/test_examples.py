"""Every tracked example in examples/ loads with the current validators and names tasks that exist.

Submits no jobs and needs no QM programs. NeuroChem examples are imported against a fake backend.
"""

import ast
import importlib
import json
import re
import runpy
import sys
from pathlib import Path

import pytest

from alframework.qm_interfaces.pyscf.gpu4pyscf import validate_gpu4pyscf_config
from alframework.samplers.acquisition import acquisition_settings
from alframework.tools import config_keys
from alframework.tools.batching import batching_settings
from alframework.tools.config import load_workflow_configs
from alframework.tools.labeling_coordinator import labeling_batch_settings
from alframework.tools.sampler_coordinator import driver_settings
from alframework.tools.sizing import apply_sizing, derive_sizing, sizing_block
from tests.helpers.fakes import import_neurochem_with_fake_backend

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = (
    "AcAc_excited_pyseqm",
    "CPP_excited_gpu4pyscf",
    "IL",
    "UO2",
    "large_scale",
    "fine_tuning",
    "mace_fine_tuning",
    "uma_fine_tuning",
    "surface_training",
    "periodic_water",
    "periodic_polymer_lammps",
    "polymer_clusters",
    "carbonate_electrolyte",
    "molten_salt",
    "reactive_sampling",
    "seeded_active_learning",
    "simple_water",
    "simple_water_multi_builder",
)
MASTERS = sorted(p for name in FAMILIES for p in (ROOT / "examples" / name).glob("master*.json"))
TASKS = ("builder_task", "sampler_task", "QM_task", "ML_task")


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("path", MASTERS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_example_configs_are_valid(path):
    master = read(path)
    configs = {role: read(path.parent / master[role + "_config_path"]) for role in ("builder", "sampler", "QM", "ML")}
    for config in configs.values():
        assert isinstance(config, dict)
    sampler = configs["sampler"]
    if "sizing" in master:  # The coordinator fills in the batch sizes and queue limits the block derives.
        apply_sizing(derive_sizing(sizing_block(master), sampler_slots=1, builder_batches=True), dict(master),
                     sampler, configs["QM"])
    acquisition_settings(sampler)
    driver_settings(sampler)
    batching_settings(sampler)
    labeling_batch_settings(configs["QM"])
    for field in TASKS:
        module, name = master[field].rsplit(".", 1)
        source = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        if not source.is_file():
            source = ROOT.joinpath(*module.split("."), "__init__.py")  # A package.
        if not source.is_file():
            source = path.parent.joinpath(*module.split(".")).with_suffix(".py")
        assert source.is_file(), master[field]
        tree = ast.parse(source.read_text())
        # A package may give a name defined in one of its modules, such as alframework.ml_interfaces.hippynn's tasks.
        assert any(
            (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name)
            or (isinstance(node, ast.ImportFrom) and any((alias.asname or alias.name) == name for alias in node.names))
            for node in tree.body
        ), master[field]
    assert all(len(spec) == 3 for spec in master["properties_list"].values())


@pytest.mark.parametrize("path", MASTERS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_example_tasks_can_be_imported(path, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    # Several examples have their own custom_modules.py.
    monkeypatch.delitem(sys.modules, "custom_modules", raising=False)
    for field in TASKS:
        module, name = read(path)[field].rsplit(".", 1)
        if module == "alframework.ml_interfaces.neurochem_interface":
            loaded = import_neurochem_with_fake_backend(monkeypatch)
        else:
            loaded = importlib.import_module(module)
        assert callable(getattr(loaded, name))


@pytest.mark.parametrize("path", MASTERS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_example_configs_have_no_key_that_nothing_reads(path, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "custom_modules", raising=False)
    tasks = []
    for field in TASKS:
        module, name = read(path)[field].rsplit(".", 1)
        if module == "alframework.ml_interfaces.neurochem_interface":
            loaded = import_neurochem_with_fake_backend(monkeypatch)
        else:
            loaded = importlib.import_module(module)
        tasks.append(getattr(loaded, name))
    configs = load_workflow_configs(str(path), base=str(path.parent))
    written = dict(zip(config_keys.ROLES, (configs.master, configs.builder, configs.sampler, configs.QM, configs.ML),
                       strict=True))
    assert config_keys.describe(config_keys.unread_keys(written, config_keys.read_names(tasks)), configs.master) == []


def test_every_example_directory_has_a_docs_page_in_a_toctree():
    """Each examples/ directory has docs/source/examples/<its name in lower case>.rst, listed in index.rst."""
    listed = set(re.findall(r"^\s+examples/(\S+)\s*$", (ROOT / "docs" / "source" / "index.rst").read_text(), re.M))
    names = sorted(path.name for path in (ROOT / "examples").iterdir()
                   if path.is_dir() and not path.name.startswith((".", "_")))
    assert names
    missing = [name for name in names if not (ROOT / "docs" / "source" / "examples" / f"{name.lower()}.rst").is_file()]
    assert not missing, f"These examples have no page in docs/source/examples: {missing}."
    unlisted = [name for name in names if name.lower() not in listed]
    assert not unlisted, f"These example pages are in no toctree in docs/source/index.rst: {unlisted}."


@pytest.mark.parametrize("name", ["mlmd_config.json", "mlmd_config_alchemi.json", "mlmd_config_cpu.json"])
def test_packed_water_configs_are_valid(name):
    config = read(ROOT / "examples/simple_water_multi_builder" / name)
    assert driver_settings(config)["strategy"] == "batched"
    batching_settings(config)
    acquisition_settings(config)


def test_simple_water_samples_one_structure_per_task():
    folder = ROOT / "examples" / "simple_water"
    for master in sorted(folder.glob("master_config*.json")):
        config = read(master)
        assert config["sampler_task"] == "alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task", master.name
        assert "maximum_builder_structures" not in config, master.name


@pytest.mark.parametrize("name", ["master_config.json", "master_config_cpu.json"])
def test_multi_builder_water_uses_packed_torchsim_dynamics(name):
    folder = ROOT / "examples" / "simple_water_multi_builder"
    master = read(folder / name)
    sampler = read(folder / master["sampler_config_path"])
    driver = driver_settings(sampler)
    assert master["sampler_task"] == "alframework.samplers.batched_mlmd.mlmd_trajectories_task"
    assert driver["strategy"] == "batched" and driver["engine"] == "torchsim"
    assert driver["batching"]["batch_size"] == master["maximum_builder_structures"] == 5
    assert driver["batching"]["partial_policy"] == "timeout"
    assert sampler["batched_calculator"] == "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"
    assert labeling_batch_settings(read(folder / master["QM_config_path"])) is None


def test_multi_builder_alchemi_config_differs_only_in_engine():
    folder = ROOT / "examples" / "simple_water_multi_builder"
    torchsim, alchemi = read(folder / "mlmd_config.json"), read(folder / "mlmd_config_alchemi.json")
    assert alchemi.pop("driver") == {"strategy": "batched", "engine": "alchemi"}
    torchsim.pop("driver")
    assert alchemi == torchsim


def test_chalcogenide_example_selects_interface_frames_from_continued_trajectories():
    folder = ROOT / "examples" / "surface_training"
    master = read(folder / "master_chalcogenide_uma.json")
    sampler = read(folder / master["sampler_config_path"])
    settings = acquisition_settings(sampler)

    assert settings["force_atoms"] == {"tags": (1, 2)}
    assert settings["selected_force_signals"] == ("ensemble_force_selected_max",)
    # The all-atom force term keeps the rest of the slab monitored.
    assert settings["eligibility"] == ["selected_force", "force_max"]
    assert settings["trajectory_policy"] == "continue"
    assert settings["selection"]["mode"] == "cohort_top_k"
    assert settings["selection"]["cohort_size"] == 4
    assert settings["selection"]["k"] == 2
    assert settings["selection"]["max_candidates_per_trajectory"] == 1
    assert sampler["anomaly_check"]["enabled"]


@pytest.mark.parametrize("name", ["surface_training/builder_chalcogenide.json",
                                  "surface_adsorption/builder_config.json",
                                  "surface_adsorption/builder_materials.json",
                                  "surface_adsorption/builder_mp_materials.json",
                                  "surface_adsorption/builder_sweep.json"])
def test_surface_examples_freeze_the_bottom_five_angstroms(name):
    config = read(ROOT / "examples" / name)
    assert config["fixed_bottom_depth_A"] == 5.0 and "fixed_bottom_layers" not in config


@pytest.mark.parametrize("name", ["qm_config_teacher_mace.json", "qm_config_teacher_uma.json"])
def test_teacher_water_configs_are_valid(name, tmp_path):
    from alframework.qm_interfaces.teacher_interface import validate_teacher_config

    qm_config = read(ROOT / "examples/simple_water" / name)
    # The example names a checkpoint you download; stand in a file so the rest can be checked.
    checkpoint = tmp_path / qm_config["teacher"]["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    master = read(ROOT / "examples/simple_water/master_config_teacher.json")
    validate_teacher_config(qm_config, dict(master, master_directory=str(tmp_path)))
    labeling_batch_settings(qm_config)


def test_polymer_cluster_teacher_config_is_valid(tmp_path):
    from alframework.qm_interfaces.teacher_interface import validate_teacher_config

    folder = ROOT / "examples" / "polymer_clusters"
    master = read(folder / "master_config_teacher.json")
    qm_config = read(folder / master["QM_config_path"])
    checkpoint = tmp_path / qm_config["teacher"]["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    validate_teacher_config(qm_config, dict(master, master_directory=str(tmp_path)))
    labeling_batch_settings(qm_config)
    # UMA's molecular task labels nonperiodic structures only, and the well must clear the largest cluster.
    assert qm_config["teacher"]["task"] == "omol" and "cluster" in read(folder / master["builder_config_path"])
    sampler = read(folder / master["sampler_config_path"])
    assert sampler["MLMD_calculator_options"]["well_params"]["r_start"] >= 20.0


@pytest.mark.parametrize("master", ["simple_water/master_config.json", "simple_water/master_config_teacher.json",
                                    "mace_fine_tuning/master_config.json", "uma_fine_tuning/master_config.json"])
def test_cluster_examples_build_non_periodic_structures(master):
    # ORCA ignores the cell, so a teacher or a fine-tuned model must see the same cluster, not a periodic box.
    path = ROOT / "examples" / master
    builder = read(path.parent / read(path)["builder_config_path"])
    assert builder["periodic"] is False


@pytest.mark.parametrize("master", ["simple_water/master_config_cpu.json", "simple_water/master_config_pyscf.json",
                                    "simple_water_multi_builder/master_config_cpu.json",
                                    "periodic_water/master_config.json", "polymer_clusters/master_config_cpu.json",
                                    "carbonate_electrolyte/master_config_cpu.json"])
def test_pyscf_example_configs_are_valid(master):
    from alframework.qm_interfaces.pyscf import validate_pyscf_config

    path = ROOT / "examples" / master
    config = read(path)
    validate_pyscf_config(read(path.parent / config["QM_config_path"]), config)
    labeling_batch_settings(read(path.parent / config["QM_config_path"]))


def test_the_cpu_quickstart_labels_and_stores_its_first_structure(tmp_path):
    """The quickstart's --test_builder and --test_qm, as shipped: one B3LYP/STO-3G water dimer, a few seconds.

    It's the one real-QM run of the quickstart's path, so a labeler that rejects the shipped settings at labeling
    time, after the configuration check passed, is caught."""
    import shutil
    import subprocess

    import h5py
    import numpy as np

    pytest.importorskip("pyscf")
    pytest.importorskip("hippynn")
    run = tmp_path / "simple_water"
    shutil.copytree(ROOT / "examples" / "simple_water", run)
    result = subprocess.run([sys.executable, "-m", "alframework", "--master", "master_config_cpu.json",
                             "--test_builder", "--test_qm"], cwd=run, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    with h5py.File(run / "qm_test.h5") as handle:
        groups = list(handle.values())
        assert len(groups) == 1
        atoms = groups[0]["coordinates"].shape[1]
        assert groups[0]["energy"].shape == (1,) and np.isfinite(groups[0]["energy"][()]).all()
        assert groups[0]["forces"].shape == (1, atoms, 3) and np.isfinite(groups[0]["forces"][()]).all()


def test_polymer_cluster_example_builds_clusters_its_well_holds():
    pytest.importorskip("rdkit")
    import numpy as np

    from alframework.builders.polymer_builder import build_polymer_box

    folder = ROOT / "examples" / "polymer_clusters"
    master = read(folder / "master_config_cpu.json")
    builder, sampler = read(folder / master["builder_config_path"]), read(folder / master["sampler_config_path"])
    radius = sampler["MLMD_calculator_options"]["well_params"]["r_start"]
    assert sampler["translate_to_center"] is True and sampler["end_dens"] is None
    for index in range(3):
        molecule = build_polymer_box(f"mol-boot-{index:010d}", builder)
        atoms, record = molecule.atoms, molecule.metadata["polymer_builder"]["cluster"]
        assert not atoms.pbc.any() and molecule.metadata["vacuum_axes"] == ["a", "b", "c"]
        assert len(atoms) <= record["budget"] <= max(builder["cluster"]["atoms"])
        assert np.linalg.norm(atoms.positions - atoms.get_center_of_mass(), axis=1).max() < radius


def test_periodic_polymer_lammps_example_dumps_the_energy_spread():
    from alframework.samplers.engines.lammps import lammps_settings

    folder = ROOT / "examples" / "periodic_polymer_lammps"
    gpu, cpu = (read(folder / read(folder / master)["sampler_config_path"])
                for master in ("master_config.json", "master_config_cpu.json"))
    for sampler in (gpu, cpu):
        driver = driver_settings(sampler)
        assert driver["strategy"] == "single" and driver["engine"] == "lammps"
    # GPUs take per-atom arrays; the CPU takes a vector. Each dump writes its own property.
    assert lammps_settings(gpu)["atom_properties"] == [("d2_energy_std", "atom_energies", "std", 1)]
    assert lammps_settings(cpu)["atom_properties"] == [("d_energy_std", "atom_energies", "std", None)]
    assert gpu["lammps"]["commands"][0].endswith(" d2_energy_std[1]")
    assert cpu["lammps"]["commands"][0].endswith(" d_energy_std")
    # Otherwise the two sampler configs are the same.
    for sampler in (gpu, cpu):
        for key in ("device", "ase_calculator", "batched_calculator", "lammps", "meta_dir"):
            sampler.pop(key, None)
    assert gpu == cpu


def test_periodic_polymer_lammps_example_builds_boxes_lammps_accepts():
    pytest.importorskip("rdkit")
    import numpy as np

    from alframework.builders.polymer_builder import build_polymer_box
    from alframework.samplers.engines.lammps import LammpsEngine, LammpsEnsemble

    folder = ROOT / "examples" / "periodic_polymer_lammps"
    builder = read(folder / read(folder / "master_config.json")["builder_config_path"])
    for index in range(2):
        atoms = build_polymer_box(f"mol-boot-{index:010d}", builder).atoms
        cell = atoms.cell.array
        assert atoms.pbc.all() and np.allclose(cell, np.diag(np.diag(cell)))
        assert set(atoms.get_chemical_symbols()) <= {"H", "C", "O"}
        # The engine checks the cell when it is built, before LAMMPS starts.
        LammpsEngine([atoms], LammpsEnsemble(()), 0.5, [300.0], [np.random.RandomState(0)]).close()


@pytest.mark.parametrize("master", ["master_config.json", "master_config_cpu.json"])
def test_carbonate_electrolyte_builds_neutral_boxes_with_octahedral_anions(master):
    pytest.importorskip("rdkit")
    import numpy as np

    from alframework.builders.rdkit_condensed_phase_builder import rdkit_condensed_phase_builder_task

    folder = ROOT / "examples" / "carbonate_electrolyte"
    builder = read(folder / read(folder / master)["builder_config_path"])
    for index in range(2):
        result = rdkit_condensed_phase_builder_task.func(
            f"mol-boot-{index:010d}", builder, builder["cell_range"], builder["Rrange"],
            builder["solute_molecule_options"], builder["solvent_molecules"])
        atoms = result.get_atoms()
        symbols = atoms.get_chemical_symbols()
        assert atoms.pbc.all() and symbols.count("Li") == symbols.count("P") >= 1
        fluorines = [k for k, symbol in enumerate(symbols) if symbol == "F"]
        distances = atoms.get_all_distances(mic=True)[np.ix_(fluorines, fluorines)]
        np.fill_diagonal(distances, np.inf)
        assert distances.min() > 2.0  # each PF6- is an octahedron, its fluorines about 2.3 A apart


def test_every_example_holds_out_ten_percent_for_validation_and_testing():
    """Every example trains on 80/10/10 (90/10 where a trainer has no test split), the trainers' default."""
    def split_settings(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("valid_size", "test_size", "valid_fraction"):
                    yield f"{path}:{key}", value
                yield from split_settings(value, path)
        elif isinstance(node, list):
            for value in node:
                yield from split_settings(value, path)

    found = [item for config in sorted((ROOT / "examples").rglob("*.json"))
             for item in split_settings(json.loads(config.read_text()), config.relative_to(ROOT))]
    assert found, "the examples set split fractions"
    assert {where: value for where, value in found if value != 0.1} == {}


def test_carbonate_electrolyte_vasp_config_is_valid():
    from alframework.qm_interfaces.ase.vasp import validate_vasp_config

    folder = ROOT / "examples" / "carbonate_electrolyte"
    master = read(folder / "master_config.json")
    qm = read(folder / master["QM_config_path"])
    validate_vasp_config(qm, master)
    # One Γ-only mesh for every box, including boxes the sampler compresses.
    assert qm["input"]["kpts"] == [1, 1, 1] and qm["input"]["gamma"] is True
    assert "kpoint_spacing_A_inv" not in qm
    assert read(folder / master["ML_config_path"])["cell_key"] == "cell"


def test_periodic_water_builds_periodic_boxes_for_a_periodic_student():
    folder = ROOT / "examples" / "periodic_water"
    from alframework.qm_interfaces.pyscf import validate_pyscf_config

    assert read(folder / "builder_config.json")["periodic"] is True
    assert read(folder / "hippynn_config.json")["cell_key"] == "cell"
    validate_pyscf_config(read(folder / "qm_config_cpu.json"), read(folder / "master_config.json"))


@pytest.mark.parametrize("name", ["QM_config.json", "QM_config_dcm.json"])
def test_cpp_gpu4pyscf_configs_are_valid(name):
    validate_gpu4pyscf_config(read(ROOT / "examples/CPP_excited_gpu4pyscf" / name))


def test_cpp_training_benchmark_runs_and_projects_an_epoch(monkeypatch, tmp_path):
    """The CPP training benchmark, run on CPU for one step of the smallest network."""
    pytest.importorskip("hippynn")
    folder = ROOT / "examples" / "CPP_excited_gpu4pyscf"
    monkeypatch.syspath_prepend(str(folder))
    for name in ("benchmark_training", "prepare"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    benchmark = importlib.import_module("benchmark_training")
    # A CPU-compatible test config must be honored even if a different kernel was
    # previously active. The production example deliberately requires Triton/GPU.
    config = read(folder/'hippynn_config.json')
    config['hippynn_kernel']='pytorch'
    (tmp_path/'hippynn_config.json').write_text(json.dumps(config))
    (tmp_path/'references').mkdir()
    (tmp_path/'references/cpp9_s0.xyz').write_bytes((folder/'references/cpp9_s0.xyz').read_bytes())
    monkeypatch.setattr(benchmark, 'HERE', tmp_path)
    import hippynn
    original_kernel=hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE
    hippynn.custom_kernels.set_custom_kernels('_pytorch_raw')
    records = [benchmark.run_case("hipnn64", 1, mode, "cpu", warmup=0, steps=1, states=4,
                                  hippynn_kernel=None if mode=='train' else 'pytorch') for mode in ("train", "eval")]
    hippynn.custom_kernels.set_custom_kernels(original_kernel)
    assert [record["result"] for record in records] == ["passed", "passed"]
    assert all(record['requested_hippynn_kernel']==record['hippynn_kernel']=='pytorch' for record in records)
    assert records[0]["parameters"] > 0 and records[0]["median_step_s"] > 0
    [row] = benchmark.projections(records, train_rows=100, eval_rows=10, walltime_hours=16)
    expected = (100 * records[0]["median_step_s"] + 10 * records[1]["median_step_s"]) / 60
    assert row["includes_eval"] and row["epoch_minutes"] == pytest.approx(expected)
    for name in ("benchmark_training", "prepare"):
        monkeypatch.delitem(sys.modules, name, raising=False)


@pytest.mark.parametrize("spares, expected", [(None, 2), (0, 0), (7, 7)])
def test_cpp_prepare_makes_spare_seeds(tmp_path, monkeypatch, spares, expected):
    from alframework.tools.bootstrap import bootstrap_spare_count

    folder = ROOT / "examples" / "CPP_excited_gpu4pyscf"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "prepare", raising=False)
    prepare = importlib.import_module("prepare").prepare
    run = prepare(tmp_path / "cpp9", count=40, spares=spares)
    master = read(run / "master_config.json")
    assert (master["bootstrap_set"], master["bootstrap_spares"]) == (40, expected)
    assert bootstrap_spare_count(master) == expected
    assert read(run / "seed_config.json")["count"] == 40 + expected, "the seed pool holds the spares"
    assert read(run / "preparation.json")["spares"] == expected
    monkeypatch.delitem(sys.modules, "prepare", raising=False)


@pytest.mark.parametrize('solvent', ['dcm', 'gas'])
def test_cpp_prepare_keeps_solvent_and_vertical_schema_consistent(tmp_path, monkeypatch, solvent):
    folder = ROOT / 'examples' / 'CPP_excited_gpu4pyscf'
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, 'prepare', raising=False)
    prepare = importlib.import_module('prepare').prepare
    # Exercise the new DCM default as well as switching that template back to gas.
    options = {} if solvent=='dcm' else dict(solvent='gas')
    run = prepare(tmp_path/solvent, count=2, **options)
    assert read(run/'QM_config.json')['solvent']['enabled'] == (solvent=='dcm')
    properties = read(run/'master_config.json')['properties_list']
    vertical = {'vertical_excitation_energies', 'vertical_transition_dipoles', 'vertical_oscillator_strengths'}
    assert set(properties) & vertical == (vertical if solvent=='dcm' else set())
    assert read(run/'preparation.json')['solvent']==solvent
    monkeypatch.delitem(sys.modules, 'prepare', raising=False)


CPP_FOLDER = ROOT / "examples" / "CPP_excited_gpu4pyscf"
CPP_REFERENCES = sorted(CPP_FOLDER.glob("references/cpp*_s0.json"), key=lambda p: int(p.name[3:-8]))
CPP_THEORY = ("xc", "basis", "charge", "multiplicity", "density_fit", "auxbasis", "grids_level",
              "scf_conv_tol", "scf_max_cycle", "nroots", "cphf_conv_tol")


def _cpp_module(monkeypatch, name):
    monkeypatch.syspath_prepend(str(CPP_FOLDER))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


def test_cpp_references_cover_six_through_twelve():
    assert [read(p)["ring_size"] for p in CPP_REFERENCES][:7] == list(range(6, 13))


@pytest.mark.parametrize("record_path", CPP_REFERENCES, ids=lambda p: p.stem)
def test_cpp_bundled_reference_is_consistent(record_path, monkeypatch):
    """Each bundled S0 reference matches its hash, ring size, offset, and the example's theory."""
    import hashlib

    from ase.io import read as read_atoms

    sampling = _cpp_module(monkeypatch, "initial_sampling")
    record, ring = read(record_path), int(record_path.name[3:-8])
    xyz = record_path.with_name(record["reference"])
    assert xyz.name == f"cpp{ring}_s0.xyz" and record["ring_size"] == ring
    assert hashlib.sha256(xyz.read_bytes()).hexdigest() == record["reference_sha256"]
    assert record["source"] == "Gas-phase S0 geometry optimization"
    assert record["success"] and record["optimizer_converged"] and record["selected_state"] == 0
    assert record["energy_offset_eV"] == pytest.approx(
        record["ground_energy_hartree"] * record["hartree_to_ev"], abs=1e-8)
    qm = read(CPP_FOLDER / "QM_config.json")
    assert {key: record["theory"][key] for key in CPP_THEORY} == {key: qm[key] for key in CPP_THEORY}
    atoms = read_atoms(xyz)
    assert len(atoms) == 10 * ring and atoms.get_chemical_formula() == f"C{6 * ring}H{4 * ring}"
    topology = sampling.infer_topology(atoms, sampling.DEFAULT_SETTINGS["screening"])
    assert topology["nring"] == ring
    assert sampling.screen_geometry(atoms.positions, topology, sampling.DEFAULT_SETTINGS["screening"]) is None
    # CAM-B3LYP/6-31G S0 energies grow by about 230.88 Ha per phenylene; a wrong
    # offset copied from another size or theory would break this.
    assert record["ground_energy_hartree"] / ring == pytest.approx(-230.8, abs=0.3)


@pytest.mark.parametrize("record_path", CPP_REFERENCES, ids=lambda p: p.stem)
def test_cpp_prepare_uses_bundled_reference(record_path, tmp_path, monkeypatch):
    import h5py

    record, ring = read(record_path), int(record_path.name[3:-8])
    run = _cpp_module(monkeypatch, "prepare").prepare(
        tmp_path / f"cpp{ring}", ring_size=ring, count=8, spares=2, generate_seeds=True)
    assert read(run / "QM_config.json")["energy_offset_eV"] == record["energy_offset_eV"]
    assert read(run / "hippynn_config.json")["n_atoms"] == 10 * ring
    assert read(run / "preparation.json")["ring_size"] == ring
    assert (run / "reference.xyz").read_bytes() == record_path.with_name(record["reference"]).read_bytes()
    with h5py.File(run / "seeds/seed.h5", "r") as handle:
        assert handle[f"cpp{ring}/coordinates"].shape == (10, 10 * ring, 3)
    for name in ("prepare", "initial_sampling"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def test_cpp_prepare_rejects_unbundled_size(tmp_path, monkeypatch):
    prepare = _cpp_module(monkeypatch, "prepare").prepare
    with pytest.raises(ValueError, match="No bundled reference for CPP13"):
        prepare(tmp_path / "cpp13", ring_size=13)
    monkeypatch.delitem(sys.modules, "prepare", raising=False)


def test_example_masters_have_valid_bootstrap_spares():
    from alframework.tools.bootstrap import bootstrap_spare_count

    for path in MASTERS:
        bootstrap_spare_count(read(path))


def test_no_old_state_names_remain():
    """State-aware code names states E#/F#; the old sE# names were removed, with no compatibility."""
    import re

    old = re.compile(r"(?<![A-Za-z_])sE[0-9#{]")
    found = [str(path.relative_to(ROOT)) for folder in ("alframework", "examples", "docs/source")
             for path in (ROOT / folder).rglob("*") if path.suffix in {".py", ".json", ".rst", ".md", ".txt"}
             and old.search(path.read_text(errors="ignore"))]
    assert found == []



def orca_masters():
    return [path for path in MASTERS if read(path)["QM_task"].startswith("alframework.qm_interfaces.ase.")
            and "orca" in read(path)["QM_config_path"].lower()]


@pytest.mark.parametrize("path", orca_masters(), ids=lambda path: str(path.relative_to(ROOT / "examples")))
def test_orca_examples_use_ase_orca_with_ase_units(path):
    master = read(path)
    config = read(path.parent / master["QM_config_path"])
    module, name = master["QM_task"].rsplit(".", 1)
    getattr(importlib.import_module(module), name).func.validate_config(config, master)
    for stage in config.get("stages", [config]):
        assert stage["ASE_calculator"] == "ase.calculators.orca.ORCA"
        assert not {"ncpu", "orca_env_file", "Ediff", "Fdiff"} & set(stage)
    properties = master["properties_list"]
    assert set(properties) <= {"energy", "forces", "dipole"}
    assert all(spec[2] == 1.0 for spec in properties.values()), "ASE gives eV and eV/Angstrom"


@pytest.mark.parametrize("path", orca_masters(), ids=lambda path: str(path.relative_to(ROOT / "examples")))
def test_orca_examples_train_on_stored_datasets_of_clusters(path):
    master = read(path)
    stored = {spec[0] for spec in master["properties_list"].values()}
    training = read(path.parent / master["ML_config_path"])
    for key in ("energy_key", "force_key", "charges_key", "dipole_key", "quadrupole_key"):
        if training.get(key) is not None:
            assert training[key] in stored
    assert training.get("cell_key") is None
    builder = read(path.parent / master["builder_config_path"])
    if "condensed_phase" in master["builder_task"] or "cfg_loader" in master["builder_task"]:
        assert builder["periodic"] is False, "ORCA labels molecules, so the builder makes clusters"


@pytest.mark.parametrize("path", orca_masters(), ids=lambda path: str(path.relative_to(ROOT / "examples")))
def test_orca_examples_label_through_ase_with_a_stand_in_orca(path, tmp_path):
    from alframework.qm_interfaces.ase.generic import label_one
    from alframework.qm_interfaces.ase.workflow import label_workflow
    from tests.helpers.ase_qm import orca_command
    from tests.helpers.labels import unlabeled_h2

    master = read(path)
    config = read(path.parent / master["QM_config_path"])
    for stage in config.get("stages", [config]):
        stage["QM_run_command"] = orca_command(tmp_path)
    label = label_workflow if "stages" in config else label_one
    molecule = label(unlabeled_h2(), config, str(tmp_path / "scratch"), master["properties_list"])
    assert molecule.check_convergence(), molecule.metadata
    assert molecule.metadata["qm_backend"] == "orca"
    assert set(master["properties_list"]) <= set(molecule.get_results())


def test_the_il_example_repeats_its_orca_calculation_and_keeps_the_old_tolerances():
    config = read(ROOT / "examples" / "IL" / "orca_config.json")
    assert config["result_mode"] == "mean_if_agree" and len(config["stages"]) == 2
    # The legacy double calculation compared at 1e-3 Hartree and 1e-4 Hartree/Bohr.
    assert config["agreement"]["energy"] == pytest.approx(1e-3 * 27.211386024367243)
    assert config["agreement"]["forces"] == pytest.approx(1e-4 * 51.422067090480645)
    assert all("%pal nprocs 128 end" in stage["input"]["orcablocks"] for stage in config["stages"])


def test_the_staged_orca_example_reads_the_small_basis_orbitals(tmp_path, monkeypatch, capsys):
    from ase.units import Hartree
    from tests.helpers.ase_qm import executable, orca_output

    command = executable(tmp_path, f"""
import sys
from pathlib import Path

request = Path(sys.argv[1]).read_text()
if Path.cwd().name == "guess":
    assert "def2-SVP" in request and "EnGrad" not in request
    Path("orca.gbw").write_bytes(b"small-basis orbitals")
    print({orca_output(energy="-2.5")!r})
else:
    assert "def2-TZVP" in request and "EnGrad" in request and "MORead" in request
    assert '%moinp "guess.gbw"' in request
    assert Path("guess.gbw").read_bytes() == b"small-basis orbitals"
    Path("orca.engrad").write_text("# The current gradient\\n#\\n" + "0.1\\n" * 6 + "# The atomic numbers\\n")
    print({orca_output(energy="-3.0")!r})
""")
    script = ROOT / "examples" / "staged_ase_qm" / "run_workflow.py"
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(sys, "argv", [str(script), "orca", "--command", command, "--scratch-dir", str(scratch)])
    runpy.run_path(str(script), run_name="__main__")
    assert (scratch / "h2/target/guess.gbw").read_bytes() == b"small-basis orbitals"
    assert f"Final energy (eV): {-3.0 * Hartree}" in capsys.readouterr().out


@pytest.mark.parametrize("repeat", [(1, 1, 1), (2, 2, 2)], ids=["2 atoms", "16 atoms"])
def test_the_staged_vasp_example_labels_iron_cells_of_any_size(tmp_path, monkeypatch, repeat):
    """ASE writes the real VASP input for each stage; only the VASP run itself is a stand-in."""
    import numpy as np
    from ase.build import bulk
    from ase.calculators.vasp import Vasp
    from alframework.qm_interfaces.ase.workflow import label_workflow
    from alframework.tools.molecules import MoleculesObject

    potentials = tmp_path / "potentials" / "potpaw_PBE" / "Fe"
    potentials.mkdir(parents=True)
    (potentials / "POTCAR").write_text("PAW_PBE Fe 06Sep2000\n ZVAL = 8.000\n End of Dataset\n")
    monkeypatch.setenv("VASP_PP_PATH", str(tmp_path / "potentials"))
    atoms = bulk("Fe", "bcc", a=2.86, cubic=True).repeat(repeat)

    def run(self, command=None, out=None, directory=None):
        incar = (Path(self.directory) / "INCAR").read_text().upper()
        if "ISPIN = 1" in incar:
            assert "ICHARG = 2" in incar and "LCHARG = .TRUE." in incar
            (Path(self.directory) / "CHGCAR").write_text("nonmagnetic charge density")
        else:
            assert "ISPIN = 2" in incar and "ICHARG = 1" in incar
            assert f"MAGMOM = {len(atoms)}*2.2" in incar
            assert (Path(self.directory) / "CHGCAR").read_text() == "nonmagnetic charge density"
        return 0, ""

    def read_results(self):
        # With smearing, VASP's free energy and its sigma -> 0 energy differ.
        self.results = {"energy": -1.0, "free_energy": -1.1, "forces": np.ones((len(self.atoms), 3))}
        self.converged = True

    monkeypatch.setattr(Vasp, "_run", run)
    monkeypatch.setattr(Vasp, "read_results", read_results)
    directory = ROOT / "examples" / "staged_ase_qm"
    master = read(directory / "staged_vasp_master_config_fragment.json")
    config = read(directory / master["QM_config_path"])
    molecule = label_workflow(MoleculesObject(atoms, "fe"), config, str(tmp_path / "scratch"),
                              master["properties_list"])
    assert molecule.check_convergence(), molecule.metadata
    assert [stage["name"] for stage in molecule.metadata["label_source"]["stages"]] == ["charge_density", "magnetic"]
    assert molecule.get_results()["free_energy"] == -1.1


def vasp_masters():
    """Master configurations, and fragments, whose QM task or QM configuration runs VASP."""
    found = []
    for path in sorted((ROOT / "examples").glob("*/*master_config*.json")):
        master = read(path)
        config = path.parent / master.get("QM_config_path", "")
        text = master.get("QM_task", "") + (config.read_text() if config.is_file() else "")
        if "vasp" in text.lower():
            found.append(path)
    return found


@pytest.mark.parametrize("path", vasp_masters(), ids=lambda path: str(path.relative_to(ROOT / "examples")))
def test_vasp_examples_train_on_the_free_energy_their_forces_match(path):
    properties = read(path)["properties_list"]
    assert properties["free_energy"][0] == "energy"
    assert properties["energy"][0] != "energy"


@pytest.mark.parametrize("family", ["fine_tuning", "seeded_active_learning"])
def test_cfg_seed_examples_build_clusters(family):
    from parsl.app.errors import RemoteExceptionWrapper

    from alframework.builders.builders import simple_cfg_loader_task

    folder = ROOT / "examples" / family
    config = read(folder / "builder_config.json")
    config["molecule_library_dir"] = str(folder / config["molecule_library_dir"])
    molecule = simple_cfg_loader_task.func("seed", config, shake=0.0)
    if isinstance(molecule, RemoteExceptionWrapper):
        molecule.reraise()
    assert not molecule.atoms.pbc.any()


@pytest.mark.parametrize("path", MASTERS, ids=lambda path: str(path.relative_to(ROOT / "examples")))
def test_examples_name_current_module_paths(path):
    """Moved modules still import from their old paths, with a FutureWarning; examples use the new ones."""
    from alframework import builders, ml_interfaces, qm_interfaces, tools

    moved = tuple(f"{package.__name__}.{name}." for package in (builders, ml_interfaces, qm_interfaces, tools)
                  for name in package.MOVED_MODULES)
    for field, value in read(path).items():
        if isinstance(value, str):
            assert not value.startswith(moved), f"{field} names a moved module: {value}"


def test_the_large_scale_example_applies_its_scaling_block_to_the_tasks_it_names(tmp_path, monkeypatch):
    from alframework.qm_interfaces.teacher_interface import validate_teacher_config
    from alframework.samplers import batched_mlmd
    from alframework.tools.config import load_config_file
    from alframework.tools.restarts import label_h5_options
    from alframework.tools.sampled_frames import data_by_reference_settings
    from alframework.tools.scaling import apply_scaling, large_run_warning

    folder = ROOT / "examples" / "large_scale"
    monkeypatch.chdir(folder)
    master = load_config_file(str(folder / "master_config.json"))
    sampler = load_config_file(str(folder / "mlmd_config.json"), master["master_directory"])
    ml = read(folder / "hippynn_config.json")
    qm = read(folder / "qm_config.json")
    # The sampler template's default: 4 nodes of 4 GPU workers, so 16 sampler tasks at once.
    apply_sizing(derive_sizing(sizing_block(master), sampler_slots=16, builder_batches=True), master, sampler, qm)
    assert (master["parallel_samplers"], master["target_queued_QM"], master["retraining"]) == \
        (16 * 256, 16384, {"after": 16384, "counts": "labels"})
    block = apply_scaling(master, sampler, ml)
    assert block == read(folder / "master_config.json")["scaling"]
    assert large_run_warning(master, sampler, batched_mlmd.mlmd_trajectories_task) is None, \
        "a large run with every measured setting on"
    batched_mlmd.returned_metadata(sampler)
    batched_mlmd.metadata_settings(sampler)
    label_h5_options(master)
    assert ml["shared_training_data"] and ml["stream_final_evaluation"]
    assert sampler["batching"]["batch_size"] == master["maximum_builder_structures"] == 256
    # Handing frames off by reference, as the README describes, needs nothing else.
    assert data_by_reference_settings(dict(master, data_by_reference={"directory": "sampling-frames",
                                                                      "sampler_frames": True}))
    checkpoint = tmp_path / qm["teacher"]["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    validate_teacher_config(qm, dict(master, master_directory=str(tmp_path)))
    assert labeling_batch_settings(qm)["mode"] == "native" and qm["batching"]["batch_size"] == 256


def test_the_large_scale_parsl_template_runs_one_pool_per_node(monkeypatch):
    folder = ROOT / "examples" / "large_scale"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "parsl_configs", raising=False)
    monkeypatch.setenv("ALF_THP_DISABLE", "1")
    monkeypatch.setenv("ALF_GPUS_PER_NODE", "8")
    monkeypatch.setenv("ALF_SAMPLER_NODES", "16")
    # The template finds the coordinator's address on import, which needs this machine's host name to resolve.
    monkeypatch.setattr("parsl.addresses.address_by_hostname", lambda: "127.0.0.1")
    templates = importlib.import_module("parsl_configs")
    executors = {executor.label: executor for executor in templates.config.executors}
    assert set(executors) == {"alf_sampler_executor", "alf_QM_executor", "alf_ML_executor"}
    sampler = executors["alf_sampler_executor"]
    assert sampler.provider.nodes_per_block == 16 and type(sampler.provider.launcher).__name__ == "SrunLauncher"
    assert sampler.max_workers_per_node == 8 and len(sampler.available_accelerators) == 8
    assert executors["alf_ML_executor"].max_workers_per_node == 1
    assert all("export ALF_THP_DISABLE=1" in executor.provider.worker_init for executor in executors.values())
    monkeypatch.delitem(sys.modules, "parsl_configs", raising=False)


def test_no_example_sets_a_density_schedule_for_nonperiodic_clusters():
    for master in MASTERS:
        config = read(master)
        if "builder_config_path" not in config or "sampler_config_path" not in config:
            continue
        builder = read(master.parent / config["builder_config_path"])
        sampler = read(master.parent / config["sampler_config_path"])
        if builder.get("periodic") is False:
            assert sampler.get("end_dens") is None, f"{master} samples clusters with a density schedule"


def test_the_molten_salt_builder_uses_the_charges_of_the_ions():
    charges = read(ROOT / "examples" / "molten_salt" / "builder_config.json")["atom_charges"]
    assert charges == {"F": -1, "Li": 1, "Na": 1, "K": 1, "Cl": -1, "Mg": 2, "Be": 2}


def test_periodic_water_pins_each_gpu4pyscf_worker_to_one_gpu(monkeypatch):
    import importlib
    monkeypatch.syspath_prepend(str(ROOT / "examples" / "periodic_water"))
    # Another example's parsl_configs must not answer this import, nor this one stay for the next test.
    previous = sys.modules.pop("parsl_configs", None)
    try:
        configs = importlib.import_module("parsl_configs")
        for name, gpu in (("config_1node", True), ("config_debug", True), ("config_1node_cpu_qm", False),
                          ("config_debug_cpu_qm", False)):
            for executor in getattr(configs, name).executors:
                if "QM" in executor.label:
                    pinned = list(executor.available_accelerators)
                    assert (len(pinned) == executor.max_workers_per_node) if gpu else not pinned, (name, executor.label)
    finally:
        sys.modules.pop("parsl_configs", None)
        if previous is not None:
            sys.modules["parsl_configs"] = previous
    assert read(ROOT / "examples" / "periodic_water" / "master_config_espresso.json")["parsl_configuration"] == \
        "parsl_configs.config_1node_cpu_qm", "Quantum Espresso runs on CPU nodes"
