"""Fine-tuning existing models in ALF's loop: the general task, its HIPPYNN, MACE and UMA adapters, and LoRA.

The general task runs with ``tests.helpers.fake_fine_tuner``. HIPPYNN fine-tuning runs for real, on CPU,
from small models that ``tests.helpers.hippynn`` trains. MACE and UMA training is checked through the
commands and configurations ALF builds.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from alframework.ml_interfaces import fine_tuning
from alframework.ml_interfaces.fine_tuning import (child_environment, fine_tune_ensemble, fine_tune_settings,
                                                   validate_fine_tune_config)
from alframework.ml_interfaces.fine_tuning import shard_atoms
from alframework.ml_interfaces.fine_tuning.mace import MaceFineTuner
from alframework.tools.molecules import MoleculesObject
from alframework.tools.data_shards import store_current_data
from tests.helpers.engines import require_engine
from tests.helpers.fake_fine_tuner import trained
from tests.helpers.labels import PROPERTIES, labeled
from tests.helpers.molecules import WATER

FAKE = "tests.helpers.fake_fine_tuner.FakeFineTuner"
#: A periodic run that also stores stress, in eV/Å³, under the dataset name ``sigma``.
STRESS_PROPERTIES = dict(PROPERTIES, stress=["sigma", "system", 1.0])
STRESS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) * 1e-3
MACE = "alframework.ml_interfaces.fine_tuning.mace.MaceFineTuner"


def ml_config(foundation, **settings):
    return {"fine_tune": {**dict(adapter=FAKE, foundation_model=str(foundation), n_models=3, seed=10, device="cpu"),
                          **settings}}


@pytest.fixture
def run(tmp_path):
    (tmp_path / "foundation.model").write_bytes(b"pretrained weights")
    (tmp_path / "h5").mkdir()
    store_current_data(str(tmp_path / "h5" / "data-0000.h5"), [labeled("a"), labeled("b", energy=-2.0)], PROPERTIES)
    return tmp_path


def fine_tune(run, config, training_id=0, **kwargs):
    return fine_tune_ensemble(config, str(run / "h5"), str(run / "models" / "model-{:04d}"), training_id,
                              master_directory=str(run), **kwargs)


# --- Settings -------------------------------------------------------------------------------------

def test_settings_resolve_local_files_against_the_master_directory(tmp_path):
    settings = fine_tune_settings({"fine_tune": dict(adapter=FAKE, foundation_model="models/base.model",
                                                     replay_file="replay/mp.xyz")}, str(tmp_path))
    assert settings["foundation_model"] == str(tmp_path / "models/base.model")
    assert settings["replay_file"] == str(tmp_path / "replay/mp.xyz")
    assert (settings["n_models"], settings["seed"], settings["device"]) == (4, 0, "cuda")
    assert settings["h5_read_workers"] is None



def test_settings_leave_hippynn_model_file_names_inside_the_member_directory(tmp_path):
    hippynn = "alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner"
    settings = fine_tune_settings({"fine_tune": dict(adapter=hippynn, foundation_model="models/base",
                                                     structure_file="experiment_structure.pt",
                                                     checkpoint_file="last_checkpoint.pt")}, str(tmp_path))
    assert settings["foundation_model"] == str(tmp_path / "models/base")
    assert (settings["structure_file"], settings["checkpoint_file"]) == ("experiment_structure.pt",
                                                                         "last_checkpoint.pt")

@pytest.mark.parametrize("adapter, setting, message", [
    ("UMA", dict(learning_rate=1e-4), r"learning_rate is a setting of HippynnFineTuner and MaceFineTuner.*use fine_tune.lr\."),
    ("MACE", dict(lr=1e-4), r"use fine_tune.learning_rate\."),
    ("MACE", dict(ema_decay=0.99), r"use fine_tune.mace_options.ema_decay\."),
    ("HIPPYNN", dict(batch_size=8), r"use fine_tune.controller_options.batch_size\."),
    ("HIPPYNN", dict(stress_dataset="stress"), r"use fine_tune.stress_key\."),
    ("UMA", dict(replay_file="replay.xyz"), r"replay_file is a setting of MaceFineTuner, .* remove it\."),
], ids=["uma_lr", "mace_lr", "mace_ema", "hippynn_batch", "hippynn_stress", "uma_replay"])
def test_a_setting_of_another_model_family_stops_the_run_and_names_the_right_one(run, adapter, setting, message):
    adapter = dict(HIPPYNN=HIPPYNN, MACE=MACE, UMA=UMA)[adapter]
    with pytest.raises(ValueError, match=message):
        validate_fine_tune_config(ml_config(run / "foundation.model", adapter=adapter, **setting))


def test_a_misspelled_fine_tune_setting_is_named_with_the_one_it_resembles(run, capsys):
    config = ml_config(run / "foundation.model", adapter=MACE, E0s="estimated", valid_fracton=0.2, lr=None)
    validate_fine_tune_config(config, {"properties_list": PROPERTIES})
    assert "doesn't read fine_tune.valid_fracton, so it has no effect; did you mean fine_tune.valid_fraction?" \
        in capsys.readouterr().out
    # An adapter that doesn't list its settings, such as this stand-in, isn't checked.
    validate_fine_tune_config(ml_config(run / "foundation.model", lr=1e-4, failing_seeds=[]))
    assert "Warning" not in capsys.readouterr().out


def test_settings_take_the_ml_configs_reader_count(tmp_path):
    block = dict(adapter=FAKE, foundation_model="base.model")
    assert fine_tune_settings({"fine_tune": block, "h5_read_workers": 4}, str(tmp_path))["h5_read_workers"] == 4
    with pytest.raises(ValueError, match="h5_read_workers"):
        fine_tune_settings({"fine_tune": block, "h5_read_workers": 0}, str(tmp_path))


@pytest.mark.parametrize("block, message", [
    (None, "needs a 'fine_tune' block"),
    (dict(foundation_model="x"), "fine_tune.adapter"),
    (dict(adapter=FAKE), "fine_tune.foundation_model"),
    (dict(adapter=FAKE, foundation_model="x", n_models=0), "positive integer"),
    (dict(adapter=FAKE, foundation_model="x", n_models=True), "positive integer"),
    (dict(adapter=FAKE, foundation_model="x", seed=-1), "seed"),
    (dict(adapter=FAKE, foundation_model="x", device="cuda:1"), "device"),
], ids=["missing", "adapter", "foundation", "zero_copies", "boolean", "seed", "device"])
def test_fine_tune_settings_name_each_invalid_value(block, message):
    with pytest.raises(ValueError, match=message):
        fine_tune_settings({} if block is None else {"fine_tune": block})


def test_startup_check_needs_the_foundation_model_and_asks_the_adapter(run):
    validate_fine_tune_config(ml_config(run / "foundation.model"), {"master_directory": str(run)})
    with pytest.raises(ValueError, match="Foundation model not found"):
        validate_fine_tune_config(ml_config(run / "missing.model"), {})
    with pytest.raises(ValueError, match="fake adapter rejects"):
        validate_fine_tune_config(ml_config(run / "foundation.model"), {"reject_fine_tuning": True})


# --- The general task -------------------------------------------------------------------------------

def test_each_round_fine_tunes_every_copy_from_the_original_checkpoint(run):
    config = ml_config(run / "foundation.model")
    assert fine_tune(run, config, 0) == ([True, True, True], 0)
    store_current_data(str(run / "h5" / "data-0001.h5"), [labeled("c")], PROPERTIES)
    assert fine_tune(run, config, 1) == ([True, True, True], 1)

    for round_, shards in ((0, ["data-0000.h5"]), (1, ["data-0000.h5", "data-0001.h5"])):
        members = [trained(run / "models" / f"model-{round_:04d}" / f"model-{member:02d}") for member in range(3)]
        assert {member["source"] for member in members} == {str(run / "foundation.model")}, \
            "every round starts from the foundation model, never from the previous round"
        assert [member["seed"] for member in members] == [10, 11, 12]
        assert [member["member"] for member in members] == [0, 1, 2]
        assert all(member["data"] == shards and member["device"] == "cpu" for member in members)


def test_a_round_records_its_lineage_and_label_sources(run):
    config = ml_config(run / "foundation.model", failing_seeds=[11])
    assert fine_tune(run, config)[0] == [True, False, True], "one failed copy doesn't stop the others"
    lineage = json.loads((run / "models" / "model-0000" / fine_tuning.LINEAGE).read_text())
    import hashlib
    assert lineage["foundation_model"] == str(run / "foundation.model")
    assert lineage["foundation_model_sha256"] == hashlib.sha256(b"pretrained weights").hexdigest()
    assert (lineage["adapter"], lineage["package"], lineage["package_version"]) == (FAKE, "fake-tuner", "1.0")
    assert lineage["shards"] == ["data-0000.h5"] and lineage["seeds"] == [10, 11, 12]
    assert lineage["completed"] == [True, False, True]
    assert lineage["settings"]["failing_seeds"] == [11]
    assert json.loads((run / "models" / "model-0000" / "label_sources.json").read_text())["shards"] == 1


def test_a_round_waits_for_every_stored_shard(run, monkeypatch):
    monkeypatch.setattr(fine_tuning.ensemble_training.wait_for_shards, "__defaults__", (0.05, 0.01))
    with pytest.raises(FileNotFoundError, match="data-0001.h5"):
        fine_tune(run, ml_config(run / "foundation.model"), h5_path=str(run / "h5" / "data-{:04d}.h5"),
                  current_h5_id=2)
    assert not (run / "models").exists()


def test_a_round_refuses_a_nonempty_directory(run):
    (run / "models" / "model-0000").mkdir(parents=True)
    (run / "models" / "model-0000" / "left.txt").write_text("from a crashed round")
    with pytest.raises(FileExistsError, match="nonempty ensemble directory"):
        fine_tune(run, ml_config(run / "foundation.model"))


@pytest.mark.slow
def test_copies_share_the_gpus_one_at_a_time(run, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    fine_tune(run, ml_config(run / "foundation.model", device="cuda", train_seconds=0.3), gpus_per_node=4)
    members = [trained(run / "models" / "model-0000" / f"model-{member:02d}") for member in range(3)]
    assert {member["device"] for member in members} == {"cuda"}
    assert {member["visible"] for member in members} == {"4", "6"}, "both masked GPUs are used, and no others"
    for gpu in ("4", "6"):
        runs = sorted((member["started"], member["finished"]) for member in members if member["visible"] == gpu)
        assert all(first[1] <= second[0] for first, second in zip(runs, runs[1:])), "two copies shared a GPU"
    assert members[0]["started"] < members[1]["finished"] and members[1]["started"] < members[0]["finished"], \
        "copies on different GPUs run at the same time"


def test_child_environment_picks_one_gpu_within_the_worker_mask(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    assert child_environment("cpu")[0] == "cpu"
    assert child_environment("cuda:2")[1]["CUDA_VISIBLE_DEVICES"] == "2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3, 7")
    assert child_environment("cuda:1") == ("cuda", {**os.environ, "CUDA_VISIBLE_DEVICES": "7"})
    with pytest.raises(ValueError, match="outside"):
        child_environment("cuda:2")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    with pytest.raises(NotImplementedError, match="both HIP_VISIBLE_DEVICES and"):
        child_environment("cuda:0")


def test_child_environment_on_amd_masks(monkeypatch):
    """Slurm sets ROCR_VISIBLE_DEVICES on AMD nodes; fine-tuning must still pick one GPU (seen on an HPC system)."""
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    name, environment = child_environment("cuda:5")
    assert name == "cuda" and environment["CUDA_VISIBLE_DEVICES"] == "5"
    assert environment["ROCR_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7", "the ROCr mask is inherited unchanged"
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert child_environment("cuda:1")[1]["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    environment = child_environment("cuda:0")[1]
    assert environment["HIP_VISIBLE_DEVICES"] == "1" and "CUDA_VISIBLE_DEVICES" not in environment
    with pytest.raises(ValueError, match="outside this worker's HIP_VISIBLE_DEVICES"):
        child_environment("cuda:2")


@pytest.mark.integration
@pytest.mark.slow
def test_multinode_round_trains_each_copy_as_its_own_app(run):
    from tests.helpers.driver import loaded_parsl

    with loaded_parsl(run / "runinfo", "alf_ML_executor"):
        future = fine_tuning.fine_tune_ensemble_multinode_task(
            ml_config(run / "foundation.model", failing_seeds=[12]), str(run / "h5"),
            str(run / "models" / "model-{:04d}"), 0, master_directory=str(run), member_retries=0)
        assert future.result(timeout=120) == ([True, True, False], 0)
    root = run / "models" / "model-0000"
    assert json.loads((root / fine_tuning.LINEAGE).read_text())["completed"] == [True, True, False]
    assert [trained(root / f"model-{member:02d}")["seed"] for member in (0, 1)] == [10, 11]
    assert json.loads((root / fine_tuning.LINEAGE).read_text())["shards"] == ["data-0000.h5"]
    assert len(list(run.glob("models/model-0000/placement-model-*-attempt-1.json"))) == 3


def test_multinode_lineage_uses_last_attempt_including_failed_or_missing_members(run, monkeypatch):
    def controlled_round(submit, n_models, ensemble_dir, training_id, *args, finish=None):
        root = Path(ensemble_dir)
        root.mkdir(parents=True)
        for member, attempt, completed in ((0, 1, False), (0, 2, True), (1, 1, True), (1, 2, False)):
            (root / f"placement-model-{member:02d}-attempt-{attempt}.json").write_text(
                json.dumps(dict(attempt=attempt, completed=completed)))
        finish()
        return [True, False, False], training_id
    monkeypatch.setattr(fine_tuning.ensemble_training, "train_ensemble_across_nodes", controlled_round)
    fine_tuning.fine_tune_ensemble_multinode_task.func(
        ml_config(run / "foundation.model"), str(run / "h5"), str(run / "models/model-{:04d}"), 0)
    lineage = json.loads((run / "models/model-0000" / fine_tuning.LINEAGE).read_text())
    assert lineage["completed"] == [True, False, False]


@pytest.mark.integration
def test_coordinator_checks_the_fine_tuning_config_before_the_bootstrap(tmp_path, monkeypatch):
    from parsl import python_app

    from tests.helpers.driver import run_alf_driver

    @python_app(executors=["alf_builder_executor"])
    def builder(moleculeid):
        raise AssertionError("no structure should be built")

    with pytest.raises(ValueError, match="Foundation model not found"):
        run_alf_driver(tmp_path, monkeypatch, builder=builder, sampler=builder, qm=builder,
                       ml=fine_tuning.fine_tune_ensemble_task, ml_config=ml_config(tmp_path / "missing.model"),
                       bootstrap_set=2, parallel_samplers=1, target_queued_QM=1, save_h5_threshold=1)
    assert not (tmp_path / "h5").exists() or not list((tmp_path / "h5").iterdir())


# --- MACE -------------------------------------------------------------------------------------------

def mace(tmp_path, **settings):
    base = dict(adapter=MACE, foundation_model=str(tmp_path / "foundation.model"), E0s="estimated")
    base.update(settings)
    return MaceFineTuner(fine_tune_settings({"fine_tune": base}, str(tmp_path)))


def arguments(command):
    return {part.split("=", 1)[0][2:]: part.split("=", 1)[1] if "=" in part else True
            for part in command[3:]}


def test_mace_command_fine_tunes_from_the_foundation_model_without_replay(tmp_path):
    adapter = mace(tmp_path)
    command = adapter.command("train.xyz", "member", 7, "cuda", "valid.xyz")
    assert command[1:3] == ["-m", "mace.cli.run_train"]
    args = arguments(command)
    assert args["foundation_model"] == str(tmp_path / "foundation.model")
    assert args["multiheads_finetuning"] == "False", "MACE would otherwise download replay data"
    assert "pt_train_file" not in args and "freeze" not in args
    assert (args["seed"], args["device"], args["E0s"], args["train_file"]) == ("7", "cuda", "estimated", "train.xyz")
    assert (args["energy_key"], args["forces_key"]) == ("REF_energy", "REF_forces")
    assert args["work_dir"] == args["model_dir"] == "member"


def test_mace_defaults_follow_maces_own_fine_tuning_advice(tmp_path):
    """mace-docs' naive recipe, and its multihead replay recipe when a replay file is set."""
    naive = arguments(mace(tmp_path).command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert (naive["lr"], naive["max_num_epochs"], naive["batch_size"]) == ("0.001", "6", "2")
    assert naive["ema"] is True and naive["amsgrad"] is True and naive["ema_decay"] == "0.999"
    assert (naive["clip_grad"], naive["weight_decay"]) == ("1.0", "0.0")
    assert (naive["energy_weight"], naive["forces_weight"], naive["scaling"]) == ("10.0", "10.0", "rms_forces_scaling")
    replay = arguments(mace(tmp_path, replay_file="replay.xyz").command("train.xyz", "member", 0, "cpu",
                                                                        "valid.xyz"))
    assert (replay["lr"], replay["max_num_epochs"], replay["ema_decay"]) == ("0.0001", "20", "0.9999")
    # Without the flag, MACE puts its own learning rate and decay in place of these.
    assert (replay["force_mh_ft_lr"], replay["loss"]) == ("True", "universal")
    assert "force_mh_ft_lr" not in naive and "loss" not in naive
    chosen = arguments(mace(tmp_path, learning_rate=5e-4, max_num_epochs=3, batch_size=8,
                            mace_options={"ema_decay": 0.99, "weight_decay": 1e-6}).command("t.xyz", "m", 0, "cpu",
                                                                                            "valid.xyz"))
    assert (chosen["lr"], chosen["max_num_epochs"], chosen["batch_size"]) == ("0.0005", "3", "8")
    assert (chosen["ema_decay"], chosen["weight_decay"]) == ("0.99", "1e-06"), "the user's choice wins"


def test_mace_warns_against_average_E0s(tmp_path, capsys):
    mace(tmp_path, E0s="estimated").validate({"properties_list": PROPERTIES})
    assert "Warning" not in capsys.readouterr().out
    mace(tmp_path, E0s="average").validate({"properties_list": PROPERTIES})
    assert "advises against" in capsys.readouterr().out


def test_mace_command_turns_on_replay_freezing_and_extra_options(tmp_path):
    # JSON gives string keys and may give whole numbers; MACE needs integer atomic numbers.
    adapter = mace(tmp_path, replay_file="replay.xyz", freeze=3, E0s={"8": -2042, "1": -13.6},
                   mace_options={"swa": True, "ema": False, "patience": 5})
    args = arguments(adapter.command("train.xyz", "member", 1, "cpu", "valid.xyz"))
    assert args["multiheads_finetuning"] == "True" and args["pt_train_file"] == str(tmp_path / "replay.xyz")
    assert args["freeze"] == "3" and args["E0s"] == "{8: -2042.0, 1: -13.6}"
    assert args["swa"] is True and "ema" not in args and args["patience"] == "5"


def test_mace_command_gives_true_or_false_options_the_form_maces_parser_reads(tmp_path):
    """MACE's switches take no value, and its other true-or-false arguments need one."""
    options = {"pin_memory": False, "foundation_model_elements": True, "save_cpu": True, "wandb": False}
    args = arguments(mace(tmp_path, mace_options=options).command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert (args["pin_memory"], args["foundation_model_elements"], args["save_cpu"]) == ("False", "True", True)
    assert "wandb" not in args


def test_mace_replay_file_needs_labels_under_the_names_mace_reads(tmp_path):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    plain, unlabeled = WATER.copy(), WATER.copy()
    plain.calc = SinglePointCalculator(plain, energy=-14.0, forces=np.zeros((3, 3)))
    renamed = WATER.copy()
    renamed.info["REF_energy"], renamed.arrays["REF_forces"] = -14.0, np.zeros((3, 3))
    write(tmp_path / "replay.xyz", [plain, plain], format="extxyz")
    replay = dict(replay_file="replay.xyz")
    with pytest.raises(ValueError, match="no labels MACE can read.* REF_energy .* REF_forces"):
        mace(tmp_path, **replay).validate({"properties_list": PROPERTIES})
    # With pseudolabel_replay, MACE labels the replay structures with the foundation model.
    mace(tmp_path, **replay, mace_options={"pseudolabel_replay": True}).validate({"properties_list": PROPERTIES})
    write(tmp_path / "replay.xyz", [unlabeled, renamed], format="extxyz")
    mace(tmp_path, **replay).validate({"properties_list": PROPERTIES})


def test_mace_options_are_checked_by_maces_own_parser_at_startup(tmp_path):
    pytest.importorskip("mace")
    from mace.tools import build_default_arg_parser

    from alframework.ml_interfaces.fine_tuning.mace import SWITCHES

    for options, message in (({"pateince": 5}, r"unrecognized arguments: --pateince=5"),
                             ({"patience": "long"}, r"--patience: invalid int value: 'long'")):
        with pytest.raises(ValueError, match=message):
            mace(tmp_path, mace_options=options).validate({"properties_list": PROPERTIES})
    switches = {name[2:] for action in build_default_arg_parser()._actions
                if action.nargs == 0 and action.dest != "help"
                for name in action.option_strings if name.startswith("--")}
    assert switches == SWITCHES


def test_mace_trains_on_stress_only_with_stress_dataset(tmp_path):
    plain = arguments(mace(tmp_path).command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert "stress_key" not in plain and "loss" not in plain and "stress_weight" not in plain
    stress = arguments(mace(tmp_path, stress_dataset="sigma").command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert (stress["stress_key"], stress["loss"]) == ("REF_stress", "stress")
    chosen = arguments(mace(tmp_path, stress_dataset="sigma", mace_options={"loss": "huber", "stress_weight": 5.0})
                       .command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert (chosen["loss"], chosen["stress_weight"]) == ("huber", "5.0")
    replay = arguments(mace(tmp_path, stress_dataset="sigma", replay_file="replay.xyz")
                       .command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    assert (replay["stress_key"], replay["loss"]) == ("REF_stress", "universal")


def test_mace_command_turns_on_lora(tmp_path):
    assert "lora" not in arguments(mace(tmp_path).command("train.xyz", "member", 0, "cpu", "valid.xyz"))
    args = arguments(mace(tmp_path, lora=True, lora_rank=8, lora_alpha=2.0).command("train.xyz", "member", 0, "cpu",
                                                                                     "valid.xyz"))
    assert (args["lora"], args["lora_rank"], args["lora_alpha"]) == ("True", "8", "2.0")


@pytest.mark.parametrize("settings, message", [
    (dict(E0s=None), "E0s"),
    (dict(lora="yes"), "lora"),
    (dict(lora=True, lora_rank=0), "lora_rank"),
    (dict(mace_options={"lora": True}), "may not set"),
    (dict(E0s="guess"), "E0s"),
    (dict(dtype="float16"), "dtype"),
    (dict(learning_rate=0), "learning_rate"),
    (dict(freeze=True), "freeze"),
    (dict(valid_fraction=1.0), "valid_fraction"),
    (dict(mace_options={"lr": 0.1, "seed": 3}), r"may not set \['lr', 'seed'\]"),
    (dict(ntk={"sketch": 8}), "fine_tune.ntk takes settings"),
    (dict(ntk={"sketch_dim": 0}), "sketch_dim"),
    (dict(ntk={"parameters": "all"}), "ntk.parameters must be one of"),
    (dict(lora=True, ntk={"parameters": "trainable"}), "merges LoRA"),
    (dict(mace_options={"stress_key": "stress"}), r"may not set \['stress_key'\]"),
    (dict(stress_dataset="sigma", mace_options={"loss": "weighted"}),
     r"mace_options.loss is 'weighted', which leaves out the stress.*\('stress', 'huber', 'universal'\)"),
    (dict(replay_file="replay.xyz", mace_options={"loss": "huber"}),
     "loss is 'huber', but with a replay_file MACE always trains on its 'universal' loss"),
    (dict(replay_file="replay.xyz", E0s="average"), "E0s is 'average', which .* with a replay_file refuses"),
    (dict(mace_options={"amsgrad": False}), "amsgrad is false, but .* no argument that turns it off"),
    (dict(max_num_epochs=4, mace_options={"swa": True, "start_swa": 4}),
     "start_swa is 4, but .*max_num_epochs is 4"),
    (dict(max_num_epochs=1, mace_options={"stage_two": True}), "start_swa is 1, but .*max_num_epochs is 1"),
], ids=["no_E0s", "lora", "lora_rank", "lora_option", "bad_E0s", "dtype", "learning_rate", "freeze",
         "valid_fraction", "managed_options", "ntk_key", "ntk_sketch", "ntk_parameters", "ntk_lora", "stress_key",
         "stress_loss", "replay_loss", "replay_E0s", "amsgrad", "late_second_stage", "no_room_for_a_second_stage"])
def test_mace_fine_tuner_names_each_invalid_setting(tmp_path, settings, message):
    if settings.get("E0s", "") is None:
        block = dict(adapter=MACE, foundation_model="x")
        with pytest.raises(ValueError, match=message):
            MaceFineTuner(fine_tune_settings({"fine_tune": block}))
        return
    with pytest.raises(ValueError, match=message):
        mace(tmp_path, **settings)


def test_mace_checks_where_the_run_stores_energies_and_forces(tmp_path):
    mace(tmp_path).validate({"properties_list": PROPERTIES})
    with pytest.raises(ValueError, match="fine_tune.forces_dataset"):
        mace(tmp_path).validate({"properties_list": {"energy": ["energy", "system", 27.2],
                                                     "forces": ["gradients", "atomic", 51.4]}})
    mace(tmp_path, forces_dataset="gradients").validate(
        {"properties_list": {"energy": ["energy", "system", 1.0], "forces": ["gradients", "atomic", 1.0]}})
    with pytest.raises(ValueError, match="replay_file not found"):
        mace(tmp_path, replay_file="missing.xyz").validate({"properties_list": PROPERTIES})
    mace(tmp_path, stress_dataset="sigma").validate({"properties_list": STRESS_PROPERTIES,
                                                      "label_units": {"sigma": "eV/Å^3"}})
    with pytest.raises(ValueError, match="fine_tune.stress_dataset is 'stress', but properties_list stores no stress"):
        mace(tmp_path, stress_dataset="stress").validate({"properties_list": STRESS_PROPERTIES})
    with pytest.raises(ValueError, match=r"label_units\['sigma'\] is 'kbar'.*eV/Å³"):
        mace(tmp_path, stress_dataset="sigma").validate({"properties_list": STRESS_PROPERTIES,
                                                          "label_units": {"sigma": "kbar"}})


@pytest.mark.parametrize("units, accepted", [({"energy": "eV", "forces": "eV/Å"}, True),
                                             ({"energy": "ev", "forces": "eV/Angstrom"}, True),
                                             ({"energy": "Hartree"}, False), ({"forces": "Ha/bohr"}, False)])
def test_mace_and_uma_refuse_labels_declared_in_units_other_than_ev(tmp_path, units, accepted):
    """MACE and UMA foundation models are in eV and eV/Å, and their shards are read without conversion."""
    master = {"properties_list": PROPERTIES, "label_units": units}
    for adapter in (mace(tmp_path), uma(tmp_path)):
        if accepted:
            adapter.validate(master)
        else:
            with pytest.raises(ValueError, match="label_units"):
                adapter.validate(master)


def test_mace_training_data_matches_the_shards(tmp_path):
    box = Atoms("OH2OH2", positions=WATER.positions.tolist() + (WATER.positions + 2.5).tolist(),
                cell=[6.0, 6.5, 7.0], pbc=True)
    store_current_data(str(tmp_path / "data-0000.h5"), [labeled("w1"), labeled("w2", energy=-3.0)], PROPERTIES)
    store_current_data(str(tmp_path / "data-0001.h5"), [labeled("box", box, energy=-5.0)], PROPERTIES)
    shards = [str(tmp_path / "data-0000.h5"), str(tmp_path / "data-0001.h5")]

    frames = shard_atoms(shards)
    assert [frame.info["REF_energy"] for frame in frames] == [-1.0, -3.0, -5.0]
    order = np.argsort(WATER.numbers, kind="stable")
    np.testing.assert_allclose(frames[0].positions, WATER.positions[order])
    np.testing.assert_allclose(frames[0].arrays["REF_forces"], labeled("w1").get_results()["forces"][order])
    assert list(frames[0].numbers) == sorted(WATER.numbers) and not frames[0].pbc.any()
    assert frames[2].pbc.all()
    np.testing.assert_allclose(frames[2].cell.lengths(), [6.0, 6.5, 7.0])

    from ase.io import read

    data = mace(tmp_path).prepare_data(shards, tmp_path)
    written = read(data, index=":")
    assert [frame.info["REF_energy"] for frame in written] == [-1.0, -3.0, -5.0]
    np.testing.assert_allclose(written[2].arrays["REF_forces"], frames[2].arrays["REF_forces"])
    assert sorted(os.listdir(tmp_path)) == ["data-0000.h5", "data-0001.h5", "train.xyz"]
    with pytest.raises(ValueError, match="no labeled frames"):
        mace(tmp_path).prepare_data([], tmp_path)

    # Stress goes to the extended XYZ as REF_stress, in ASE's Voigt order, beside the box's energy and forces.
    stressed = labeled("box", box, energy=-5.0)
    stressed.qm_results["stress"] = STRESS
    (tmp_path / "stress").mkdir()
    store_current_data(str(tmp_path / "stress" / "data-0000.h5"), [stressed], STRESS_PROPERTIES)
    [frame] = read(mace(tmp_path, stress_dataset="sigma").prepare_data([str(tmp_path / "stress" / "data-0000.h5")],
                                                                        tmp_path / "stress"), index=":")
    np.testing.assert_allclose(frame.info["REF_stress"], STRESS)
    assert frame.info["REF_energy"] == -5.0 and frame.pbc.all()
    with pytest.raises(ValueError, match="has no 'sigma' dataset to fine-tune stress on; set fine_tune.stress_dataset"):
        mace(tmp_path, stress_dataset="sigma").prepare_data([shards[1]], tmp_path)
    # A shard from elsewhere may store a stress on a frame its pbc marks nonperiodic, inside a valid box.
    import h5py

    with h5py.File(tmp_path / "stress" / "data-0000.h5", "a") as handle:
        handle["H04_O02/pbc"] = np.zeros((1, 3), dtype=bool)
    with pytest.raises(ValueError, match=r"stress/data-0000.h5:H04_O02 frame 0 stores the stress 'sigma' but has pbc "
                                         r"\[False, False, False\]"):
        shard_atoms([str(tmp_path / "stress" / "data-0000.h5")], stress_dataset="sigma")
    with h5py.File(tmp_path / "stress" / "data-0000.h5", "a") as handle:
        handle["H04_O02/pbc"][:] = True
        del handle["H04_O02/cell"]
    with pytest.raises(ValueError, match="H04_O02 frame 0.*finite nonsingular cell"):
        shard_atoms([str(tmp_path / "stress" / "data-0000.h5")], stress_dataset="sigma")


def test_mace_reads_each_frames_charge_and_spin(tmp_path):
    """MACE's own arguments and reader give the state the shard stores, and MACE's defaults, a neutral singlet, where
    it stores none."""
    pytest.importorskip("mace")
    from mace.data.utils import KeySpecification, load_from_xyz, update_keyspec_from_kwargs
    from mace.tools import build_default_arg_parser

    labels = [labeled(f"w{index}", energy=-float(index)) for index in range(3)]
    for label, charge, mult in zip(labels, (0, 1, -1), (3, 2, 4)):
        label.update_metadata({"charge": charge, "mult": mult})
    store_current_data(str(tmp_path / "data-0000.h5"), labels, PROPERTIES)
    (tmp_path / "plain").mkdir()
    store_current_data(str(tmp_path / "plain" / "data-0000.h5"), [labeled("w")], PROPERTIES)

    def read_by_mace(directory):
        tuner = mace(tmp_path)
        data = tuner.prepare_data([str(directory / "data-0000.h5")], directory)
        command = tuner.command(data, str(directory), 0, "cpu", valid_file=data)
        keys = update_keyspec_from_kwargs(KeySpecification(), vars(build_default_arg_parser().parse_args(command[3:])))
        return [(frame.properties["energy"], frame.properties["total_charge"], frame.properties["total_spin"])
                for part in load_from_xyz(data, keys) if isinstance(part, list) for frame in part]

    assert sorted(read_by_mace(tmp_path)) == [(-2.0, -1, 4), (-1.0, 1, 2), (0.0, 0, 3)]
    assert read_by_mace(tmp_path / "plain") == [(-1.0, None, None)]


def stressed_crystals(directory, symbol, lattice, count=6):
    """A shard of rattled cubic cells of ``symbol`` with energy, force and stress labels, as a periodic run stores."""
    from ase.build import bulk

    rng = np.random.default_rng(0)
    labels = []
    for index in range(count):
        atoms = bulk(symbol, lattice[0], a=lattice[1], cubic=True)
        atoms.rattle(0.05, seed=index)
        label = MoleculesObject(atoms, f"{symbol}{index}")
        label.store_results({"energy": -4.0 * len(atoms) + 0.1 * index, "forces": rng.normal(0, 0.1, (len(atoms), 3)),
                             "stress": STRESS + rng.normal(0, 1e-4, 6)})
        label.set_converged_flag(True)
        labels.append(label)
    directory.mkdir(parents=True, exist_ok=True)
    store_current_data(str(directory / "data-0000.h5"), labels, STRESS_PROPERTIES)
    return [str(directory / "data-0000.h5")]


@pytest.mark.real_model
@pytest.mark.slow
def test_mace_fine_tunes_a_small_model_on_stress(tmp_path):
    """One small real MACE run: MACE reads REF_stress with ALF's stress_key and loss, as the shard's stress in ASE's
    Voigt order, and reports its stress error. With swa, ALF samples the second stage's model, the last one trained."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    from tests.helpers.mace import tiny_mace

    torch.save(tiny_mace([14]), tmp_path / "foundation.model")
    shards = stressed_crystals(tmp_path / "h5", "Si", ("diamond", 5.43))
    tuner = mace(tmp_path, E0s="foundation", device="cpu", max_num_epochs=2, valid_fraction=0.3,
                 stress_dataset="sigma", mace_options={"swa": True, "start_swa": 1})
    tuner.validate({"properties_list": STRESS_PROPERTIES})
    member = tmp_path / "copy"
    member.mkdir()
    tuner.train_member(tuner.prepare_data(shards, member), member, 0, 0, "cpu", child_environment("cpu")[1])
    assert tuner.member_complete(member)
    assert "RMSE Stress" in (member / "train.log").read_text()
    from alframework.ml_interfaces.fine_tuning.mace import load_mace_batched_ensemble

    first, second = (torch.load(member / name, map_location="cpu", weights_only=False).state_dict()
                     for name in ("mace.model", "mace_stagetwo.model"))
    member.rename(tmp_path / "model-00")
    member = tmp_path / "model-00"
    [sampled] = load_mace_batched_ensemble(str(tmp_path), device="cpu", dtype="float64")._members
    weights = dict(sampled.model.named_parameters())
    assert all(torch.equal(value, second[name]) for name, value in weights.items())
    assert any(not torch.equal(value, first[name]) for name, value in weights.items())
    import h5py
    from ase.io import read
    from mace.data import AtomicData
    from mace.data.utils import KeySpecification, config_from_atoms
    from mace.tools import AtomicNumberTable

    with h5py.File(shards[0]) as handle:
        [group] = handle.values()
        stored = group["sigma"][()]
    frames = read(member / "train.xyz", index=":")
    assert len(frames) == len(stored) == 6
    keys = KeySpecification(info_keys={"energy": "REF_energy", "stress": "REF_stress"},
                            arrays_keys={"forces": "REF_forces"})
    for frame, (xx, yy, zz, yz, xz, xy) in zip(frames, stored):
        data = AtomicData.from_config(config_from_atoms(frame, key_specification=keys),
                                      z_table=AtomicNumberTable([14]), cutoff=4.0)
        np.testing.assert_allclose(data.stress[0].numpy(), [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _mixed_labels():
    box = Atoms("OH2OH2", positions=WATER.positions.tolist() + (WATER.positions + 2.5).tolist(),
                cell=[6.0, 6.5, 7.0], pbc=True)
    return [labeled(f"w{i}", energy=-float(i)) for i in range(5)] + [labeled("box", box, energy=-9.0)]


def _published_over_parts(directory, labels):
    from alframework.tools.label_parts import HDF5HeldLabels
    snapshot = directory / "data-0000.h5"
    held = HDF5HeldLabels(snapshot, PROPERTIES, batch_size=2)
    held.hold(labels)
    held.commit(snapshot, PROPERTIES, {})
    return str(snapshot)


def test_fine_tuning_reads_a_snapshot_published_over_parts_like_one_shard(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "parts").mkdir()
    plain = str(tmp_path / "plain" / "data-0000.h5")
    store_current_data(plain, _mixed_labels(), PROPERTIES)
    snapshot = _published_over_parts(tmp_path / "parts", _mixed_labels())
    import h5py
    with h5py.File(snapshot) as handle:
        assert any(dataset.is_virtual for group in handle.values() for dataset in group.values())

    expected, found = shard_atoms([plain]), shard_atoms([snapshot])
    assert len(found) == len(expected) == 6
    for mine, theirs in zip(found, expected, strict=True):
        assert list(mine.numbers) == list(theirs.numbers) and mine.info == theirs.info
        np.testing.assert_array_equal(mine.positions, theirs.positions)
        np.testing.assert_array_equal(mine.arrays["REF_forces"], theirs.arrays["REF_forces"])
        np.testing.assert_array_equal(mine.cell.array, theirs.cell.array)
        assert (mine.pbc == theirs.pbc).all()


def test_mace_failure_reports_the_end_of_its_log(tmp_path, monkeypatch):
    import subprocess

    def fails(command, cwd, env, stdout, stderr):
        stdout.write("epoch 1\nRuntimeError: CUDA out of memory\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fails)
    from ase.io import write
    write(str(tmp_path / "train.xyz"), [WATER.copy() for _ in range(3)], format="extxyz")
    with pytest.raises(RuntimeError, match="exited with 1: epoch 1 | RuntimeError: CUDA out of memory"):
        mace(tmp_path).train_member(str(tmp_path / "train.xyz"), tmp_path, 0, 0, "cpu", dict(os.environ))
    assert not mace(tmp_path).member_complete(tmp_path)


def test_mace_copy_trains_on_a_split_alf_made(tmp_path, monkeypatch):
    """Without NTK too, ALF splits the labels, so valid_fraction is sized as in every other trainer."""
    import subprocess

    from ase.io import read, write

    from alframework.ml_interfaces.fine_tuning.mace import TRAIN_SPLIT, VALID_SPLIT
    frames = [WATER.copy() for _ in range(15)]
    for index, atoms in enumerate(frames):
        atoms.positions[1, 0] += 0.01 * index
    write(str(tmp_path / "train.xyz"), frames, format="extxyz")
    commands = []

    def runs(command, cwd, env, stdout, stderr):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", runs)
    mace(tmp_path).train_member(str(tmp_path / "train.xyz"), tmp_path, 0, 3, "cpu", dict(os.environ))
    args = arguments(commands[0])
    assert (args["train_file"], args["valid_file"]) == (str(tmp_path / TRAIN_SPLIT), str(tmp_path / VALID_SPLIT))
    assert "valid_fraction" not in args
    # 10% of 15 labels is 1.5, which rounds up to 2.
    assert [len(read(args[key], index=":")) for key in ("train_file", "valid_file")] == [13, 2]


def test_mace_ntk_copy_trains_on_its_recorded_split_then_fits_the_basis(tmp_path, monkeypatch):
    import subprocess

    from alframework.ml_interfaces.fine_tuning.mace import BASIS_FILE, MODEL_NAME, SPLIT_FILE

    store_current_data(str(tmp_path / "data-0000.h5"), [labeled(f"w{i}", energy=-float(i)) for i in range(5)],
                       PROPERTIES)
    member = tmp_path / "model-00"
    member.mkdir()
    adapter = mace(tmp_path, ntk={"sketch_dim": 8})
    data = adapter.prepare_data([str(tmp_path / "data-0000.h5")], member)
    commands = []

    def runs(command, cwd, env, stdout, stderr):
        commands.append(command)
        output = MODEL_NAME + ".model" if "mace.cli.run_train" in command else BASIS_FILE
        (member / output).write_bytes(b"written")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", runs)
    adapter.train_member(data, member, 0, 3, "cpu", dict(os.environ))
    args = arguments(commands[0])
    assert (args["train_file"], args["valid_file"]) == (str(member / "ntk_train.xyz"), str(member / "ntk_valid.xyz"))
    assert "valid_fraction" not in args
    assert commands[1][1:] == ["-m", "alframework.ml_interfaces.ntk.mace", str(member), "cpu"]
    split = json.loads((member / SPLIT_FILE).read_text())
    rows = sorted(frame["row"] for part in ("train", "valid") for frame in split[part]["frames"])
    assert rows == list(range(5)) and split["seed"] == 3 and split["ntk"]["parameters"] == "readouts"
    from ase.io import read
    trained = read(str(member / "ntk_train.xyz"), index=":")
    assert len(trained) == len(split["train"]["frames"]) and all("alf_frame" not in a.info for a in trained)
    assert adapter.member_complete(member)
    (member / BASIS_FILE).unlink()
    assert not adapter.member_complete(member)


def test_torchsim_ensemble_evaluates_every_copy_on_the_batch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from alframework.ml_interfaces.fine_tuning.mace import MaceBatchedEnsemble
    from alframework.ml_interfaces.torchsim_ensemble import TorchSimBatchedEnsemble

    seen = []

    class FakeModel:
        def __init__(self, scale):
            self.scale = scale

        def __call__(self, state):
            seen.append(state)
            return {"energy": torch.full((state.n_systems,), self.scale, dtype=torch.float64),
                    "forces": state.positions * self.scale}

    rows = torch.tensor([[[5.0, 0.0, 0.0], [1.0, 6.0, 0.0], [0.0, 0.0, 7.0]]] * 2, dtype=torch.float64)
    positions = torch.arange(15, dtype=torch.float64).reshape(5, 3)
    numbers = torch.tensor([8, 1, 1, 8, 8])  # Water and O2, whose anions are both doublets.
    ensemble = MaceBatchedEnsemble("unused", device="cpu", dtype="float64", models=[FakeModel(1.0), FakeModel(2.0)])
    energies, forces = ensemble.evaluate(numbers, positions, rows, [True, True, True], [3, 2])
    torch.testing.assert_close(energies, torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=torch.float64))
    assert forces.shape == (2, 5, 3)
    torch.testing.assert_close(forces[1], positions * 2)
    state = seen[0]
    assert state.system_idx.tolist() == [0, 0, 0, 1, 1]
    # TorchSim 0.6 keeps one row of periodic flags, 0.7 one row per system.
    assert {tuple(row) for row in state.pbc.reshape(-1, 3).tolist()} == {(True, True, True)}
    torch.testing.assert_close(state.cell[0], rows[0].T, msg="TorchSim cells are column vectors")
    assert not state.has_extras("charge"), "MACE gets no charge or spin"

    charged = TorchSimBatchedEnsemble([FakeModel(1.0), FakeModel(2.0)], device="cpu", dtype="float64", charge=-1, spin=2)
    charged.evaluate(numbers, positions, rows, [False] * 3, [3, 2])
    assert seen[-1].charge.tolist() == [-1, -1] and seen[-1].spin.tolist() == [2, 2]
    # One copy loads; a run whose acquisition reads the copies' spread refuses it (acquisition.require_members).
    assert MaceBatchedEnsemble("unused", device="cpu", models=[FakeModel(1.0)]).n_models == 1
    with pytest.raises(ValueError, match="No fine-tuned copies"):
        MaceBatchedEnsemble("unused", device="cpu", models=[])


@pytest.mark.real_model
def test_mace_copies_that_read_charge_and_spin_are_sampled_in_the_configured_state(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    pytest.importorskip("torch_sim")
    from mace.calculators import MACECalculator

    from alframework.ml_interfaces.fine_tuning.mace import load_mace_batched_ensemble
    from alframework.samplers.batched_mlmd import check_evaluator_state
    from tests.helpers.mace import CHARGE_AND_SPIN, tiny_mace

    path = tmp_path / "aware" / "model-00" / "mace.model"
    path.parent.mkdir(parents=True)
    torch.save(tiny_mace([1, 8], embedding_specs=CHARGE_AND_SPIN), path)

    def sampled(**state):
        models = load_mace_batched_ensemble(str(tmp_path / "aware"), device="cpu", dtype="float64", **state)
        energies, forces = models.evaluate(torch.tensor(WATER.numbers), torch.tensor(WATER.positions),
                                           torch.eye(3, dtype=torch.float64)[None] * 20, [False] * 3, [3])
        return models, float(energies[0, 0]), forces[0].numpy()

    found = {}
    for charge, spin in ((0, 1), (1, 2)):
        reference = WATER.copy()
        reference.info.update(charge=charge, spin=spin)
        reference.calc = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64")
        models, found[charge], forces = sampled(charge=charge, spin=spin)
        assert found[charge] == pytest.approx(reference.get_potential_energy(), abs=1e-8)
        np.testing.assert_allclose(forces, reference.get_forces(), atol=1e-8)
    assert abs(found[0] - found[1]) > 1e-3, "the two states must differ for this test to check anything"
    # The last evaluator is for the cation, so it refuses a seed built as a neutral singlet.
    cation, neutral = labeled("cation"), labeled("neutral")
    cation.update_metadata({"charge": 1, "mult": 2})
    neutral.update_metadata({"charge": 0, "mult": 1})
    check_evaluator_state(cation, models)
    with pytest.raises(ValueError, match="evaluator applies charge 1 and spin multiplicity 2"):
        check_evaluator_state(neutral, models)
    # Without a setting, these copies sample neutral singlets.
    models, energy, _ = sampled()
    assert (models.charge, models.spin, energy) == (0, 1, found[0])

    plain = tmp_path / "plain" / "model-00"
    plain.mkdir(parents=True)
    torch.save(tiny_mace([1, 8]), plain / "mace.model")
    assert load_mace_batched_ensemble(str(tmp_path / "plain"), device="cpu").charge is None
    with pytest.raises(ValueError, match="batched_calculator_options.charge is 1, but these MACE copies don't read"):
        load_mace_batched_ensemble(str(tmp_path / "plain"), device="cpu", charge=1)


def test_mace_samples_the_second_stage_that_swa_trains(tmp_path):
    """MACE writes both stages' models, the second one last."""
    from alframework.ml_interfaces.fine_tuning.mace import member_model

    plain, staged = mace(tmp_path), mace(tmp_path, mace_options={"swa": True})
    assert not plain.member_complete(tmp_path) and not staged.member_complete(tmp_path)
    (tmp_path / "mace.model").touch()
    assert plain.member_complete(tmp_path) and not staged.member_complete(tmp_path)
    assert member_model(tmp_path) == tmp_path / "mace.model"
    (tmp_path / "mace_stagetwo.model").touch()
    assert staged.member_complete(tmp_path) and member_model(tmp_path) == tmp_path / "mace_stagetwo.model"


def test_mace_neighbor_search_defaults_to_alfs_choice(monkeypatch, tmp_path):
    pytest.importorskip("torch_sim")
    import inspect
    import sys
    import types
    from alframework.ml_interfaces.fine_tuning import mace
    from alframework.tools.geometry import neighbor_search
    assert inspect.signature(mace.load_mace_batched_ensemble).parameters["neighbor_backend"].default == "auto"
    assert mace.mace_neighbor_list("auto") is neighbor_search("auto")
    assert mace.mace_neighbor_list("torch_n2") is neighbor_search("torch_n2")
    assert mace.mace_neighbor_list("torchsim") is None, "None lets MACE's TorchSim model choose"
    for backend in ("ase", "vesin", "cells"):  # ALF's CPU searches handle fully periodic systems only
        with pytest.raises(ValueError, match="MACE neighbor_backend must be one of"):
            mace.mace_neighbor_list(backend)

    built = []

    class FakeMace:
        def __init__(self, path, **options):
            built.append(options["neighbor_list_fn"])

    monkeypatch.setitem(sys.modules, "mace.calculators.mace_torchsim", types.SimpleNamespace(MaceTorchSimModel=FakeMace))
    (tmp_path / "model-00").mkdir()
    (tmp_path / "model-00" / f"{mace.MODEL_NAME}.model").touch()
    mace.load_mace_batched_ensemble(str(tmp_path), device="cpu")
    mace.load_mace_batched_ensemble(str(tmp_path), device="cpu", neighbor_backend="torchsim")
    assert built == [neighbor_search("auto"), None]
    with pytest.raises(ValueError, match="MACE neighbor_backend must be one of"):
        mace.load_mace_batched_ensemble(str(tmp_path), device="cpu", neighbor_backend="ase")


def test_mace_example_configuration_is_valid():
    example = Path(__file__).resolve().parents[1] / "examples" / "mace_fine_tuning"
    master = json.loads((example / "master_config.json").read_text())
    settings = fine_tune_settings(json.loads((example / "fine_tune_config.json").read_text()), str(example))
    assert settings["adapter"] == MACE and settings["n_models"] >= 2
    MaceFineTuner(settings).validate(master)
    sampler = json.loads((example / "mlmd_config.json").read_text())
    assert sampler["batched_calculator"] == "alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble"


def test_lineage_records_the_adapters_defaults(run):
    from alframework.ml_interfaces.fine_tuning import write_lineage

    (run / "models").mkdir()
    settings = fine_tune_settings({"fine_tune": dict(adapter=MACE, foundation_model=str(run / "foundation.model"),
                                                     E0s="foundation")})
    write_lineage(run / "models", settings, [str(run / "h5" / "data-0000.h5")])
    recorded = json.loads((run / "models" / fine_tuning.LINEAGE).read_text())["settings"]
    assert (recorded["E0s"], recorded["dtype"], recorded["max_num_epochs"]) == ("foundation", "float64", 6)
    assert recorded["replay_file"] is None and recorded["mace_options"]["ema_decay"] == 0.999


# --- HIPPYNN ----------------------------------------------------------------------------------------
# Real fine-tuning on CPU, from tiny ensembles that tests.helpers.hippynn trains.

HIPPYNN = "alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner"
QUICK = {"max_epochs": 2, "batch_size": 4, "eval_batch_size": 4, "termination_patience": 10}


@pytest.fixture(scope="module")
def pretrained(trained_ensemble):
    """Share the session's water ensemble. Each test writes its fine-tuned copies in its own directory."""
    return trained_ensemble


def water_labels(directory, count=16, scale=1.5, seed=3, stress=False):
    """Water whose energy surface differs from the pretrained one, so fine-tuning changes the model; with ``stress``,
    in a periodic 6 Angstrom cube with a Voigt ``stress`` near 1e-3 eV/Å³."""
    import h5py

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    coordinates = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])[None] \
        + rng.normal(0.0, 0.03, (count, 3, 3))
    with h5py.File(directory / "data-0000.h5", "w") as handle:
        group = handle.create_group("water")
        group["species"] = np.array(["O", "H", "H"], dtype="S")
        group["coordinates"] = coordinates
        group["energy"] = scale * (coordinates**2).sum(axis=(1, 2))
        group["forces"] = -2 * scale * coordinates
        group["_id"] = np.array([f"w{index}".encode() for index in range(count)])
        if stress:
            group["cell"] = np.tile(np.eye(3) * 6.0, (count, 1, 1))
            group["stress"] = 1e-3 * scale * (np.arange(1.0, 7.0) + rng.normal(0.0, 0.1, (count, 6)))
    return directory


def hippynn_tuner(source, **settings):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    block = {**dict(adapter=HIPPYNN, foundation_model=str(source), E0s="foundation", device="cpu",
                    learning_rate=1e-3, controller_options=QUICK), **settings}
    return HippynnFineTuner(fine_tune_settings({"fine_tune": block}))


def fine_tune_in_process(tmp_path, tuner, member=0, seed=0, count=16, stress=False):
    """Run one copy's training in this process, as the child process would."""
    from alframework.ml_interfaces.fine_tuning.hippynn import fine_tune_hippynn_member

    labels = water_labels(tmp_path / "h5", count=count, stress=stress)
    member_dir = tmp_path / "copy"
    fine_tune_hippynn_member(dict(source=str(tuner.source(member)), data=tuner.prepare_data(
        [str(labels / "data-0000.h5")], member_dir), member_dir=str(member_dir), seed=seed, device="cpu",
        settings=tuner.settings))
    assert tuner.member_complete(member_dir)
    return member_dir


@pytest.mark.slow
def test_hippynn_transfer_reads_the_selected_labels_even_when_the_old_columns_remain(tmp_path, pretrained):
    import h5py
    from alframework.ml_interfaces.fine_tuning.hippynn import fine_tune_hippynn_member
    from alframework.ml_interfaces.hippynn.compat import checkpoints

    path = water_labels(tmp_path / "h5") / "data-0000.h5"
    with h5py.File(path, "a") as handle:
        for key in ("energy", "forces"):
            handle["water/" + key + "_cc"] = handle["water/" + key][()]
            handle["water/" + key][:] = np.nan
    tuner = hippynn_tuner(pretrained, energy_key="energy_cc", force_key="forces_cc")
    member = tmp_path / "copy"
    fine_tune_hippynn_member(dict(source=str(tuner.source(0)), data=tuner.prepare_data([str(path)], member),
                                  member_dir=str(member), seed=0, device="cpu", settings=tuner.settings))
    modules = checkpoints().load_saved_tensors(str(member / "experiment_structure.pt"),
                                               str(member / "best_model.pt"), map_location="cpu")[0]["training_modules"]
    assert set(modules.evaluator.db_info["targets"]) == {"species", "energy_cc", "forces_cc"}
    assert {"energy_cc", "forces_cc"} <= {node.db_name for node in modules.model.nodes_to_compute}
    assert "Training complete" in (member / "training_log.txt").read_text()


def state(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.mark.hippynn_only
@pytest.mark.slow
def test_hippynn_round_fine_tunes_copies_that_alf_samplers_load(tmp_path, pretrained):
    torch = pytest.importorskip("torch")
    from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble, load_hippynn_batched_ensemble

    water_labels(tmp_path / "h5")
    config = {"fine_tune": dict(adapter=HIPPYNN, foundation_model=str(pretrained), n_models=2, device="cpu",
                                E0s="average", learning_rate=1e-3, controller_options=QUICK)}
    validate_fine_tune_config(config, {"properties_list": PROPERTIES})
    assert fine_tune(tmp_path, config, 1) == ([True, True], 1)

    root = tmp_path / "models" / "model-0001"
    lineage = json.loads((root / fine_tuning.LINEAGE).read_text())
    assert sorted(lineage["foundation_model_files"]) == [
        "model-00/best_checkpoint.pt", "model-00/experiment_structure.pt",
        "model-01/best_checkpoint.pt", "model-01/experiment_structure.pt"]
    assert lineage["package"] == "hippynn" and lineage["settings"]["E0s"] == "average"
    assert [json.loads((root / f"model-{m:02d}" / "fine_tune_args.json").read_text())["source"]
            for m in (0, 1)] == [str(pretrained / "model-00"), str(pretrained / "model-01")]
    for member in (0, 1):
        before, after = state(pretrained / f"model-{member:02d}" / "best_model.pt"), state(root / f"model-{member:02d}" / "best_model.pt")
        assert any(not torch.equal(before[key], after[key]) for key in before if before[key].is_floating_point())

    # The fine-tuned members reload through ALF's ASE and batched loaders, and the two agree member by member.
    calculators = HIPNN_ASE_load_ensemble(str(root), device="cpu")
    assert len(calculators) == 2
    energies, forces = load_hippynn_batched_ensemble(str(root), device="cpu").evaluate(
        torch.tensor(WATER.numbers), torch.tensor(WATER.positions), torch.zeros(1, 3, 3), [False] * 3, [3])
    assert energies.shape == (2, 1)
    for index, calculator in enumerate(calculators):
        atoms = WATER.copy()
        atoms.calc = calculator
        assert atoms.get_potential_energy() == pytest.approx(float(energies[index, 0]), abs=1e-4)
        np.testing.assert_allclose(atoms.get_forces(), forces[index].numpy(), atol=1e-4)


@pytest.fixture(scope="module")
def stress_pretrained(tmp_path_factory):
    """A tiny periodic HIPPYNN model trained on energies, forces and ``stress``."""
    pytest.importorskip("hippynn")
    from tests.helpers.hippynn import train_tiny_member

    return train_tiny_member(tmp_path_factory.mktemp("stress-pretrained"), cell=6.0, stress=True, epochs=1)


@pytest.mark.hippynn_only
@pytest.mark.slow
def test_hippynn_fine_tuning_keeps_training_a_model_on_its_stress(tmp_path, stress_pretrained, pretrained):
    torch = pytest.importorskip("torch")
    member_dir = fine_tune_in_process(tmp_path / "stress", hippynn_tuner(stress_pretrained, stress_key="stress"),
                                      stress=True)
    assert "StressMAE" in (member_dir / "training_log.txt").read_text()
    before, after = state(stress_pretrained / "best_model.pt"), state(member_dir / "best_model.pt")
    assert any(not torch.equal(before[key], after[key]) for key in before if before[key].is_floating_point())
    refusals = [(pretrained, "stress", "fine_tune.stress_key is 'stress', but this HIPPYNN model was trained "
                                       "without stress"),
                (stress_pretrained, None, "trained on stress stored as 'stress'.*set fine_tune.stress_key to 'stress'")]
    # Each is refused at startup, and again by a copy that starts anyway.
    master = {"properties_list": dict(PROPERTIES, stress=["stress", "system", 1.0])}
    hippynn_tuner(stress_pretrained, stress_key="stress").validate(master)
    for index, (source, key, message) in enumerate(refusals):
        with pytest.raises(ValueError, match=message):
            hippynn_tuner(source, stress_key=key).validate(master)
        with pytest.raises(ValueError, match=message):
            fine_tune_in_process(tmp_path / str(index), hippynn_tuner(source, stress_key=key), stress=True)


@pytest.mark.slow
def test_hippynn_fine_tuning_refuses_periodic_data_for_a_model_trained_without_a_cell(tmp_path, pretrained):
    with pytest.raises(ValueError, match="water frame 0 is periodic, but cell_key is not set.*start from a model trained"):
        fine_tune_in_process(tmp_path, hippynn_tuner(pretrained), stress=True)


def test_hippynn_fine_tuning_gives_labels_the_form_the_loss_reads():
    """As ALF's trainer does: energies per real atom, not per padded row, and quadrupoles as XX, YY, ZZ, XY, XZ, YZ
    without the trace."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from alframework.ml_interfaces.fine_tuning.hippynn import clean_arrays

    tensor = [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 10.0]]
    database = SimpleNamespace(remove_high_property=lambda *args, **kwargs: None, arr_dict={
        "species": torch.tensor([[8, 1, 1], [8, 1, 0]]), "energy": torch.tensor([-9.0, -8.0]),
        "moments": torch.tensor([tensor, tensor])})
    clean_arrays(database, {"inputs": ["species"], "targets": ["energy", "energyperatom", "moments"]},
                 hippynn_tuner("unused", quadrupole_key="moments").settings)
    torch.testing.assert_close(database.arr_dict["energyperatom"], torch.tensor([-3.0, -4.0]))
    torch.testing.assert_close(database.arr_dict["moments"], torch.tensor([[-4.0, -1.0, 5.0, 2.0, 3.0, 5.0]] * 2))


@pytest.mark.parametrize("option", [{"remove_high_energy_cut": 5.0}, {"remove_high_energy_std": 6.0}],
                         ids=["cut", "std"])
def test_hippynn_fine_tuning_filters_energies_by_what_the_elements_give(option):
    """A few large clusters aren't outliers for having more atoms, and a wrong label is one, though it lies among the
    total energies."""
    torch = pytest.importorskip("torch")
    Database = pytest.importorskip("hippynn.databases.database").Database
    from alframework.ml_interfaces.fine_tuning.hippynn import clean_arrays

    sizes = np.repeat([1, 2, 4], [40, 40, 2])
    species = np.array([([8, 1, 1] * size + [0] * 12)[:12] for size in sizes])
    energies = -2080.0 * sizes + np.random.default_rng(2).normal(0.0, 0.1, len(sizes))
    energies[50] += 30.0
    database = Database({"species": torch.as_tensor(species), "energy": torch.as_tensor(energies)[:, None]},
                        inputs=["species"], targets=["energy"], seed=1, quiet=True)
    clean_arrays(database, {"inputs": ["species"], "targets": ["energy"]}, hippynn_tuner("unused", **option).settings)
    assert sorted(set(range(82)) - set(database.arr_dict["indices"].tolist())) == [50]


def test_hippynn_source_is_one_model_or_each_member_in_turn(tmp_path):
    # Source selection and fingerprinting only need the files' names and bytes.
    for member in ("model-00", "model-01"):
        (tmp_path / member).mkdir()
        (tmp_path / member / "experiment_structure.pt").write_bytes(b"graph")
        (tmp_path / member / "best_checkpoint.pt").write_bytes(member.encode())
    single = hippynn_tuner(tmp_path / "model-01")
    assert [single.source(member) for member in range(3)] == [tmp_path / "model-01"] * 3
    ensemble = hippynn_tuner(tmp_path)
    assert [ensemble.source(member).name for member in range(3)] == ["model-00", "model-01", "model-00"]
    assert sorted(single.fingerprint()) == ["best_checkpoint.pt", "experiment_structure.pt"]


@pytest.mark.slow
def test_hippynn_frozen_nodes_keep_their_weights(tmp_path, pretrained):
    torch = pytest.importorskip("torch")
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    load_checkpoint = checkpoints().load_checkpoint

    from alframework.ml_interfaces.fine_tuning.hippynn import frozen_parameters

    member_dir = fine_tune_in_process(tmp_path, hippynn_tuner(pretrained, freeze=["hipnn"]))
    source = load_checkpoint(str(pretrained / "model-00" / "experiment_structure.pt"),
                             str(pretrained / "model-00" / "best_checkpoint.pt"), restart_db=False, map_location="cpu")
    frozen = set(frozen_parameters(source["training_modules"].model, ["hipnn"]))
    before, after = source["training_modules"].model.state_dict(), state(member_dir / "best_model.pt")
    assert frozen and all(torch.equal(before[name], after[name]) for name in frozen)
    assert any(not torch.equal(before[name], after[name]) for name in before
               if name not in frozen and before[name].is_floating_point()), "the energy head should still train"
    with pytest.raises(ValueError, match=r"'nonesuch' matches no parameters.*'henergy'"):
        frozen_parameters(source["training_modules"].model, ["nonesuch"])


@pytest.mark.slow
@pytest.mark.parametrize("E0s", ["foundation", "average"])
def test_hippynn_E0s_are_kept_or_refit(tmp_path, pretrained, E0s):
    torch = pytest.importorskip("torch")
    # Freeze the energy head, so only a refit can change its atomic energies.
    member_dir = fine_tune_in_process(tmp_path, hippynn_tuner(pretrained, E0s=E0s, freeze=["henergy"]))
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    load_checkpoint = checkpoints().load_checkpoint
    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes.targets import HEnergyNode

    model = load_checkpoint(str(pretrained / "model-00" / "experiment_structure.pt"),
                            str(pretrained / "model-00" / "best_checkpoint.pt"), restart_db=False,
                            map_location="cpu")["training_modules"].model
    henergy = find_unique_relative(model.nodes_to_compute, HEnergyNode)
    head = f"moddict.{model.names_dict[henergy]}."
    e0 = f"{head}layers.0.weight"  # The per-element energies.
    before, after = model.state_dict(), state(member_dir / "best_model.pt")
    assert torch.equal(before[e0], after[e0]) == (E0s == "foundation")
    # A refit changes only the atomic energies: the rest of the frozen head keeps its pretrained weights.
    readout = [name for name in before if name.startswith(head) and name != e0 and before[name].is_floating_point()]
    assert readout and all(torch.equal(before[name], after[name]) for name in readout)


def _pretrained_model(pretrained):
    from alframework.ml_interfaces.hippynn.compat import checkpoints

    return checkpoints().load_checkpoint(str(pretrained / "model-00" / "experiment_structure.pt"),
                                         str(pretrained / "model-00" / "best_checkpoint.pt"), restart_db=False,
                                         map_location="cpu")["training_modules"].model


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("ensemble", ["trained_ensemble", "trained_charge_ensemble"])
def test_hippynn_E0_refit_fits_only_the_labels_offset_from_the_model(request, ensemble):
    """Labels that are the model's own energies plus a per-element shift are matched exactly after the refit; a
    fit to their total energies would count the composition-linear part of the interaction energy twice. With
    charges, the model's own energies include the Coulomb energy."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from types import SimpleNamespace

    from hippynn.graphs import Predictor
    from alframework.ml_interfaces.fine_tuning.hippynn import refit_e0s

    model = _pretrained_model(request.getfixturevalue(ensemble))
    species = torch.tensor([[8, 1, 1], [1, 1, 0], [8, 8, 0], [8, 1, 0], [8, 1, 1]])
    coordinates = torch.tensor(WATER.positions, dtype=torch.float32).repeat(5, 1, 1)
    coordinates[1:4, 1, 0] += 0.3
    coordinates[4, 2, 1] += 0.1
    predictor = Predictor.from_graph(model)

    def predict():
        inputs = {node: {"species": species, "coordinates": coordinates}[node.db_name] for node in predictor.inputs}
        return predictor(node_values=inputs)["energy"].reshape(-1)

    shift = {1: -0.5, 8: -2.0}
    labels = predict() + torch.tensor([sum(shift.get(int(z), 0.0) for z in row) for row in species])
    database = SimpleNamespace(splits={"train": {"species": species, "coordinates": coordinates, "energy": labels}})
    settings = {"energy_key": "energy", "species_key": "species", "controller_options": {}}
    fitted = refit_e0s(model, database, settings, "cpu")
    np.testing.assert_allclose(fitted, [-0.5, -2.0], atol=1e-3)
    torch.testing.assert_close(predict(), labels, atol=1e-3, rtol=0)


@pytest.mark.slow
def test_hippynn_E0_refit_refuses_a_model_without_an_E0_term(pretrained):
    from types import SimpleNamespace

    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes.targets import HEnergyNode
    from alframework.ml_interfaces.fine_tuning.hippynn import refit_e0s

    model = _pretrained_model(pretrained)
    find_unique_relative(model.nodes_to_compute, HEnergyNode).torch_module.first_is_interacting = True
    with pytest.raises(ValueError, match="has no E0 term"):
        refit_e0s(model, SimpleNamespace(splits={}), {}, "cpu")


@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.slow
def test_hippynn_fine_tunes_a_hiphop_model_on_another_level_of_theory(tmp_path):
    pytest.importorskip("hippynn")
    from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_calculator
    from tests.helpers.hippynn import train_tiny_member

    source = train_tiny_member(tmp_path / "dft", "hiphop")
    member_dir = fine_tune_in_process(tmp_path, hippynn_tuner(source, E0s="average"))
    atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    atoms.calc = HIPNN_ASE_calculator(str(member_dir), energy_key="energy", device="cpu")
    assert np.isfinite(atoms.get_potential_energy()) and np.isfinite(atoms.get_forces()).all()
    assert "Shifted the atomic energies (E0s) to the labels" in (member_dir / "training_log.txt").read_text()


@pytest.mark.slow
def test_hippynn_uses_a_separate_test_set(tmp_path, pretrained, monkeypatch):
    from alframework.ml_interfaces.hippynn import interface as hippynn_interface

    used = []
    real = hippynn_interface.use_separate_test_set
    monkeypatch.setattr(hippynn_interface, "use_separate_test_set",
                        lambda database, directory, *args, **options: used.append(directory)
                        or real(database, directory, *args, **options))
    test_dir = water_labels(tmp_path / "qm_test", count=6, seed=9)
    fine_tune_in_process(tmp_path, hippynn_tuner(pretrained, h5_test_dir=str(test_dir)))
    assert used == [str(test_dir)]


@pytest.mark.slow
def test_hippynn_refuses_an_unknown_stopping_key(tmp_path, pretrained):
    with pytest.raises(ValueError, match=r"stopping_key 'Loss-Error' is not one of the model's validation losses, \['Loss'\]"):
        fine_tune_in_process(tmp_path, hippynn_tuner(pretrained, stopping_key="Loss-Error"))


@pytest.mark.slow
def test_hippynn_copy_with_nonfinite_parameters_fails(tmp_path, pretrained, monkeypatch):
    """HIPPYNN keeps a first epoch whose loss is NaN as the best one, and still logs that training completed."""
    import hippynn.experiment
    import torch

    def diverged(training_modules, **_):
        with torch.no_grad():
            next(p for p in training_modules.model.parameters() if p.is_floating_point()).fill_(float("nan"))

    monkeypatch.setattr(hippynn.experiment, "setup_and_train", diverged)
    with pytest.raises(RuntimeError, match="nonfinite model parameters"):
        fine_tune_in_process(tmp_path, hippynn_tuner(pretrained))


@pytest.mark.parametrize("settings, message", [
    (dict(E0s=None), "E0s is required"),
    (dict(E0s="estimated"), "E0s is required"),
    (dict(learning_rate=-1), "learning_rate"),
    (dict(valid_size=0), "valid_size"),
    (dict(valid_size=0.5, test_size=0.5), "sum to less than 1"),
    (dict(freeze="hipnn"), "freeze must be a list"),
    (dict(lora="yes"), "lora must be"),
    (dict(lora=True, lora_rank=0), "lora_rank"),
    (dict(lora=True, lora_alpha=0), "lora_alpha"),
    (dict(lora=True, lora_targets="hipnn"), "lora_targets"),
], ids=["no_E0s", "mace_E0s", "learning_rate", "valid_size", "split_sum", "freeze_string", "lora", "lora_rank", "lora_alpha",
        "lora_targets"])
def test_hippynn_fine_tuner_names_each_invalid_setting(tmp_path, settings, message):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    block = {**dict(adapter=HIPPYNN, foundation_model=str(tmp_path), E0s="foundation"), **settings}
    if block["E0s"] is None:
        del block["E0s"]
    with pytest.raises(ValueError, match=message):
        HippynnFineTuner(fine_tune_settings({"fine_tune": block}))


def test_hippynn_startup_check_finds_the_model_files(tmp_path):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    def check(master=None, **settings):
        block = {**dict(adapter=HIPPYNN, foundation_model=str(tmp_path / "source"), E0s="foundation"), **settings}
        HippynnFineTuner(fine_tune_settings({"fine_tune": block})).validate(master or {"properties_list": PROPERTIES})

    (tmp_path / "source" / "model-00").mkdir(parents=True)
    with pytest.raises(ValueError, match="neither a HIPPYNN model"):
        check()
    (tmp_path / "source" / "model-00" / "experiment_structure.pt").write_bytes(b"graph")
    with pytest.raises(ValueError, match="best_checkpoint.pt not found"):
        check()
    (tmp_path / "source" / "model-00" / "best_checkpoint.pt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="'gradients', which properties_list doesn't store"):
        check(force_key="gradients")
    with pytest.raises(ValueError, match="h5_test_dir not found"):
        check(h5_test_dir=str(tmp_path / "missing"))
    # Labels are read in eV, eV/Å and eV/Å³, as ALF's HIPPYNN trainer reads them, in the run and in a test set.
    with pytest.raises(ValueError, match=r"label_units\['energy'\] is 'kcal/mol'"):
        check({"properties_list": PROPERTIES, "label_units": {"energy": "kcal/mol"}})
    with pytest.raises(ValueError, match=r"label_units\['sigma'\] is 'GPa'.*eV/Å³"):
        check({"properties_list": STRESS_PROPERTIES, "label_units": {"sigma": "GPa"}}, stress_key="sigma")
    stressed = labeled("box", Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]], cell=[4.0, 4.5, 5.0], pbc=True))
    stressed.qm_results["stress"] = STRESS
    (tmp_path / "test").mkdir()
    store_current_data(str(tmp_path / "test" / "data-0000.h5"), [stressed], STRESS_PROPERTIES,
                       label_units={"sigma": "GPa"})
    with pytest.raises(ValueError, match="data-0000.h5: 'sigma' declares units 'GPa', but the trainer works in eV/Å³"):
        check({"properties_list": STRESS_PROPERTIES}, stress_key="sigma", h5_test_dir=str(tmp_path / "test"))
    # Every check above runs before the source is read, which takes hippynn.
    pytest.importorskip("hippynn")
    with pytest.raises(ValueError, match="model-00 doesn't hold a HIPPYNN checkpoint ALF can read in "
                                         "experiment_structure.pt and best_checkpoint.pt .*: UnpicklingError"):
        check()


def test_hippynn_reads_shards_in_place(tmp_path):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    tuner = HippynnFineTuner(fine_tune_settings({"fine_tune": dict(adapter=HIPPYNN, foundation_model="x",
                                                                    E0s="foundation")}))
    assert tuner.prepare_data([str(tmp_path / "h5" / "data-0000.h5"), str(tmp_path / "h5" / "seed.h5")], tmp_path) \
        == {"directory": str(tmp_path / "h5"), "files": ["data-0000.h5", "seed.h5"]}
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="share one directory"):
        tuner.prepare_data([str(tmp_path / "a" / "x.h5"), str(tmp_path / "b" / "y.h5")], tmp_path)
    with pytest.raises(ValueError, match="no labeled shards"):
        tuner.prepare_data([], tmp_path)


def test_hippynn_failure_reports_the_end_of_its_training_log(tmp_path, monkeypatch):
    import subprocess

    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    (tmp_path / "source").mkdir()
    for name in ("experiment_structure.pt", "best_checkpoint.pt"):
        (tmp_path / "source" / name).write_bytes(b"x")
    tuner = HippynnFineTuner(fine_tune_settings({"fine_tune": dict(adapter=HIPPYNN, foundation_model=str(tmp_path / "source"),
                                                                    E0s="foundation")}))

    def fails(command, cwd, env, stdout, stderr):
        (Path(cwd) / "training_log.txt").write_text("epoch 1\nTraceback\nRuntimeError: CUDA out of memory\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fails)
    member_dir = tmp_path / "copy"
    member_dir.mkdir()
    with pytest.raises(RuntimeError, match="exited with 1: epoch 1 | Traceback | RuntimeError: CUDA out of memory"):
        tuner.train_member({"directory": "h5", "files": []}, member_dir, 0, 0, "cpu", dict(os.environ))
    assert json.loads((member_dir / "fine_tune_args.json").read_text())["source"] == str(tmp_path / "source")
    assert not tuner.member_complete(member_dir), "a log without 'Training complete' and no best_model.pt"


@pytest.mark.slow
@pytest.mark.parametrize("module", [
    "fine_tuning",
    # Base also imports each adapter first in a fresh interpreter.
    pytest.param("fine_tuning.hippynn", marks=pytest.mark.base_only),
    pytest.param("fine_tuning.mace", marks=pytest.mark.base_only),
    pytest.param("fine_tuning.uma", marks=pytest.mark.base_only),
])
def test_fine_tuning_modules_import_without_their_model_packages(module):
    """A coordinator imports these to check its configuration, and needs no model package for that."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", f"""
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    assert name.split('.')[0] not in ('torch', 'hippynn', 'mace', 'fairchem', 'torch_sim'), name
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import alframework.ml_interfaces.{module}
from alframework.ml_interfaces.fine_tuning import hippynn, mace, uma
"""], check=True, capture_output=True)


@pytest.mark.slow
def test_hippynn_example_configuration_is_valid(tmp_path, pretrained):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    example = Path(__file__).resolve().parents[1] / "examples" / "fine_tuning"
    master = json.loads((example / "master_config.json").read_text())
    assert master["ML_task"] == "alframework.ml_interfaces.fine_tuning.fine_tune_ensemble_task"
    config = json.loads((example / "hippynn_config.json").read_text())
    # The initial sampling ensemble also supplies the weights for the first fine-tuning round.
    assert config["fine_tune"]["foundation_model"] == master["model_path"].format(0)
    # The startup check reads each member's structure, so the members are real.
    for member in ("model-00", "model-01"):
        (tmp_path / "models" / "model-0000" / member).mkdir(parents=True)
        for name in ("experiment_structure.pt", "best_checkpoint.pt"):
            shutil.copy(pretrained / member / name, tmp_path / "models" / "model-0000" / member / name)
    settings = fine_tune_settings(config, str(tmp_path))
    assert settings["adapter"] == HIPPYNN
    tuner = HippynnFineTuner(settings)
    tuner.validate(master)
    assert len(tuner.sources()) == 2


@pytest.mark.slow
@pytest.mark.parametrize("count", [3, 5], ids=["three", "five"])
def test_hippynn_fine_tunes_a_small_first_round(tmp_path, pretrained, count):
    """A 10% split of a few labels still holds out one each. Scoring 10% of the training split each epoch would
    score none, so that stops with a clear error unless fraction_train_eval asks for more."""
    with pytest.raises(ValueError, match="fraction_train_eval 0.1 selects none"):
        fine_tune_in_process(tmp_path / "default", hippynn_tuner(pretrained), count=count)
    tuner = hippynn_tuner(pretrained, controller_options={**QUICK, "fraction_train_eval": 1.0})
    member_dir = fine_tune_in_process(tmp_path / "all", tuner, count=count)
    log = (member_dir / "training_log.txt").read_text()
    assert "Training complete" in log


@pytest.mark.slow
def test_hippynn_refuses_too_few_labels(tmp_path, pretrained):
    with pytest.raises(ValueError, match="at least 3 labeled structures"):
        fine_tune_in_process(tmp_path, hippynn_tuner(pretrained), count=2)


def test_hippynn_copy_is_complete_only_with_its_model_and_a_finished_log(tmp_path):
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    tuner = HippynnFineTuner(fine_tune_settings({"fine_tune": dict(adapter=HIPPYNN, foundation_model="x",
                                                                    E0s="foundation")}))
    (tmp_path / "best_model.pt").write_bytes(b"weights")
    (tmp_path / "training_log.txt").write_text("Epoch 0\nEpoch 1\n")
    assert not tuner.member_complete(tmp_path), "stopped before HIPPYNN finished"
    (tmp_path / "training_log.txt").write_text("Epoch 0\nTraining complete.\n")
    assert tuner.member_complete(tmp_path)


@pytest.mark.slow
def test_hippynn_never_trains_or_freezes_integer_parameters(pretrained):
    pytest.importorskip("torch")
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    load_checkpoint = checkpoints().load_checkpoint

    from alframework.ml_interfaces.fine_tuning.hippynn import frozen_parameters, trainable_names

    model = load_checkpoint(str(pretrained / "model-00" / "experiment_structure.pt"),
                            str(pretrained / "model-00" / "best_checkpoint.pt"), restart_db=False,
                            map_location="cpu")["training_modules"].model
    integer = [name for name, parameter in model.named_parameters() if not parameter.is_floating_point()]
    assert integer and not set(integer) & set(trainable_names(model)), "the species map is a parameter, not a weight"
    with pytest.raises(ValueError, match="matches no parameters"):
        frozen_parameters(model, [integer[0]])


@pytest.mark.slow
def test_hippynn_names_what_the_shards_lack(tmp_path, pretrained):
    import h5py

    labels = water_labels(tmp_path / "h5")
    with h5py.File(labels / "data-0000.h5", "a") as handle:
        del handle["water"]["forces"]
    from alframework.ml_interfaces.fine_tuning.hippynn import fine_tune_hippynn_member

    tuner = hippynn_tuner(pretrained)
    with pytest.raises(ValueError, match=r"needs \['forces'\], which the shards lack"):
        fine_tune_hippynn_member(dict(source=str(tuner.source(0)), data=tuner.prepare_data(
            [str(labels / "data-0000.h5")], tmp_path / "copy"), member_dir=str(tmp_path / "copy"), seed=0,
            device="cpu", settings=tuner.settings))

# --- HIPPYNN LoRA -----------------------------------------------------------------------------------
# Low-rank factors on small random graphs: no training, only what LoRA changes.

def lora_graph(kind):
    """A small random HIPPYNN energy graph."""
    import torch
    from hippynn.graphs import GraphModule, inputs, networks, targets

    with torch.random.fork_rng():
        torch.manual_seed(2)
        species, positions = inputs.SpeciesNode("species"), inputs.PositionsNode("positions")
        net = getattr(networks, kind)("hipnn", (species, positions), module_kwargs={
            "possible_species": [0, 1, 8], "n_features": 6, "n_sensitivities": 4, "dist_soft_min": 0.5,
            "dist_soft_max": 2.5, "dist_hard_max": 3.0, "n_interaction_layers": 1, "n_atom_layers": 1})
        energy = targets.HEnergyNode("henergy", net).system_energy
        return GraphModule((species, positions), (energy,)).double().eval()


@pytest.fixture(params=["Hipnn", "HipHopnn"])
def lora_model(request):
    """A graph from ``lora_graph``, run with HIPPYNN's native kernels."""
    custom_kernels = pytest.importorskip("hippynn.custom_kernels")
    previous = custom_kernels.CUSTOM_KERNELS_ACTIVE
    custom_kernels.set_custom_kernels(False)
    try:
        yield lora_graph(request.param)
    finally:
        custom_kernels.set_custom_kernels(previous)


def lora_energy(graph):
    import torch

    return graph(torch.tensor([[8, 1, 1]]), torch.tensor(WATER.positions)[None])[0]


def trained_lora(graph):
    """``graph`` with LoRA factors whose B halves are no longer zero, as after training."""
    import torch
    from alframework.ml_interfaces.hippynn.lora import apply_lora

    apply_lora(graph, rank=2, alpha=1.0)
    with torch.no_grad():
        for name, parameter in graph.named_parameters():
            if name.endswith("_lora_B"):
                parameter.normal_(0.0, 0.1)
    return graph


@pytest.mark.real_model
def test_hippynn_lora_starts_as_the_pretrained_model(lora_model):
    import torch
    from alframework.ml_interfaces.hippynn.lora import apply_lora, lora_parameter_count

    before = lora_energy(lora_model)
    assert apply_lora(lora_model, rank=2, alpha=1.0) and lora_parameter_count(lora_model) > 0
    torch.testing.assert_close(lora_energy(lora_model), before)


@pytest.mark.real_model
def test_hippynn_lora_trains_only_the_energy_head_factors(lora_model):
    from alframework.ml_interfaces.hippynn.lora import apply_lora

    apply_lora(lora_model, rank=2, alpha=1.0)
    trainable = [n for n, p in lora_model.named_parameters() if p.requires_grad and p.is_floating_point()]
    network = [n for n in trainable if not n.endswith(("_lora_A", "_lora_B"))]
    head = tuple(f"moddict.{key}." for node, key in lora_model.names_dict.items() if node.name == "henergy")
    assert network and all(n.startswith(head) for n in network)
    assert not any(n.endswith("_lora_base") for n in trainable)


@pytest.mark.real_model
def test_hippynn_lora_survives_pickling(lora_model):
    import copy
    import io
    import torch

    changed = lora_energy(trained_lora(lora_model))
    buffer = io.BytesIO()
    torch.save(lora_model, buffer)
    buffer.seek(0)
    torch.testing.assert_close(lora_energy(torch.load(buffer, weights_only=False)), changed)
    torch.testing.assert_close(lora_energy(copy.deepcopy(lora_model)), changed)


@pytest.mark.real_model
def test_hippynn_lora_merge_keeps_predictions(lora_model):
    import torch
    from alframework.ml_interfaces.hippynn.lora import merge_lora

    before = lora_energy(lora_model)
    changed = lora_energy(trained_lora(lora_model))
    assert not torch.allclose(changed, before)
    assert merge_lora(lora_model) > 0 and not any("_lora_" in n for n, _ in lora_model.named_parameters())
    torch.testing.assert_close(lora_energy(lora_model), changed)


@pytest.mark.real_model
def test_hippynn_lora_refuses_unknown_targets(lora_model):
    from alframework.ml_interfaces.hippynn.lora import apply_lora

    with pytest.raises(ValueError, match="not nodes"):
        apply_lora(lora_model, targets=["nonesuch"])


# --- UMA --------------------------------------------------------------------------------------------
# fairchem isn't installed here; real UMA rounds run in a separate environment.

UMA = "alframework.ml_interfaces.fine_tuning.uma.UmaFineTuner"


def uma(tmp_path, **settings):
    from alframework.ml_interfaces.fine_tuning.uma import UmaFineTuner

    (tmp_path / "uma.pt").write_bytes(b"weights")
    block = {**dict(adapter=UMA, foundation_model=str(tmp_path / "uma.pt"), task="omol", E0s="average"), **settings}
    return UmaFineTuner(fine_tune_settings({"fine_tune": block}))


@pytest.mark.parametrize("settings, message", [
    (dict(task=None), "task is required"),
    (dict(task="omol25"), "task is required"),
    (dict(E0s=None), "E0s is required"),
    (dict(E0s="estimated"), "E0s is required"),
    (dict(epochs=None), "exactly one of fine_tune.epochs and fine_tune.steps"),
    (dict(steps=10), "exactly one of fine_tune.epochs and fine_tune.steps"),
    (dict(batch_size=0), "batch_size"),
    (dict(lr=0), "lr must be a finite positive number"),
    (dict(valid_fraction=1.5), "valid_fraction"),
    (dict(ema_decay=1), "ema_decay must be at least 0 and below 1"),
    (dict(freeze_backbone="true"), "freeze_backbone must be a boolean"),
    (dict(lora_rank=0), "lora_rank must be a positive integer"),
    (dict(ntk={}), "NTK requires freeze_backbone or lora"),
    (dict(lora=True, ntk={"sketch_dim": 0}), "sketch_dim must be a positive integer"),
    (dict(stress_coefficient=0), "stress_coefficient must be a finite positive number"),
    (dict(stress_dataset="stress"), "fine_tune.task 'omol' was trained on nonperiodic structures, which have no"),
], ids=["no_task", "bad_task", "no_E0s", "mace_E0s", "neither", "both", "batch_size", "lr", "valid_fraction", "ema_decay",
        "freeze_type", "lora_rank", "ntk_full", "ntk_sketch", "stress_coefficient", "omol_stress"])
def test_uma_fine_tuner_names_each_invalid_setting(tmp_path, settings, message):
    from alframework.ml_interfaces.fine_tuning.uma import UmaFineTuner

    block = {**dict(adapter=UMA, foundation_model="x", task="omol", E0s="average"), **settings}
    for key in [key for key, value in block.items() if value is None and key in ("task", "E0s")]:
        del block[key]
    with pytest.raises(ValueError, match=message):
        UmaFineTuner(fine_tune_settings({"fine_tune": block}))


@pytest.mark.parametrize("task", ["omol", "omat", "odac", "oc20", "oc25", "omc"])
def test_uma_accepts_head_only_lora_and_ntk_for_every_task(tmp_path, task):
    for settings in (dict(freeze_backbone=True), dict(lora=True), dict(freeze_backbone=True, ntk={}),
                     dict(lora=True, ntk={"sketch_dim": 8})):
        assert uma(tmp_path, task=task, **settings).settings["task"] == task


def _ntk_tuner(name, tmp_path, ntk):
    if name == "mace":
        return mace(tmp_path, ntk=ntk)
    if name == "uma":
        return uma(tmp_path, freeze_backbone=True, ntk=ntk)
    return hippynn_tuner(tmp_path, ntk=ntk)


@pytest.mark.parametrize("name", ["mace", "uma", "hippynn"])
def test_every_fine_tuner_reads_ntk_rows_the_same_way(tmp_path, name):
    """fine_tune.ntk.rows chooses the basis rows, and so the rows each adaptive pick adds, for every fine-tuner."""
    from alframework.ml_interfaces.fine_tuning import ntk_estimator_options

    default = _ntk_tuner(name, tmp_path, {}).settings["ntk"]
    assert default["rows"] == ["energy", "forces"] and default["force_scale"] == 0.1
    energy = _ntk_tuner(name, tmp_path, {"rows": ["energy"], "energy_scale": 0.02}).settings["ntk"]
    assert energy["rows"] == ["energy"] and energy["force_scale"] is None
    assert _ntk_tuner(name, tmp_path, energy).settings["ntk"] == energy
    assert "rows" not in ntk_estimator_options(energy) and ntk_estimator_options(energy)["force_scale"] is None
    for ntk, message in (({"rows": ["energy", "forces", "hessian"]}, r'must be \["energy"\] or'),
                         ({"rows": ["energy"], "hessian_scale": 1.0}, "takes settings from"),
                         ({"rows": ["forces"]}, r'must be \["energy"\] or'),
                         ({"rows": "energy"}, "list of distinct row kinds"),
                         ({"rows": ["energy"], "force_scale": 0.1}, "applies only when"),
                         ({"force_scale": None}, r"fine_tune\.ntk\.force_scale.*positive.*None"),
                         ({"rows": ["energy", "forces"], "force_scale": None}, "force_scale must be a finite positive"),
                         ({"rows": ["energy", "forces"], "force_scale": 0}, "force_scale must be a finite positive number")):
        with pytest.raises(ValueError, match=message):
            _ntk_tuner(name, tmp_path, ntk)


def test_uma_startup_check_names_a_missing_force_dataset_or_checkpoint(tmp_path):
    uma(tmp_path).validate({"properties_list": PROPERTIES})
    with pytest.raises(ValueError, match="fine_tune.forces_dataset"):
        uma(tmp_path).validate({"properties_list": {"energy": ["energy", "system", 27.2],
                                                    "forces": ["gradients", "atomic", 51.4]}})
    with pytest.raises(ValueError, match="checkpoint file"):
        uma(tmp_path, foundation_model=str(tmp_path)).validate({"properties_list": PROPERTIES})
    uma(tmp_path, task="omat", stress_dataset="sigma").validate({"properties_list": STRESS_PROPERTIES})
    with pytest.raises(ValueError, match="fine_tune.stress_dataset is 'stress', but properties_list stores no stress"):
        uma(tmp_path, task="omat", stress_dataset="stress").validate({"properties_list": STRESS_PROPERTIES})
    with pytest.raises(ValueError, match=r"label_units\['sigma'\] is 'GPa'.*eV/Å³"):
        uma(tmp_path, task="omat", stress_dataset="sigma").validate({"properties_list": STRESS_PROPERTIES,
                                                                     "label_units": {"sigma": "GPa"}})


@pytest.mark.parametrize("family", ["mace", "uma"])
def test_fine_tuning_accepts_gpu4pyscf_ground_state_storage_names(tmp_path, family):
    from alframework.qm_interfaces.pyscf.gpu4pyscf import validate_gpu4pyscf_properties

    properties = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}
    validate_gpu4pyscf_properties(properties, nroots=0)
    adapter = mace(tmp_path) if family == "mace" else uma(tmp_path)
    adapter.validate({"properties_list": properties})
    with pytest.raises(ValueError, match="forces_dataset"):
        adapter.validate({"properties_list": {**properties, "F0": ["other_forces", "atomic", 1.0]}})


def test_uma_defaults_follow_fairchems_template(tmp_path):
    settings = uma(tmp_path).settings
    assert (settings["epochs"], settings["steps"], settings["batch_size"], settings["lr"]) == (1, None, 2, 4e-4)
    assert (settings["weight_decay"], settings["max_neighbors"]) == (1e-3, 300)


@pytest.mark.parametrize("length, frames, steps", [
    (dict(epochs=1), 90, 45), (dict(epochs=3), 299, 450), (dict(epochs=None, steps=60), 5000, 60),
    (dict(epochs=20), 2000, 20000)])
def test_a_uma_copy_s_averaged_weights_forget_the_model_after_the_first_step(tmp_path, length, frames, steps):
    """Its output head is still nearly random. A weight average with decay d keeps d ** (steps - 1) of it."""
    from alframework.ml_interfaces.fine_tuning.uma import ema_decay, training_config

    settings = uma(tmp_path, **length).settings
    decay = ema_decay(settings, frames)
    assert 0 < decay <= 0.999 and decay ** (steps - 1) < 1e-3
    assert ema_decay(dict(settings, ema_decay=0.99), frames) == 0.99
    config = training_config(dict(settings, ema_decay=decay), tmp_path / "train", tmp_path / "valid", [0.0] * 100,
                             1.0, tmp_path / "runs", 0, "cpu")
    assert config["runner"]["train_eval_unit"]["ema_decay"] == decay


def test_uma_training_config_follows_fairchems_template(tmp_path):
    from alframework.ml_interfaces.fine_tuning.uma import training_config

    tuner = uma(tmp_path, task="omat", steps=8, epochs=None, lr=1e-4)
    config = training_config(tuner.settings, tmp_path / "train", tmp_path / "valid", [0.5] * 100, 1.3,
                             tmp_path / "runs", 7, "cpu")
    job = config["job"]
    assert (job["device_type"], job["seed"], job["timestamp_id"], job["run_dir"]) == ("CPU", 7, "copy", str(tmp_path / "runs"))
    assert job["logger"] is None and job["scheduler"]["mode"] == "LOCAL"
    model = config["runner"]["train_eval_unit"]["model"]
    assert model["checkpoint_location"] == str(tmp_path / "uma.pt"), "a local file, so nothing downloads"
    assert (config["epochs"], config["steps"], config["lr"]) == (None, 8, 1e-4)
    data = config["data"]
    assert data["dataset_name"] == "omat" and data["elem_refs"] == [0.5] * 100 and data["normalizer_rmsd"] == 1.3
    assert data["train_dataset"]["splits"]["train"]["src"] == str(tmp_path / "train")
    assert data["train_dataset"]["a2g_args"] == {"r_data_keys": ["spin", "charge"]}
    assert data["regress_stress"] is False and [task["name"] for task in data["tasks_list"]] == ["energy", "forces"]
    assert config["train_dataset"]["dataset_configs"] == {"omat": "${data.train_dataset}"}
    samplers = [config[key]["batch_sampler_fn"]["seed"] for key in ("train_dataloader", "eval_dataloader")]
    assert samplers == [7, 7]
    json.dumps(config)  # Written as JSON, which Hydra reads as YAML.

    # With stress_dataset, as fairchem's energy, force and stress template: the head regresses stress, with its loss.
    stress = training_config(uma(tmp_path, task="omat", stress_dataset="sigma", stress_coefficient=3.0).settings,
                             tmp_path / "train", tmp_path / "valid", [0.5] * 100, 1.3, tmp_path / "runs", 7,
                             "cpu")["data"]
    assert stress["regress_stress"] is True
    assert [task["name"] for task in stress["tasks_list"]] == ["energy", "forces", "stress"]
    task = stress["tasks_list"][2]
    assert (task["level"], task["property"], task["out_spec"]["dim"]) == ("system", "stress", [1, 9])
    assert task["loss_fn"]["loss_fn"]["_target_"] == "fairchem.core.modules.loss.MAELoss"
    assert (task["loss_fn"]["coefficient"], task["datasets"]) == (3.0, ["${data.dataset_name}"])


@pytest.mark.parametrize("lora", [False, True])
def test_uma_train_config_freezes_backbone_and_selects_lora_initializer(tmp_path, lora):
    from alframework.ml_interfaces.fine_tuning.uma import training_config

    settings = uma(tmp_path, freeze_backbone=not lora, lora=lora, ntk={"sketch_dim": 16}).settings
    config = training_config(settings, tmp_path / "train", tmp_path / "valid", [0.0] * 100, 1.0,
                             tmp_path / "runs", 0, "cpu")
    model = config["runner"]["train_eval_unit"]["model"]
    assert model["overrides"]["freeze_backbone"] is True
    assert model["_target_"].endswith("initialize_lora_model" if lora else "initialize_finetuning_model")
    assert settings["ntk"]["sketch_dim"] == 16
    if lora:
        assert (model["rank"], model["alpha"]) == (4, 1.0)


@pytest.mark.parametrize("task, expected", [("omol", [(0, 1), (1, 2)]), ("oc25", [(0, 0), (0, 0)])])
def test_uma_training_database_matches_the_samplers_charge_and_spin(tmp_path, task, expected):
    pytest.importorskip("fairchem.core")
    import torch
    from ase.build import molecule
    from fairchem.core.calculate.torchsim_interface import _simstate_to_atomicdata_batch
    from fairchem.core.datasets import AseDBDataset

    from alframework.ml_interfaces.fine_tuning import ENERGY_KEY, FORCES_KEY
    from alframework.ml_interfaces.fine_tuning.uma import write_database
    from alframework.ml_interfaces.torchsim_ensemble import packed_state

    frames = []
    for info in ({}, {"charge": 1, "spin": 2}):  # The second as a labeler's shard records it.
        atoms = molecule("H2O")
        atoms.info.update(info, **{ENERGY_KEY: -1.0})
        atoms.arrays[FORCES_KEY] = np.zeros((3, 3))
        frames.append(atoms)
    write_database(tmp_path, frames, task)
    dataset = AseDBDataset(dict(src=str(tmp_path), a2g_args={"r_data_keys": ["spin", "charge"]}))
    assert [(int(dataset[i].charge), int(dataset[i].spin)) for i in range(len(dataset))] == expected
    if task != "omol":
        # A stress label reaches fairchem as its 3x3 tensor, from ASE's Voigt order.
        from alframework.ml_interfaces.fine_tuning import STRESS_KEY

        box = frames[0].copy()
        box.set_cell([6.0, 6.5, 7.0])
        box.pbc = True
        box.info[STRESS_KEY] = STRESS
        write_database(tmp_path / "stress", [box], task)
        stressed = AseDBDataset(dict(src=str(tmp_path / "stress"), a2g_args={"r_data_keys": ["spin", "charge"]}))[0]
        expected_tensor = [[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]]
        np.testing.assert_allclose(stressed.stress.numpy().reshape(3, 3), np.array(expected_tensor) * 1e-3)
    if task != "omol":
        # The batched UMA sampler passes no charge or spin for these tasks, so fairchem uses 0 and 0 there too.
        atoms = frames[0]
        state = packed_state(torch.tensor(atoms.numbers), torch.tensor(atoms.positions), torch.zeros((1, 3, 3)),
                             torch.zeros(3, dtype=torch.bool), [len(atoms)], device="cpu", dtype=torch.float32)
        sampled = _simstate_to_atomicdata_batch(state, task)
        assert (int(sampled.charge[0]), int(sampled.spin[0])) == expected[0]


@pytest.mark.real_model
@pytest.mark.slow
@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_uma_fine_tunes_a_tiny_checkpoint_on_stress(tmp_path, lora):
    """One small real fairchem run, from a tiny random UMA, in full or through ALF's LoRA model: it trains the stress
    task ALF adds, and the copy keeps it. Over so few steps the averaged weights, which the sampler loads, are the
    trained ones."""
    pytest.importorskip("fairchem.core")
    import torch

    from alframework.ml_interfaces.fine_tuning.uma import MODEL_NAME, UmaFineTuner, fine_tune_uma_member
    from tests.helpers.uma import tiny_uma_member

    shards = stressed_crystals(tmp_path / "h5", "Cu", ("fcc", 3.6))
    source = tiny_uma_member(tmp_path / "source", "omat", [Atoms("Cu", cell=[3.0] * 3, pbc=True)])
    tuner = UmaFineTuner(fine_tune_settings({"fine_tune": dict(
        adapter=UMA, foundation_model=str(source / MODEL_NAME), task="omat", E0s="average", device="cpu",
        valid_fraction=0.3, stress_dataset="sigma", lora=lora)}))
    tuner.validate({"properties_list": STRESS_PROPERTIES})
    member = tmp_path / "copy"
    member.mkdir()
    fine_tune_uma_member(dict(shards=shards, member_dir=str(member), seed=0, device="cpu", settings=tuner.settings))
    assert tuner.member_complete(member)
    checkpoint = torch.load(member / MODEL_NAME, map_location="cpu", weights_only=False)
    assert [task["name"] for task in checkpoint.tasks_config] == ["energy", "forces", "stress"]
    assert checkpoint.model_config["backbone"]["regress_stress"] is True
    assert checkpoint.ema_state_dict["n_averaged"] > 1
    for name, trained in checkpoint.model_state_dict.items():
        torch.testing.assert_close(checkpoint.ema_state_dict[f"module.{name}"], trained)


def test_uma_splits_differ_by_seed_and_keep_one_structure_aside():
    from alframework.ml_interfaces.fine_tuning import uma

    def split(count, fraction, seed):
        parts = uma.split([Atoms("H", info={"frame": index}) for index in range(count)], fraction, seed=seed)
        return [[atoms.info["frame"] for atoms in part] for part in parts]

    train, valid = split(10, 0.1, seed=0)
    assert len(valid) == 1 and sorted(train + valid) == list(range(10))
    assert split(10, 0.3, seed=0)[1] != split(10, 0.3, seed=1)[1]
    assert split(2, 0.1, seed=0)[1] and split(2, 0.9, seed=0)[0], "two labels still train"
    with pytest.raises(ValueError, match="at least 2"):
        split(1, 0.1, seed=0)


def test_uma_refit_references_are_least_squares_per_element():
    from ase.build import molecule
    from ase.calculators.singlepoint import SinglePointCalculator

    from alframework.ml_interfaces.fine_tuning.uma import fitted_references

    frames = []
    for name in ("H2O", "H2", "O2"):
        atoms = molecule(name)
        energy = -13.6 * (atoms.numbers == 1).sum() - 2042.0 * (atoms.numbers == 8).sum()
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=np.full((len(atoms), 3), 0.5))
        frames.append(atoms)
    references, force_rms = fitted_references(frames)
    assert references[1] == pytest.approx(-13.6) and references[8] == pytest.approx(-2042.0)
    assert force_rms == pytest.approx(0.5)


def test_uma_refuses_a_zero_normalization_scale_from_force_free_frames():
    """fairchem divides the targets by the force RMS, so frames whose forces are all zero would give NaN."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from alframework.ml_interfaces.fine_tuning.uma import fitted_references

    frames = []
    for symbol, energy in (("H", -13.6), ("O", -2042.0), ("H", -13.6)):
        atoms = Atoms(symbol, positions=[[0, 0, 0]])
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=np.zeros((1, 3)))
        frames.append(atoms)
    with pytest.raises(ValueError, match="3 training frames give 0.0 eV/Angstrom.*E0s 'foundation'"):
        fitted_references(frames)


def test_uma_keeps_the_checkpoints_own_references(tmp_path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from alframework.ml_interfaces.fine_tuning.uma import checkpoint_references

    references = [float(value) for value in range(100)]
    checkpoint = SimpleNamespace(tasks_config=[
        {"name": "omat_energy", "element_references": {"element_references": {"_args_": [[0.0] * 100]}},
         "normalizer": {"rmsd": 2.0}},
        {"name": "omol_energy", "element_references": {"element_references": {"_args_": [references]}},
         "normalizer": {"rmsd": 1.342}}])
    torch.save(checkpoint, tmp_path / "uma.pt")
    assert checkpoint_references(tmp_path / "uma.pt", "omol") == (references, 1.342)
    with pytest.raises(ValueError, match="no reference energies for task 'odac'"):
        checkpoint_references(tmp_path / "uma.pt", "odac")
    checkpoint.tasks_config[1]["normalizer"]["rmsd"] = 0.0
    torch.save(checkpoint, tmp_path / "uma.pt")
    with pytest.raises(ValueError, match="energy normalizer of 0.0 for task 'omol'"):
        checkpoint_references(tmp_path / "uma.pt", "omol")


def test_uma_reads_charge_and_spin_from_the_shards(tmp_path):
    from alframework.tools.data_shards import store_current_data

    hydroxide = Atoms("OH", positions=[[0, 0, 0], [0.97, 0, 0]])
    anion, plain = labeled("anion", hydroxide), labeled("plain", hydroxide)
    anion.update_metadata({"charge": -1})
    store_current_data(str(tmp_path / "data-0000.h5"), [anion, plain], PROPERTIES)
    store_current_data(str(tmp_path / "data-0001.h5"), [labeled("water")], PROPERTIES)
    frames = shard_atoms([str(tmp_path / "data-0000.h5"), str(tmp_path / "data-0001.h5")])
    assert [(frame.info.get("charge"), frame.info.get("spin")) for frame in frames] == [(-1, 1), (0, 1), (None, None)]


def test_uma_copy_runs_fairchem_in_a_child_and_reports_its_failure(tmp_path, monkeypatch):
    import subprocess

    tuner = uma(tmp_path)
    member_dir = tmp_path / "copy"
    member_dir.mkdir()
    calls = []

    def fails(command, cwd, env, stdout, stderr):
        calls.append(command)
        stdout.write("Fine-tuning UMA task omol\nTraceback\nRuntimeError: out of memory\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fails)
    with pytest.raises(RuntimeError, match="exited with 1: Fine-tuning UMA task omol | Traceback | RuntimeError: out of memory"):
        tuner.train_member(tuner.prepare_data(["a.h5"], member_dir), member_dir, 0, 5, "cpu", dict(os.environ))
    assert calls[0][1:3] == ["-m", "alframework.ml_interfaces.fine_tuning.uma"]
    arguments = json.loads((member_dir / "fine_tune_args.json").read_text())
    assert (arguments["seed"], arguments["device"], arguments["shards"]) == (5, "cpu", ["a.h5"])
    assert not tuner.member_complete(member_dir)
    (member_dir / "uma.pt").write_bytes(b"weights")
    assert tuner.member_complete(member_dir)
    with pytest.raises(ValueError, match="no labeled shards"):
        tuner.prepare_data([], member_dir)


def test_uma_loader_needs_the_fine_tuning_task():
    from alframework.ml_interfaces.fine_tuning.uma import load_uma_batched_ensemble

    with pytest.raises(ValueError, match="needs the task the copies were fine-tuned on"):
        load_uma_batched_ensemble("models/model-0000", task=None)


def test_uma_example_configuration_is_valid(tmp_path):
    from alframework.ml_interfaces.fine_tuning.uma import UmaFineTuner

    example = Path(__file__).resolve().parents[1] / "examples" / "uma_fine_tuning"
    master = json.loads((example / "master_config.json").read_text())
    config = json.loads((example / "fine_tune_config.json").read_text())
    checkpoint = tmp_path / config["fine_tune"]["foundation_model"]  # Where hf download puts it.
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    tuner = UmaFineTuner(fine_tune_settings(config, str(tmp_path)))
    tuner.validate(master)
    sampler = json.loads((example / "mlmd_config.json").read_text())
    assert sampler["batched_calculator"] == "alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble"
    assert sampler["batched_calculator_options"]["task"] == tuner.settings["task"]


@pytest.mark.slow
def test_hippynn_lora_trains_only_low_rank_factors_and_heads_and_loads_everywhere(tmp_path, pretrained):
    torch = pytest.importorskip("torch")
    from alframework.ml_interfaces.hippynn.compat import checkpoints
    from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble, load_hippynn_batched_ensemble
    from alframework.ml_interfaces.hippynn.lora import merge_lora
    from alframework.ml_interfaces.hippynn.ntk import EnergyForceNTK
    load_checkpoint = checkpoints().load_checkpoint

    member_dir = fine_tune_in_process(tmp_path, hippynn_tuner(pretrained, lora=True, lora_rank=2))
    assert "low-rank parameters" in (member_dir / "training_log.txt").read_text()
    source = load_checkpoint(str(pretrained / "model-00" / "experiment_structure.pt"),
                             str(pretrained / "model-00" / "best_checkpoint.pt"), restart_db=False,
                             map_location="cpu")["training_modules"].model.state_dict()
    tuned = state(member_dir / "best_model.pt")
    bases = {name: value for name, value in tuned.items() if name.endswith("_lora_base")}
    assert bases, "LoRA should adapt the network's weights"
    for name, value in bases.items():
        # The pretrained weights stay frozen as the base of each update.
        torch.testing.assert_close(value, source[name[:-len("_lora_base")]])
    assert any(not torch.equal(tuned[name], torch.zeros_like(tuned[name])) for name in tuned if name.endswith("_lora_B"))
    # ALF's checkpoint loader reads the adapted copy.
    model = load_checkpoint(str(member_dir / "experiment_structure.pt"), str(member_dir / "best_checkpoint.pt"),
                            restart_db=False, map_location="cpu")["training_modules"].model
    trainable = {name for name, p in model.named_parameters() if p.requires_grad and p.is_floating_point()}
    assert any(n.endswith(("_lora_A", "_lora_B")) for n in trainable)
    assert not any(n.endswith("_lora_base") for n in trainable)
    network = [n for n in trainable if not n.endswith(("_lora_A", "_lora_B"))]
    assert network and all("henergy" in n or "moddict" in n for n in network)
    # So do ALF's ASE and batched ensemble loaders, and they agree.
    ensemble = tmp_path / "ensemble"
    shutil.copytree(member_dir, ensemble / "model-00")
    [calculator] = HIPNN_ASE_load_ensemble(str(ensemble), device="cpu")
    energies, forces = load_hippynn_batched_ensemble(str(ensemble), device="cpu").evaluate(
        torch.tensor(WATER.numbers), torch.tensor(WATER.positions), torch.zeros(1, 3, 3), [False] * 3, [3])
    atoms = WATER.copy()
    atoms.calc = calculator
    assert atoms.get_potential_energy() == pytest.approx(float(energies[0, 0]), abs=1e-4)
    np.testing.assert_allclose(atoms.get_forces(), forces[0].numpy(), atol=1e-4)
    # NTK on the adapted copy linearizes in the LoRA factors and heads only.
    from hippynn.graphs import GraphModule
    from alframework.ml_interfaces.hippynn.interface import _target
    graph = GraphModule(model.input_nodes, [_target(model, "energy")]).double()
    estimator = EnergyForceNTK(graph, [WATER.copy()], energy_scale=0.05, force_scale=0.1, sketch_dim=8)
    names = list(estimator.adapter.live_parameters())
    assert any(name.endswith(("_lora_A", "_lora_B")) for name in names)
    assert not any(n.endswith("_lora_base") for n in names)
    assert np.isfinite(float(estimator.predict(WATER.copy(), hessian_probes=2)["hessian_rms_uncertainty"][0]))
    # Merging (in place, so last) folds the factors in and keeps the predictions.
    graph = GraphModule(model.input_nodes, [_target(model, "energy")]).double()
    from hippynn.graphs.nodes.inputs import SpeciesNode
    species, coordinates = torch.tensor([[8, 1, 1]]), torch.tensor(WATER.positions, dtype=torch.float64)[None]
    arguments = [species if isinstance(node, SpeciesNode) else coordinates for node in graph.input_nodes]
    before = graph(*arguments)[0]
    merged = merge_lora(graph)
    assert merged > 0 and not any("_lora_" in name for name, _ in graph.named_parameters())
    torch.testing.assert_close(graph(*arguments)[0], before)


@pytest.fixture(scope="module")
def ntk_training(tmp_path_factory, device):
    """The NTK rows only affect the basis fit. Share the filtered training data and checkpoint per device."""
    import subprocess
    from types import SimpleNamespace

    h5py = pytest.importorskip("h5py")
    require_engine("torchsim")
    from alframework.ml_interfaces.hippynn.ntk_basis import CHECKPOINT_FILES, MANIFEST_FILE

    directory = tmp_path_factory.mktemp("ntk-training")
    labels = water_labels(directory / "h5") / "data-0000.h5"
    with h5py.File(labels, "r+") as handle:
        handle["water/forces"][0] = 1000.0
    checkpoint = directory / "checkpoint"

    def train_once(command, cwd, **kwargs):
        if checkpoint.exists():
            shutil.copytree(checkpoint, cwd, dirs_exist_ok=True)
            return subprocess.CompletedProcess(command, 0)
        result = subprocess.run(command, cwd=cwd, **kwargs)
        if result.returncode == 0:
            checkpoint.mkdir()
            for name in (*CHECKPOINT_FILES, MANIFEST_FILE, "training_log.txt"):
                shutil.copy(Path(cwd) / name, checkpoint)
        return result

    return labels, SimpleNamespace(run=train_once, STDOUT=subprocess.STDOUT)


@pytest.mark.slow
@pytest.mark.parametrize("rows", [None, ["energy"]], ids=["energy_forces", "energy"])
@pytest.mark.parametrize("device", list(dict.fromkeys(("cpu", os.environ.get("ALF_TEST_NTK_DEVICE", "cpu")))),
                         scope="module")
def test_hippynn_fine_tune_prepares_single_member_ntk(tmp_path, pretrained, device, rows, ntk_training, monkeypatch):
    torch = pytest.importorskip("torch")
    from alframework.ml_interfaces.fine_tuning import hippynn
    from alframework.ml_interfaces.hippynn.ntk_basis import BASIS_FILE, MANIFEST_FILE, load_hippynn_ground_state_ntk
    from alframework.samplers.batched_mlmd import sample_trajectories

    labels, training = ntk_training
    ntk = {"sketch_dim": 8} if rows is None else {"sketch_dim": 8, "rows": rows}
    tuner = hippynn_tuner(pretrained, lora=True, lora_rank=2, ntk=ntk, remove_high_forces_cut=100.0)
    root = tmp_path / "fitted"
    member = root / "model-00"
    # Only the training child is shared. run_ntk_fit launches a real basis fit for each case.
    monkeypatch.setattr(hippynn, "subprocess", training)
    assert fine_tuning.fine_tune_member(tuner.settings, [str(labels)], member, 0, device)
    manifest = json.loads((member / MANIFEST_FILE).read_text())
    # 15 labels survive the force cut; 10% of them, rounded, is 2 each for validation and testing.
    assert manifest["training_structure_count"] == 11
    assert 0 not in manifest["files"][0]["groups"][0]["rows"]
    fit_device = "cpu" if device == "cpu" else "cuda:0"
    assert f'"device": "{fit_device}"' in (member / "ntk_fit.log").read_text()
    evaluator = load_hippynn_ground_state_ntk(root, device, force_score="selected", ntk_engine="reverse",
                                              hippynn_kernel=False)
    estimator = evaluator.estimator
    assert estimator.engine == "reverse" and estimator.training_structure_count == 11
    assert evaluator.ntk_pick_kinds == (("energy", "forces") if rows is None else ("energy",))
    assert estimator.device == torch.device(device) and evaluator.n_models == 1
    assert any(name.endswith("_lora_B") for name in estimator.adapter.live_parameters())
    name = "ntk_force_selected_max"
    config = {
        "driver": {"engine": "torchsim"}, "dt": 0.25, "maxt": 0.002, "Ncheck": 2,
        "min_time": 0.0005, "distcut": 0.3, "metadata_files": "none", "random_seed": 7,
        "srt_temp": [300., 300.], "end_temp": [300., 300.], "amp_temp": [0., 0.], "per_temp": [1., 1.],
        "amp_dens": None, "per_dens": None, "end_dens": None,
        "acquisition": {"force_atoms": {"indices": [0, 2]},
                        "terms": {name: {"uncertainty": name, "cutoff": 1e-12}},
                        "eligibility": [name], "strategy": "largest"},
    }
    atoms = WATER.copy()
    [sample] = sample_trajectories([MoleculesObject(atoms, "mol-0000-0000000000")], evaluator, config, device=device)
    metadata = sample.get_metadata()
    assert metadata["trajectory_outcome"] == "eligible", metadata.get("sampling_error", metadata)
    structure = estimator.structure_from_atoms(sample.get_atoms())
    expected = estimator.score_forces(structure, atom_indices=[0, 2])["force_uncertainty_score"][0]
    np.testing.assert_allclose(metadata["selected_force_uncertainty"][name], expected.cpu(), rtol=5e-5)
    (member / BASIS_FILE).unlink()
    assert not tuner.member_complete(member)


def test_the_uma_schedule_matches_fairchems_own():
    pytest.importorskip("fairchem.core")
    import torch
    from fairchem.core.units.mlip_unit.mlip_unit import _get_consine_lr_scheduler
    from alframework.ml_interfaces.fine_tuning.uma import cosine_lr_scheduler
    options = dict(warmup_factor=0.2, warmup_epochs=0.01, lr_min_factor=0.01, n_iters_per_epoch=37)
    for limits in (dict(epochs=3), dict(steps=90)):
        rates = []
        for build in (cosine_lr_scheduler, _get_consine_lr_scheduler):
            optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-3)
            scheduler = build(optimizer=optimizer, **options, **limits)
            steps = []
            for _ in range(111):
                steps.append(optimizer.param_groups[0]['lr'])
                optimizer.step()
                scheduler.step()
            rates.append(steps)
        assert rates[0] == rates[1]


def test_fairchems_command_is_found_by_its_registered_entry_point():
    pytest.importorskip("fairchem.core")
    from importlib.metadata import entry_points
    from alframework.ml_interfaces.fine_tuning.uma import fairchem_main
    [registered] = entry_points(group="console_scripts", name="fairchem")
    assert fairchem_main() is registered.load() and callable(fairchem_main())

def uma_container(**children):
    import torch

    module = torch.nn.Module()
    for name, child in children.items():
        setattr(module, name, child)
    return module


def uma_radial_model():
    """The module layout UMA's LoRA targets: radial MLPs inside each block's SO(2) convolution."""
    import torch
    from types import SimpleNamespace

    radial = uma_container(net=torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU(), torch.nn.Identity(),
                                                   torch.nn.Linear(4, 4)))
    block = uma_container(edge_wise=uma_container(so2_conv_1=uma_container(rad_func=radial)))
    backbone = uma_container(blocks=torch.nn.ModuleList([block]), condition=torch.nn.Linear(2, 4))
    backbone.regress_config = SimpleNamespace(direct_forces=False)
    return uma_container(backbone=backbone, output_heads=torch.nn.Linear(4, 1))


def test_uma_lora_starts_as_the_pretrained_model():
    pytest.importorskip("torch")
    import torch
    from alframework.ml_interfaces.fine_tuning.uma_lora import install_lora

    model = uma_radial_model()
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    targets = install_lora(model, rank=2, alpha=1.0)
    assert all(torch.equal(module.weight, initial[f'{name}.weight']) for name, module in targets.items())
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {f'{name}.parametrizations.weight.0.{factor}' for name in targets for factor in ('a', 'b')} | {
        'output_heads.weight', 'output_heads.bias'}


def exported_uma_lora(tmp_path):
    """A LoRA training checkpoint whose regular and EMA factors differ, exported for stock UMA."""
    import torch
    from types import SimpleNamespace
    from alframework.ml_interfaces.fine_tuning.uma_lora import export_lora_checkpoint, install_lora

    model = uma_radial_model()
    targets = install_lora(model, rank=2, alpha=1.0)
    ema = torch.optim.swa_utils.AveragedModel(model)
    for module in targets.values():
        torch.nn.init.constant_(module.parametrizations.weight[0].b, 0.2)
    for module in ema.module.modules():
        if hasattr(module, 'parametrizations'):
            torch.nn.init.constant_(module.parametrizations.weight[0].b, 0.4)
    original = tmp_path / 'training.pt'
    torch.save(SimpleNamespace(model_config={'model_config': {'_target_': 'native'}, 'rank': 2, 'alpha': 1.0},
                               model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict()), original)
    output, factors = tmp_path / 'uma.pt', tmp_path / 'uma_lora.pt'
    export_lora_checkpoint(original, output, factors)
    return targets, ema, torch.load(output, weights_only=False), factors


def test_uma_lora_export_loads_in_stock_uma(tmp_path):
    pytest.importorskip("torch")
    import torch

    targets, _, stock, _ = exported_uma_lora(tmp_path)
    assert stock.model_config == {'_target_': 'native'}
    torch.optim.swa_utils.AveragedModel(uma_radial_model()).load_state_dict(stock.ema_state_dict, strict=True)
    for name, module in targets.items():
        torch.testing.assert_close(stock.model_state_dict[f'{name}.weight'], module.weight)
        assert not torch.equal(stock.ema_state_dict[f'module.{name}.weight'], module.weight)


def test_uma_lora_restores_exact_ema_factors(tmp_path):
    pytest.importorskip("torch")
    import torch
    from alframework.ml_interfaces.fine_tuning.uma_lora import restore_ema_lora

    _, ema, stock, factors = exported_uma_lora(tmp_path)
    ordinary = torch.optim.swa_utils.AveragedModel(uma_radial_model())
    ordinary.load_state_dict(stock.ema_state_dict, strict=True)
    restore_ema_lora(ordinary.module, factors)
    for name, value in ema.module.state_dict().items():
        torch.testing.assert_close(ordinary.module.state_dict()[name], value)


@pytest.mark.parametrize("mask", ["", "-1", "NoDevFiles"])
def test_a_mask_that_hides_every_gpu_stops_fine_tuning_with_one_clear_error(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(RuntimeError, match="hides every GPU on this worker"):
        fine_tuning._single_node_devices({"device": "cuda"}, None)
    assert fine_tuning._single_node_devices({"device": "cpu"}, None) == ["cpu"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert fine_tuning._single_node_devices({"device": "cuda"}, None) == ["cuda:0", "cuda:1"]
