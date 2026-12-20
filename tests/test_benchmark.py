"""The GPU sizing benchmark: its suggestions from measurements, reading a run directory, and a tiny CPU run.

The suggestion tests use made-up measurements, so they check the rules, not any GPU.
"""

import json
import sys

import pytest

from alframework.benchmark import recommend


def _train(profile, batch, step, reserved=1.0, result="passed"):
    return dict(kind="training", profile=profile, batch=batch, train_step_s=step, peak_reserved_gib=reserved,
                result=result)


def _sample(profile, count, step, reserved=1.0, result="passed"):
    return dict(kind="sampling", profile=profile, trajectories=count, step_s=step, peak_reserved_gib=reserved,
                result=result)


def test_training_suggestions_pick_the_smallest_batch_near_the_best_throughput():
    # Throughput 100, 160, 190, 200 structures/s; 64 reaches 95% of the best, and 128 ran out of memory.
    records = [_train("hipnn64", 16, 0.16), _train("hipnn64", 32, 0.2), _train("hipnn64", 64, 64 / 190),
               _train("hipnn64", 128, 128 / 200), _train("hipnn64", 256, None, result="oom")]
    suggestion = recommend.training_suggestions(records, memory_gib=40, train_rows=6400, epochs=10, walltime_hours=1)
    assert suggestion["hipnn64"]["batch_size"] == 64
    assert suggestion["hipnn64"]["fitting_batches"] == [16, 32, 64, 128]
    assert suggestion["hipnn64"]["epoch_minutes"] == pytest.approx(100 * (64 / 190) / 60)
    assert suggestion["hipnn64"]["fits_walltime"]


def test_training_suggestions_leave_out_batches_over_the_memory_share():
    records = [_train("hiphop145", 8, 0.1, reserved=28), _train("hiphop145", 16, 0.15, reserved=37)]
    suggestion = recommend.training_suggestions(records, memory_gib=40, memory_fraction=0.8)["hiphop145"]
    assert suggestion["batch_size"] == 8 and suggestion["fitting_batches"] == [8]


def test_gpus_per_member_splits_the_run_batch_into_shares_that_fit():
    fitting = {8: {}, 16: {}}
    assert recommend.gpus_for_batch(16, fitting) == 1
    assert recommend.gpus_for_batch(32, fitting) == 2
    assert recommend.gpus_for_batch(64, fitting) == 4
    assert recommend.gpus_for_batch(36, fitting) is None, "no divisor up to 8 gives a share that was measured"


def test_sampling_suggestions_give_trajectories_per_gpu_and_parallel_samplers():
    records = [_sample("hipnn64", 1, 0.01), _sample("hipnn64", 16, 0.02), _sample("hipnn64", 64, 0.07),
               _sample("hipnn64", 256, None, result="oom")]
    suggestion = recommend.sampling_suggestions(records, memory_gib=40, sampler_gpus=4)["hipnn64"]
    assert suggestion["trajectories_per_gpu"] == 64 and suggestion["parallel_samplers"] == 256


def test_benchmark_reads_a_run_directory(tmp_path):
    from alframework.benchmark.__main__ import read_run

    (tmp_path / "master_config.json").write_text(json.dumps(dict(
        ML_config_path="ml.json", sampler_config_path="sampler.json", parallel_samplers=64,
        properties_list={"E0": [], "F0": [], "E1": [], "F1": [], "dE01": []})))
    (tmp_path / "ml.json").write_text(json.dumps(dict(network_choice=0, n_models=4, batch_size=64, gpus_per_member=2,
                                                      network_params={"n_features": 64, "dist_hard_max": 8.0})))
    (tmp_path / "sampler.json").write_text(json.dumps(dict(batching={"batch_size": 16})))
    (tmp_path / "reference.xyz").write_text("1\n\nH 0 0 0\n")
    run = read_run(tmp_path)
    assert (run["states"], run["members"], run["batch_size"], run["gpus_per_member"]) == (2, 4, 64, 2)
    assert (run["sampler_batch"], run["parallel_samplers"]) == (16, 64)
    assert run["network"]["network_params"]["dist_hard_max"] == 8.0
    assert run["structure"] == str(tmp_path / "reference.xyz")


def test_benchmark_projects_measured_times_and_keeps_failed_batches(tmp_path, monkeypatch, capsys):
    from alframework.benchmark import __main__ as benchmark

    def measure(case):
        assert case["states"] == 2 and case["profile"] == "hipnn64"
        if case["kind"] == "training":
            if case["batch"] == 8:
                return _train(case["profile"], 8, None, result="oom")
            return _train(case["profile"], case["batch"], 1.2)
        assert case["kind"] == "sampling" and case["members"] == 2
        return _sample(case["profile"], case["trajectories"], 0.5)

    monkeypatch.setattr(benchmark, "run_in_process", measure)
    # Reporting should also work without optional packages installed to supply versions.
    for package in ("torch", "hippynn"):
        monkeypatch.setitem(sys.modules, package, None)
    output = tmp_path / "sizing.json"
    benchmark.main(["--device", "cpu", "--atoms", "6", "--profiles", "hipnn64", "--states", "2", "--members", "2",
                    "--train-batches", "4", "8", "--sample-batches", "3", "--train-rows", "17", "--epochs", "30",
                    "--sampler-gpus", "2", "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["environment"]["torch"] is None and result["environment"]["hippynn"] is None
    assert [r["result"] for r in result["records"]] == ["passed", "oom", "passed"]
    train, sample = result["training"]["hipnn64"], result["sampling"]["hipnn64"]
    assert train["batch_size"] == 4 and train["fitting_batches"] == [4]
    # The last of five batches holds just one structure.
    assert train["epoch_minutes"] == pytest.approx(5 * 1.2 / 60)
    assert train["training_hours"] == pytest.approx(30 * 5 * 1.2 / 3600)
    assert sample["parallel_samplers"] == 6 and sample["structures_per_second"] == 12
    printed = capsys.readouterr().out
    assert "Training (one GPU)" in printed and "Suggestions" in printed


@pytest.fixture(scope="module")
def cpu_measurement():
    """Keep one real CLI launch. A private worker contains the other cases' Torch and HIPPYNN settings."""
    pytest.importorskip("hippynn")
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from alframework.benchmark.__main__ import run_in_process
    from alframework.benchmark.cases import run_case

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
        def measure(case):
            if case["states"] == 1 and case["kind"] == "training":
                return run_in_process(case)
            # run_case sets the seed, thread count and kernels anew for each measurement.
            return worker.submit(run_case, case).result()

        yield measure


@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.slow
@pytest.mark.parametrize("states", [1, 2])
def test_benchmark_runs_on_cpu_and_writes_every_measurement(tmp_path, states, cpu_measurement, monkeypatch):
    from alframework.benchmark import __main__ as benchmark

    monkeypatch.setattr(benchmark, "run_in_process", cpu_measurement)
    output = tmp_path / "sizing.json"
    benchmark.main(["--device", "cpu", "--atoms", "6", "--profiles", "hipnn64", "--states", str(states),
                    "--members", "2", "--train-batches", "2", "--sample-batches", "2", "--steps", "1",
                    "--warmup", "0", "--output", str(output)])
    result = json.loads(output.read_text())
    assert [r["result"] for r in result["records"]] == ["passed"] * 2, result["records"]
    assert [(r["kind"], r["states"]) for r in result["records"]] == [("training", states), ("sampling", states)]
    assert result["training"]["hipnn64"]["batch_size"] == 2
    assert result["sampling"]["hipnn64"]["trajectories_per_gpu"] == 2


def test_benchmark_names_why_a_runs_parsl_configuration_did_not_load(tmp_path, capsys):
    from alframework.benchmark.__main__ import read_run

    (tmp_path / "unreachable_parsl.py").write_text("raise OSError('no route to the coordinator')\n")
    (tmp_path / "master_config.json").write_text(json.dumps(dict(parsl_configuration="unreachable_parsl.config",
                                                                 ML_config_path="ml.json")))
    (tmp_path / "ml.json").write_text(json.dumps(dict(network_params={"n_features": 8})))
    read_run(tmp_path)
    assert "OSError: no route to the coordinator" in capsys.readouterr().out


def test_benchmark_reads_a_sized_run_as_its_coordinator_would(tmp_path, monkeypatch):
    """The large-scale example sizes its run with a sizing block and names its Parsl module beside it."""
    from pathlib import Path
    from alframework.benchmark.__main__ import read_run
    example = Path(__file__).resolve().parents[1] / "examples" / "large_scale"
    monkeypatch.chdir(tmp_path)  # not the run directory, which "master_directory": "pwd" would otherwise mean
    # The template finds the coordinator's address on import, which needs this machine's host name to resolve.
    monkeypatch.setattr("parsl.addresses.address_by_hostname", lambda: "127.0.0.1")
    # Another example's parsl_configs, imported by an earlier test, would otherwise answer the run's import.
    monkeypatch.delitem(sys.modules, "parsl_configs", raising=False)
    run = read_run(example)
    assert (run["sampler_batch"], run["parallel_samplers"]) == (256, 16 * 256)
    assert (run["members"], run["gpus_per_member"]) == (8, 4)


def test_benchmark_sampling_throughput_is_the_total_over_every_sampler_gpu():
    records = [_sample("hipnn64", 64, 0.07)]
    suggestion = recommend.sampling_suggestions(records, memory_gib=40, sampler_gpus=8)["hipnn64"]
    assert suggestion["structures_per_second_per_gpu"] == pytest.approx(64 / 0.07)
    assert suggestion["structures_per_second"] == pytest.approx(8 * 64 / 0.07)


def test_gpus_per_member_also_divides_the_runs_other_batch_totals():
    fitting = {32: {}}
    assert recommend.gpus_for_batch(64, fitting) == 2
    assert recommend.gpus_for_batch(64, fitting, totals=[65]) is None, "an eval batch of 65 can't split over 2 GPUs"
    assert recommend.gpus_for_batch(64, fitting, totals=[96, None]) == 2, "an unset total isn't checked"


def test_benchmark_explains_a_run_it_cannot_measure(tmp_path, capsys):
    from alframework.benchmark.__main__ import parse, read_run

    (tmp_path / "master_config.json").write_text(json.dumps(dict(ML_config_path="ml.json",
                                                                 ML_task="mace_fine_tuning_task")))
    (tmp_path / "ml.json").write_text(json.dumps(dict(fine_tune={"n_models": 2})))
    with pytest.raises(ValueError, match="measures HIPPYNN networks, not MACE or UMA"):
        read_run(tmp_path)
    with pytest.raises(SystemExit):
        parse(["--profiles", "run"])
    assert "needs --run-dir" in capsys.readouterr().err
