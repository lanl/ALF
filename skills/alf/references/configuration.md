# Configuration

## Where it is documented

- [Configuration guide](https://lanl.github.io/ALF/dev/user_guide/configuration.html): every master-config field,
  path conventions, outputs and restarts, `--check_config`, and the stage test commands.
- [Units](https://lanl.github.io/ALF/dev/user_guide/units.html): what `properties_list` multipliers convert.
- [Batching](https://lanl.github.io/ALF/dev/user_guide/batching.html): queue depths and retraining cadence.
- Source: `alframework/__main__.py` (the entry point), `alframework/tools/config.py`, `alframework/tools/preflight.py`.

## How a run is wired

The master config names one task per stage by import path, and one config file per stage:

```json
{
  "master_directory": "pwd",
  "parsl_configuration": "parsl_configs.config_local_cpu",
  "builder_task": "alframework.builders.builders.simple_condensed_phase_builder_task",
  "builder_config_path": "builder_config_cpu.json",
  "QM_task": "alframework.qm_interfaces.pyscf.pyscf_task",
  "QM_config_path": "qm_config_pyscf_cpu.json",
  "ML_task": "alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task",
  "ML_config_path": "hippynn_config_cpu.json",
  "sampler_task": "alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task",
  "sampler_config_path": "mlmd_config_cpu.json",
  "properties_list": {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}
}
```

That is part of `examples/simple_water/master_config_cpu.json`. Relative paths resolve from `master_directory`;
`"pwd"` means the directory ALF is launched from, so launch from the run directory.

## Choosing settings

- **`properties_list`** maps a result key to `[dataset, scope, multiplier]`. Use `system` per structure, `atomic`
  per atom and `pair_atomic` for arrays shaped `[pairs, atoms, 3]`, such as nonadiabatic couplings. For
  `pair_atomic`, the labeler must record `nac_pairs` in molecule metadata. Give one unique pair of nonnegative
  integer state indices per row, ordered low to high. The multiplier converts the labeler's output at write
  time. Check the output units first. For Hartree and Hartree/Bohr,
  use `27.211386024367243` and `51.422067090480645` to store eV and eV/Å. Stress uses eV/Å³ for periodic cells.
- **Ground state through a state-aware labeler** (PySCF, GPU4PySCF with `nroots: 0`): store `E0` and `F0` under
  the datasets `energy` and `forces`, as above. Excited states use `E1`, `F1`, ... and gaps `dE01`.
- **Loop size**: `bootstrap_set` labels train the first model; `retraining: {"after": N}` retrains after N new
  converged labels; `maximum_stored_labels` stops the run. `finite_bootstrap: true` is for a builder that reads a
  fixed list of seeds.
- **Throughput.** `target_queued_QM` and `parallel_samplers` control structures in flight. `minimum_QM` sets a
  threshold for collecting completed work. See the batching guide before changing these settings.

## Common mistakes

- Leaving a multiplier at `1.0` for a code that reports Hartree: the model trains on the wrong scale.
- Launching from another directory with `master_directory: "pwd"`: config and output paths resolve elsewhere.
- Reusing a run directory: an existing status file makes ALF restart from it. Use a new directory for a new run.
- Ignoring `--check_config`'s unread-key warning: a misspelled optional setting silently keeps its default. Only
  top-level keys are checked; nested blocks, such as a calculator's `input`, are not.
- Running `--test_ml` before any labeled shards exist, or `--test_sampler` before a model is trained.

## How to check

`--check_config` validates the normal configuration without starting Parsl. Use the checks in
[the skill](../SKILL.md#choose-a-check) when needed. After `--test_qm`, confirm energies and forces in
`qm_test.h5` are in eV and eV/Å. Training uses the labeled shards separately.
