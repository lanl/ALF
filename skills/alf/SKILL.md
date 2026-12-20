---
name: alf
description: >-
  Help users configure, check and run ALF (alframework) active-learning campaigns for interatomic potentials.
  Covers builders, QM and teacher labels, training, fine-tuning, acquisition, samplers and Parsl executors.
  Use AGENTS.md for changes to ALF's source. One-off ASE, MD, QM or training tasks outside ALF are out of scope.
license: BSD-3-Clause
compatibility: >-
  Uses Python and shell commands to inspect the installed alframework and run selected checks. Reads linked
  documentation and examples. Scheduler submissions and production runs require user approval.
metadata:
  tags: [alframework, active-learning, mlip, qm-labeling, parsl]
---

# ALF

Use ALF to select structures for labeling and training or fine-tuning a potential. A master config connects
four stages through Parsl. Builders create structures, labelers supply reference data, trainers fit models
and samplers select new structures. For an introduction see the
[quickstart](https://lanl.github.io/ALF/dev/getting_started/quickstart.html).

The repository ships this skill in `skills/alf/`. Copy the whole directory to install it separately, including
on Windows if the `.claude/skills/alf` symlink is unavailable.

## Scope the request

For an existing run or a focused question, begin with the supplied command, config, error and logs. Ask only
for information that would change the diagnosis. Use the least expensive check that can answer the question.
A settings question usually needs only the matching docs, source or `--check_config`.

For a new campaign, agree on the scientific choices, hardware, budget, acceptance criteria and permissions
before writing configs. State assumptions about the intended result, model and sampling plan.

1. **Intended result.** A trained ensemble, a fine-tuned model, a labeled dataset, or a working config to hand off.
2. **System.** Molecular or periodic, elements, charge and spin, density or cell, and where the starting
   structures come from.
3. **Reference level.** QM code, method, basis or cutoff, and its units. Never pick these silently.
4. **Model.** Train from scratch (HIPPYNN) or fine-tune a pretrained model (HIPPYNN, MACE, UMA).
5. **Sampling.** Temperatures, trajectory length, dynamics engine, and how frames are chosen.
6. **Hardware.** Workstation or cluster, scheduler, GPUs per node and their vendor.
7. **Budget.** How many labels, and how long a run may take.
8. **Correctness check.** How the user will judge the labels and the model (see each note).
9. **Permissions.** What you may write, install, or submit.

## Match the installation

Check the interpreter for each stage. Match Python minor and Parsl versions across the coordinator and workers.
Use the docstrings and local docs for the copy that the interpreter imports.
The [release docs](https://lanl.github.io/ALF/) follow `main`.
The [development docs](https://lanl.github.io/ALF/dev/) and the examples linked here follow `development`.

```bash
python - <<'EOF'
import importlib.util as u, sys
from importlib.metadata import version, PackageNotFoundError
print("python", sys.version.split()[0])
for dist in ("alf", "hippynn", "torch", "torch-sim-atomistic", "nvalchemi-toolkit", "mace-torch",
             "fairchem-core", "pyscf", "gpu4pyscf-cuda12x", "parsl", "ase"):
    try:
        print(dist, version(dist))
    except PackageNotFoundError:
        print(dist, "not installed")
spec = u.find_spec("alframework")
print("alframework", spec.origin if spec else "not importable")
EOF
```

ALF requires Python 3.14 or newer. Its optional packages are extras such as `.[full,torchsim]` (see the
[installation guide](https://lanl.github.io/ALF/dev/getting_started/installation.html)). The `full` extra pins
HIPPYNN development. Keep UMA workers in a separate environment from HIPPYNN and MACE. If something the run needs is missing, say what and ask before installing anything.

## Choose the relevant notes

Read the notes for the stages you need before writing configs.

| Task | Note |
| --- | --- |
| Master config, stage configs, task paths, `properties_list`, units, restarts | [configuration.md](references/configuration.md) |
| Choosing and configuring a QM labeler or a foundation-model teacher | [labeling.md](references/labeling.md) |
| Training HIPPYNN, fine-tuning HIPPYNN, MACE or UMA, single-model NTK uncertainty | [models.md](references/models.md) |
| Samplers, dynamics engines, acquisition cutoffs and frame selection | [sampling.md](references/sampling.md) |
| Parsl configurations, clusters, which hardware runs what, GPUs and MPI, scaling, monitoring a run | [clusters.md](references/clusters.md) |

## Start from the nearest example

Copy the closest example and change one stage at a time. The
[your own system guide](https://lanl.github.io/ALF/dev/getting_started/your_own_system.html) walks through it.

| Starting point | Example |
| --- | --- |
| First run on a laptop or workstation | [simple_water](https://github.com/lanl/ALF/tree/development/examples/simple_water) (`master_config_cpu.json`) |
| Molecular liquids and mixtures | [IL](https://github.com/lanl/ALF/tree/development/examples/IL), [carbonate_electrolyte](https://github.com/lanl/ALF/tree/development/examples/carbonate_electrolyte) |
| Periodic boxes labeled with PySCF | [periodic_water](https://github.com/lanl/ALF/tree/development/examples/periodic_water) |
| Ionic melts and periodic solids | [molten_salt](https://github.com/lanl/ALF/tree/development/examples/molten_salt), [UO2](https://github.com/lanl/ALF/tree/development/examples/UO2) |
| Surfaces and adsorbates | [surface_training](https://github.com/lanl/ALF/tree/development/examples/surface_training), [surface_adsorption](https://github.com/lanl/ALF/tree/development/examples/surface_adsorption) |
| Polymers | [polymer_clusters](https://github.com/lanl/ALF/tree/development/examples/polymer_clusters), [periodic_polymer_lammps](https://github.com/lanl/ALF/tree/development/examples/periodic_polymer_lammps) |
| Reactions | [reactive_sampling](https://github.com/lanl/ALF/tree/development/examples/reactive_sampling) |
| Starting from structures the user has | [seeded_active_learning](https://github.com/lanl/ALF/tree/development/examples/seeded_active_learning) |
| Fine-tuning a pretrained model | [mace_fine_tuning](https://github.com/lanl/ALF/tree/development/examples/mace_fine_tuning), [uma_fine_tuning](https://github.com/lanl/ALF/tree/development/examples/uma_fine_tuning), [fine_tuning](https://github.com/lanl/ALF/tree/development/examples/fine_tuning) (HIPPYNN) |
| Excited states | [AcAc_excited_pyseqm](https://github.com/lanl/ALF/tree/development/examples/AcAc_excited_pyseqm), [CPP_excited_gpu4pyscf](https://github.com/lanl/ALF/tree/development/examples/CPP_excited_gpu4pyscf) |
| Many nodes | [large_scale](https://github.com/lanl/ALF/tree/development/examples/large_scale) |

## Reuse first

1. Use a shipped task. Builders, labelers, trainers and samplers are chosen by import path in the master config.
2. Pass native input through. ASE calculators, VASP and LAMMPS take their own settings in the stage config.
3. Write a new piece only for missing behavior, following the contracts in the
   [extending guide](https://lanl.github.io/ALF/dev/user_guide/extending.html), and check it with
   `alframework.testing`.

## Protect the run directory

- Keep each run's configs together in one run directory, and keep scratch files in the folder you were given.
- Don't delete or overwrite an existing run's status file, `h5store/`, `models/`, or sampler output. To start a
  fresh run, use a new directory, or ask before archiving the old files.
- Don't print environment variables or credentials. Ask before installing, upgrading, or removing packages.
- Put site details (accounts, partitions, paths) where the user tells you, never in shared example files.

## Choose a check

Run from the run directory with its actual master filename. For the CPU quickstart, use
`master_config_cpu.json`. Begin with the relevant low-cost checks.

```bash
python -m alframework --master master_config.json --check_config
python -m alframework --master master_config.json --test_builder --builder_count 4
```

- `--check_config` validates the normal configuration and executor bindings without starting Parsl.
  Before testing with existing labels, run it first and resolve any label settings or reference mismatches.
  Stage tests skip those checks. Investigate unread keys. A typo can silently leave a default in effect.
- Standalone `--test_builder` writes `structures.extxyz` and `report.json` in a new local preview directory.
  Inspect the geometry before labeling.

**The remaining stage checks start Parsl and may submit scheduler jobs.** Inspect `parsl_debug_configuration`
or, if absent, the normal `parsl_configuration`. Check the executors. ALF creates or rewrites the configured
status file before the stage runs, even if the stage later fails. Use a disposable run directory and verify
that status and output paths point there. Get approval before submitting jobs, starting a campaign or scaling up.

| Stage flag after `--master master_config.json` | Prerequisites and effects |
| --- | --- |
| `--test_qm` | Builds and labels a sample. Replaces `qm_test.h5` outside the training shards. Check energy and forces in eV and eV/Å. |
| `--test_ml` | Needs existing labeled shards. Trains or fine-tunes an ensemble and can advance model and training IDs. |
| `--test_sampler` | Needs a trained model. Builds structures and runs one sampler task with the current model. |

Fix failures before testing dependent stages. Use a few structures, a short trajectory or a few epochs. See
[Stage Test Commands](https://lanl.github.io/ALF/dev/user_guide/configuration.html#stage-test-commands).

## Troubleshooting

Start with the [troubleshooting guide](https://lanl.github.io/ALF/dev/getting_started/troubleshooting.html).
For GPU or LAMMPS issues, check [cluster settings](references/clusters.md) and the
[LAMMPS guide](https://lanl.github.io/ALF/dev/user_guide/samplers_lammps.html).
Use the following evidence to locate the failure.

- The coordinator traceback and `lifetime_failed_*` counters in the status file identify the failing stage.
- Logs under `runinfo/` show scheduler and Parsl worker errors.
- `QM_scratch_dir` holds program input and output for external calculations.
- HIPPYNN writes `training_log.txt`. MACE and UMA fine-tuning write `train.log`.
- Check sampler metadata, LAMMPS logs and existing reports. To generate a separate report, use
  `python -m alframework.tools.run_report RUN_DIR --out NEW_DIR`.

## Report the result

Name the configs and tasks used, the reason for the choice and the checks run. Give measured results with
units. Identify failed or capped runs and explain any checks omitted.
