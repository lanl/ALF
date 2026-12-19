---
name: alf
description: >-
  Set up, check, and run ALF (alframework) active-learning campaigns for machine-learned interatomic potentials:
  choosing builders, QM labelers, ML trainers or fine-tuners, samplers and acquisition, writing the master and stage
  configs, running ALF's stage checks, and preparing Parsl configurations for workstations and clusters. Use when
  the code imports alframework or the user wants an ALF run. Not for plain ASE, MD or training work with no ALF
  loop, and not for changing ALF's own source, which follows AGENTS.md at the repository root.
license: BSD-3-Clause
compatibility: >-
  Runs Python and shell commands to inspect the installed alframework and to run ALF's stage checks locally. Reads
  the linked docs and example pages. Never submits scheduler jobs or starts a production run without the user.
metadata:
  tags: [alframework, active-learning, mlip, qm-labeling, parsl]
---

# ALF

This skill helps you set up and run ALF, the active learning framework for machine-learned interatomic potentials.
ALF loops over four stages: builders make structures, a QM labeler labels them, an ML trainer fits an ensemble,
and samplers run the models to find uncertain structures for the next round. A coordinator schedules the stages as
Parsl tasks. A run is a master config plus four stage configs.

## What ALF Is For

ALF chooses which structures are worth an expensive label. Use it to:

- build a training set for a new potential from scratch, labeling only the structures the current models are
  unsure about;
- select samples to fine-tune an existing or foundation model (HIPPYNN, MACE, UMA) at a new level of theory;
- label with a foundation-model teacher instead of QM and train a smaller student.

It is the wrong tool for one-off MD with an existing model, single-point QM calculations, or training once on a
fixed dataset with no selection. Use the underlying packages for those.

Start with [What ALF Is](https://lanl.github.io/ALF/dev/getting_started/what_is_alf.html),
[How Active Learning Works](https://lanl.github.io/ALF/dev/getting_started/how_active_learning_works.html), the
[quickstart](https://lanl.github.io/ALF/dev/getting_started/quickstart.html) and the
[glossary](https://lanl.github.io/ALF/dev/user_guide/glossary.html).

## Finding Answers

- **Match the docs to the install.** The [release docs](https://lanl.github.io/ALF/) follow `main`, and the
  [development docs](https://lanl.github.io/ALF/dev/) follow `development`; the links in this skill point to the
  development docs. Check which branch a checkout is on with `git -C <ALF checkout> rev-parse --abbrev-ref HEAD`.
- **Read the docs for the code that runs.** The install check below prints where `alframework` is imported
  from. If that path is inside the checkout (an editable install), its `docs/source/*.rst` and module docstrings
  describe the code at the checked-out revision (`git -C <ALF checkout> rev-parse HEAD`), uncommitted edits
  included. If it's elsewhere, such as a pip install or another checkout, read the docstrings in that installed
  copy and the rendered docs for its version or branch, not this checkout's. Module docstrings explain the design
  and the reasons for it.
- **Ask ALF.** `--check_config` lists the settings no task reads and suggests the closest real name.
- **Errors.** The troubleshooting page's
  [Where To Look](https://lanl.github.io/ALF/dev/getting_started/troubleshooting.html#where-to-look) section, and
  "Where the evidence is" below.

## Getting This Skill

The skill ships with the ALF repository, not with the pip package. Clone ALF, or copy `skills/alf/` into your
agent's skills directory; for Claude Code, that is `~/.claude/skills/alf` or a project's `.claude/skills/alf`. The
repository's `.claude/skills/alf` is a symbolic link; on a Windows checkout without symbolic links, copy the folder
instead.

## Instructions

Scope the request in proportion to it, then follow the steps that apply.

### Scope the request first

- **An existing run, a failing command, or a focused question** (an error, a setting, a config check): start from
  the config, command and error the user gave. Run the install check and the stage check for that stage, and ask
  only for missing information that would change the diagnosis or the next action.
- **A new campaign:** go through this checklist before writing configs or running anything. Ask about the
  scientific choices, hardware, budget and permissions (items 2, 3, 6, 7, 8, 9); for the others, state a one-line
  assumption if needed.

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

### Check the installation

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

### Start from the nearest example

Copy the closest example and change one stage at a time; the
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

### Run the stage checks, in order

Each check runs one stage in the foreground through ALF's normal entry point and stops with that stage's error.
Run them from the run directory, in this order, and fix each before the next:

```bash
python -m alframework --master master_config.json --check_config
python -m alframework --master master_config.json --test_builder --builder_count 4
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json --test_ml       # needs labeled shards
python -m alframework --master master_config.json --test_sampler  # needs a trained model
```

- `--check_config` loads every config and task and binds them to Parsl executors, without starting Parsl. Read
  its unread-key warnings: they usually mean a misspelled setting.
- `--test_builder` exports `structures.extxyz` and `report.json` to a new preview directory. Look at the
  structures before labeling them.
- `--test_qm` writes `qm_test.h5`. Check that energies and forces are in eV and eV/Å.
- The QM, ML and sampler checks create or update the status file and use `parsl_debug_configuration` when the
  master config has one.

Keep exploratory work small: a few structures, one short trajectory, a tiny network or a few epochs. Don't start
the full loop, submit scheduler jobs, or scale up until the user agrees to the settings.

### Route to a note

Read the notes named in every matching row before writing configs.

| Task | Note |
| --- | --- |
| Master config, stage configs, task paths, `properties_list`, units, restarts | [configuration.md](references/configuration.md) |
| Choosing and configuring a QM labeler or a foundation-model teacher | [labeling.md](references/labeling.md) |
| Training HIPPYNN, fine-tuning HIPPYNN, MACE or UMA, single-model NTK uncertainty | [models.md](references/models.md) |
| Samplers, dynamics engines, acquisition cutoffs and frame selection | [sampling.md](references/sampling.md) |
| Parsl configurations, clusters, which hardware runs what, GPUs and MPI, scaling, monitoring a run | [clusters.md](references/clusters.md) |

### Reuse first

1. Use a shipped task: builders, labelers, trainers and samplers are chosen by import path in the master config.
2. Pass native input through: ASE calculators, VASP and LAMMPS take their own settings in the stage config.
3. Write a new piece only for missing behavior, following the contracts in the
   [extending guide](https://lanl.github.io/ALF/dev/user_guide/extending.html), and check it with
   `alframework.testing`.

Say which path you took and why, in one line, when you hand back the work.

### Workspace rules

- Keep each run's configs together in one run directory, and keep scratch files in the folder you were given.
- Don't delete or overwrite an existing run's status file, `h5store/`, `models/`, or sampler output. To start a
  fresh run, use a new directory, or ask before archiving the old files.
- Don't print environment variables or credentials. Ask before installing, upgrading, or removing packages.
- Put site details (accounts, partitions, paths) where the user tells you, never in shared example files.

### Report the result

Name the configs you wrote and the ALF tasks they use. Report only measured results, with units, and say which
stage checks ran. If something wasn't run, say "Not run" and why. A failed or capped run is reported as such.

## Troubleshooting

The [troubleshooting guide](https://lanl.github.io/ALF/dev/getting_started/troubleshooting.html) lists more.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `... requires unconfigured Parsl executors [...]` | No executor with the label a task needs | Add it, or check `parsl_configuration` |
| `Required input parameter ... not defined in any space.` | A task needs a setting no config gives | Add it to that stage's config |
| `Nothing in ALF or the configured tasks reads these keys ...` | Misspelled or unused setting | Use the suggested name |
| Many labels fail to converge | Strained starting structures | Check `--test_builder` output; raise the minimum distance or lower the density |
| Energies or forces at the wrong scale | Wrong `properties_list` multiplier | Convert to eV and eV/Å (see the units page) |
| `possible_species is missing atomic numbers present in HDF5` | An element the model doesn't list | Add its atomic number to `possible_species` |
| `Need to train model before testing sampling` | `--test_sampler` before any training | Run the bootstrap or `--test_ml` first |
| No frames selected | Cutoffs above the models' uncertainty | Compare recorded uncertainty with the cutoffs; lengthen trajectories |
| Jobs start but tasks never run | Workers can't import ALF or reach the coordinator | Check `worker_init` and the logs under `runinfo/` |
| `Another ALF coordinator is using this run: ...` | A coordinator or check already runs there | Stop it, or use another directory |
| GPU out of memory in training or sampling | Batch, network or trajectory count too large for the GPU | Lower them, or size them with `python -m alframework.benchmark` (see the GPU sizing guide) |
| No GPU found, or CUDA or ROCm errors at import | A PyTorch build that doesn't match the driver or vendor | Install the PyTorch build for that hardware in the worker environment |
| A task runs on an unexpected GPU | The scheduler or Parsl visibility mask, or `gpus_per_node` | See GPU Selection in the samplers guide; set the sampler's `device` |
| `LAMMPS's Python ML-IAP can't run in this Python` | LAMMPS can't attach to this Python | Use a Python with a shared `libpython`, as LAMMPS was built against |
| `The LAMMPS worker didn't connect` | LAMMPS or its MPI launcher didn't start | Check the launcher in `PARSL_MPI_PREFIX` and `mpi4py` in the worker environment |

### Where the evidence is

- The status file: its `lifetime_failed_*` counters show which stage fails.
- `runinfo/` in the run directory: Parsl's logs, for jobs that don't start or workers that don't connect.
- QM scratch directories (`QM_scratch_dir`): each structure's program input and output.
- Each model member's `training_log.txt`.
- Sampler metadata, and each LAMMPS trajectory's `log.lammps`.
- The task timeline and the run report: `python -m alframework.tools.run_report RUN_DIR`.
