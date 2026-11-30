# ALF 2.0 paper runbook

This runbook is for the people and coding agents who run the case-study calculations from this branch.
[PAPER.md](PAPER.md) explains the design and the reasons behind it. This file lists what to run, in
order, what each step needs, and what to report. Each work package is meant to be handed to one agent.

## Rules for every work package

- Run from a clone of `alf2_paper`. ALF itself lives on `development`. Fixes to ALF go there through a
  pull request, never directly to `main` or `development`. Commit paper scripts and configs to
  `alf2_paper` only, and only when the work package asks for it.
- Keep outputs outside the repository, under one directory per work package (below, `$RUNS/<package>`).
  Commits contain code and configs only. They must not contain labels, models, logs, usernames,
  hostnames, cluster paths or job IDs.
- Record with every result: the `alf2_paper` and ALF commits, the configs used, `pip freeze` of each
  environment, the GPU and CPU models, and the wall time.
- A work package measures something and reports it against the decision rule stated for it. The
  authors make the decision. Do not change the plan, the panel, the splits or the cutoffs to make a
  result look better.
- Do not silence upstream warnings, and don't put held-out labels in a training directory. The
  scripts check this, so a refusal means something is wrong.
- Report as a short Markdown summary with a table, plus the JSON reports the scripts write. If a step
  fails, report the failure and the error, not a workaround.

## Setup

```bash
git clone -b alf2_paper https://github.com/lanl/ALF.git && cd ALF
python -m pip install -e '.[tests,topology,torchsim]'
```

| Environment | For | Add |
| --- | --- | --- |
| UMA | case 1: fine-tuning, sampling, pilots | `fairchem-core`, ALF's `torchsim` extra |
| GPU4PySCF | case 2: labels, qualification | ALF's `gpu4pyscf` and `pyscf` extras (NVIDIA GPUs only) |
| HIPPYNN | case 2: training, NTK | `hippynn`, ALF's `alchemi` extra for batched sampling |
| VASP | case 1: labels and relaxations | VASP 6 on the path given by `QM_run_command` in `examples/surface_training/vasp_chalcogenide.json`, and the PBE.54 POTCARs in `VASP_PP_PATH` |

The UMA checkpoint `uma-s-1p2p1.pt` comes from the gated `facebook/UMA` repository on Hugging Face.
Accept its license, download it once, and place it at `foundation/checkpoints/uma-s-1p2p1.pt` relative
to the run directory, which is where `uma_chalcogenide.json` looks for it. Compute nodes read the file
and never download it.

Check the setup before any calculations:

```bash
python -m pytest -q tests/test_surface_pilots.py tests/test_case_study_panels.py tests/test_examples.py
(cd examples/surface_training && python -m alframework --master master_chalcogenide_uma.json --check_config)
```

Run every command below from the repository root.

## Order

```
Case 1:  S1 relax ──> S2 checks ──> S3 pilot labels ──> S4 pilots ──> S5 production ──> S6 validation
Case 2:  M1 basis pilot ──> M2 sampling pilot ──> M3 shared bootstrap ──> M4 production ──> M5 validation
Both:    T  timing and figures, after S5 and M4
```

Case 1 and case 2 are independent and can run at the same time.

## Case 1: ligands on chalcogenide surfaces

### S1. Relax the references (VASP)

Goal: DFT-relaxed bulk cells, (110) slabs and ligands at the labels' level of theory, and builder
configs that read the relaxed slabs.

```bash
python -m examples.surface_training.relax bulk "$RUNS/S1" --dry-run      # inspect the INCAR and KPOINTS first
python -m examples.surface_training.relax bulk "$RUNS/S1"
python -m examples.surface_training.relax slab "$RUNS/S1"
python -m examples.surface_training.relax ligand "$RUNS/S1"
python -m examples.surface_training.relax builder-config "$RUNS/S1"
```

- First converge the bulk mesh and smearing for the semimetals HgTe and HgSe. Run `bulk` with
  `--materials HgTe HgSe` and `--bulk-kpts` at 8, 10 and 12, and report the lattice constant and energy
  for each. Use the converged mesh for all four materials.
- `--uma CHECKPOINT` pre-relaxes with UMA to save ionic steps. The final geometries are always VASP's.
- Keep `report.json`, `bulks/`, `slabs/`, `ligands/`, and the `*_relaxed.json` builder configs.
- Report: the lattice constants against the starting cells, and the bond-rotation angle and buckling of
  each relaxed slab face from `report.json`. Report any relaxation that hit `--nsw`.

### S2. Check the slab reference settings (VASP single points)

Goal: show that the production settings are converged for these slabs.

On two relaxed adslabs (HgTe and HgSe, each with methylamine), compare single points that vary one
setting at a time:

- k-point mesh: 2 × 3 × 1 (`kpoint_length_A: 40`) against 4 × 6 × 1;
- smearing: 0.05 eV against 0.02 eV;
- cell height: 48 Å against about 38 Å, keeping the dipole correction.

Write a small script on `alf2_paper` (for example `examples/surface_training/single_points.py`) that
calls ALF's VASP task with modified copies of `vasp_chalcogenide.json`. Report the energy differences in
meV/atom and the largest force differences on tags 1 and 2. The decision rule for the cell height: use
38 Å if the energy changes by less than 1 meV/atom and the interface forces by less than 0.01 eV/Å.

### S3. Label the pilot pools (VASP)

Goal: labels for the fine-tuning pilot. Use the relaxed builder configs from S1.

```bash
python -m examples.surface_training.chalcogenide label "$RUN" fixed "$RUNS/S3/pilot_train.h5" --count 48
python -m examples.surface_training.chalcogenide label "$RUN" holdout "$RUNS/S3/holdout.extxyz"
```

`$RUN` is a copy of `examples/surface_training` with the relaxed builder configs in place. The fixed pool
holds builder geometries distinct from the bootstrap. Later it also serves as the extra labels for the
seed-only control in S5. Report the label counts by material and ligand, and any VASP failures.

### S4. UMA pilots (GPU)

Goal: choose the fine-tuning mode, and decide whether NTK can run during case 1 sampling.

```bash
python -m examples.surface_training.uma_pilot --run "$RUN" modes "$RUNS/S4/modes10" \
  --train "$RUNS/S3/pilot_train.h5" --holdout "$RUNS/S3/holdout.extxyz" --seeds 17 18
python -m examples.surface_training.uma_pilot --run "$RUN" modes "$RUNS/S4/modes30" \
  --train "$RUNS/S3/pilot_train.h5" --holdout "$RUNS/S3/holdout.extxyz" --modes lora head --epochs 30 --seeds 17 18
python -m examples.surface_training.uma_pilot --run "$RUN" ntk-cost "$RUNS/S4/ntk-lora" --mode lora
python -m examples.surface_training.uma_pilot --run "$RUN" ntk-cost "$RUNS/S4/ntk-head" --mode head
```

- Report a table of adsorbate, near-adsorbate and all-atom force MAE and relative pose energy MAE for
  the foundation model and each mode and seed, split into in-composition and HgSe frames. Add the
  fine-tuning time per copy and the NTK cost ratio (scoring time over the MD force call) at each batch
  size.
- Decision rule: prefer LoRA or head-only over full fine-tuning if its HgSe interface force error is
  within the spread between seeds. That keeps NTK available. If no mode beats the foundation model on
  the holdout, stop and report it: the case study needs rethinking before any production labels.
- The NTK arm for case 1 is worth adding only if per-atom NTK scoring costs no more than about the MD
  force call itself.

### S5. Production runs (VASP labels, GPU sampling and fine-tuning)

Goal: the ALF arm and its two controls, each at 96 accepted labels (48 bootstrap plus 48 more), with two
or three seeds.

| Arm | Master | Extra labels |
| --- | --- | --- |
| ALF | `master_chalcogenide_uma.json` | 48 selected by interface force disagreement |
| Random | `master_chalcogenide_uma_random.json` | 48 selected at random from the same kind of dynamics |
| Seed-only | none | the 48 fixed-pool labels from S3, fitted once together with the bootstrap |

- Before starting, set the mode chosen in S4 in `uma_chalcogenide.json` (`lora`, or `freeze_backbone`
  for head-only), and point the builder at the relaxed configs from S1.
- Make one copy of the run directory per arm and seed. For a replicate, change `fine_tune.seed` in
  `uma_chalcogenide.json` and `random_seed` in the sampler config. Keep the builder `seed`, so every
  arm and replicate starts from the same 48 bootstrap structures. Label them once and copy the
  bootstrap shard and status file, as in M3, after checking that a run started this way skips the
  bootstrap. Otherwise label each copy's bootstrap and record that the labels were recomputed.
- The seed-only arm: fit the four copies once on the bootstrap shard plus `pilot_train.h5`, with
  `python -m alframework --master ... --test_ml` in a copy whose HDF5 directory holds both.
- Report: accepted labels per generation and arm, the fraction of cohorts that filled both label slots,
  how many frames became eligible only through the all-atom `force_max` term, and any trajectory
  anomalies. Keep `runs/*/sampling/`, which holds the per-atom uncertainty of every candidate.

### S6. Validation (VASP)

Goal: score every arm on DFT data that no arm selected.

- Pooled MD test set: draw the same number of frames at random from each arm's sampling trajectories,
  label them with VASP, and keep them outside every run's HDF5 directory. Score every model with
  `chalcogenide.py score` (per-region force MAE and relative pose energies).
- Binding: relax each ligand on each surface (one site per material) with VASP and with every final
  model, at fixed cell and with the same frozen atoms. Compare adsorption energies, metal–donor distances
  and donor tilt. This needs a new script on `alf2_paper` that reuses `relax.py`'s VASP settings.
- Calibration: for the ALF arm's labeled frames, compare per-atom force error with per-atom ensemble
  spread (`atomic_uncertainty` in the sampling metadata), split into interface (tags 1 and 2),
  subsurface (tag 0, not fixed) and fixed atoms.
- Optional, if the budget allows: one VASP trajectory of about 1 ps for HgTe with methylamine, run with
  `chalcogenide.py md`, and the same start with each final model.

## Case 2: molecular excited states

All runs use the paper panel (`--preset paper`: `panel_100.json`, 84 training, 6 validation and 10
held-out molecules in nine families, S0–S5, a shared bootstrap of 1,008 labels).

### M1. Basis pilot (GPU)

Goal: choose the basis and confirm that six-state labels are affordable and stable.

```bash
python -m examples.molecular_excited_states.prepare "$RUNS/M1/run" --preset paper --local
python -m examples.molecular_excited_states.qualify "$RUNS/M1/run" "$RUNS/M1/631gs-tzvp.json" \
  --nroots 5 --gradients --gpu-labels --bases '6-31g*' def2-tzvp
python -m examples.molecular_excited_states.qualify "$RUNS/M1/run" "$RUNS/M1/tzvp-tzvpd.json" \
  --nroots 5 --gradients --gpu-labels --bases def2-tzvp def2-tzvpd
```

The nine molecules marked `qualification` (one per family) are checked at a relaxed and a distorted
geometry. Report, per family and root:

- the root-matching overlaps and excitation-energy shifts between bases;
- which roots reorder or change character when diffuse functions are added (likely Rydberg mixing);
- wall time, peak GPU memory, and convergence of a complete six-state label with gradients, per basis.

Decision rule: use the smallest basis whose S1–S5 roots match the next larger basis (overlap at least
0.8 and shift at most 0.2 eV) in most families. If saturated carbonyls fail without diffuse functions
and def2-TZVPD is affordable, use it. Price the 1,008-label bootstrap and about 6,600 further labels
with the measured time per label.

### M2. Sampling pilot (GPU)

Goal: choose which states to propagate and calibrate the acquisition cutoffs, before production.

Prepare an ensemble and an NTK run with the chosen basis
(`prepare.py ... --preset paper --basis BASIS --mode ensemble|ntk`), label a reduced bootstrap
(for example `--bootstrap-per-molecule 2`), train once, and run one round of sampling.

- Report how many candidates pass each cutoff (ensemble gap disagreement 0.01 eV, NTK gap uncertainty
  0.01) per propagated state, and the force and gap errors of the trained model on the validation
  molecules (`evaluate.py label-holdout ... --split validation`, then `score`).
- Decision rule: cutoffs at which each policy fills its cohorts within the trajectory time. The states
  to propagate are those whose dynamics stay inside the geometry and connectivity screens. `prepare.py`
  cycles over S0–S5 by default. This paper runs no nonadiabatic dynamics, so no S1–S0 gap filter is
  applied.

### M3. Shared bootstrap (GPU)

Goal: label the 1,008 bootstrap geometries once, for every arm.

Prepare the three arms with the same `--seed`, basis, and settings, so their seed pools and bootstrap
selections are identical. Run one arm until the log reports `Finite bootstrap finished`, then stop it
before training. Copy its label shards and status file into the other arms' run directories. Before any
production run, check on a small run (for example two molecules with `--bootstrap-per-molecule 2`) that
an arm started this way skips the bootstrap and trains on the copied labels. If it doesn't, report it
and label each arm's bootstrap separately; the structures are the same.

### M4. Production runs (GPU)

Goal: ensemble, NTK and random arms at equal accepted labels, two seeds each.

```bash
for mode in ensemble ntk random; do
  python -m examples.molecular_excited_states.prepare "$RUNS/M4/$mode-1" --preset paper --basis BASIS --mode $mode
done
```

- For the second seed, copy each run directory and change `random_seed` in `hippynn_config.json` and the
  sampler config. Keep the bootstrap.
- Set `ALF_TASK_TIMELINE_DIR` to a run-specific directory in every worker environment.
- Report: accepted and attempted labels per round, label failures by reason, and the time per stage.

### M5. Validation (GPU)

Goal: score every arm on reference data that no arm selected.

```bash
python -m examples.molecular_excited_states.evaluate label-holdout "$RUNS/M4/ensemble-1" "$RUNS/M5/holdout.h5" --frames-per-molecule 8
python -m examples.molecular_excited_states.evaluate compare "$RUNS/M5/holdout.h5" --run "$RUNS/M4/ensemble-1" \
  --ensemble ... --ntk ... --random ... --timelines ENSEMBLE NTK RANDOM
```

- `compare` reports the ensemble arm twice: as its ensemble mean (`mean_over_molecules`) and member by
  member (`members`, `mean_over_members`, `range_over_members`). Report both. The NTK and random arms
  have one model each, which both comparisons use.
- TDA trajectories: about 0.5 ps at 0.5 fs on S0 and on S1 for two or three held-out molecules. This
  needs a new script on `alf2_paper`. Compare distributions of the C=O length, pyramidalization, key
  dihedrals and gaps with each model's MD from the same starts, and score every model on the frames.
- Nuclear-ensemble spectra: a few hundred geometries from each final model's S0 dynamics per held-out
  molecule. Compute S1–S5 excitation energies with the model and with TDDFT single points, and the
  spectrum from both (oscillator strengths from TDDFT on the same geometries). This needs a new script;
  `properties.py` already has the broadening and overlap metric.
- Pooled test set: frames drawn equally from every arm's MD, labeled with the production settings.
- Calibration: uncertainty against error per state and per gap, for the ensemble and NTK. Also check
  how sensitive the NTK ranking is to the sketch width, sketch seed, ridge, and observation scales.

## T. Timing and figures

Collect the per-stage times from the task timelines (`evaluate.py compare --timelines`) and the GPU hours
per arm, with NTK basis fitting and scoring counted. Write the figure scripts on `alf2_paper` so that
they read only the JSON reports and label files listed above.
