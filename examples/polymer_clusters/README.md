# Polymer Clusters

A small active-learning run on one machine. The builder packs short polyethylene and methyl-capped poly(ethylene
oxide) chains into a periodic box. It then cuts a cluster of 30 or 40 atoms out of the box: whole repeat units, with a
hydrogen on each bond the cut breaks, as the OPoly26 dataset cuts its clusters from polymer cells. PySCF labels each
cluster at B3LYP/STO-3G, and two small HIPPYNN models train on the labels. MD on the clusters, held together by a
well potential, finds more structures to label.

| File | Sets |
|---|---|
| [`master_config_cpu.json`](master_config_cpu.json) | Tasks, paths, and a finite run: 16 bootstrap labels, then sampling until 24 are stored |
| [`builder_config_cpu.json`](builder_config_cpu.json) | Six chains of 3–5 repeat units at 0.45–0.5 g/cm³, cut into clusters of at most 30 or 40 atoms |
| [`qm_config_pyscf_cpu.json`](qm_config_pyscf_cpu.json) | PySCF B3LYP/STO-3G on one thread |
| [`mlmd_config_cpu.json`](mlmd_config_cpu.json) | 300 K MD of up to 0.25 ps with a spherical well (`well_params`, 8 Å) that keeps each cluster together, low uncertainty cutoffs, and close contacts labeled |
| [`hippynn_config_cpu.json`](hippynn_config_cpu.json) | Two small HIP-NN-TS models for H, C and O |
| [`parsl_configs.py`](parsl_configs.py) | `config_local_cpu`: the sampler, labeler and trainer as local threads |

It needs ALF with RDKit (the `topology` extra), PySCF and HIPPYNN.

## Run

Copy the directory to a run directory, then run each step from there:

```bash
python -m alframework --master master_config_cpu.json --check_config
python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler
```

- `--check_config` checks every configuration without running anything.
- `--test_builder` writes four clusters to `preview/structures.extxyz`, with a `report.json` of their formulas and
  sizes. Open them in a viewer.
- `--test_qm` labels one cluster and prints its energy and forces. A cluster takes seconds to a minute on one thread.
- The run labels 16 bootstrap clusters, trains the first two models, and then samples until 24 labels are stored,
  retraining after every 4 new ones. Labels go to `h5store_cpu/`, models to `models_cpu/`, and progress to
  `status_cpu.txt`.
- `--test_sampler` runs one trajectory with the latest models and reports where it stopped.

Two small models trained for a few epochs on a few labels disagree very little, even about geometries they
describe badly, so `Escut` (0.1 eV) and `Fscut` (0.005 eV/Å) are set low enough that most trajectories reach a
frame to label within the run. `distcut_frames` `"label"` labels a frame whose atoms come closer than `distcut`
instead of discarding the trajectory, which teaches the models what too close looks like. Set the cutoffs for
your own models from the spreads their trajectories record.

## Larger Clusters With A Teacher

`master_config_teacher.json` labels clusters of up to 150, 300 or 500 atoms with UMA's molecular task (`omol`)
instead of PySCF, through ALF's teacher labeler. UMA's `omol` task was trained on OMol25 data, at the DFT level of
OPoly26. Its other files:

| File | Sets |
|---|---|
| [`builder_config_teacher.json`](builder_config_teacher.json) | Polyethylene, capped poly(ethylene oxide) and an ethylene–propylene copolymer: 28–32 chains per box, cut into clusters of at most 150, 300 or 500 atoms |
| [`qm_config_teacher_uma.json`](qm_config_teacher_uma.json) | The UMA small checkpoint and its `omol` task, labeling up to 4 clusters at once |
| [`mlmd_config_teacher.json`](mlmd_config_teacher.json) | The same MD as the PySCF run, with a 20 Å well for the larger clusters |

Use two Python 3.14 environments with the same version of Parsl. From the ALF checkout, install
`.[full,topology]` for the coordinator, builder, sampler and trainer. In a separate environment for UMA,
install `.[teacher-uma]` with `--no-binary lmdb`. The `config_teacher` profile starts a local QM process
with that environment's Python. Set `ALF_QM_PYTHON` to its absolute path.

Accept the license for the gated UMA weights on Hugging Face. Use the Hugging Face CLI to download the
checkpoint into the run directory, then start ALF in the HIPPYNN environment.

```bash
hf auth login
hf download facebook/UMA checkpoints/uma-s-1p2p1.pt --local-dir teachers
export ALF_QM_PYTHON=/path/to/uma/bin/python
python -m alframework --master master_config_teacher.json --check_config
python -m alframework --master master_config_teacher.json --test_builder --builder_count 3 --builder_output_dir preview_teacher
python -m alframework --master master_config_teacher.json --test_qm
python -m alframework --master master_config_teacher.json
```

Each box holds about 2,000 atoms and takes several seconds to pack. The run labels 16 bootstrap clusters, then
samples until 32 labels are stored, retraining after every 8.

## Scale Up

The clusters here are small so that every step runs on a laptop. For a real dataset:

- Raise `cluster.atoms` (OPoly26 uses 150, 200 and 300 atoms), with enough chains for the box to hold the largest
  cluster: `examples/structure_builders/polymer_cluster_builder.json` cuts 300-atom clusters.
- Label with a molecular code at a production level, such as ORCA at OPoly26's ωB97M-V/def2-TZVPD, or with a teacher
  model for molecules.
- Train larger models on a GPU, and run more samplers and labelers at once.
- Raise the well's `r_start` to clear the largest cluster.
