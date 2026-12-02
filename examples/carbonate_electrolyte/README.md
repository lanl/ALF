# Carbonate Electrolyte

Active learning for a lithium-ion battery electrolyte, LiPF₆ in a 1:1 mix of ethylene carbonate (EC) and dimethyl
carbonate (DMC), in periodic boxes. `rdkit_condensed_phase_builder_task` builds every molecule from SMILES and packs
the salt and solvents into a box, a periodic DFT code labels it, and a periodic HIPPYNN ensemble learns from the
labels.

Two profiles share the setup:

| File | Production (VASP on a cluster) | Local (PySCF on one machine) |
|---|---|---|
| Master | [`master_config.json`](master_config.json) | [`master_config_cpu.json`](master_config_cpu.json) |
| Builder | [`builder_config.json`](builder_config.json): 2 or 3 salt pairs in 13–14 Å boxes | [`builder_config_cpu.json`](builder_config_cpu.json): 1 salt pair in 8.5–9 Å boxes |
| Labeler | [`vasp_config.json`](vasp_config.json): PBE-D3(BJ), 650 eV, Γ point | [`qm_config_pyscf_cpu.json`](qm_config_pyscf_cpu.json): PBE, GTH-DZVP, Γ point |
| Sampler | [`mlmd_config.json`](mlmd_config.json): 300–500 K, density drawn toward 1.1–1.4 g/cm³ | [`mlmd_config_cpu.json`](mlmd_config_cpu.json): 300 K, fixed cell |
| Trainer | [`hippynn_config.json`](hippynn_config.json): 8 periodic models | [`hippynn_config_cpu.json`](hippynn_config_cpu.json): 2 small periodic models |
| Resources | [`parsl_configs.py`](parsl_configs.py): Slurm profiles | `config_local_cpu` in the same file |

## How The Boxes Are Built

Each box draws a cell from `cell_range`, one solute set from `solute_molecule_options`, and a target density from
`Rrange`. It places the solutes, then fills the box with solvent molecules, drawn by the weights in
`solvent_molecules`, until the density is reached. No two atoms of different molecules come closer than
`min_dist`.

- **Neutral boxes.** Every solute set is neutral as a whole and every solvent is neutral, so ions are listed in
  pairs, `"[Li+]", "F[P-](F)(F)(F)(F)F"`. The builder refuses a charged solvent or an unbalanced set.
- **Sound geometries.** RDKit has no geometry for phosphorus's six neighbors, so the builder sets the fluorines of
  PF₆⁻ on an ideal octahedron. It checks every embedded molecule for crushed angles and clashes.
- **Reproducible.** The same molecule ID and `seed` give the same box.

## Run Locally

The local profile needs ALF with RDKit (the `topology` extra), PySCF and HIPPYNN. Copy the directory to a run
directory and run each step from there:

```bash
python -m alframework --master master_config_cpu.json --check_config
python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview_cpu
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler
```

- PySCF labels a box in minutes on four threads (`num_threads` in `qm_config_pyscf_cpu.json`).
- The run labels 16 bootstrap boxes, trains the first models, and samples until 20 labels are stored,
  retraining after every 4.

Two small models trained on a few labels disagree very little, even about geometries they describe badly. So the
local sampler's `Escut` (0.1 eV) and `Fscut` (0.005 eV/Å) are set low enough that most trajectories reach a frame
to label. `distcut_frames` `"label"` labels a frame whose atoms come closer than `distcut` instead of discarding
it. Set the cutoffs for your own models from the spreads their trajectories record.

## Run On A Cluster

Set the Slurm placeholders in `parsl_configs.py` and VASP's command and pseudopotentials for your site, then run
`master_config.json` with the same steps. The VASP settings are a starting point:

- **Cutoff.** `encut` 650 eV is about 1.3 times the largest default cutoff (ENMAX) of the PAW potentials used,
  `Li_sv` among them. Labels then span a range of cell volumes without Pulay stress errors, as the sampler's
  density schedule needs.
- **k-points.** `kpts` `[1, 1, 1]` with `gamma` labels every box at the Γ point alone, so a box the sampler
  compresses keeps the same mesh as the rest. VASP's Γ-only build, `vasp_gam`, runs these labels faster than
  `vasp_std`.
- **Dispersion.** `ivdw` 12 adds Grimme's D3 correction with Becke–Johnson damping.
- **Energy.** `free_energy` is stored as the energy, which is consistent with the forces under Gaussian smearing.
  VASP's `energy` is kept as `energyNonDiff`.

The production sampler draws each trajectory's final density from `end_dens`, so the labels cover compressed and
expanded liquid as well as the starting density.
