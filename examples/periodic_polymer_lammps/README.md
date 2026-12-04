# Periodic Polymer With LAMMPS Dynamics

Active learning for amorphous polymer boxes, with MD in LAMMPS. The builder packs four chains of polyethylene and
methyl-capped poly(ethylene oxide) into a periodic cubic box of about 120-150 atoms. VASP labels each box (PBE-D3,
Γ point), and HIPPYNN trains periodic models with two interaction layers. The sampler runs each trajectory in
LAMMPS (`driver.engine: lammps`), which writes each atom's ensemble energy spread, a per-atom uncertainty, into a
dump file that you can color atoms by.

Documentation: https://lanl.github.io/ALF/dev/examples/periodic_polymer_lammps.html, and the LAMMPS dynamics
guide at https://lanl.github.io/ALF/dev/user_guide/samplers_lammps.html.

| File | Sets |
|---|---|
| [`master_config.json`](master_config.json) | Tasks and paths, with HIPPYNN training and LAMMPS sampling on GPU nodes |
| [`master_config_cpu.json`](master_config_cpu.json) | The same on CPU nodes |
| [`builder_config.json`](builder_config.json) | Four chains of 3–6 repeat units, packed at 0.65–0.75 g/cm³ |
| [`vasp_config.json`](vasp_config.json) | VASP PBE-D3 at the Γ point; `QM_run_command` starts VASP |
| [`mlmd_config.json`](mlmd_config.json) | LAMMPS on a GPU through KOKKOS, dumping the energy spread as an array, `d2_energy_std` |
| [`mlmd_config_cpu.json`](mlmd_config_cpu.json) | LAMMPS on the CPU, dumping the energy spread as a vector, `d_energy_std` |
| [`hippynn_config.json`](hippynn_config.json), [`hippynn_config_cpu.json`](hippynn_config_cpu.json) | Periodic HIP-NN-TS models for H, C and O, four on GPUs or two on CPUs |
| [`parsl_configs.py`](parsl_configs.py) | `config_gpu` and `config_cpu`, Slurm profiles with placeholders for your site; on CPUs, four samplers per node, each with a quarter of its cores |

It needs ALF with RDKit (the `topology` extra), HIPPYNN, VASP, and LAMMPS with Python ML-IAP (KOKKOS with CUDA for
the GPU configuration).

## Run

Set `QM_run_command` in `vasp_config.json` to how your site starts VASP, such as `srun vasp_gam`, and the
partitions and accounts in `parsl_configs.py`. Copy the directory to a run directory, then run each step from there
(use `master_config.json` for GPU nodes):

```bash
python -m alframework --master master_config_cpu.json --check_config
python -m alframework --master master_config_cpu.json --test_builder --builder_count 4 --builder_output_dir preview
python -m alframework --master master_config_cpu.json --test_qm
python -m alframework --master master_config_cpu.json
```

Each trajectory's LAMMPS log and `energy_spread.lammpstrj` are in `sampling_cpu/dynamics-<molecule id>/`
(`sampling/` with the GPU configuration).
