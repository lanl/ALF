# Train Surface Models On CO/Cu(111)

The two masters use the same periodic VASP RPBE labeler and the same builder.
The builder generates clean Cu(111) slabs and CO on atop, bridge, and hollow
sites. It gives each candidate a small, reproducible coordinate perturbation,
so the first set includes different forces even on clean slabs. Sampling uses
fixed-cell MD to preserve the vacuum gap of each candidate. Each trajectory
is limited to 0.1 ps in the example.

| Master | Training | Sampling |
| --- | --- | --- |
| `master_uma.json` | Fine-tune two copies of the UMA-S `oc20` task | UMA ensemble through TorchSim, on CUDA |
| `master_hippynn.json` | Train two periodic HIPPYNN models from scratch | HIPPYNN ensemble through ASE, on CPU |

Run the commands from this directory. The builder uses the neighboring
`surface_adsorption` example's Cu and CO files. If you move the example, update
the relative paths in `builder_config.json`.

1. Install ALF and provide VASP and the Cu, C, and O PAW files. Set
   `VASP_PP_PATH` and edit `QM_run_command` in `vasp_config.json` if you use
   a launcher or wrapper. The example uses 450 eV, Gaussian smearing of 0.1 eV,
   and a 20 Å total vacuum gap before the initial perturbation. The
   `kpoint_spacing_A_inv` setting of 0.15 Å⁻¹ gives a Γ-centered 5 × 5 × 1 mesh
   for this Cu(111) cell and adjusts the in-plane counts for other cells.
   The surface builder marks `c` as a vacuum axis with one k-point.
   Static labels use `EDIFF=1e-7` and allow up to 200 electronic steps.
   Converge the spacing, cutoff, smearing, slab thickness, and vacuum for
   your application.
2. For UMA, install ALF's `teacher-uma` extra with `--no-binary lmdb` in a dedicated GPU
   worker environment. Accept the [UMA checkpoint terms](https://huggingface.co/facebook/UMA)
   on a machine with network access, then run
   `hf download facebook/UMA checkpoints/uma-s-1p2p1.pt --local-dir foundation`.
   The trainer and sampler both select `oc20`. The example uses
   `E0s: "foundation"` to keep that task's energy references for this narrow
   RPBE example. The workers read the checkpoint from disk.
3. For HIPPYNN, install ALF's `full` extra in a separate environment. A single-host Parsl
   configuration and a debug configuration are supplied for both masters.
   Adjust execution resources and the labeling command for your site.

Choose either master for the following checks:

```bash
master=master_uma.json  # or master_hippynn.json
python -m alframework --master "$master" --check_config
python -m alframework --master "$master" --test_builder
python -m alframework --master "$master" --test_qm
python -m alframework --master "$master"
```

`--check_config` validates the inputs. `--test_builder` constructs a candidate,
and `--test_qm` runs one real VASP single point and writes `qm_test.h5` for
inspection. Move that file after each check if you test both masters in this
directory. A full run builds its bootstrap set, trains the ensemble, then
labels structures selected during MD. The two masters have separate status
files and keep shards, models, and scratch files under their own `runs/` paths. The small
label budget is meant to demonstrate the workflow. If the ensemble agrees on
every trajectory, ALF may collect no further labels. Set acquisition thresholds
from your validation errors for production work.

## Prepare Seeds And Set Constraints

The example uses the supplied CO coordinates. For larger SMILES adsorbates,
`relax_smiles: true` minimizes the embedded geometry with RDKit before
placement. You can also supply an externally relaxed structure file. ALF
labels each selected MD frame at its sampled geometry. A gas-phase
adsorption-energy reference is a separate DFT calculation.

Use relaxed bulk input cells for the desired lattice constants. To sample
strain, supply strained bulk cells as additional materials and run
fixed-cell MD for each candidate. The builder config sets
`fixed_bottom_depth_A: 5.0`, which freezes the substrate atoms within 5 Å of
the bottom. Scalar ASE and the batched ASE, TorchSim,
and ALCHEMI engines support this setting. Keep `end_dens` null and
`translate_to_center` false.

Every sampler config here enables `anomaly_check`. A trajectory ends when an
adsorbate splits apart, and the first loss of surface contact is recorded
without ending it. The HIPPYNN example runs one ASE trajectory per task
through `mlmd_trajectories_task`, which runs this check like the TorchSim
examples do.

To test electrostatic finite-size effects, set `slab_dipole_correction: true`
at the top level of the VASP config. Use the same slab and adslab geometries
for each test and separate the scratch directories. Compare dipole off and on and
compare 0.15 Å⁻¹ with 0.12 Å⁻¹ (6 × 6 × 1 on the example cell) using forces
and relative site energies. Start fresh label sets when changing the reference
settings.

## Compare Models On The Same DFT Data

Once one run has written finalized `data-*.h5` shards, copy those files to the
other master's `h5/` directory in a **fresh** run. Copy the bootstrap shard
alone to compare the first training round, or copy a fixed snapshot of all the
finalized shards for a larger comparison. For example:

```bash
mkdir -p runs/hippynn/h5
cp runs/uma/h5/data-0000.h5 runs/hippynn/h5/
python -m alframework --master master_hippynn.json --test_ml
python -m alframework --master master_hippynn.json --test_sampler
```

`--test_ml` trains on the shards already in the selected run directory.
`--test_sampler` loads its trained model and attempts one trajectory. It may
finish without selecting a frame if the acquisition thresholds are not reached.
The same commands work with the UMA master and its own training artifacts.
VASP's force-consistent `free_energy` and forces are stored as `energy` and
`forces` in eV and eV/Å. Both trainers use the same labels and periodic cells.
They choose their own internal validation splits. For a direct comparison,
evaluate both on the same independent VASP frames excluded from both training
runs. Compare force errors, including the adsorbate atoms, and relative
atop, bridge, and hollow energies at the same composition. For adsorption
energies, use clean-slab and isolated-CO reference energies from a consistent
DFT protocol.

## Choose A Starting Model For Another Surface

UMA's pretrained `oc20` task targets RPBE dry adsorption. Its off-the-shelf
predictions do not use r²SCAN. You can initialize a model from UMA and fine-tune
it against r²SCAN energies and forces. Use a separate run and fit energy
references for the new labels rather than reusing the RPBE references. A fixed
composition can only identify reference energy combinations, so add independent
compositions if you need transferable element references.

[MACE-MH-1](https://github.com/ACEsuit/mace/releases) is another starting point.
It has an `oc20_usemppbe` PBE surface head and a separate `matpes_r2scan` head.
Compare the chosen heads on held-out structures at your target level of theory.
For MAPbI₃, start from the [ordered bulk and bond-protection example](../surface_adsorption/README.md),
update the HIPPYNN species if training from scratch, and label that material
with your chosen DFT setup before deciding which model transfers better.

## Chalcogenide Adsorption With UMA OC25

[The master config](master_chalcogenide_uma.json) uses ALF's built-in
`surface_builder_task` to cut stoichiometric zinc-blende (110) slabs from
[conventional bulk cells](chalcogenide_bulks/). For each candidate it samples
CdSe, CdTe, or HgTe and places either methylamine or methylphosphine from
SMILES. The builder picks the N or P anchor by element and places the ligand
near an exposed Cd or Hg atop site. The bootstrap targets 48 accepted VASP
labels and can draw up to 12 additional structures to replace failed labels. Each
material–ligand pair has a one-in-six chance per draw, with the draw determined
by the builder seed and the candidate ID. Realized counts vary by pair.
Record the accepted counts for each pair when comparing models.

The supplied bulk cells are illustrative zinc-blende references. For production
runs, start from geometries relaxed at the labels' level of theory:

1. Relax each conventional bulk cell (`ISIF = 3`) with the label functional and
   dispersion, a higher cutoff to avoid Pulay stress (OC25 used 500 eV), a dense
   Γ-centered mesh, and `EDIFFG = -0.02`. Converge the mesh and smearing first for
   semimetals such as HgTe and HgSe. Use these lattice constants, not experimental
   ones, so the slabs are unstrained at their own level of theory.
2. Cut the (110) slab from the relaxed bulk and relax it at fixed cell
   (`ISIF = 2`) with the label settings, both faces free and the middle layers
   fixed. Zinc-blende (110) surfaces don't reconstruct, but they relax strongly
   by bond rotation, and a bulk-cut surface carries large forces before any
   ligand is placed.
3. Pass the relaxed slab to the builder as `slab_file` in place of `bulk_file`.
   A prepared slab sets its own lateral size and termination, so drop
   `target_a_A`, `target_b_A`, `min_in_plane_A`, `slab_symmetry`, and
   `allow_independent_terminations` for it. `fixed_bottom_depth_A` then freezes
   the bottom 5 Å in the relaxed geometry.

Adsorption energies need the relaxed clean slab and the relaxed gas-phase
ligand, computed with the same cell, mesh, frozen layers, and settings.

The builder selects the two cleavage gaps independently and
requires equivalent faces on the bare slab. With the supplied cells, the
slab is 17.1–18.3 Å thick. The in-plane repeat is 2 by 2, giving surface
dimensions of about 17–18 Å by 12–13 Å and 151 atoms including the ligand.
The cell height is 48 Å with at least 20 Å of vacuum. The reference label
is a single point on the bulk-cut slab with its ligand. TorchSim trajectories
hold the cell fixed and freeze the substrate atoms within 5 Å of the bottom
(`fixed_bottom_depth_A: 5.0`). A depth works even where molecules split the
slab into thin planes. Set it to `0` for a fully mobile slab, or use
`fixed_bottom_layers` to freeze whole planes instead. The same
batched sampler honors either setting, and the VASP single points still label
forces on every atom.

From the repository root, enter `examples/surface_training`. Set the
checkpoint path in [`uma_chalcogenide.json`](uma_chalcogenide.json), the VASP
command in [`vasp_chalcogenide.json`](vasp_chalcogenide.json), and the worker
and PAW paths for your machine. Then run:

```bash
python -m alframework --master master_chalcogenide_uma.json --check_config
python -m alframework --master master_chalcogenide_uma.json --test_builder
python -m alframework --master master_chalcogenide_uma.json --test_qm
python -m alframework --master master_chalcogenide_uma.json
```

The VASP reference follows the OC25 dataset that the UMA `oc25` task was
trained on: RPBE-D3 with zero damping, no spin polarization, 400 eV,
`PREC = Normal`, `LASPH = .TRUE.`, and a slab dipole correction. Its
Γ-centered mesh uses a reciprocal spacing of 0.2 Å⁻¹ in plane and one point
along the vacuum axis. That gives 2 × 3 × 1 for these slabs, the same mesh as
the OC25 dataset. It differs from OC25
where accuracy matters more than a match: Gaussian smearing of 0.05 eV,
`LREAL = .FALSE.`, and `EDIFF = 1e-5`. It uses `AMIN = 0.01` to damp charge
sloshing during electronic convergence. [VASP dipole correction guide](https://vasp.at/wiki/LDIPOL)

Use a consistent licensed PBE PAW release across workers. Set `VASP_PP_PATH`
to the parent of the `potpaw_PBE` directory, and set `VASP_PP_VERSION` for a
versioned directory such as `potpaw_PBE.54`. ASE's default `minimal` setups
use the plain element potentials (Hg, Cd, Se, Te, C, N, P, H), as OC25 does.
Record their `TITEL` lines with the labels. Check reference convergence
before generating the production labels. The labels omit spin–orbit coupling
(`LSORBIT = .FALSE.`).

All four UMA members start each fit from the original OC25 checkpoint and train
on cumulative accepted labels with ALF's 20:2 UMA energy and force loss.
The example retains the foundation elemental references. Check PAW and energy
conventions before comparing absolute energies. The first fit uses bootstrap
labels. Later generations drive fixed-cell batched TorchSim trajectories.
ALF ranks frames by the largest per-atom force disagreement on the exposed
substrate and ligand (ASE tags `1` and `2`). Trajectories continue after
crossing the `0.20 eV/Å` cutoff, subject to the runtime geometry screens.
A frame is also eligible when the largest force component disagreement on
any atom (`force_max`) exceeds `3 × Fscut` (`0.9 eV/Å`), so the rest of the
slab is still monitored. That signal is one component's spread, where the
interface score is the norm of an atom's three, so the same atom can score up
to √3 higher on the interface term.
ALF retains the highest-scoring eligible frame per trajectory and labels up
to two frames from each cohort of four. VASP labels all atoms, and fine-tuning
uses all reference forces. Check how often cohorts fill both label slots in a
short pilot and adjust the cutoff before scaling.
