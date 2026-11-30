# ALF 2.0 paper: case-study design

This branch holds the scripts for the ALF 2.0 paper's case studies: pilots, reference preparation,
qualification, evaluation, and benchmarks. ALF itself, including the features the case studies show, is
on `development`. This note records the design decisions, the reasons for them, and the checks still to
run. It describes plans, not results. [RUNBOOK.md](RUNBOOK.md) lists what to run, in order.

## The two case studies

| | Case study 1 | Case study 2 |
| --- | --- | --- |
| System | Methylamine and methylphosphine on zinc-blende (110) CdSe, CdTe and HgTe; HgSe held out | About 100 molecules (H, C, N, O) in several chromophore families, about ten whole molecules held out |
| Reference | VASP, RPBE-D3 | GPU4PySCF TDA, S0–S5 (functional and basis settled by the pilot) |
| Model | UMA-S OC25, fine-tuned | HIPPYNN, multi-state, trained by ALF |
| New feature shown | Atom-resolved acquisition | Single-model NTK uncertainty |
| Compared | Pretrained, seed-only and ALF-adapted UMA | Ensemble, NTK and random acquisition |

Both use 4-member ensembles where an ensemble is used. Arms are compared at equal accepted label counts,
with matched propagation, labels per round, stopping rule and architecture, two or three seeds per arm,
and validation against DFT that no run selected.

## Case study 1: ligands on chalcogenide surfaces

### Model

UMA OC25 only. The labels' level of theory matches the OC25 dataset's (below), and UMA's Open Catalyst
tasks are RPBE-based. MACE has no OC25 model, and MACE-MH-1's surface head is PBE, so a MACE arm would
partly measure a functional mismatch.

### Acquisition

The sampler (`sampler_chalcogenide_uma.json`) ranks frames by the largest per-atom force disagreement on
the exposed substrate and ligand (`force_atoms: {"tags": [1, 2]}`; the surface builder tags them 1 and 2).
An all-atom `force_max` term at `3 × Fscut` keeps the rest of the slab eligible. Trajectories continue
after a cutoff, and cohort top-k selection labels up to two frames per cohort of four. The bottom 5 Å of
the substrate is frozen (`fixed_bottom_depth_A: 5.0`); a depth, rather than a layer count, freezes a real
slab bottom even where molecules split a substrate into thin planes.

NTK is optional here: an arm only if `uma_pilot.py ntk-cost` shows per-atom NTK scoring is affordable at
MD check frequency, otherwise an offline check that NTK and the ensemble agree on where the uncertainty
sits. Full fine-tuning can't use NTK, so an ensemble-against-NTK comparison needs both arms in the same
mode (LoRA, or head-only).

### Reference calculations

`vasp_chalcogenide.json` follows OC25's DFT where it sets the level of theory. OC25's settings are
`SOLVENT_BASE_FLAGS` in fairchem's `src/fairchem/data/oc/utils/vasp_flags.py` at commit `dba2f17`, the
commit the OC25 paper cites:

| Setting | OC25 | Here |
| --- | --- | --- |
| Functional, dispersion | RPBE, D3 zero damping (`IVDW 11`) | same |
| Spin | not spin-polarized | same |
| `ENCUT`, `PREC`, `LASPH` | 400 eV, Normal, True | same |
| Dipole correction | along z | same, centered on the slab |
| k-points | `round(40 / |a|) × round(40 / |b|) × 1` | same rule (`kpoint_length_A: 40`), Γ-centered; 2 × 3 × 1 for these slabs |
| `LREAL` | Auto | False |
| `SIGMA` (Gaussian) | 0.1 eV | 0.05 eV |
| `EDIFF` | 1e-4 eV for training data | 1e-5 eV |

The last three differ where accuracy matters more than a match. Spin–orbit coupling is omitted; these
energies and forces don't need it.

POTCARs: fairchem writes OC inputs with ASE's `setups="minimal"` on the PBE family, and ALF's VASP
interface uses the same default. For this system that selects the plain element potentials (Hg, Cd, Se,
Te, C, N, P, H; in the PBE.54 library their `TITEL` dates are 2000–2002). Neither code fixes the library
release, so record the `TITEL` lines with every set of labels.

OC25's element list includes Hg, Cd, Se and Te. No public source gives per-element counts, so how well
Hg-chalcogenide surfaces are covered is unknown; if poorly, present the result as adaptation to chemistry
outside the pretraining data.

### Surfaces

Zinc-blende (110). Every surface atom is 3-coordinated on both faces, and the slab is nonpolar,
stoichiometric and symmetric. The builder's slabs are 9 layers (18 Å) of 16 atoms, 4 × 2 primitive
(110) cells (about 18 × 13 Å), so one ligand is 1/8 monolayer with periodic images about 13 Å apart.

- Zinc-blende (100) is polar with 2-coordinated surface atoms. The builder refuses a symmetric,
  stoichiometric (100) slab; without that requirement it makes an all-anion top face and an all-cation
  bottom face, with a built-in dipole. Physical (100) facets on nanocrystals are cation-rich and need
  X-type ligands for electron counting; ALF's builders keep ligands neutral for now.
- Wurtzite (100), the m-plane, is the nonpolar counterpart of zinc-blende (110). Oas et al. (Nano Lett.
  2026) model wurtzite CdSe (100). It exists only for CdSe in this panel, and the builder currently cuts
  it with 2-coordinated atoms rather than the stable 3-coordinated dimer termination.

The (110) surface doesn't reconstruct but relaxes strongly by bond rotation (surface anion out, cation
in, about 30°). A bulk-cut surface carries large forces before any ligand is involved, the surface cation's
empty dangling bond after relaxation is the Lewis-acid site amines and phosphines bind to, and adsorption
energies need relaxed endpoints. So the case study starts from DFT-relaxed geometries (`relax.py`):

1. Relax the conventional bulk cells (`ISIF 3`) at the labels' level of theory, at 500 eV to avoid Pulay
   stress, with a dense Γ-centered mesh and `EDIFFG -0.02`, as OC25 relaxed its own bulks
   (`SOLVENT_BULK_VASP_FLAGS`). Converge the mesh and smearing for the semimetallic HgTe and HgSe first.
   Use the DFT lattice constants, not experimental ones, so the slabs are unstrained at their own level
   of theory.
2. Cut the (110) slabs from the relaxed bulk and relax them at fixed cell (`ISIF 2`) with the label
   settings, both faces free and the middle layers fixed, so the bottom face is a relaxed surface too.
   Compare the bond-rotation angle and buckling with the literature. Give these slabs to the builder as
   `slab_file`; `fixed_bottom_depth_A` then freezes the bottom 5 Å in the relaxed geometry. A UMA
   pre-relaxation can save DFT ionic steps, but the final geometries are DFT's.
3. Relax methylamine and methylphosphine in a large box at Γ.
4. Keep the cell fixed from then on, in labels and MD.

The bootstrap adslabs are not relaxed: the builder places ligands on the relaxed slabs, and ALF's MD
explores from there. Before production, check that reducing the cell height from 48 Å to about 38 Å
(about 15 Å of vacuum above the ligand, with the dipole correction) changes a single-point energy by less
than 1 meV/atom, and check the 2 × 3 × 1 mesh and 0.05 eV smearing for HgTe and HgSe slabs against
4 × 6 × 1.

### Pilots, before the production labels

`uma_pilot.py modes` fine-tunes one copy per mode (full, LoRA, head-only) on the 48 bootstrap labels and
scores each, and the foundation model, on the HgSe holdout: adsorbate, near-adsorbate and all-atom force
errors, and relative pose energies. Run at the example's 10 epochs, then LoRA and head-only again at 30 to
rule out undertraining, with two seeds. fairchem's own recipe is full fine-tuning; LoRA for UMA is ALF's
addition. This is also the first check that UMA fine-tuning improves held-out accuracy in ALF.

`uma_pilot.py ntk-cost` times per-atom NTK scoring on the 23 interface atoms of a 151-atom slab against
the MD force call, for LoRA and head-only copies.

### Comparison and validation

- The seed-only arm gets the same label budget as the ALF arm (96 builder labels against 48 bootstrap
  plus 48 selected). Random selection from the same kind of MD is the stronger control
  (`master_chalcogenide_uma_random.json`, which differs from the ALF arm only in its acquisition and
  run paths).
- Validate against DFT without DFT MD, which costs days per picosecond at 151 atoms: compare binding
  energies and poses from VASP relaxations with each model's (`chalcogenide.py` reports metal–donor
  distance and donor tilt), and score every model on one test set pooled from every arm's MD. One short
  AIMD trajectory (HgTe with methylamine, about 1 ps) is an optional figure.
- Adsorption energies are `E(adslab) − E(slab) − E(ligand)`, all relaxed with the same cell, mesh, frozen
  layers and settings. The fine-tuned model has only seen adslabs, so the validation set includes clean
  slabs and ligands, and relative pose energies and forces remain the headline metrics.
- Figures: per-atom uncertainty maps on selected frames (stored under `atomic_uncertainty` in the
  sampling metadata), and a per-atom calibration plot of force error against spread for interface,
  subsurface and frozen atoms. VASP labels every atom, so this needs no extra calculations.

## Case study 2: molecular excited states

### Sampling

State-selected adiabatic dynamics in every arm, without gap-seeking, so every arm draws candidates from
the same kind of dynamics. NTK's gap scores (`ntk_dE##`) focus labels on uncertain gaps without biasing
the dynamics. Gap-seeking remains in the paper only as a described ALF capability. Decide in the pilot
which states to propagate (`prepare.py` cycles over S0–S5 by default). No S1–S0 gap filter is applied:
earlier work applied one after active learning because it ran nonadiabatic dynamics, and this paper
doesn't. State which model drives MD in each arm (the ensemble mean, or the single NTK model).

### Panel

`panel_100.json` (`prepare.py --preset paper`): 100 molecules, H, C, N and O only, at most 30 atoms,
in nine families (saturated carbonyls, cyclic ketones, conjugated carbonyls, dicarbonyls, aromatic
carbonyls, benzenoids, aza-aromatics, five-membered heteroaromatics, hydrocarbon π systems). It keeps the
molecules of `panel.json` and `chromophores.json` up to 30 atoms and adds molecules in the same families.
84 train, 10 are held out (one per family, two for saturated carbonyls, each with its stated purpose),
and the 6 of `property_validation.json` form the validation split. One molecule per family is marked for
qualification. Every stereocenter and double bond is specified, and acetylacetone is its Z enol.

The bootstrap is shared by every arm: 84 × 12 = 1,008 six-state labels, with 4 spare seeds per molecule.
Each arm then adds 12 labels per training molecule (about 1,000). Three arms and two seeds come to about
1,000 + 6 × 1,000 labels; price them with the pilot's time per label. Report errors per family and per
molecule as well as pooled.

### Reference pilot

The goal is to show ALF's capabilities, including labeling many states at once, so the case study keeps
S0–S5. Run them on relaxed and distorted structures of the qualification molecules with CAM-B3LYP,
comparing 6-31G*, def2-TZVP, and def2-TZVPD if affordable (`qualify.py --bases`). def2-TZVP fits easily on a GPU: the largest molecule,
nonan-2-one, has about 420 basis functions. Report each root's character (valence n→π* or π→π*, or
Rydberg) per family. Without diffuse functions, the S2–S5 Rydberg states of saturated carbonyls come out
too high and mix with valence states, so either use def2-TZVPD or weight the panel toward conjugated
carbonyls and dicarbonyls, whose low-lying states are mostly valence. Record convergence, wall time, peak
memory, how often roots reorder between neighbouring geometries, and how often higher roots fail. The
timings also size the reference trajectories below.

### Comparison and validation

- Validate against DFT dynamics, which is affordable for molecules: short TDA trajectories (about 0.5 ps
  at 0.5 fs) on S0 and S1 for two or three held-out molecules, comparing ML-MD distributions of key
  coordinates and gaps and scoring every arm on the same DFT frames; nuclear-ensemble absorption spectra
  across S1–S5 from each model's S0 MD against TDDFT single points on the same geometries, the showcase
  for many-state labeling, with the cost ratio; and a test set pooled from every arm's MD. Experimental
  vertical excitations test TDDFT rather than ALF, so they serve only as context.
- Score the ensemble arm both as its ensemble mean and member by member (mean and range over the four
  members), against the single models of the NTK and random arms. The member scores compare the labels
  each policy chose; the ensemble mean also credits the ensemble's averaging.
- Measure "cheaper": GPU hours and wall time for 4 ensemble copies against one model plus the basis fit
  and NTK scoring, at equal accepted labels. With about 2,000 training frames and six states the basis
  fit is substantial; include it, and measure whether fewer force rows keep the ranking. Plot uncertainty against actual error per state and per gap
  for the ensemble and NTK, and check the NTK ranking's sensitivity to sketch width, sketch seed, ridge
  and observation scales.

## Framing

Gap targeting and covariance-based selection have prior art, so the acquisition method isn't claimed as
new. Present NTK as a cheaper single-model alternative to an ensemble at equal accepted label counts, and
claim savings in reference calculations only if the production runs show them. Record the ALF and paper
branch commits for every production run.

## Sources checked

- OC25 dataset paper, arXiv 2509.17862 (DFT settings, §5.1.3).
- fairchem `vasp_flags.py` and `vasp.py` at commit `dba2f17b46273533eccd7768a8a0fd028878fe86`.
- ColabFit OC25 dataset page (element list).
- B. G. Levine, C. Ko, J. Quenneville, T. J. Martínez, Mol. Phys. 104, 1039 (2006), on TDDFT conical
  intersections.
- A. R. Tan et al., arXiv 2305.01754 (2023), single-model uncertainty against ensembles.
- arXiv 2606.12704 (2026), a comparison of seven fine-tuning strategies for universal MLIPs.
- V. Oas et al., Nano Lett. 26, 12111 (2026), DOI 10.1021/acs.nanolett.6c02896.
