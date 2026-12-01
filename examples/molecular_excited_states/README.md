# Learn S₀ And S₁ Surfaces From A SMILES Panel

This example trains HIPPYNN from scratch on gas-phase CAM-B3LYP/6-31G* TDA energies and forces for the
ground state and the first excited state of a panel of carbonyl molecules. `prepare.py` writes one run
directory for each acquisition mode (ensemble, NTK, or random), with the same panel, bootstrap and seed.

## The Panel

`panel.json` holds 24 training molecules and six whole-molecule holdouts across five carbonyl families,
from 4 to 28 atoms including hydrogens. It pairs carbonyls with reference vertical excitations
(formaldehyde, acetaldehyde, acetone, acrolein, glyoxal, and propynal) and experimentally studied
methylglyoxal and cyclobutanone with related molecules that vary branching, ring size, carbonyl position,
conjugation, or flexibility. For example, 3-methylbutan-2-one pairs branching with the two pentanone
isomers, 4-methylcyclohexanone varies substitution at a fixed ring size, and propynal adds a triple bond
conjugated with the carbonyl. The cyclobutanone experiment at 200 nm starts in S₂, so the S₀/S₁ model
tests the lower surfaces and off-equilibrium gradients.
[QUESTDB](https://arxiv.org/abs/2011.14675) · [Methylglyoxal spectroscopy](https://doi.org/10.1029/95JD00541) · [Cyclobutanone experiment](https://doi.org/10.1063/5.0266559)

The holdouts are 2-methylpropanal (branching), pentan-3-one (carbonyl position), cycloheptanone (ring
size), methacrolein (substitution next to the conjugated carbonyl), diacetyl (α-dicarbonyl substitution),
and nonan-2-one (a larger, more flexible ketone). Each holdout's `transfer_test` field records what it
tests.

To use your own molecules, pass `--panel` with a JSON list of SMILES, or of named records with `family`
and `split` fields. Each must be a distinct neutral, connected, closed-shell molecule of at most 30 atoms
including hydrogens (`--max-atoms`).

## Running

Install ALF with its `topology` and `alchemi` extras, HIPPYNN, and GPU4PySCF in the worker environments.
From the repository root, prepare one run per acquisition mode:

```bash
python examples/molecular_excited_states/prepare.py /path/to/ensemble --mode ensemble
python examples/molecular_excited_states/prepare.py /path/to/ntk --mode ntk
python examples/molecular_excited_states/prepare.py /path/to/random --mode random
```

Add `--local` to use the single-host Parsl configuration on a workstation with one GPU. With the default
Slurm configuration, set `ALF_PARTITION` and adapt the worker resources. Then, from each run directory:

```bash
python -m alframework --master master_config.json --check_config
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

## How It Works

`prepare.py` uses ALF's `rdkit_molecules_builder` to embed reference conformers and generate screened
distortion pools with farthest-point seed selection; the same functionality is available as
`python -m alframework.builders.rdkit_molecules_builder`. It also writes the example's QM, HIPPYNN, and
acquisition settings.

The collection builder cycles through the training seed files in panel order and draws one geometry per
molecule on each pass. Failed labels can be replaced from later passes, so accepted counts can vary by
molecule. Later iterations start from seed geometries or completed label shards and propagate short S₀ or
S₁ trajectories. Each molecule's topology follows it through MD, labeling, and replay. One HIPPYNN model
fits both states, with an elemental energy reference fitted on the training split. Force losses and NTK
uncertainty use real atoms only.

## Comparing Acquisition Modes

The modes rank frames that pass the physical screens by ensemble gap spread, single-model NTK gap
uncertainty, or seeded random choice. All use the same bootstrap, label caps, and cohort sizes, so compare
results at equal **accepted** QM label counts. Calibrate the ensemble and NTK cutoffs on a short pilot
run so each mode yields enough candidates, and record how many trajectories and QM calculations each mode
needed. To record per-task timings, set `ALF_TASK_TIMELINE_DIR` to a run-specific shared directory in each
worker environment; the timeline includes ML training time and records NTK fitting as the `ntk_fit` phase
of its sampler task.
