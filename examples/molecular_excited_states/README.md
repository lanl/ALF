# Learn S₀ and S₁ surfaces from a SMILES panel

This example trains HIPPYNN from scratch on gas-phase CAM-B3LYP/6-31G* TDA
energies and forces. The supplied panel has 24 training molecules and six
whole-molecule holdouts across five carbonyl families. It spans 4–28 atoms
including hydrogens. Replace `panel.json` with a JSON list of SMILES or add
named records with `family` and `split` fields for a larger panel. The default
limit is 30 atoms including hydrogen. Each input must describe a distinct
neutral, connected, closed-shell molecule.

The panel pairs carbonyls with reference vertical excitations (formaldehyde,
acetaldehyde, acetone, acrolein, glyoxal, and propynal) and experimentally
studied methylglyoxal and cyclobutanone with related molecules that vary
branching, ring size, carbonyl position, conjugation, or flexibility.
3-Methylbutan-2-one pairs branching with the two pentanone isomers.
4-Methylcyclohexanone varies substitution at fixed ring size. Propynal
adds a triple bond conjugated with the carbonyl.
The cyclobutanone 200 nm experiment starts in S₂. The S₀/S₁ model here
tests the lower surfaces and off-equilibrium gradients.
[QUESTDB](https://arxiv.org/abs/2011.14675) · [Methylglyoxal spectroscopy](https://doi.org/10.1029/95JD00541) · [Cyclobutanone experiment](https://doi.org/10.1063/5.0266559)

The six whole-molecule tests are 2-methylpropanal (branching), pentan-3-one
(carbonyl position), cycloheptanone (ring size), methacrolein (substitution
next to the conjugated carbonyl), diacetyl (α-dicarbonyl substitution), and
nonan-2-one (larger, more flexible ketone). Their purposes are also recorded
in the panel manifest.

Install ALF and its topology and ALCHEMI extras, HIPPYNN, and GPU4PySCF in
the worker environments. From the repository root, prepare runs with the
same panel and seed:

```bash
python examples/molecular_excited_states/prepare.py /path/to/ensemble --mode ensemble
python examples/molecular_excited_states/prepare.py /path/to/ntk --mode ntk
python examples/molecular_excited_states/prepare.py /path/to/random --mode random
```

Add `--local` to use the single-host Parsl configuration on a workstation with
one GPU. With the default Slurm configuration, set `ALF_PARTITION` and adapt the
worker resources. Use the same settings for all comparisons. From each run
directory:

```bash
python -m alframework --master master_config.json --check_config
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

The example uses ALF's `rdkit_molecules_builder` module for geometry preparation.
It embeds reference conformers and generates screened distortion pools with
farthest-point seed selection. The same functionality is available outside
this example via `python -m alframework.builders.rdkit_molecules_builder`.
`prepare.py` supplies the example's QM, HIPPYNN, and acquisition settings.
The built-in collection builder cycles through the training seed files in
panel order and draws one geometry per molecule on each pass. Failed labels
can be replaced from later passes, so accepted counts can vary by molecule.
Later iterations start from seed geometries or completed label shards and
propagate short S₀ or S₁ trajectories. The molecule's topology follows it
through MD, labeling, and replay. The same HIPPYNN fits both states with a
shared train-split elemental energy reference. Force losses and NTK use real
atoms only.

The initial settings rank by ensemble gap spread, single-model NTK gap
uncertainty, or seeded random selection over frames passing the physical
screens. All use the same bootstrap, label caps, and cohort sizes. Compare
results at equal **accepted** QM label counts. Calibrate the initial ensemble
and NTK acquisition cutoffs on a short pilot run so each policy yields adequate
candidates, and record how many trajectories and QM calculations each policy
needed. Set `ALF_TASK_TIMELINE_DIR` to a run-specific shared directory in
each worker environment. The timeline includes ML training task seconds and
records cold NTK fitting as the `ntk_fit` phase of its sampler task.
