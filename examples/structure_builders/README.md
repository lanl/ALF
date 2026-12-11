# Structure Builders

Starting configurations for two builders, to preview structures and to adapt for your own system:

| File | Builder task | Builds |
|---|---|---|
| [`nanotube_builder.json`](nanotube_builder.json) | `alframework.builders.nanotube_builder.nanotube_builder_task` | Periodic carbon nanotubes of four chiralities, 8–15 Å repeats, 12 Å of vacuum around each |
| [`nanotube_builder_finite.json`](nanotube_builder_finite.json) | `alframework.builders.nanotube_builder.nanotube_builder_task` | Finite boron nitride tubes, 8–12 Å long, with hydrogen on every bond the cut breaks |
| [`nanotube_builder_decorated.json`](nanotube_builder_decorated.json) | `alframework.builders.nanotube_builder.nanotube_builder_task` | Periodic carbon tubes with one or two nitrogen atoms in the wall, up to one vacancy, and one to three methylamines bound atop carbon |
| [`polymer_builder.json`](polymer_builder.json) | `alframework.builders.polymer_builder.polymer_builder_task` | Periodic boxes of three or four chains at 0.4–0.5 g/cm³: polyethylene, methyl-capped poly(ethylene oxide), and a random ethylene–propylene copolymer |
| [`polymer_cluster_builder.json`](polymer_cluster_builder.json) | `alframework.builders.polymer_builder.polymer_builder_task` | Finite clusters of up to 150, 200 or 300 atoms, whole repeat units capped with hydrogen, cut from boxes of the same three polymers |

The [builders guide](../../docs/source/user_guide/builders.rst) explains every setting.

## Preview Structures

Run this from the example directory with ALF installed:

```bash
python preview.py
```

It builds three structures from each file and writes them to `.extxyz` files next to it for a viewer. The
polymer builder and the decorated tubes' SMILES ligands need RDKit (the `topology` extra); without it, the script
skips those files.

## Use In An ALF Run

Set the builder task from the table as `builder_task`, and point `builder_config_path` at the file. Then
choose a sampler and labeler for the structures:

- **Periodic nanotubes** list `vacuum_axes` `["a", "b"]`, so a k-point spacing gives one point across the
  tube. Samplers keep their cell fixed: leave `end_dens` null.
- **Decorated nanotubes** are periodic like the plain ones. One nitrogen leaves the tube with an odd number of
  electrons and two with an even number, so the file sets no `mult`; set `charge` and `mult` in the builder file
  for a fixed electronic state, or configure the labeler's spin. To catch ligands that fragment or desorb during
  sampling, enable the multi-trajectory sampler's `anomaly_check`.
- **Finite nanotubes** are nonperiodic, in a box with vacuum. A local-basis labeler (ORCA, Q-Chem,
  PySCF) is the usual choice for them. A plane-wave labeler, for matching periodic data, needs a correction
  for the periodic images: VASP applies one by default, and Quantum ESPRESSO needs `assume_isolated`.
- **Polymer boxes** are built at about half a typical polymer density, since rigid chains can't pack
  closer. Compress them during sampling with the sampler's `end_dens`.
- **Polymer clusters** are finite and nonperiodic, like finite nanotubes. Keep them together during
  sampling with a well potential (`well_params`), and leave `end_dens` null. Each box takes several
  seconds to pack before the cut.

The finite tubes cap boron and nitrogen with one hydrogen bond length, 1.1 Å, between the usual B–H and
N–H lengths. Sampling relaxes the caps.
