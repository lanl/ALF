# Structure Builders

Starting configurations for the nanotube builder, to preview structures and to adapt for your own system:

| File | Builder task | Builds |
|---|---|---|
| [`nanotube_builder.json`](nanotube_builder.json) | `alframework.builders.nanotube_builder.nanotube_builder_task` | Periodic carbon nanotubes of four chiralities, 8–15 Å repeats, 12 Å of vacuum around each |
| [`nanotube_builder_finite.json`](nanotube_builder_finite.json) | `alframework.builders.nanotube_builder.nanotube_builder_task` | Finite boron nitride tubes, 8–12 Å long, with hydrogen on every bond the cut breaks |

The [builders guide](../../docs/source/user_guide/builders.rst) explains every setting.

## Preview Structures

Run this from the example directory with ALF installed:

```bash
python preview.py
```

It builds three structures from each file and writes them to `.extxyz` files next to it for a viewer.

## Use In An ALF Run

Set the builder task from the table as `builder_task`, and point `builder_config_path` at the file. Then
choose a sampler and labeler for the structures:

- **Periodic nanotubes** list `vacuum_axes` `["a", "b"]`, so a k-point spacing gives one point across the
  tube. Samplers keep their cell fixed: leave `end_dens` null.
- **Finite nanotubes** are nonperiodic, in a box with vacuum. A local-basis labeler (ORCA, Q-Chem,
  PySCF) is the usual choice for them. A plane-wave labeler, for matching periodic data, needs a correction
  for the periodic images: VASP applies one by default, and Quantum ESPRESSO needs `assume_isolated`.

The finite tubes cap boron and nitrogen with one hydrogen bond length, 1.1 Å, between the usual B–H and
N–H lengths. Sampling relaxes the caps.
