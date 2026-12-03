# Periodic Water With PySCF

ALF learns liquid water in periodic boxes, labeled with periodic DFT (PBE, GTH-DZVP, Γ point) from
PySCF or GPU4PySCF, and trains a periodic HIPPYNN ensemble. The full walkthrough is in the
[periodic water example docs](https://lanl.github.io/ALF/dev/examples/periodic_water.html).

- `qm_config.json` runs on a GPU with GPU4PySCF: `pip install "alf[gpu4pyscf]"`.
- `qm_config_cpu.json` runs on the CPU with PySCF: `pip install "alf[pyscf]"`. For bring-up without a GPU,
  set it as `QM_config_path` in `master_config.json`, along with `parsl_configs.config_1node_cpu_qm` and
  `parsl_configs.config_debug_cpu_qm`, which run the QM tasks on CPU nodes.

`parsl_configs.config_1node` runs four GPU4PySCF workers per GPU node, each pinned to one GPU, as GPU4PySCF
requires. `master_config_espresso.json` already uses the CPU variants.

## Running

Set the machine in `parsl_configs.py`, then:

```bash
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

If many structures fail to converge, the builder's boxes are probably too strained: raise `min_dist` or
lower the density range in `builder_config.json`.
