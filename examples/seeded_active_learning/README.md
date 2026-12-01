# Seeded Active Learning

ALF starts from structures you provide, and optionally from labels you already have, in place of a
random bootstrap. The full walkthrough is in the
[seeded active learning example docs](https://lanl.github.io/ALF/dev/examples/seeded_active_learning.html).

## Before You Run

1. Put starting structures in `fragment_library/` as ASE-readable `.cfg` files.
2. Optionally, put labeled data in `h5store/` as ALF shards (`data-0000.h5`, `data-0001.h5`, ...). When
   `status.txt` is absent and `h5store/data-0000.h5` exists, ALF skips bootstrap labeling and trains
   `models/model-0000` from those shards. Match the species and data keys in `hippynn_config.json` to them.
3. Set `QM_run_command` in `orca_config.json`, and the machine in `parsl_configs.py`.

## Running

```bash
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_ml
python -m alframework --master master_config.json --test_sampler
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

Run `--test_ml` once `h5store/` holds at least one shard, and `--test_sampler` once
`models/model-0000` exists.
