# Fine-Tuning A Pretrained HIPPYNN Ensemble

ALF samples with a HIPPYNN ensemble you have already trained, labels with ORCA the structures where its
members disagree, and fine-tunes copies of the ensemble on those labels. Each round starts every copy
from the pretrained weights and trains on all labels so far. The full walkthrough is in the
[fine-tuning example docs](https://lanl.github.io/ALF/dev/examples/fine_tuning.html).

## Before You Run

1. Copy each pretrained member to `models/model-0000/model-00`, `model-01`, and so on, each with
   `experiment_structure.pt`, `best_checkpoint.pt`, and `best_model.pt`. ALF samples with it from the
   start, so there is no bootstrap. Don't create `status.txt`.
2. Optionally, put earlier labels in `h5store/` as ALF shards, in eV and eV/Å. Every round trains on them.
3. Put starting structures in `fragment_library/` as ASE-readable `.cfg` files, set `QM_run_command` in
   `orca_config.json`, and set the machine in `parsl_configs.py`.

## Running

```bash
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_sampler
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

To fine-tune once on the labels in `h5store/`, without sampling or labeling, run `--test_ml`.

ALF ships no model weights. HIPPYNN checkpoints load through PyTorch, which can run code stored in the
file, so use only checkpoints you trust.
