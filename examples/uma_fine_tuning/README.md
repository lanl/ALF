# Fine-Tuning UMA

ALF fine-tunes copies of a UMA checkpoint's `omol` task on water clusters it selects and labels with
ORCA. Each round starts every copy from the original checkpoint and trains on all labels so far; the
copies' disagreement during MD picks the next structures. The full walkthrough is in the
[UMA fine-tuning example docs](https://lanl.github.io/ALF/dev/examples/uma_fine_tuning.html).

## Before You Run

1. On a machine with network access, accept UMA's license at
   [huggingface.co/facebook/UMA](https://huggingface.co/facebook/UMA), then download the checkpoint.
   Compute nodes only read the file.

   ```bash
   hf auth login
   hf download facebook/UMA checkpoints/uma-s-1p2p1.pt --local-dir foundation
   ```

2. Install ALF's `teacher-uma` extra with `--no-binary lmdb` in a dedicated environment for the ML
   and sampler workers. Keep HIPPYNN and MACE in separate environments.
3. Set `QM_run_command` in `orca_config.json`, and the machine in `parsl_configs.py`.

## Running

```bash
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

ALF ships no model weights. UMA's weights are covered by the FAIR Chemistry License, which you accept on
Hugging Face. Fine-tuned copies are derivative works, so sharing them is subject to it, and publications
using UMA must acknowledge it.
