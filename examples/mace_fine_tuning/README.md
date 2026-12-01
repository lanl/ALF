# Fine-Tuning MACE

ALF fine-tunes copies of a MACE foundation model on water clusters it selects and labels with ORCA.
Each round starts every copy from the original checkpoint and trains on all labels so far; the copies'
disagreement during MD picks the next structures. The full walkthrough is in the
[MACE fine-tuning example docs](https://lanl.github.io/ALF/dev/examples/mace_fine_tuning.html).

## Before You Run

1. Download a MACE checkpoint to `foundation/mace-mp-0-small.model`. Compute nodes often have no network.
2. Install `mace-torch` and ALF's `torchsim` extra in the ML and sampler worker environments.
3. Set `QM_run_command` in `orca_config.json`, and the machine in `parsl_configs.py`.

## Running

```bash
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json
```

The settings follow MACE's naive [fine-tuning recipe](https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html),
with `E0s` set to `estimated` because the labels' isolated-atom energies aren't available.

ALF ships no model weights. You supply the checkpoint, and its license applies: MACE-MP-0 is MIT
licensed, while several other MACE foundation models use the Academic Software License.
