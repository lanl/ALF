# Models

## Where it is documented

- [ML interfaces](https://lanl.github.io/ALF/dev/user_guide/ml_interfaces.html): HIPPYNN training, ensemble size,
  and adding an architecture.
- [Fine-tuning](https://lanl.github.io/ALF/dev/user_guide/fine_tuning.html), with pages for
  [HIPPYNN](https://lanl.github.io/ALF/dev/user_guide/fine_tuning_hippynn.html),
  [MACE](https://lanl.github.io/ALF/dev/user_guide/fine_tuning_mace.html) and
  [UMA](https://lanl.github.io/ALF/dev/user_guide/fine_tuning_uma.html).
- [Uncertainty sources](https://lanl.github.io/ALF/dev/user_guide/uncertainty_sources.html): single-model NTK
  uncertainty and other non-ensemble measures.
- Source: `alframework/ml_interfaces/` (`hippynn/`, `fine_tuning/`, `ntk/`).

## Which trainer fits

| Need | `ML_task` |
| --- | --- |
| Train a HIPPYNN ensemble from scratch | `alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task` |
| The same, one member across several nodes | `alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_multinode_task` |
| Fine-tune a pretrained model | `alframework.ml_interfaces.fine_tuning.fine_tune_ensemble_task` |

Fine-tuning takes a `fine_tune` block whose `adapter` names the family:
`alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner`, `alframework.ml_interfaces.fine_tuning.mace.MaceFineTuner`,
or `alframework.ml_interfaces.fine_tuning.uma.UmaFineTuner`.

## Choosing settings

- **Scratch or fine-tuning** is the user's choice; the fine-tuning guide compares them and the teacher-student path.
- **`E0s`** is required for fine-tuning, because the right reference energies depend on the labels' level of theory.
- **Ensemble size**: the ensemble's disagreement chooses frames, so use two or more models unless acquisition uses a
  single model's own uncertainty (NTK). Fine-tuning's `n_models` defaults to 4.
- **Single-model uncertainty**: `fine_tune.ntk` fits an NTK basis after fine-tuning MACE, UMA or HIPPYNN, and the
  loaders `load_mace_ntk`, `load_uma_ntk` and `load_hippynn_ground_state_ntk` serve it to the sampler.
- For transfer learning with separate columns per method, declare `label_references` in the master
  configuration and choose all training targets from one method. See
  [multiple references](https://lanl.github.io/ALF/dev/user_guide/configuration.html#configuration-label-references).
- **Stress** (periodic cells only, off by default): store `"stress": ["stress", "system", 1.0]`, then set
  `stress_key` beside `cell_key` for the HIPPYNN trainer, or `fine_tune.stress_dataset` for MACE and UMA. A HIPPYNN
  model trained on stress is fine-tuned with its `fine_tune.stress_key`. See
  [stress labels](https://lanl.github.io/ALF/dev/user_guide/qm_interfaces.html#qm-stress-labels).

## Common mistakes

- `possible_species` missing an element that the labels contain.
- Installing UMA alongside HIPPYNN or MACE. Use Python 3.14 and a separate UMA worker environment with
  `.[teacher-uma]` and `--no-binary lmdb`. The `full` extra installs the HIPPYNN development commit ALF tests.
- Labels in units other than the pretrained model's (eV and eV/Å for ALF's samplers).
- Requesting stress for a builder that makes molecules or slabs: those labels fail, since stress needs a cell
  periodic in all three directions.
- Training a large network during bring-up. Use a small network and a few epochs for `--test_ml`.

## How to check

`--test_ml` trains or fine-tunes one ensemble from existing shards and can advance the model ID. Check each
member's `training_log.txt` for HIPPYNN or `train.log` for MACE and UMA. For memory errors try a smaller batch
or network, or a larger GPU. See the [GPU sizing guide](https://lanl.github.io/ALF/dev/user_guide/gpu_sizing.html).
