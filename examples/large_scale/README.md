# Running On Many Nodes

A template for an ALF run on many nodes, with the settings that the
[Running at Scale guide](https://lanl.github.io/ALF/dev/user_guide/running_at_scale.html) describes for
runs of that size. The chemistry is the water cluster of `simple_water`, labeled by a foundation-model
teacher, so the example is about the workflow. Replace the builder, sampler, labeler and trainer with your
own; the scaling settings carry over. The full walkthrough is in the
[many-node example docs](https://lanl.github.io/ALF/dev/examples/large_scale.html).

## What It Sets

- **Task sizes in one place.** The `sizing` block in `master_config.json` states 256 trajectories per
  sampler task, 256 structures per QM task, and 16,384 labels per round. ALF derives the batch sizes, the
  builder width and the queue limits from it, and prints what it derived with a capacity report for each
  stage.
- **The `scaling` block.** It gathers the settings that change how ALF runs at scale, such as
  serialization, label storage, compact sampler returns, shared training arrays, and the records read by
  `run_report`.
- **A label budget.** `maximum_stored_labels` makes the run finite: ALF stores at least that many labels,
  lets the last training finish, and exits.
- **One Parsl worker pool per node** in `parsl_configs.py`: sampler and QM workers each pinned to one GPU,
  and one training worker per node, each ensemble member training on that node's GPUs.

## Running

Download the teacher checkpoint named in `qm_config.json`. Pack the HIPPYNN environment
(`.[full,torchsim,lightning]`) for the sampler and ML workers separately from the UMA environment
(`.[teacher-uma]` with `--no-binary lmdb`) for the QM workers. Use the same Python 3.14 and Parsl
versions in both. Then describe the machine and start the coordinator on a login node.

```bash
export ALF_PARTITION=<partition> ALF_ACCOUNT=<account>
export ALF_GPUS_PER_NODE=4 ALF_CORES_PER_NODE=32
export ALF_SAMPLER_NODES=16 ALF_QM_NODES=4 ALF_ML_NODES=8
export ALF_SAMPLER_RESOURCE_OPTIONS='#SBATCH --gpus-per-node=4' ALF_QM_RESOURCE_OPTIONS='#SBATCH --gpus-per-node=4'
export ALF_ML_RESOURCE_OPTIONS='#SBATCH --gpus-per-node=4'
# The workers' node environment: a packed environment unpacked once per node, node-local caches, no huge pages.
export ALF_ENV_TARBALL=/shared/envs/hippynn.tar.gz ALF_QM_ENV_TARBALL=/shared/envs/uma.tar.gz
export ALF_NODE_LOCAL_CACHES=1 ALF_THP_DISABLE=1
python -m alframework --master master_config.json --check_config
python -m alframework --master master_config.json --test_builder
python -m alframework --master master_config.json
```

`parsl_configs.py` lists every variable it reads. `records/` and `run_report/` show the run as it goes,
and `python -m alframework.tools.run_report .` remakes the report at any time.

To hand sampled frames to QM through a shared filesystem instead of through the coordinator, add
`"data_by_reference": {"directory": "sampling-frames", "sampler_frames": true}` to the `scaling` block.
