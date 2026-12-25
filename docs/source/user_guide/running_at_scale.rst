.. _running-at-scale:

Running At Scale
================

A run on many nodes asks more of the shared filesystem, of the coordinator, which submits and collects every
task, and of each training member, which reads every label. This page describes what ALF offers for each, and
what each setting changes. Everything here is off unless you set it, and none of it changes what a run
computes, only how it gets there.

.. _running-at-scale-settings:

Scaling Settings In One Place
-----------------------------

The settings below usually live in three configurations: the master, the sampler's, and the ML
configuration's. A ``scaling`` block in the master configuration takes any of them, by the same names, and
passes each to the configuration that uses it, so a large run can state them together:

.. code-block:: json

   "scaling": {
     "parsl_data_serializer": "pickle",
     "coordinator_trim_after_snapshot": true,
     "disable_transparent_huge_pages": true,
     "label_storage_batch_size": 8192,
     "label_h5_layout": {"compression": "gzip", "level": 1, "shuffle": true, "frame_chunk": 1024},
     "trajectory_summary_path": "records/trajectories.jsonl",
     "coordinator_loop_path": "records/coordinator_loop.csv",
     "returned_metadata": "compact",
     "returned_momenta": false,
     "metadata_files": "per_task",
     "shared_training_data": true,
     "stream_final_evaluation": true
   }

Each setting keeps its own default and meaning, and can still be set in its own configuration instead. One
set in both places with different values stops the coordinator at startup, so neither wins silently. A sampler
or ML setting needs a task that declares it reads it: the multi-trajectory sampler
(``alframework.samplers.batched_mlmd``) declares the sampler settings, and the HIPPYNN multi-node tasks the ML
ones (the HDF5 reader settings also apply to single-node training and fine-tuning). Any other task stops the coordinator at
startup, with a message saying how a task of your own declares a setting. The block is
read when the coordinator starts, which prints the settings it applied, and an edit to it waits for a restart.
A run with ``parallel_samplers`` of 4,096 or more that leaves the serializer, bounded label storage, per-task
metadata files or compact returns off gets a warning naming them.

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Setting
     - Read by
     - What it changes
   * - ``parsl_data_serializer`` ``"pickle"``
     - master
     - Task inputs serialize with pickle, dill only as the fallback, which is much faster
       (:ref:`running-at-scale-coordinator-cpu`).
   * - ``poll_interval``
     - master
     - Seconds between the coordinator's passes, default 60. A finished stage waits up to one before the next
       starts.
   * - ``coordinator_trim_after_snapshot``
     - master
     - Returns the coordinator's freed heap to the system after each stored shard, which can be gigabytes
       for a large generation, in a fraction of a second.
   * - ``write_status_on_change``
     - master
     - The status file is rewritten only on passes where it changed. Each rewrite is a sync and a rename on the
       shared filesystem, which can take seconds while the filesystem is busy, blocking the pass; most passes,
       such as those waiting for nodes, change nothing.
   * - ``disable_transparent_huge_pages``
     - master
     - The coordinator and its child processes opt out of huge pages, which can make large allocations many
       times slower on a busy host (:ref:`running-at-scale-huge-pages`). Workers use ``ALF_THP_DISABLE``.
   * - ``label_storage_batch_size``
     - master
     - Finished labels are written as HDF5 parts while QM runs, which shortens the pause before training from
       many minutes to seconds and keeps the coordinator's memory small (:ref:`running-at-scale-storing-labels`).
   * - ``label_h5_layout``
     - master
     - A lossless layout for those parts: lzf, or gzip at a lower level, with shuffle and whole-frame chunks
       writes and reads them several times faster than the default gzip 6. With many compositions,
       ``group_by`` ``"atom_count"`` publishes a snapshot in a fraction of a second instead of many minutes
       (:ref:`running-at-scale-label-groups`).
   * - ``data_by_reference``
     - master
     - Sampled frames go to QM, and labels come back, through shared files rather than through the
       coordinator (:ref:`by reference <running-at-scale-data-by-reference>`). Sampled frames also need
       ``maximum_stored_labels``. Labels by reference replace the coordinator writing parts with a short
       offline merge of the QM workers' parts (:ref:`labels by reference <running-at-scale-labels-by-reference>`).
   * - ``trajectory_summary_path``, ``coordinator_memory_sample``, ``coordinator_memory_path``,
       ``coordinator_loop_path``
     - master
     - Records for watching a large run: one trajectory summary instead of every metadata file, the
       coordinator's memory, and the time of each phase of its loop (:doc:`monitoring`).
   * - ``returned_metadata`` ``"compact"``
     - sampler
     - Returned structures leave out the per-trajectory arrays their metadata file keeps, so each trajectory
       takes much less coordinator memory and serializes much faster
       (:ref:`running-at-scale-coordinator-memory`).
   * - ``returned_momenta`` ``false``
     - sampler
     - Returned structures leave out their MD momenta, a sizable part of what each returned structure costs.
   * - ``metadata_files`` ``"per_task"``
     - sampler
     - One metadata file per sampler task instead of one per trajectory (:ref:`running-at-scale-small-files`).
   * - ``shared_training_data``
     - ML
     - A member's ranks on a node map one copy of the training arrays instead of each loading its own, which
       for millions of structures is a full copy of the data per rank (:ref:`running-at-scale-training`).
   * - ``stream_final_evaluation``
     - ML
     - The final test accumulates errors and histograms on each rank instead of gathering every prediction,
       which bounds the parent's memory and shortens the test. Its metrics agree with the default to within
       floating-point rounding, not bit for bit.
   * - ``h5_read_workers``
     - ML
     - Processes reading each HDF5 file; by default large files use one per core.
   * - ``h5_read_max_inflight_bytes``
     - ML
     - Optional limit on the estimated decoded bytes of groups in flight during a parallel read.

Settings that size the work stay in their own configurations, since they change what tasks run or what they
run on: ``batching`` (the sampler and QM configurations each have one; see :doc:`batching`),
``maximum_builder_structures``, ``parallel_samplers``, ``target_queued_QM``, ``gpus_per_member``,
``member_nodes`` and ``member_launcher``. Naming one in the block stops the coordinator with a message saying
where it goes. The master configuration's ``sizing`` block can derive the batch sizes, the builder width and the
queue limits from what each task holds and how many labels a round adds (see :ref:`batching-sizing`), and every
run prints its capacity against its Parsl executors at startup (see :ref:`the capacity report <batching-capacity>`). Settings that describe the nodes themselves stay in the workers' environment, set in the
Parsl configuration's ``worker_init`` (for example with ``alframework.tools.worker_setup.worker_setup``):
the node-local environment and caches below, ``ALF_THP_DISABLE``, and ``ALF_TASK_TIMELINE_DIR``.
See the :doc:`multi-node example <../examples/large_scale>` for a complete configuration.

When many nodes start at once, each worker importing libraries from shared storage opens thousands of
small files. Nodes also compete to write package caches in the same home directory. To reduce both
sources of contention, configure a node-local environment and caches. The Parsl helper
``alframework.tools.worker_setup.setup_from_environment`` reads the settings below.

Node-Local Environment
----------------------

Pack the environment once into an archive on shared storage, and set
``ALF_ENV_TARBALL`` to it (``ALF_QM_ENV_TARBALL``, ``ALF_ML_ENV_TARBALL``, and
``ALF_SAMPLER_ENV_TARBALL`` override it for one role). Each block's setup unpacks it into
``$ALF_NODE_LOCAL_DIR`` (by default ``$TMPDIR``, or ``/tmp``) and starts its workers from that copy. A
node unpacks a given archive once: blocks landing on the same node take turns under a lock, and later
blocks reuse the copy. A rebuilt archive, with a different size or modification time, unpacks into a
new directory. If unpacking fails, the block stops with a message instead of starting workers. The
coordinator and Parsl's interchange keep using ``ALF_<ROLE>_PYTHON``, and ALF's own source still comes
from ``ALF_SOURCE``, so a code change needs no new archive.

The environment in the archive must still work after being moved:

- **conda:** ``conda pack -n alf -o alf-env.tar.gz``, with ``conda-pack`` installed in another
  environment. Its ``bin/conda-unpack`` runs after unpacking.
- **uv:** a plain virtual environment can't be moved, since it refers to its base interpreter by an
  absolute path, which would still load the standard library from shared storage. Instead, install a
  uv-managed Python into the directory you will archive, with ``UV_PYTHON_INSTALL_DIR``, install
  ALF's dependencies into that interpreter with ``uv pip install --python <it>``, and archive the
  directory. Set ``ALF_ENV_PYTHON`` to the interpreter's path inside the archive, such as
  ``cpython-3.14.7-linux-x86_64-gnu/bin/python3``.

Unpack the archive on the node, not onto shared storage, and check that its interpreter imports ALF's
dependencies there before a long run.

A provider's ``worker_init`` runs once per block, on its first node. For blocks of several nodes whose
launcher starts workers on all of them (``SrunLauncher``), pass ``all_nodes=True`` to ``worker_setup`` (or
``setup_from_environment``): the setup then runs on every node of the block as one ``srun`` step, and a
node that cannot unpack stops the block. ``all_nodes`` can also be the command that runs one task per
node, such as ``mpiexec -ppn 1``. Reading the archive from shared storage is usually fine, since
decompressing dominates the time to unpack it.

Node-Local Caches And HDF5
--------------------------

``ALF_NODE_LOCAL_CACHES=1`` points ``XDG_CACHE_HOME``, ``MPLCONFIGDIR``,
``NUMBA_CACHE_DIR``, ``TRITON_CACHE_DIR``, and ``CUPY_CACHE_DIR`` at node-local storage. Each new node
then compiles GPU4PySCF's CuPy kernels once; to reuse compiled kernels, set ``ALF_CUPY_CACHE_DIR`` to
a cache filled beforehand. It also sets ``HDF5_USE_FILE_LOCKING=FALSE``, which is safe for ALF, since
it writes each shard once and renames it into place, and readers never see a partial one.

.. _running-at-scale-small-files:

Fewer Small Files
-----------------

A parallel filesystem handles every file creation on a metadata server, and a run that writes one file
per structure sends all of them there at once. On Lustre, a directory's files and subdirectories stay
on that directory's metadata server, and small files may be stored on it too (Data-on-MDT), so giving
each task its own subdirectory still loads the same server. On large Lustre filesystems, single file writes
during sampling can stall for many minutes, with or without per-task subdirectories. A stage waits for its
slowest task, so one stall delays the whole stage, and stalls become more likely as the number of nodes grows.

- Set the sampler's ``metadata_files`` to ``"per_task"``, one file per task instead of one per
  trajectory, or to ``"none"``. The metadata still returns to the coordinator with each structure
  (see :doc:`samplers`).
- Set ``trajectory_summary_path`` so progress plots read one summary file, not every metadata file
  (see :doc:`monitoring`).
- On Lustre, create the run's output directories, such as ``meta_dir`` and
  ``ALF_TASK_TIMELINE_DIR``, before the run, spread over several metadata servers:
  ``lfs mkdir -c 8 <dir>``. ALF keeps a directory that already exists, and new files and
  subdirectories are then spread over those servers. ``lfs getdirstripe <dir>`` shows the layout.

.. _running-at-scale-coordinator-memory:

Coordinator Memory
------------------

The coordinator keeps every sampled structure in memory until its QM task finishes, so its memory
grows with the number of structures in a cycle. With the default settings each structure, mostly ASE atoms
and sampler metadata, costs far more than its coordinates, and with thousands of samplers that reaches tens
of gigabytes, on what is often a shared login node. Finished labels don't add to it: each pass of
the loop moves them to ``held_labels_dir`` on disk (see :ref:`configuration-restarts`), and a store
reads them back one held piece, at most 1,000 labels, at a time.

- Set the sampler's ``returned_metadata`` to ``"compact"`` with ``metadata_files`` ``"per_task"``:
  structures return without the per-trajectory arrays the metadata file already keeps (see
  :doc:`samplers`).
- Set the sampler's ``returned_momenta`` to ``false``: structures return without their MD momenta,
  a sizable part of each. Parsl's interchange holds a serialized copy of every queued QM task.
- Progress plots don't add to it: each update runs in its own new process rather than a fork of the
  coordinator, which would copy much of a large coordinator's memory (see :ref:`samplers-progress-plots`).
- Watch the coordinator's resident memory over a smaller run and scale it by the number of
  structures per cycle before going larger. Setting ``coordinator_memory_sample`` (see :doc:`configuration`)
  records it, with that of Parsl's interchanges, throughout the run.

.. _running-at-scale-data-by-reference:

Finite workflows using the multi-trajectory sampler, immediate frame selection and native batched QM
can hand sampled frames to QM by reference, through files on a shared filesystem, instead of through
the coordinator. This is off unless the master configuration turns it on:

.. code-block:: json

   "data_by_reference": {"directory": "sampling-frames", "sampler_frames": true}

``directory`` is relative to ``master_directory`` unless absolute. The sampler
writes one pickle file per batch with eligible frames and returns trajectory summaries and frame
references. The coordinator counts completed frames toward the normal sampler wave, and QM workers
read the original frames once the wave opens. Both worker roles need access to the same absolute paths.
Set ``maximum_stored_labels`` for a finite workflow and size the spool for the largest in-flight
wave, queued cleanup, and any abandoned files. A receipt publishes a closed, flushed batch file.
ALF keeps each file through QM retries and until its last frame's outcome is recorded. Bounded
HDF5 storage makes successful labels durable as held parts. With legacy storage their input files
stay until the training shard is published. The coordinator retires files in its normal polling loop
and cleans the invocation directory after workers exit. Restart starts a fresh spool and resumes
from persisted status and labels. Remove abandoned directories after the workers have exited.
For debugging exact QM inputs, add ``"keep_files": true`` to ``data_by_reference``. The coordinator
preserves all staged batches and prints the path, file count, and bytes at normal exit. Size a retained
spool for the full debug run. The earlier names of these settings, ``sampler_frame_spool`` and
``keep_sampler_frames``, are refused with a message naming ``data_by_reference``.

.. _running-at-scale-labels-by-reference:

Labels can come back by reference too, with ``"labels": true``. It needs native batched QM and bounded
label storage (``label_storage_batch_size``), and doesn't need ``directory`` or a finite workflow:

.. code-block:: json

   "data_by_reference": {"directory": "sampling-frames", "sampler_frames": true, "labels": true}

Each QM task then screens its labels as the coordinator would, writes the converged ones as one HDF5 part
under ``.alf-label-parts/incoming/`` beside the label store, and returns a receipt with the IDs, the reason
for each rejected label, and each formula's periodicity. The coordinator appends the receipts to the
generation's manifest (``parts.jsonl``), with one sync per pass, so it no longer receives, holds or writes
the labels themselves. Before a snapshot is published, ``merge_workers`` processes (default 16) merge the
worker parts into parts of ``label_storage_batch_size`` labels, so the snapshot and every reader see the
same layout as the coordinator's own parts, and the worker parts are removed (kept with ``keep_files``). A restart counts each
receipt once, whether or not its part was merged, and removes worker parts no receipt names.

Merging is quick next to labeling, and the merged snapshot reads much faster than the unmerged worker parts
would, which is why they are merged.

Durable labels become visible through the atomically published HDF5 snapshot. HIPPYNN training and
fine-tuning read its backing parts directly in serial and parallel, keeping at most one part open per
group reader, and stop with an error if a part is missing, rather than reading HDF5's fill values.
``ALF_H5_READ_WORKERS`` controls group parallelism. Keep the snapshot and its referenced parts
together when moving a run.

.. _running-at-scale-coordinator-cpu:

Coordinator CPU
---------------

The coordinator is one Python process, and it serializes every task's input structures before Parsl sends
them. Parsl does this with dill, a pure-Python pickler, which is slow enough that with thousands of tasks of
hundreds of structures the coordinator spends most of its time serializing, and the last tasks of a stage
start minutes after the first. Two settings cut this substantially:

- The sampler's ``returned_metadata`` ``"compact"`` (see :ref:`running-at-scale-coordinator-memory`):
  fewer objects per structure, much faster to serialize.
- The master's ``parsl_data_serializer`` ``"pickle"`` (see :doc:`configuration`): plain pickle first, dill
  only as the fallback, much faster again.

.. _running-at-scale-huge-pages:

Transparent Huge Pages
----------------------

At scale the coordinator allocates large blocks of memory: harvested results, held-label pieces, and the
arrays of each stored shard. On a host whose transparent huge pages are always on
(``cat /sys/kernel/mm/transparent_hugepage/enabled`` shows ``[always]``), the kernel backs these with huge
pages, and on a busy shared login node that can make large allocations many times slower. Smaller
allocations are much less affected, so small runs don't show it.

A process can opt out for itself and every process it starts, without administrator rights (Linux's
``prctl(PR_SET_THP_DISABLE)``, kept across ``exec`` and inherited by child processes). ALF does this in two
places, each off unless set:

- **The coordinator:** ``"disable_transparent_huge_pages": true`` in the master configuration. The
  coordinator opts out when it starts, before Parsl does, so Parsl's interchanges inherit it.
- **Workers** read ``ALF_THP_DISABLE`` when an ALF task starts. Set it to ``1``, ``true`` or ``yes`` to
  disable huge pages. Values of ``0``, ``false`` and ``no`` leave the system setting in effect. If the
  Parsl configuration calls ``setup_from_environment``, set the variable before starting the coordinator.
  Alternatively, use the initialization lines from ``worker_setup(disable_huge_pages=True)`` in
  ``worker_init``. Child processes inherit the setting, including ensemble members and their ranks.
  For multi-node training, each member's process on each node also opts out when requested.

``grep THP_enabled /proc/<pid>/status`` shows ``0`` for a process once it applies. Training members allocate
the same way as the coordinator: reading the database pads every group into arrays of the full dataset, then
converts them, and the ranks load their setup. On a busy host, reading a large shard is several times faster
without huge pages.

.. _running-at-scale-batched-builders:

Batched Builders
----------------

Each builder task is a Parsl task that the coordinator creates, serializes and tracks. With one structure
per task, a run with hundreds of thousands of trajectories submits as many builder tasks: the coordinator
spends minutes of CPU creating them, and sampling starts late while its workers work through the builders.
A builder that takes ``moleculeids`` and returns a list, with
``maximum_builder_structures`` in the master configuration (see :doc:`builders`), divides that by the batch
size. Matching it to the sampler's batch size (see :doc:`batching`) gives one builder task per sampler task.
A failed builder task loses its whole batch, so a batched builder should draw a structure that fails again
rather than raise.

.. _running-at-scale-storing-labels:

Storing Labels
--------------

Before each training, the coordinator stores the labels held since the last one as a new HDF5 shard, on its
main thread, and then submits the training. The time grows with the number of labels, and reaches many
minutes for a large round. Two things dominate it:

- Compression: shards are written with gzip level 6 on one thread. For coordinates and forces it saves only
  a modest fraction of the space, at several times the time of writing them uncompressed.
- Large allocations: storing builds one array per formula and property, which is slow on a host with
  transparent huge pages always on (see :ref:`running-at-scale-huge-pages`).

Plan for this pause between the end of labeling and the start of training in large runs.

``label_storage_batch_size`` (see :doc:`configuration`) removes most of it: finished labels are written as
HDF5 parts of at most that many structures while QM runs, and at the training boundary ALF publishes one
virtual shard over them. ``label_h5_layout`` chooses a lossless layout for those writes: lzf or a lower gzip
level, HDF5's byte-shuffle filter, and chunks of whole frames instead of h5py's guess, which can split frames
badly. Bounded storage removes almost all of the pause at the training boundary and keeps the coordinator's
memory small, at the cost of writing while QM runs. With gzip level 6 that writing is slowest; lzf or gzip
level 1, with shuffle and whole-frame chunks, writes and reads back several times faster, with similar or
smaller files. Every layout stores the same values.

The shards stay HDF5 with the same datasets, dtypes and values, so trainers and other readers read them
unchanged. Writing parts happens on the coordinator as results arrive, so choose a layout whose writing keeps
pace with your QM wave; keep the default where other tools expect gzip level 6.

Each pass of the coordinator's loop writes one part, then more while a full part's worth of finished labels is
waiting, for up to 30 seconds, so the loop keeps answering while labels don't pile up behind it.

.. _running-at-scale-label-groups:

Grouping Labels By Atom Count
-----------------------------

A shard groups its frames by sorted species list unless told otherwise, which suits data with a few compositions:
each group stores its species once. With many compositions, such as structures drawn from a dozen elements in
varying proportions, almost every label is a group of its own, and every per-group step grows with the number of
labels: creating each group's datasets, mapping them in the snapshot, and every reader opening them in turn.
``label_h5_layout`` ``{"group_by": "atom_count"}`` groups frames by atom count instead (and keeps periodic,
partly periodic and topology-tagged frames apart), storing ``species`` for each frame. Every frame keeps its
values; trainers read either grouping, and a directory may hold both. Frame order changes with the grouping, so
seeded splits differ.

With many compositions, grouping by formula makes nearly one group per label, so publishing the snapshot and
walking its groups take many minutes; grouping by atom count makes a handful of groups and takes a fraction of
a second.

A warning names this setting when a stored shard has more than 10,000 formula groups and more than one group per
ten labels. The NeuroChem interface reads only formula groups, and refuses ``"atom_count"``.

With many distinct atom counts the number of groups stays small, but each group then spans every label part, so
a snapshot maps about groups times parts segments per column; a warning reports a snapshot that maps more than a
million.

.. _ml-multinode-training:

Training Across Several Nodes
-----------------------------

The standard HIPPYNN tasks train on one node, so an ensemble of 8 on a 4-GPU node runs 4
members at a time. The multi-node tasks can spread an ensemble over any number of nodes,
with each member still training on one GPU. To use one, set ``ML_task``:

.. code-block:: json

   {
     "ML_task": "alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_multinode_task",
     "gpus_per_node": 4,
     "member_retries": 1
   }

For several electronic states, use ``train_excited_state_HIPPYNN_ensemble_multinode_task``.
Set the ensemble size with ``n_models`` in the ML configuration, and the nodes in the Parsl
configuration; see :ref:`parsl-multinode-training`. Models are written and loaded the same way
as with the standard tasks.

ALF waits for the whole ensemble
   ALF treats the ensemble as one training task. It promotes the new model only after every
   member has succeeded, and it doesn't store new data or start another training until then.
   Sampling and labeling continue on the current model in the meantime, and finished labels
   wait in ``held_labels_dir`` until the next store. Progress appears in the coordinator's
   output, for example ``Training 0003: 35/40 members finished, 1 retrying, 0 failed``.

Failed members are retried
   A member that raises an error, loses its worker or node, or doesn't finish training is run
   again, up to ``member_retries`` more times. The default is ``1``, and ``0`` turns retries off.
   Members that succeeded aren't rerun. ALF renames a failed member's directory, for example to
   ``failed-model-03-attempt-1``, which ensemble loaders ignore. Nothing is deleted. If a member
   runs out of retries, the others still finish, but ALF doesn't promote that ensemble, and the
   next training starts from a new training ID. There's no time limit, so training waits for as
   long as Slurm keeps a block queued. Retries mainly help with lost nodes: a retried member keeps
   its seed, so a numerical failure is likely to repeat.

Each member uses one GPU
   Each member's GPU comes from its Parsl worker, within any mask set by the scheduler or
   ``available_accelerators``. So ``device_string`` must be ``from_multiprocessing``, ``cuda``, or
   ``cpu``. Without ``available_accelerators``, ALF stops with an error if a node has more workers than
   ``gpus_per_node``, counting every worker pool the launcher starts on the node (see
   :ref:`the capacity report <batching-capacity>`), since members would share a GPU. The coordinator makes this check at
   startup, and ``--check_config`` makes it without starting the run.

Each attempt writes ``placement-model-03-attempt-1.json`` in the ensemble directory, with its
host, worker, device, and start and end times. The record stays even if the node is lost.

.. _ml-multigpu-members:

Several GPUs per member
   Set ``gpus_per_member`` in the ML configuration to train each member on that many GPUs, with
   PyTorch Lightning data parallelism. For example, with ``4`` on 4-GPU nodes, an ensemble of 4
   trains one member per node, on 4 nodes. Each member's Parsl worker must see that many GPUs;
   :ref:`parsl-multinode-training` shows the layouts. Install the ``lightning`` extra in the ML
   worker environment. Both multi-node tasks support it; the single-node tasks stop with an error.
   The ``sizing`` block's ``labels_per_member_gpu`` can set ``gpus_per_member`` and ``member_nodes`` from
   the labels a round adds (:ref:`batching-sizing-training`).

   The batch sizes in the ML configuration, including the scheduler's maximum, are totals across
   a member's GPUs, so each must divide evenly by ``gpus_per_member``. With ``batch_size`` 64 and 4
   GPUs, each GPU trains on 16 per step. Each step is the same as on one GPU, but each GPU
   does less work in it, so 4 GPUs train less than 4 times faster. Measure the speedup before
   relying on it.

   The batch size doesn't grow during such a training, as it does on one GPU. HIPPYNN's Lightning trainer
   keeps the first ``batch_size``, even where ``lightning_training.json`` records a larger one. The learning
   rate starts to fall only after as many plateaus as it would have taken to reach the scheduler's
   ``max_batch_size``. To lower it from the first plateau, set ``max_batch_size`` to ``batch_size``. To train
   with larger batches, raise both.

   Several GPUs also make room for larger networks. Each GPU keeps a whole copy of the model, but
   the memory that grows with the batch is divided among them, and for HIPPYNN networks that is
   usually most of the memory. A network that runs out of memory at some batch size on one GPU can
   train at that total batch size on several. A network whose parameters don't fit on one GPU still
   won't fit, since the model isn't split across GPUs.

   A member trained this way writes the same files as one trained on a single GPU, so it is loaded
   the same way. ``lightning_training.json`` records the devices and the batch sizes per GPU. Some
   things differ:

   - Each GPU validates its own slice of the validation set, and the losses are averaged, which
     early stopping uses. When the set doesn't divide evenly, a few structures count twice.
   - The training set isn't evaluated during training (``fraction_train_eval``), and plots aren't
     made during training. The final evaluation and plots still run on the full splits: each GPU
     predicts every n-th evaluation batch, and the metrics are computed over all of them, so they are
     the ones a single GPU would report.
   - By default a member uses one node. ``member_nodes`` spreads it over several, below.
   - A training loss that isn't finite on any GPU reaches every GPU's weights through the averaged
     gradients, so the member stops at the end of that epoch with a ``FloatingPointError``. Each GPU
     that saw it prints its host and its first such batch: one GPU before the others points at that
     batch or device. The member's seed is printed at the start of training and recorded in
     ``lightning_training.json``, so a member that fails can be trained again with the same seed.

   To train a member on several nodes, set ``member_nodes`` and ``member_launcher``; ``gpus_per_member``
   is then the total, and each node uses ``gpus_per_member / member_nodes`` of its GPUs. The member's
   worker runs ``member_launcher`` followed by ALF's own command. The launcher must start exactly one
   process on each of the member's nodes, each seeing that node's GPUs, give each its node number
   (``ALF_NODE_RANK``, or ``SLURM_PROCID``, ``PMI_RANK``, ``OMPI_COMM_WORLD_RANK`` or ``GROUP_RANK``), and
   stop the others if one fails. With Slurm, for example, on nodes of 8 GPUs and ``member_nodes`` 2:

   .. code-block:: json

      {
        "gpus_per_member": 16,
        "member_nodes": 2,
        "member_launcher": ["srun", "--overlap", "-N", "2", "-n", "2", "--ntasks-per-node=1",
                            "--gpus-per-task=8", "--kill-on-bad-exit=1", "--nodelist=<the member's nodes>"]
      }

   Each node process starts that node's ranks, and they find node 0's address in a small file in the
   member's directory, which must be on storage all its nodes share. The node processes import the same
   ALF as the worker. Each member still takes one Parsl worker, so choosing each worker's group of nodes,
   and giving it a launcher that reaches them, belongs to the site's Parsl configuration;
   the capacity report and ``check_capacity`` count one worker per ``member_nodes`` nodes when they warn
   about members that will wait. :ref:`running-at-scale-training` describes how epoch time scales with nodes.

   These ML configuration settings apply to ground- and excited-state members. The first two are
   off by default.

   - ``shared_training_data`` (``ALF_LIGHTNING_SHARED_DATA=1``): ``true`` writes the split arrays once,
     as ``.npy`` files, instead of into the setup file every rank loads, and each rank maps them, so a
     node holds one copy instead of one per GPU; with ``ALF_NODE_LOCAL_DIR`` set, each node copies them
     there first. The ranks train on the same arrays with the same sampling.
   - ``stream_final_evaluation`` (``ALF_LIGHTNING_STREAM_FINAL=1``): ``true`` bounds memory during the
     final test, as described in :ref:`running-at-scale-training`.
   - ``h5_read_workers`` (``ALF_H5_READ_WORKERS``): how many processes read each HDF5 file, for
     HIPPYNN training and fine-tuning. For large files, ground-state training and fine-tuning
     can use one per core, up to the number of groups. Excited-state training uses one by default.
   - ``h5_read_max_inflight_bytes``: optional positive integer in the ML configuration. It limits the
     estimated decoded bytes of groups being read or waiting to be returned by parallel workers.
     Oversized groups and groups with variable-length values read alone. Training arrays that
     have already reached the trainer also consume memory.

   ``ALF_LIGHTNING_STATS=1`` writes each rank's node, step and epoch times and peak memory to
   ``lightning_stats/`` in the member's directory; steps are synchronized when it is on, so their times
   include the gradient all-reduce.

.. _running-at-scale-training:

Training With Many Labels
-------------------------

Every member reads the whole HDF5 database and screens every structure for close atom pairs before it
trains, and tests the best model on every split afterwards, so these grow with the number of labels. The
screen uses ALF's batched neighbor search, once per training, and the final test is split over the member's
GPUs (see :ref:`ml-multigpu-members`). For a large round, loading and screening the data take minutes before
training starts, and the final test, plots and saving take minutes after it.

The training log reports how long each step of this preparation took, in lines starting with
``Preparation:``: reading the HDF5 data, screening close atoms, conversion and outlier removal, splitting,
E0 values, and the setup written for the ranks. Reading a large shard decompresses each dataset on one
thread, so ALF reads the groups of files of 256 MiB or more in parallel processes, one per available core
up to one per group; the batches are the same, in the same order. The ML configuration's ``h5_read_workers``
sets the number (``1`` reads serially), or ``ALF_H5_READ_WORKERS`` without it. For a large shard, with huge
pages off, several processes read it noticeably faster than one, with identical arrays. Turning off huge pages
(see :ref:`running-at-scale-huge-pages`) matters more.

The parallel reader keeps up to one pending group per reader and returns groups in file order. Set
``h5_read_max_inflight_bytes`` to lower the estimated decoded bytes held by pending reads. A group whose
size exceeds the limit, or whose variable-length values make its size unknown, runs alone. The limit
applies to pending reads. Arrays already received by the training process can use additional memory.

A shard published over parts (``label_storage_batch_size``) is a small file of virtual datasets: ALF counts the
parts it references when deciding to read in parallel, and each process reads the parts' datasets directly
rather than through HDF5's virtual layer, which is several times slower. The arrays are the same.

Data parallelism (see :ref:`ml-multigpu-members`) keeps the time per epoch flat only while a member's GPUs
grow with the labels. On one node, each epoch takes longer in proportion to the labels per GPU (four times
the labels per GPU, four times the epoch). ``member_nodes`` spreads a member over several nodes. Keeping the
batch per GPU fixed as nodes are added gives close to a linear speedup; keeping the total batch fixed gives
less, because each GPU processes fewer structures per second at smaller batches. A larger total batch means
fewer optimizer steps per epoch, so check accuracy before changing it. Reading and preparing the data, and the
final test and plots, don't get faster with more GPUs, and each rank holds a full copy of the data unless the
ML configuration's ``shared_training_data`` is ``true``. Size the ML job's walltime for all of these, and
measure the scaling on your own system with ``ALF_LIGHTNING_STATS=1``.

For ALF's standard Lightning loss and plot graphs, set the ML configuration's ``stream_final_evaluation`` to
``true`` (or ``ALF_LIGHTNING_STREAM_FINAL=1`` in the ML workers' environment) to bound memory during final
evaluation. Each rank accumulates sums and element counts so RMSE
and combined losses use the whole split. For histogram plots, ranks save only the plotted columns temporarily
to ``ALF_NODE_LOCAL_DIR`` or the system temporary directory, then use common bin edges and return bin counts.
Unrecognized loss and plot graphs use the regular whole-split evaluator. The option applies after training
has finished and the ranks have loaded the best checkpoint.

.. _running-at-scale-ntk-bases:

NTK Bases
---------

A sampler that scores with NTK loads a fitted basis, ``ntk_basis.npz``, saved beside the model checkpoint.
When that basis is fitted depends on the model:

- **Ground-state packed HIPPYNN:** you prepare the basis once, after training (see
  :ref:`prepared-ground-state-hippynn-force-ntk`). Sampler workers only read it.
- **Fine-tuned HIPPYNN and UMA members:** with an ``ntk`` block in ``fine_tune``, the training task fits
  the basis after each member trains and records it in ``ntk_fit.log`` (see :doc:`fine_tuning_hippynn`
  and :doc:`fine_tuning_uma`). Sampler workers only read it.
- **Excited-state HIPPYNN:** the first worker to load a new checkpoint fits the basis (see
  :doc:`excited_states`). It holds an exclusive lock on ``.ntk_basis.npz.lock`` in the member directory
  while it fits. Other workers loading the same member wait for the lock, then load the saved basis. This
  happens once per checkpoint, so expect a pause after each retraining. The task timeline (see
  :doc:`monitoring`) records the fit as the ``ntk_fit`` phase.

The lock is a POSIX ``flock`` on the shared filesystem that holds the models, so it needs ``flock`` to work
across nodes. On Lustre, that is the ``flock`` mount option. With ``localflock``, workers on different nodes
don't see each other's locks and may each fit the same basis; the saved file stays valid but the work is
repeated. With ``noflock``, the lock fails and so does the sampler task.

.. _running-at-scale-failed-gpu-tasks:

Failed GPU Tasks
----------------

A Parsl worker runs many tasks, one after another. ALF's tasks free what they held when they fail, including
PyTorch's and CuPy's cached GPU memory in a worker that uses them, before the worker takes its next task, and a trajectory
that fails keeps only its error message (``sampling_error``), not the exception. Ensemble members train in a
child process, so their memory is freed when it exits. Python otherwise keeps a failed task's objects, such as its MD engine
and the tensors of the evaluation that failed, until its cycle collector happens to run. A batch that runs
its GPU out of memory can then leave tens of gigabytes allocated: that worker fails its next tasks almost at
once and, being free first, takes the tasks resubmitted to replace them. Your own tasks do the same when declared with
``alframework.tools.tasks.alf_task`` (see :doc:`extending`); one declared with ``@python_app`` can use
``alframework.tools.task_failure_cleanup.releases_memory_on_failure``, under ``@python_app`` and ``timed``.

The task timeline (see :doc:`monitoring`) records each task's peak GPU memory, to find what grew.

Related
-------

- :ref:`parsl-multinode-training`: one-node blocks, so a lost node only affects its own ensemble members.
- :ref:`ml-multinode-training` and :ref:`ml-multigpu-members`: spreading an ensemble over nodes, and
  training one member on several GPUs.
- :doc:`batching`: several structures per task, so fewer, larger tasks.
- :doc:`gpu_sizing`: measuring batch sizes and GPUs per member on your own hardware.
