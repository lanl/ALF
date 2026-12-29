.. _water-batched-dynamics:

Simple Water With Batching
==========================

Once :doc:`simple_water` runs, ``examples/simple_water_multi_builder`` introduces batching. Each
``simple_multi_condensed_phase_builder_task`` builds five water structures. ALF buffers them and submits up to
five trajectories to each ``mlmd_trajectories_task``, and TorchSim advances them together. A partial batch can
launch after five seconds.

Run It On A CPU
---------------

``master_config_cpu.json`` uses the quickstart's PySCF labels, small HIPPYNN models, and local threads, and adds
TorchSim on the CPU. Unlike the quickstart, it keeps going after the initial fit, so you can watch batched
sampling select frames for labeling. Install the ``torchsim`` extra as well as ``full``, then from a fresh copy of
the example:

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"
   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 5
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

``--check_config`` reports the batch width and that one builder task fills a sampler batch. The run labels 15
bootstrap dimers and trains, samples batches of five trajectories with that model, labels the frames they
select, retrains after 10 new labels, and stops at 25, in a few minutes on one core. Each sampler task writes one
metadata file per trajectory under ``sampling_cpu/task-*/``.

Models trained on so few labels can differ widely in how much they disagree, so ``mlmd_config_cpu.json`` sets
``Fscut`` below that range and every trajectory selects a frame. That keeps the demonstration reliable, but it
isn't a cutoff to use for real models. See :doc:`../user_guide/acquisition` for choosing cutoffs.

Run It On GPUs
--------------

For GPUs, ``master_config.json`` keeps the Slurm profile, with ORCA labels and TorchSim on the sampler GPUs.
Install the ``torchsim`` extra in the sampler worker environment with the PyTorch build for your GPU. The Slurm
template requests four GPUs per sampler node and runs up to one worker per GPU. Adapt scheduler requests, worker
counts, and ``gpus_per_node`` together for your hardware, then follow :ref:`water-cluster-check` from a fresh copy
of the example.

``mlmd_config_alchemi.json`` holds the same settings with the ALCHEMI engine; set ``sampler_config_path`` to it
and install the ``alchemi`` extra to use it. See :ref:`samplers-multi-trajectory` for the engines and
:doc:`../user_guide/batching` for sizing.
