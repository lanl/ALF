Active Learning Framework
=========================

ALF builds training datasets for machine-learned interatomic potentials. It
generates structures, samples them with molecular dynamics, labels selected
configurations, and retrains the models as the dataset grows. Sampling can use
uncertainty from ensemble disagreement or from a single model.

Start with the :doc:`CPU quickstart <getting_started/quickstart>` to label,
train, sample and retrain with a small water example. See
:doc:`getting_started/how_active_learning_works` for the ideas behind the loop,
:doc:`getting_started/first_cluster_run` for moving a run to a cluster, and
:doc:`getting_started/your_own_system` for adapting a run to your system.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   getting_started/what_is_alf
   getting_started/how_active_learning_works
   getting_started/installation
   getting_started/quickstart
   getting_started/first_cluster_run
   getting_started/your_own_system
   getting_started/troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: The Active-Learning Loop

   user_guide/configuration
   user_guide/builders
   user_guide/samplers
   user_guide/acquisition
   user_guide/uncertainty_sources
   user_guide/ml_interfaces
   user_guide/qm_interfaces
   user_guide/monitoring

.. toctree::
   :maxdepth: 2
   :caption: Extended Workflows

   user_guide/excited_states
   user_guide/teacher_student
   user_guide/fine_tuning

.. toctree::
   :maxdepth: 2
   :caption: Running On Clusters

   user_guide/parsl
   user_guide/batching
   user_guide/gpu_sizing
   user_guide/running_at_scale

.. toctree::
   :maxdepth: 2
   :caption: Adding Your Own Code

   user_guide/extending

.. toctree::
   :maxdepth: 2
   :caption: Reference

   user_guide/units
   user_guide/glossary
   changelog

.. toctree::
   :maxdepth: 2
   :caption: Examples: Ground State

   examples/simple_water
   examples/simple_water_multi_builder
   examples/periodic_water
   examples/periodic_polymer_lammps
   examples/polymer_clusters
   examples/structure_builders
   examples/carbonate_electrolyte
   examples/seeded_active_learning
   examples/staged_ase_qm
   examples/molten_salt
   examples/il
   examples/uo2
   examples/reactive_sampling
   examples/surface_adsorption
   examples/atom_resolved_uncertainty
   examples/large_scale

.. toctree::
   :maxdepth: 2
   :caption: Examples: Fine-Tuning

   examples/fine_tuning
   examples/mace_fine_tuning
   examples/uma_fine_tuning
   examples/surface_training

.. toctree::
   :maxdepth: 2
   :caption: Examples: Excited States

   examples/acac_excited_pyseqm
   examples/cpp_excited_gpu4pyscf
   examples/molecular_excited_states

.. toctree::
   :maxdepth: 2
   :caption: API Documentation

   api_documentation/modules
   license

Indices And Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
