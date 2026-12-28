ALF Changelog
=============

This log starts with the migration to Python 3.14.

Unreleased
----------

Breaking Changes
~~~~~~~~~~~~~~~~

- **Check GPU4PySCF inputs that carry an ASE charge or spin.** For each of
  ``charge`` and ``mult``, ``gpu4pyscf_excited_state_task`` now reads ALF
  metadata first, then ``atoms.info``, then the QM configuration. Earlier
  runs ignored ``atoms.info``. To reproduce them, put the previous charge
  and multiplicity in the ALF molecule metadata. If the resolved state
  changes, start a separate label directory.
- **Relabel open-shell periodic cells made by ``pyscf_task`` with k-points.**
  PySCF counts unpaired electrons over the whole k-point mesh, and ALF
  passed it one cell's. With more than one k-point, such cells were labeled
  with too few unpaired electrons, or failed. ``mult`` is one cell's
  multiplicity at any ``periodic.kpts``. Closed-shell cells, Γ-point cells
  and molecules are unaffected. Start a separate label directory.
- **Relabel open-shell periodic cells made by ``pyscf_task`` with
  smearing.** With ``periodic.smearing_eV``, both spins shared one Fermi
  level, so the SCF could settle on a different number of unpaired electrons
  than ``mult`` or ``multiplicity`` asked for. Each spin has its own Fermi
  level. A run whose configuration sets both ``multiplicity`` above 1 and
  ``smearing_eV`` stops when it resumes. Start a separate label directory for
  it, and for a run whose structures carry such a ``mult``. Closed-shell cells
  and labels made without smearing are unaffected.
- **Check forces from the legacy Q-Chem task.** Q-Chem rotates molecules to
  its standard orientation by default and prints forces, dipoles and
  quadrupoles in that frame. ``qchem_dft_calculator_task`` stored them beside
  the original coordinates. Labels are right if ``rem`` had
  ``NO_REORIENT TRUE``, ``SYM_IGNORE TRUE`` or
  ``POINT_GROUP_SYMMETRY FALSE``. Otherwise, compare the "Standard Nuclear
  Orientation" in the stored ``qchem.out`` files with your structures, and
  relabel those that differ in a separate label directory. Such labels are
  unconverged, also through ASE's Q-Chem calculator. Energies are unaffected.
- **Python 3.14 or newer is required** on the coordinator and every worker.
  If you use Python 3.12 or 3.13, create fresh environments and update the
  Python paths in your launch scripts and Parsl configuration. Use the same
  Python minor version and Parsl version throughout a run.
- **HIPPYNN 0.1.3 is unsupported as a runtime.** The ``full`` extra uses Git
  to install a pinned HIPPYNN development revision that requires PyTorch
  2.15 or newer. If you call HIPPYNN directly, review the
  `HIPPYNN API changes <https://github.com/lanl/hippynn/blob/cf978aacf4ff2f8e6e10b13c873d20fb7a63110b/CHANGELOG.rst>`_.
- **Reinstall HIPPYNN if you followed ALF's development branch.** The
  revision pinned by ``full`` moved from ``8edb99ad`` to ``cf978aac``.
  Update the coordinator and every worker together, with
  ``pip install -e ".[full]"``. Existing checkpoints load, predict and
  fine-tune as before. Refit prepared NTK bases of models that predict
  charges. New models with three or more interaction layers start training
  from less strongly reduced readouts of the third and later layers.
- **UMA workers need a separate environment.** FairChem 2.27 requires
  PyTorch 2.13. Install ``teacher-uma`` in the environment that runs UMA
  and keep ``full`` in the HIPPYNN environment.
- **Check adsorbate coverage and binding sites on open facets.** The surface
  builder counted second-layer atoms within ``surface_depth_A`` as binding
  sites. ``site_fraction`` then gave twice the requested coverage on
  fcc(100), fcc(110) and bcc(100), and about half of the ``ontop``
  molecules there sat over a buried atom. Only atoms an adsorbate can reach
  from above count now. On square and rectangular facets, ``hollow`` is the
  center of the four atoms; it was off center, and the true hollow was
  labeled ``bridge``. A build fails if higher atoms cover every atom of
  ``surface_elements``. Finish runs in progress first, or start a separate
  label directory. Existing labels remain valid for their structures, but
  recompute coverages from the atoms rather than ``site_coverage``. Sites on
  fcc(111) and bcc(110), and ``mode: random``, are unchanged.
- **Retrain UMA copies fine-tuned for fewer than about 5,000 steps.** The
  sampler loads a running average of each copy's weights. fairchem's fixed
  decay, 0.999, left much of the model after the first step in it, whose
  output head is new and nearly random: 96% after 45 steps, 41% after 900
  and 1% after 4,500. ``fine_tune.ema_decay`` defaults to a decay set from
  the number of steps. Set it to ``0.999`` to reproduce earlier copies.
- **Name the head of a MACE teacher that has several.** MACE used a head
  called "default", or else the first, whatever ``teacher.task`` said, and a
  restart could switch heads without notice. Such a model needs
  ``teacher.options.head``, and ``teacher.task`` is refused for MACE. Remove
  ``task``. If it was meant to pick a head, relabel in a separate label
  directory. To continue a run, name the head its labels came from. The error
  at startup names that head, and ALF compares it with the stored labels. If
  ALF still refuses, because the stored labels record a ``task`` or MACE isn't
  installed on the coordinator, set ``teacher.allow_mixed_labels`` to true
  after checking the head.
- **MACE copies fine-tuned with** ``swa`` **are sampled from their second
  stage.** ALF loaded the first stage's ``mace.model`` and never used
  ``mace_stagetwo.model``, the model MACE trains last. This also applies to
  copies you already have. To keep sampling the first stage, move their
  ``mace_stagetwo.model`` files away. If you use ``fine_tune.ntk`` with
  ``swa``, refit each copy's basis with
  ``python -m alframework.ml_interfaces.ntk.mace <copy's directory>``.
- **Retrain copies of MACE models that read charge and spin.** Fine-tuning
  dropped the charge and multiplicity stored with each label, so ions and
  open-shell structures trained as neutral singlets. To sample another state
  than a neutral singlet, set ``charge`` and ``spin`` in
  ``batched_calculator_options``. Most MACE foundation models take neither
  and are unaffected.
- **Rename** ``fine_tune`` **settings that belong to another model family.**
  A setting the chosen adapter doesn't read had no effect. With
  ``learning_rate`` set for UMA, which calls it ``lr``, copies trained at the
  default rate. Such a setting stops the run at startup, and the error names
  the one to use. To keep what earlier rounds did, remove the setting.
- **Check MACE copies fine-tuned with a** ``replay_file``. MACE replaced
  ``learning_rate``, ``ema_decay`` and ``mace_options.loss`` with 1e-4,
  0.99999 and ``"universal"``. The first two settings apply now, and the
  default decay is the documented 0.9999. Any other ``loss`` stops the run.
  To reproduce earlier copies, remove ``learning_rate`` and ``loss``, and set
  ``mace_options.ema_decay`` to ``0.99999``.
- **Refit older HIPPYNN NTK bases.** The model check now includes distance
  cutoffs that were missing from saved model identities. For prepared bases,
  choose a new ``--basis-file`` and pass that filename as ``basis_file`` when loading.
  The original model checkpoint can be reused.
- **Check runs that sampled in several threads of one process.** This needs a
  Parsl ``ThreadPoolExecutor`` with ``max_threads`` above 1 for the samplers.
  Trajectories sampled side by side by the multi-trajectory sampler shared one
  set of calculators, so some steps used the forces and uncertainties of
  another trajectory. Labels are valid for their structures, but frames may
  have been selected by the wrong uncertainty. Each thread loads its own
  models. ``HighThroughputExecutor`` workers, and the thread executors of the
  shipped examples, which have one thread, are unaffected.
- **Size GPUs again for runs on periodic cells.**
  ``python -m alframework.benchmark`` treated every structure as an isolated
  cluster, where atoms have fewer neighbors, so it suggested training batches
  and trajectory counts that can run out of memory in a run on periodic
  cells. It uses the structure's cell and boundary in both measurements. A
  structure periodic in only one or two directions, or periodic with several
  electronic states, is refused, as in training.
- **Check NTK force scores when using probes.** A positive ``force_probes``
  count alone selects projected RMS in ``score``, ``predict``, ``NTKASECalculator``
  and the generic ``NTKPackedEvaluator``. Pass ``forces=True`` for the previous
  exact RMS, maximum and per-atom scores. Recheck cutoffs calibrated on exact
  scores if you switch to projections. The prepared ground-state loader uses
  ``force_score="exact"`` for exact scores.
- **Check LAMMPS trajectories of small structures with mixed masses.** With
  ``driver.engine: lammps`` and ``friction_per_fs`` above 0, the thermostat
  took the same share of the net random force from every atom, whatever its
  mass, and held structures without fixed atoms above the scheduled
  temperature. At 300 K, a water molecule ran near 765 K, and 96 atoms of
  water ran about 10 K too hot. ALF removes the center of mass's velocity
  instead, as the other engines do. ``kinetic_temperature_K`` of earlier
  trajectories shows their temperature, and their labels remain valid. To
  reproduce them, set ``friction_per_fs`` to 0 and add ``fix langevin`` with
  ``zero yes`` to ``lammps.commands``.
- **Check multi-stage VASP labels with** ``charge``, ``nelect`` **or**
  ``nupdown`` **in** ``input``. ``ase_workflow_task`` and
  ``ase_calculator_task`` didn't store the charge or multiplicity these set,
  so the shards read as neutral singlets. Energies and forces are unaffected.
  The labels store the state VASP ran. If a model reads charge or spin, or a
  dataset mixes states, relabel these structures in a separate label
  directory. A structure whose own charge or multiplicity differs from the one
  ``input`` runs fails before VASP starts; change ``input`` to match, or use
  ``VASP_ase_calculator_task``.
- **Check polar surfaces built from a negative Miller index.** The surface
  builder dropped the overall sign of each ``miller_indices`` entry, so
  ``[0, 0, -1]`` built the (0 0 1) face. The sign now chooses the exposed
  face where the crystal's two faces differ. This affects entries whose first
  nonzero number is negative, on crystals such as wurtzite and zincblende
  compounds. To rebuild the earlier slabs, reverse the signs. Labels already
  computed are valid for the face that was built, which the metadata names
  correctly.
- **Set ``cell_key`` to train HIPPYNN on periodic data.** Without it,
  ground-state training and fine-tuning stop at the first periodic frame.
  They used to fit the labels of a periodic structure to an isolated cluster
  of its atoms. Set ``cell_key`` to ``"cell"`` and retrain. To fine-tune on
  periodic data, start from a model trained with ``cell_key``. If your labels
  do describe clusters, because the labeler ignored the box, the
  troubleshooting page shows how to mark the frames as nonperiodic.
- **A run with a label budget needs its final model to succeed.** Once
  ``maximum_stored_labels`` was met, ALF exited with code 0 even if its last
  training had failed or been interrupted, so the newest model had not seen
  the newest labels. Starting such a run again repeats that training, and a
  failure exits with code 1. To check a finished run, compare
  ``current_model_id`` in its status file with ``current_training_id`` minus
  one; if it is lower, run the same command again.
- **Check nanotubes rolled from a hexagonal ``sheet_file`` with a 120° cell.**
  The nanotube builder applied (n, m) to the file's own vectors, though the
  indices are defined for vectors 60° apart, so (6, 6) built a zigzag tube
  of a bit over half the armchair tube's radius. It now follows the
  convention. To build an earlier (n, m) tube again, ask for (n - m, m), or
  for (n, m - n) if m is larger. ``honeycomb`` sheets, and files with a 60°
  cell, are unaffected. Labels of earlier tubes remain valid.
- **Retrain HIPPYNN models trained with ``quadrupole_key``.** ALF gave
  HIPPYNN the nine components of the quadrupole where it expects six in its
  own order, so most were compared with the wrong one. ALF now passes them in
  that order, without the trace, which HIPPYNN's quadrupole doesn't have.
- **Check HIPPYNN models trained with an energy filter on several
  compositions.** ``remove_high_energy_cut`` and ``remove_high_energy_std``
  compared total energies, which grow with the number of atoms. Large
  structures were left out for their size, and wrong labels within the spread
  of sizes were kept. Both settings compare the energy left after a fit of one
  energy per element, also when fine-tuning. That spread is much smaller, so
  review the limits you set, then retrain. Data with a single composition is
  filtered as before.
- **Check runs that started from the UO2 example.** Its sampler drove the
  density toward 0.9 to 1.1 g/cm³, a tenth of the crystal's 11.3 g/cm³, so
  trajectories expanded the solid. ``end_dens`` in
  ``examples/UO2/mlmd_config.json`` is ``[10.0, 11.5]``. If you copied the
  file, set the range for your material and check the structures sampled.
- **Check runs that started from the molten salt example.** Its boxes were
  8.5 to 13 Å long for 100 atoms, about twice the density of the melts, and
  the sampler keeps the box, so runs sampled highly compressed salts.
  ``box_length_range`` in ``examples/molten_salt/builder_config.json`` is
  ``[12.5, 15]``. The labels are valid, but add structures near your target
  density.
- **Check the location of ``udd_bias_weight``.** The single-structure and
  multi-trajectory MLMD tasks reject a top-level weight that they previously
  ignored. Remove it to reproduce an unbiased run or put it under
  ``MLMD_calculator_options`` to apply the bias. The dedicated
  ``simple_udd_sampling_task`` still accepts the top-level setting.
- **Extended XYZ geometries keep their charge and multiplicity.**
  ``external_geometry_builder_task`` read ``charge`` and ``mult`` from HDF5
  sources and ignored them in ``.xyz`` and ``.extxyz`` files, whose frames
  were labeled with the QM configuration's values. If your files have
  either in their comment lines, labels change: start a separate label
  directory, or set ``keep_stored_state: false`` to reproduce earlier ones.
- **Check explicit null NTK force scales.** If ``fine_tune.ntk.rows`` includes
  forces or is omitted, ``force_scale: null`` previously produced an energy-only
  basis and now fails validation. Omit ``force_scale`` to use 0.1 eV/Å or
  supply a finite positive value. To reproduce the energy-only fit, set
  ``rows`` to ``["energy"]`` and omit ``force_scale``.

Upgrading Your Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~

For HIPPYNN training and sampling, run these commands from the ALF checkout.
Keep the old environment available until you have checked your models.

.. code-block:: bash

   python3.14 -m venv .venv-alf
   .venv-alf/bin/python -m pip install ".[full]"

If you also use UMA as a teacher, create a second environment. The polymer
teacher example uses ``ALF_QM_PYTHON`` to select its worker interpreter and
requires the ``topology`` extra on the coordinator.

.. code-block:: bash

   .venv-alf/bin/python -m pip install ".[topology]"
   python3.14 -m venv .venv-uma
   .venv-uma/bin/python -m pip install ".[teacher-uma]" --no-binary lmdb
   export ALF_QM_PYTHON="$PWD/.venv-uma/bin/python"

**Existing checkpoints.** ALF can load trusted HIPPYNN 0.1.3 checkpoints,
including Coulomb and Wolf models, without converting the files. Before
resuming a campaign, compare the energy and forces for a known structure
in the old and new environments.

**Sparse message passing.** Keep ``hippynn_kernel="sparse"`` in existing ALF
configurations. ALF selects sparse message passing within HIPPYNN's PyTorch
backend for training, sampling and benchmarks.

Improvements
~~~~~~~~~~~~

- Label molecules with ADF through ``ase_calculator_task`` and the optional
  ``ams`` extra. The PLAMS adapter passes the charge and multiplicity of
  each structure, checks electronic convergence and also supports periodic
  stress with BAND.
- For ground-state HIPPYNN sampling with TorchSim or ALCHEMI, set
  ``ntk_batch_size`` in ``batched_calculator_options`` to score several
  structures together at acquisition checks. The default of 1 preserves
  single-structure scoring. This setting is independent of the MD batch size.
- For batched ground-state HIPPYNN sampling, set ``compile_networks`` to
  ``true`` in ``batched_calculator_options`` to compile each member's network
  on first use. Compilation is off by default. The optional
  ``warn_low_distances`` setting controls sensitivity warnings for this
  evaluator independently of compilation.
- ALF names the ensemble members that failed when a retraining gives no
  model, and counts it in ``lifetime_failed_ML_tasks``. Sampling continues
  with the older model.
- ``--check_config`` now catches missing arguments and misplaced options for
  built-in batched loaders before ALF submits sampling tasks. For local
  novelty, put the wrapped loader's options in ``base_options``.
- Build coordination complexes with ``metal_complex_builder_task``. It draws
  from weighted Architector inputs and carries each selected conformer's
  charge and multiplicity to labeling. Set ``architector_python`` to run
  Architector and its xTB bindings in a separate environment.
- Set ``selection_mode: "shuffled"`` in the external geometry builder to use
  every frame once before repeating any, across the bootstrap and all later
  models. ``--test_builder`` reports how many structures repeat a source
  frame. The default, ``"deterministic_hash"``, is unchanged and can repeat
  frames.
- Use ``python -m pytest -m "not real_qm and not real_model"`` to check
  ALF without solving a QM problem or running a neural network potential.
  The full suite retains real solver, training and checkpoint tests.
- Pull requests run shared checks once in the base job and HIPPYNN
  benchmarks in the HIPPYNN job. Tests reuse trained models and render
  training plots as PNG by default.

Bug Fixes
~~~~~~~~~

- The polymer builder keeps stereocenters and double-bond geometries written
  next to an attachment point. It inverted some of these stereocenters, so a
  cellulose repeat unit built amylose, and a double bond written there, as in
  ``[*]/C=C/[*]``, ended the builder process without a message. Labels of
  such chains are right for the structures that were built. Units without
  this stereochemistry build the same boxes.
- ALF loads HIPPYNN models that predict charges, including those trained with
  ``electrostatics_flag``, when a newer HIPPYNN than the one that saved them
  is installed. HIPPYNN's charge layer has since gained inputs, and it can't
  run the older models by itself. ALF adds the inputs on loading and keeps
  the weights and predictions. Refit prepared NTK bases for these models. To
  load a checkpoint in your own scripts, use ``load_checkpoint`` from
  ``alframework.ml_interfaces.hippynn.compat``.
- LAMMPS runs with KOKKOS on several MPI ranks finish when a rank owns no
  atoms, as in a slab with vacuum. With HIPPYNN models of more than one
  interaction layer, that rank skipped an exchange the others waited for,
  and the run hung. This needs the HIPPYNN revision pinned by ``full``.
- LAMMPS ensembles count forces from pairs centered on ghost atoms once,
  including during uncertainty-driven dynamics. HIPPYNN versions that add
  these forces directly to ``data.f`` could cause a startup force mismatch
  or incorrect dynamics on CPUs without KOKKOS. HIPPYNN ``8edb99ad`` and
  earlier are unaffected. Rerun affected periodic or multi-rank
  trajectories with the updated ALF. LAMMPS's per-atom
  stress leaves these pairs out with every LAMMPS release; the global
  pressure includes them.
- ``pyscf_task``, ``gpu4pyscf_excited_state_task`` and the coupled cluster
  calculator accept ``ecp``, PySCF's effective core potential, for
  molecules. ALF had no way to set one, so basis sets made for a potential,
  such as def2 from Rb on, ran without it. Check earlier labels of molecules
  with these elements. Runs that leave ``ecp`` out are unchanged.
- Runs with ``label_storage_batch_size`` or ``data_by_reference: "labels"``
  store labels when only some carry a ``molecule_id``. Publishing the shard
  failed, also after a restart. A label without one reads as empty text, as
  it does in a shard stored at once.
- Ground-state HIPPYNN training reads shards where only some groups have
  ``topology_atom_ids``.
- A run stopped by Ctrl-C, ``SIGTERM`` or an error keeps the labels and the
  training that finished since its last poll. They were lost, and with
  ``poll_interval`` at its default of 60 seconds that could be a minute of
  finished QM work.
- Excited states from ``pyscf_task`` on the CPU converge more reliably.
  ``tda_lindep`` defaults to ``1e-14`` there instead of ``1e-20``, which let
  rounding noise into PySCF's solver, so valid structures could run through
  every cycle and fail. The GPU default stays ``1e-20``.
- When reusing a PySCF or coupled-cluster ASE calculator at fixed geometry,
  changing the charge or spin multiplicity triggers a fresh calculation.
  Check labels from earlier runs that changed only the electronic state
  while reusing a calculator. The PySCF tasks reject malformed gradients
  and stress tensors. GPU4PySCF reports a preloaded multi-GPU backend as
  a device configuration error.
- A bootstrap whose labels all fail to converge stops before storing
  anything, and a restart labels it again. ALF stored an empty shard, or
  kept the failed results of a finite bootstrap, so every restart failed
  too. To recover a run with an empty ``data-0000.h5``, delete that file and
  set ``current_h5_id`` to 0 in the status file.
- A bootstrap whose QM or builder tasks all crash stops after
  ``bootstrap_set`` failures without one label. It built new structures
  forever. It waits for running labels first, and doesn't count builders that
  ended with their allocation.
- ALF and ``--check_config`` refuse, before Parsl starts, a missing or
  unusable ``bootstrap_set``, ``model_path``, ``h5_path`` or ``status_path``,
  a ``finite_bootstrap`` other than true or false (``"false"`` turned it on),
  a ``plotting_utility`` that doesn't load, and ``parallel_samplers`` or
  ``target_queued_QM`` of 0 or less, which left a run idle. Setting either to
  0 during active learning still pauses the run.
- A bootstrap with ``"partial_policy": "full_only"`` QM batches no longer
  stalls when periodic and nonperiodic structures wait in separate batches
  that can't fill. ALF submits them partly filled, as it does in active
  learning.
- HIPPYNN NTK rejects unrecognized elements before they can be treated as
  padding. Prepared bases verify both checkpoint files on load, and models
  trained without force labels can supply forces for packed dynamics.
- A single-state energy-only ``NTKPackedEvaluator`` honors explicit force
  requests and preserves the adaptive energy row. Without a request or
  separate force diagnostics it continues to score energy only.
- Prepared packed HIPPYNN inference checks atomic numbers and periodicity
  together once per evaluation. The single-structure MLMD sampler accepts
  missing or null calculator options as an empty dictionary.
- The reactive builder displaces every structure differently. It applied one
  fixed set of displacements, so each reaction gave the same few structures
  however often it was built. ``rattle_stdev_A`` sets their size, 0.001 Å by
  default as before. ``seed`` and the molecule ID set each random choice.
- The reactive and defect-crystal builders run on Parsl workers again. They
  relied on another module to load ``ase.io`` and ``ase.build``, so every
  task failed in a fresh worker while ``--test_builder`` passed.
- ``reactive_sampling`` starts its NEB band across a periodic boundary when
  that is the shorter way. An atom that crossed one was moved back through
  the whole cell. NEB also checks the reactant, not just the product and the
  images between them. Reactions without periodic boundaries keep their paths.
- The defect-crystal builder searches the whole cell for interstitial sites.
  In a cell that isn't orthogonal it searched only part of it, and in a
  primitive fcc cell it put the interstitial on an atom. Discard such
  structures. Orthogonal cells get the same sites as before.
- PySEQM checks each molecule's ``charge`` and ``mult`` before labeling.
  Use an integer charge and a positive integer multiplicity consistent
  with the electron count. Invalid metadata fails only that molecule,
  so the rest of the batch can proceed.
- ``pyseqm_task`` labels open-shell molecules with its default settings.
  ALF asked for Pulay DIIS, which PySEQM refuses for unrestricted solves, so
  every such label failed. ALF leaves the converger of these solves to
  PySEQM unless the configuration sets ``scf_converger``. Singlets are
  unchanged.
- On Apple Silicon, the ``pyscf`` and ``full`` extras exclude PySCF 2.15.1
  because its source distribution lacks a file required for the build.
- A mistaken edit to a configuration file no longer ends a run. ALF refuses
  limits that aren't numbers, stage settings the task rejects, and a missing
  required setting, and keeps the previous configuration. Settings read only
  at startup, such as ``h5_path``, ``status_path`` and
  ``maximum_stored_labels``, keep their starting value with a warning. At
  startup and with ``--check_config``, ALF also refuses a missing or
  non-numeric ``parallel_samplers``, ``target_queued_QM`` or ``minimum_QM``,
  which stopped a run after its nodes had started.
- Ensemble UDD keeps its signed weight convention. Use a negative
  ``udd_bias_weight`` for exploration. Earlier examples used a positive
  weight, which favors agreement. The single-trajectory UDD task now
  accepts the weight in ``MLMD_calculator_options`` or at the top level.
- ALF rejects invalid UDD settings and checks for at least two members
  when using ensemble disagreement for acquisition or a nonzero bias.
  A zero weight also disables the bias when using gap-seeking.
- ALF stops at startup if ``topology_check`` has an option it doesn't know
  or an ``enabled`` other than ``true`` or ``false``. A misspelled
  ``enabled`` left the bond check off without a message, and ``"false"``
  turned it on. Runs with either mistake may have labeled broken molecules
  or skipped valid ones. ``topology_check`` limits and ``anomaly_check``
  settings are also checked at startup, not by each sampler task.
- With ``acquisition.strategy: "random"``, a trajectory whose predictions
  become infinite or NaN fails. The ASE engine and the single-structure
  sampler could send its broken geometry to QM. The other strategies and
  engines already stopped such trajectories.
- Single-trajectory ASE sampling now supports ``force_rms``. ASE computes
  spreads and UDD in double precision to avoid spurious disagreement
  between identical single-precision predictions.
- HIPPYNN ensembles reject elements missing from a member's one-hot
  encoder. A zero-radius well now gives zero force at its origin.
- The density schedule (``end_dens``) works with ``driver.engine: lammps``.
  Most trajectories stopped at the first check after the cell changed. The
  few that continued through a large compression used incomplete periodic
  images, so their forces were wrong. Rerun those.
- Frames chosen by ``cohort_top_k`` and by ``reactive_sampling`` keep a
  ``charge`` and ``mult`` set in ``atoms.info``. ALF dropped them, so a
  labeler that reads them there used its configured state instead: triplet
  O2 was labeled as a singlet. Check labels of charged or open-shell
  structures from builders or reaction files that set the state this way.
  States in ALF's metadata, where its own builders put them, were kept.
- HIPPYNN models trained with ``electrostatics_flag`` run in periodic cells
  and on several MPI ranks with ``driver.engine: lammps``, without KOKKOS.
  ALF kept too few ghost atoms for their charges. The check at the start of
  each trajectory usually stopped these runs. Forces of trajectories that
  passed it were off by less than 1e-3 eV/Å on the starting structure.
  KOKKOS, which every GPU uses, can't run these models where there are ghost
  atoms. ALF says so, at startup if the configuration shows it, instead of
  reporting that LAMMPS and the evaluator load different models. A finite
  molecule on one rank still runs.
- LAMMPS retains the UDD energy below the bias force threshold and
  rejects nonfinite values in its initial model consistency check.
- LAMMPS can load the ``lammps_model.pt`` that ``build_lammps_pickle``
  saves. Every load failed, and for models trained with
  ``electrostatics_flag`` the file left out the Coulomb energy. Rebuild the
  file for a trained member with ``hippynn_mliap_member`` from
  ``alframework.ml_interfaces.hippynn.mliap`` and ``torch.save``; the
  members themselves are unaffected. If LAMMPS's Python ML-IAP package is
  missing, training stops at the start rather than at the end.
- HIPPYNN training and HIPPYNN, MACE and UMA fine-tuning keep every element
  in each copy's training set. If all frames with a rare element were held
  out, that copy had no fitted atomic energy for it, and the copies could
  disagree by thousands of eV. One such frame moves to training. Other
  splits are the same as before for the same seed. Retrain ensembles whose
  uncertainty is very large for one element that few labels contain.
- HIPPYNN members trained with ``gpus_per_member`` above 1 train until
  ``max_epochs`` or until they stop improving, as on one GPU. They stopped
  after ``termination_patience`` + 1 epochs even while still improving, or
  56 epochs with the defaults. Retrain members whose
  ``training_summary.json`` shows that number of epochs.
- A batch that a HIPPYNN model already fits exactly no longer makes its
  parameters NaN. The derivative of a root mean square error is infinite at
  zero. This happened most easily with one structure in the last batch and
  large total energies, which single precision rounds to steps of about
  1e-3 eV, and ALF kept the best model from before it. Other losses are
  unchanged. A fine-tuned copy keeps the loss its source model was saved
  with, so sources trained by an earlier ALF can still show this.
- With ``compile_networks``, a new batch size no longer compiles HIPPYNN
  networks again. HIPPYNN can time two orders of summation for each batch
  size, and switching between them could trigger another compilation.
  Predictions are unaffected.
- ``VASP_ase_calculator_task`` applies ``initial_magnetic_moments``. It
  ignored the setting without a warning, so magnetic structures started from
  VASP's defaults. A run whose configuration has it stops at a restart,
  because its stored labels were made without it. Remove the setting to
  continue the same way, or start a separate label directory to use it.
- With Quantum ESPRESSO, a structure whose ``mult`` is 1 fails if
  ``input_data`` sets a nonzero ``tot_magnetization``, as other conflicts
  between a structure's state and ``input_data`` do. It ran with the
  configured magnetization, and its label was stored as a singlet. Relabel
  such structures.
- ALF stops at startup if ``input_dft`` names a Quantum ESPRESSO hybrid
  functional, such as ``"hse"``. Every such label failed after ``pw.x`` had
  finished, because ASE doesn't read the final energy of a hybrid run.
- Quantum ESPRESSO's ``CONTROL`` and ``SYSTEM`` sections in ``input_data``
  work in any letter case. ALF dropped them unless they were lower case,
  without a warning, so settings such as ``tefield`` never reached ``pw.x``.
  A run whose configuration has an upper-case section stops at a restart,
  because its stored labels were made without it. Use a separate label
  directory.
- ALF installs ASE below 3.30. With ASE 3.30.0, VASP labels fail for
  structures with a charge, even 0, or a multiplicity, and ``ispin: 2``
  without moments starts nonmagnetic. If you have 3.30.0, install 3.29.0
  and check spin-polarized VASP labels made with it.
- ``VASP_ase_calculator_task`` starts each calculation in an empty directory
  and moves an earlier attempt to ``<molecule>.previous-N``. If VASP failed
  without an error status, the earlier attempt's ``OUTCAR`` was stored as the
  new label, even for another geometry with the same ID.
- With ``kpoint_spacing_A_inv``, ``VASP_ase_calculator_task`` labels molecules
  in a box at the Γ point, so one run can label them beside crystals and
  slabs. These structures failed.
- ``VASP_ase_calculator_task`` refuses a charged molecule in a box that isn't
  cubic, and a charged slab with ``slab_dipole_correction``, before VASP
  starts. VASP stops on the dipole correction for these, so every such label
  failed after its job had launched. Use a cubic box, or set
  ``molecule_dipole_correction`` to ``false``.
- MACE arguments in ``fine_tune.mace_options`` that need a value of true or
  false, such as ``foundation_model_elements`` and ``pin_memory``, accept
  JSON ``true`` and ``false``. ``true`` stopped training, and ``false`` was
  ignored. ``amsgrad: false``, which MACE can't do, is refused. At startup,
  ALF also checks the labels of a ``replay_file`` and, where MACE is
  installed, the names and values in ``mace_options``.
- A HIPPYNN copy whose fine-tuning diverged to NaN parameters counts as
  failed. It counted as complete, and its round's model was used.
- Fine-tuning a HIPPYNN model trained with ``electrostatics_flag`` accepts
  ``"E0s": "average"``, which previously stopped with a ``KeyError``. The
  fit compares the labels with the model's total energy, including its
  Coulomb energy.
- Prepared NTK bases for these models load reliably. ALF could refuse a
  matching basis because the order of the model's two networks varied
  between loads. If ALF still refuses one, prepare it again with a new
  ``--basis-file``. Scores from bases that loaded are unaffected.
