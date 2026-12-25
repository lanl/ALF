# AGENTS.md - ALF

Use this guide for changes to ALF itself. For campaign setup and troubleshooting, start with
[the ALF skill](skills/alf/SKILL.md).

## Design Ethos

ALF serves many systems, models, QM codes and clusters. Discuss tradeoffs with maintainers when a change
conflicts with these principles.

1. **Keep modules general.** Put dataset recipes in application configs and backend details in their adapters.
   For example, a labeler implements k-point spacing without knowing which dataset requested it.

2. **Give each setting one meaning.** Share defaults, validation and units across ground-state training,
   excited-state training and fine-tuning. See `alframework/tools/splits.py` and `ntk_settings` in
   `alframework/ml_interfaces/fine_tuning/__init__.py`.

3. **Make new behavior opt-in.** Honor explicit values. Omitting a new setting must preserve existing behavior
   and generated commands. Get maintainer agreement to change a meaning or default, including physics corrections.
   Document affected runs and how to reproduce earlier results.

4. **Record what changes the labels.** Use `alf_task(label_settings=...)` and `alframework/tools/label_settings.py`
   to record the effective policy after resolving defaults, config and native inputs. A k-point spacing is a
   policy. Each structure's mesh is its result. See the VASP dipole correction. On resume or append, check
   compatibility at startup, before launching Parsl or writing labels. On mismatch, stop and report the fields
   and both values. If provenance is missing, explain how to recover it from the original inputs or start a
   separate dataset.

5. **Validate early.** Check configuration with `validate_config` and `--check_config`. Check runtime data as soon
   as it arrives. Name the offending setting, value and remedy. For small splits give available and required counts.
   Handle backend limits in the integration code.

6. **Use native inputs.** Pass through settings the backend already accepts. Document how they interact with
   ALF-managed settings and which names ALF owns, as for groups and variables in `lammps.commands`.

7. **Route model capabilities through adapters.** For NTK uncertainty, fine-tuning and similar features, extend
   the affected model's adapter. Reject unsupported requests at startup, naming the model and feature.

8. **Use familiar names and units.** Accept names such as `surface_elements` before internal indices exist.
   Document physical units for inputs, defaults and thresholds.

9. **Keep dependencies light.** Prefer existing dependencies. Add optional ones as extras in `setup.py` and
   import them only where used.

10. **Keep workflows working with supported dependency versions.** Prefer published packages where possible.
    For features that need a newer revision, check compatibility in one module when the feature is requested.
    Name the required revision in the error and document how to install the tested revision.
    Support CPU, CUDA and ROCm where available and document limits.

11. **Check scaling.** Consider how work grows with atoms, frames, trajectories, ensemble size and nodes.
    Batch operations, reuse results, keep tensors on device and avoid per-step synchronization and unnecessary
    quadratic work. Explain how settings affect cost.

12. **Keep warnings visible.** Limit any filter to the specific upstream warning and affected call or test.
    Document when it can be removed.

13. **Keep public branches portable.** Check the diff for private data, research material and site details
    before committing. See Contributing.

14. **Reuse existing code.** Search first. Keep each scientific convention, validation rule, conversion and
    transformation in its owning module. Extract helpers to remove duplication, isolate a dependency or simplify
    complex logic. Avoid pass-through wrappers. Compare behavior before consolidating and preserve scientific
    distinctions.

15. **Test observable behavior.** Extend an existing case first. Preserve distinct scientific conditions and
    failure modes. See Test Standards for choosing stand-ins, real integrations and independent expectations.

## Verification

Use the affected entry point. For new settings or validation changes, run `--check_config` on a representative
config. For the CPU water example, run
`python -m alframework --master master_config_cpu.json --check_config` from `examples/simple_water/`.

Run the relevant stage in a disposable run directory when a real execution is needed. Standalone
`--test_builder --builder_count 4` previews structures locally. Check the executor, budget and output paths
before `--test_qm`, `--test_ml` or `--test_sampler`. They start Parsl and update run state. See
[Stage Test Commands](docs/source/user_guide/configuration.rst#stage-test-commands) for prerequisites and outputs.

When adding a setting, run a representative existing config with the setting omitted and check the affected output
or generated command. Then enable the setting and verify its documented effect. For changes to label
compatibility, check both a compatible resume and a mismatch that must stop before writing. Report which checks
ran and identify any backend or hardware path you could not exercise.

## Where New Code Goes

ALF's Parsl coordinator runs builders, labelers, trainers and samplers. A master config names their tasks by dotted
path and points to four stage configs. Keep stage code with its stage and shared machinery in `alframework/tools/`.
Give each topic a module and isolate optional dependencies so unrelated imports work.
Add an example page under `docs/source/examples/` for each new directory in `examples/`. API pages are generated.

Extend a calculator config, engine, acquisition option or model adapter before introducing a task. Model-specific
code lives in the model package if one exists, otherwise in the feature's per-model module. Import helpers from
their defining module as described in `docs/source/api_documentation/modules.rst`.

Look in `alframework/tools/` before adding a helper.

- `config.py` provides `integer`, `finite_float` and `load_module_from_string`.
- `files.py` provides `cached_sha256` and `resolve_path`.
- `molecules.py` checks charge and multiplicity with `checked_state`.
- `molecular_topology.py` provides `import_rdkit`.

Include tests, a user-guide section, the applicable `alframework.testing` contract check and an example or
preview when users need one.

| Adding | Where | Also |
| --- | --- | --- |
| A builder | `builders/<name>_builder.py`, with a task `<name>_builder_task`. Shared placement and randomness helpers stay in `builders/` (`ligand_placement.py`, `rng.py`) | A row and section in `builders.rst`; `check_builder_task` |
| A QM code that ASE drives | First `ase.generic.ase_calculator_task` with a calculator config. Code-specific preparation goes in `qm_interfaces/ase/<code>.py` (as `vasp.py`, `espresso.py`); multi-stage calculations use `ase/workflow.py` | `qm_interfaces.rst`; `check_labeler_task`; `label_settings` if it changes what labels mean |
| A QM code with its own Python API | A package `qm_interfaces/<code>/` (as `pyscf/`) | The same |
| A foundation-model teacher | `qm_interfaces/teacher_interface.py` | `teacher_student.rst` |
| An ML architecture or trainer | `ml_interfaces/<model>/` (as `hippynn/`) | "Adding New ML Architectures" in `ml_interfaces.rst`; `check_evaluator` |
| A fine-tuning family | An adapter class in `ml_interfaces/fine_tuning/<family>.py` | `fine_tuning_<family>.rst`; "Adding A Model Family" in `fine_tuning.rst` |
| NTK uncertainty for a model | An `NTKAdapter` subclass (`ml_interfaces/ntk/adapter.py`), in the model's package or in `ml_interfaces/ntk/<model>.py` | `uncertainty_sources.rst` |
| A dynamics engine | `samplers/engines/<name>.py`, registered in `BUILT_IN_ENGINES` (`engines/factory.py`). A packed engine subclasses `PackedMLMDEngine` (`engines/packed.py`) | "Dynamics Engines" in `extending.rst`; `check_engine` |
| An acquisition strategy, score term, selection mode or cohort selector | `samplers/acquisition.py` (`STRATEGIES`, `SCORE_TERMS`, `SELECTION_MODES`, `COHORT_SELECTORS`, dispatched in `select_candidates`). A selector with its own math gets a module in `samplers/` (as `adaptive_ntk.py`) | `acquisition.rst` |
| An uncertainty source | A model's own score, reported through `observe_uncertainty` or `alf_uncertainty`. A model-independent score is a wrapping loader in `samplers/` (as `local_novelty.py`) | `uncertainty_sources.rst` |
| A sampler task | `samplers/<name>_sampling.py`, only when no engine or acquisition option fits | `samplers.rst` |
| Machinery shared across stages | `tools/<topic>.py` | The page of the subsystem it serves |
| A Parsl template | An example's `parsl_configs.py`; `alframework/parsl_resource_configs/` only for maintained site templates | `parsl.rst` |

Paths in the table are relative to `alframework/`, and the docs pages are in `docs/source/user_guide/`.

## Environments

- Use Python 3.14 or newer. Install with `python -m pip install -e ".[tests]"`, adding extras from `setup.py` as
  needed. The `full` extra installs PySCF and the tested HIPPYNN development commit from Git.
- Install UMA in its own environment with `python -m pip install -e ".[teacher-uma]" --no-binary lmdb`. Add
  `tests,pyscf` for the UMA CI job. HIPPYNN and fairchem-core need different Torch versions, and MACE and UMA
  have needed different e3nn versions. Keep `full` and `teacher-mace` out of the UMA worker environment.
- CI tests Python 3.14 in separate base, HIPPYNN, engines, MACE, UMA and LAMMPS jobs. Mirror the job that
  matches your change in `.github/workflows/unit-tests.yml`. Use `python -m pytest --durations=20` for timings.
  Tests default to headless plotting and PNG for HIPPYNN's training plots. Explicit PDF exports still use PDF.
- ALF supports HIPPYNN development. Load historical checkpoints with `load_checkpoint` or `load_saved_tensors` from
  `alframework.ml_interfaces.hippynn.compat`, which update old electrostatic members to the installed version.
  When updating the pin, verify prediction and continued training from older checkpoints. The nightly caller on
  main also checks the latest development head in the HIPPYNN, engines and LAMMPS jobs. One additional MPICH job
  tests a development revision with `MLIAPInterface.atom_properties` until upstream supports it.
- LAMMPS with KOKKOS on the CPU is compiled and tested only by the nightly caller and by manual runs of the workflow.
  After changing the LAMMPS engine, start a manual run on your branch.
- No CI job has a GPU. Before a release, and after changing how an engine uses its device, run the engine tests on
  a GPU node with CUDA or ROCm builds of PyTorch, the engines and LAMMPS, and check which ones skip. PyTorch calls
  both kinds of GPU `cuda`:

  ```bash
  ALF_TEST_ENGINE_DEVICE=cuda python -m pytest tests/test_dynamics_engines.py tests/test_sampler_coordinator.py \
      tests/test_gap_seeking.py tests/test_own_uncertainty.py tests/test_sampling_windows.py
  ```

## Choosing Tests

For a focused change, the fast tier plus tests of the changed behavior and affected integrations are enough.
For example, use `python -m pytest tests/test_ntk.py -k mace` for MACE NTK changes. Look for skips and check
CI for optional backends missing locally. Use `python -m pytest --durations=20` to find slow tests.

### Broad Changes To Shared Code, Dependencies Or Test Selection

```bash
python -m pytest -m "not slow and not integration and not real_qm and not real_model"
python -m pytest -m "real_qm or real_model"           # backend checks in the current environment
python -m pytest -m science                           # numerical and physical properties
python -m pytest -m integration                       # real coordinator and Parsl runs
python -m pytest                                      # full suite; optional packages that aren't installed skip
```

The first command runs the fast tier. The markers are defined in `pytest.ini`. Run the fast tier while you
work, then the modules you changed and the full suite before a commit.

## Documentation

Run the strict CI build from `docs/`. Documentation-only changes need only this build.

```bash
rm -f source/api_documentation/alframework*.rst
sphinx-apidoc --separate --implicit-namespaces --module-first -d 5 \
    -o source/api_documentation ../alframework
sphinx-build -W --keep-going -b html source build/html
```

`sphinx-apidoc` skips pages that already exist, so the `rm` clears pages from an earlier build that would miss new
or moved modules. Don't pass `-f` to `sphinx-apidoc`: it overwrites the tracked
`source/api_documentation/modules.rst`.

## Code Standards

Match the surrounding code. Keep unrelated renaming and reformatting in separate changes.

- **Tasks.** Define a stage task with `@alf_task(role, declares=..., validate_config=..., label_settings=...)` from
  `alframework/tools/tasks.py`; the roles are `builder`, `sampler`, `QM` and `ML`. Trainers that submit one task per
  ensemble member use `@alf_join_task`. New task functions end in `_task`.
- **New settings.** Read each key by its literal name, or declare it, so `--check_config`'s unread-key warning
  (`alframework/tools/config_keys.py`) and `tests/test_examples.py` accept it. Reject bad values in
  `validate_config`. Record it through `label_settings` if it changes what labels mean. Document it on its stage's
  user-guide page.
- **Optional imports.** Import heavy or optional packages inside the functions that use them, and say so in the
  module docstring. Put version differences in a compat module or a supported-versions list, never in scattered
  `try` blocks.
- **Errors.** Full sentences that name the setting (dotted, such as `fine_tune.ntk.rows`), the value received
  (`{value!r}`), and what is allowed or how to fix it.
- **Style.** There is no linter. Lines stay within about 120 characters. Each module opens with a docstring that
  explains its design and reasons. Function docstrings may be plain reStructuredText prose or Google- or
  NumPy-style sections, which the docs build renders through `sphinx.ext.napoleon`; match the module's existing
  style. Type hints are sparse; don't add them wholesale. Document constants with `#:` comments. Match the quoting
  and layout of the file you edit.
- **Comments and docstrings.** Describe the behavior, scientific convention or reason for a choice. Use
  neutral inputs in snippets. Keep the details of particular examples, datasets, benchmark runs and machines
  in their own documentation. Retain names needed to identify an interface or credit a method. Check for
  case-specific references when reviewing comments and docstrings in shared code, tests and workflows.
- **Moving a module.** Register the old path in `alframework/_moved_modules.py`, so configs and pickles that name
  it keep working with a `FutureWarning`.
- **Plug-ins.** Builders, labelers, evaluators, engines and fine-tuners follow the contracts in
  `docs/source/user_guide/extending.rst`; check one with `alframework.testing`.
- **Data.** ALF stores energies in eV, lengths in Å and forces in eV/Å. Each `properties_list` entry specifies
  `[dataset, scope, multiplier]`. Apply the multiplier once when writing labels. Structures travel as
  `MoleculesObject` (`alframework/tools/molecules.py`); label shards are written by `alframework/tools/data_shards.py`.
- **Names.** State-aware code names energies `E0`, `E1`, ..., forces `F0`, `F1`, ... and gaps `dE01`; ground-state
  code keeps `energy` and `forces`. Call the Levine-Coe-Martinez bias "gap-seeking".

## Test Standards

- **Choose a meaningful assertion.** Check ALF's API, units, storage and physics with independent values and
  asymmetric data that exposes swapped indices, states, atoms, signs or components. Check counts before loops.
  A plausible, finite result can still be wrong. For example, relabeling must preserve charge and multiplicity.
- **Consolidate equivalent paths.** Parameterize where useful. Reuse fixtures, calculators, tasks and trained
  checkpoints when they fit. Keep specialized fixtures local. Reserve training, processes and distributed
  execution for checks that need them.
- **Demonstrate a regression.** Show the test failing before the fix and passing afterward. Preserve assertions
  and numerical tolerances. Judge quality by defects caught, reliability, runtime and maintenance cost.
- **Choose the smallest useful calculation.** Use known outputs from `tests/helpers/fakes.py` for signs and units.
  Keep at most one small, well-conditioned real calculation per external path to check execution, shape and
  finiteness. Avoid QM finite differences, comparisons against a QM code's own results and convergence-sensitive
  systems. Finite differences of a model's own outputs can check ALF's wrappers.
- **Stand-ins copy the real API.** A stand-in for a package that isn't installed must match the real package's
  names and signatures.
- **Keep solver and model calls explicit.** Use fixed outputs for bookkeeping, conversion and reporting checks.
  Mark an actual QM solve `real_qm(backend="pyscf")` or use the relevant backend name. Mark tests that build,
  train or evaluate an ML potential `real_model`, including tests of random weights. Shared trained ensembles
  in `tests/conftest.py` mark their consumers. On PRs and development pushes, use `hippynn_only` for expensive
  tests the HIPPYNN job covers alone. Keep mixed-backend tests in a job with all required dependencies.
- **Names.** Test names are sentences that keep the tool or method under test, such as
  `test_a_misspelled_sampler_key_is_named_with_the_setting_it_resembles`. Test files stay generic
  (`tests/test_<topic>.py`) so new tools fit in existing files, and each starts with a docstring saying what it
  covers.
- **Mechanics.** A test must not be able to pass while checking nothing. Skip on missing packages with
  `pytest.importorskip` or the helpers in `tests/helpers/engines.py`. Mark a test `slow` when it trains a model, uses a
  training fixture, starts processes, or takes more than about half a second; `integration` when it drives a real
  coordinator, Parsl or `python -m alframework`; and `science` when it checks a numerical or physical property
  against an independent value. Linux-only and GPU tests skip elsewhere.

## Docs Standards

- **Accurate.** Check every default, setting name, unit and behavior against the code before writing it.
- **General.** The user guide describes ALF without naming materials; config snippets use neutral systems or
  placeholders. Example pages and `examples/` hold material-specific settings and walkthroughs.
- **For users.** No results, timings or memory figures from internal runs, and no qualification status. State
  effects qualitatively. No release-note voice ("now", "no longer", "as before"); describe behavior as it is.
- **Structure.** Each topic has one home: uncertainty sources in `uncertainty_sources.rst`, multi-node training in
  `running_at_scale.rst`, templates for your own pieces in `extending.rst`, walkthroughs on example pages.
  Keep existing `.. _label:` targets when moving sections.
- **Form.** Headings capitalize every word. Use `~` for subsections under `-` sections. Call
  `simple_mlmd_sampling_task` the single-structure sampler and `mlmd_trajectories_task` the multi-trajectory
  sampler. State units with thresholds.
- **Links and citations.** Prefer links to bare URLs. Cite published methods with inline links where the docs use
  them. Don't edit the README's citation list; report a suspected error instead.

## Contributing

- Branch from `development` and open pull requests against it.
- Record user-visible changes under `Unreleased` in `CHANGELOG.rst`. Put breaking changes first and explain
  who is affected and how to migrate. At release, move those entries under the version and date.
- **Commit messages.** One imperative subject that describes the user-visible effect, with no prefix and no
  trailing period. The body explains the cause and the change in prose, names config keys inline, uses bullets for
  multi-part changes, and ends with a "Docs: ..." line when docs changed.
- **Before each commit**, check the diff, including example configs, reference metadata and defaults that the API
  docs render, for usernames, home or scratch paths, job IDs, node, partition or account names, and internal
  results. Use placeholders or environment variables for site settings.

Keep datasets, checkpoints, research pilots, qualification and benchmark scripts, and planning notes in separate
repositories or side branches.

## Agent Skills

The `.claude/skills/alf` link exposes `skills/alf/` to Claude Code.

When you edit the skill:

- Keep `SKILL.md` and each note under 500 lines. `SKILL.md` holds only what applies to every request: scoping, the
  installation check, the stage checks, routing, reuse and workspace rules.
- Each note answers the same questions for its area: which docs page, API page and example cover the task; which
  component fits which need; common mistakes; how to check the result.
- Link to the published development docs and to examples on GitHub, not to clone-relative paths.
- Every module, setting and flag a note names must exist; check them before you commit.
- If the docs miss something the skill needs, fix the docs too.
