# AGENTS.md - ALF

Guidelines for AI coding agents and people contributing to ALF.

## Design Ethos

ALF is shared infrastructure. Many systems, QM codes, models, and clusters run through the same active-learning
loop. When a proposed change conflicts with these principles, raise the specific tradeoff with the maintainers.

1. **Keep modules general.** Put dataset-specific recipes in application configs and backend-specific
   requirements in the adapter that owns them. For example, an application can set `kpoint_spacing_A_inv` to
   reproduce a dataset's sampling convention. The labeler implements the spacing rule without needing to know which
   dataset requested it.

2. **Give each setting one meaning.** A setting has the same documented meaning everywhere it applies, including
   ground-state training, excited-state training, and fine-tuning. When multiple paths interpret the same setting,
   share the logic that defines its behavior. See `alframework/tools/splits.py` for training splits and
   `ntk_settings` in `alframework/ml_interfaces/fine_tuning/__init__.py` for NTK settings.

3. **Make new behavior opt-in.** When a new setting is omitted, preserve the behavior and generated commands of
   existing configs. Changing an existing setting's meaning or effective default requires maintainer agreement,
   including when the change corrects a physics convention. Document which runs are affected and how users can
   reproduce earlier results. Honor explicit user values when applying defaults.

4. **Record what changes the labels.** Record the effective label settings after resolving ALF defaults, config
   values, and native backend inputs. Use `alf_task(label_settings=...)` and `alframework/tools/label_settings.py`;
   the VASP labeler's dipole correction is the existing example. Distinguish a shared policy, such as a k-point
   spacing, from what it produces for an individual structure, such as the mesh, and record the policy. When
   resuming a run or appending to a dataset, check compatibility at startup. On a mismatch, stop before writing
   labels and report the differing fields, their recorded values, and their requested values. If legacy data lacks
   provenance, explain how to establish it from the original inputs or start a separate dataset.

5. **Fail early and name the fix.** Validate everything the config can establish at startup through
   `validate_config` and `--check_config`. Check conditions that depend on runtime data as soon as that data is
   available. For an invalid setting, name the setting, the value received, and how to correct it. For an
   undersized training split, report the available and required counts. Handle upstream limits in the integration
   code so each example can use scientifically appropriate settings.

6. **Use upstream mechanisms.** When a backend already accepts native input for a feature, pass that input through
   and document how it interacts with ALF-managed settings. For example, the LAMMPS engine uses ML-IAP Unified and
   accepts raw commands through `lammps.commands`. Keep the groups and variables ALF owns identifiable so users can
   write commands that coexist with them.

7. **Expose model capabilities through adapters.** Route model-dependent features such as NTK uncertainty and
   fine-tuning through a shared interface with an adapter per model, including HIPPYNN, MACE, and UMA. Check at
   startup that the model's adapter implements each requested capability; if it doesn't, name the model and the
   feature before launching the work. To add support, extend the existing adapter for the affected model; a
   capability added for one model doesn't require work on every other model.

8. **Use settings users can reason about.** Let users identify things by names they know. For example, the surface
   and ligand builders accept `surface_elements`, so a user can select elements before ALF assigns internal
   indices. Document the units of every physical quantity, including thresholds and defaults.

9. **Keep dependencies light.** Minimize what every user must install. When an application needs a new
   dependency, add it as an optional extra in `setup.py`, import it only in the code that uses it, and let the rest
   of ALF work without it. Prefer what ALF already depends on when it does the job.

10. **Support dependency versions users can obtain.** Keep supported workflows working with the dependency
    versions ALF documents as supported, preferring pip-installable releases. If an optional feature needs a newer
    or unreleased upstream revision, isolate the feature check in a compatibility module such as
    `alframework/ml_interfaces/hippynn/compat.py`. When the feature is requested, explain what version or revision
    to install. Support CPU, CUDA, and ROCm wherever the dependency supports the operation, and document platform
    limits.

11. **Make scaling-critical code reasonably fast.** Code whose cost grows with atoms, frames, trajectories, ensemble
    members, or nodes (MD and acquisition checks, labeling batches, data loading, training, NTK rows) deserves a
    deliberate look at its cost. Batch work, keep tensors on their device, avoid per-step host synchronization and
    quadratic loops where a linear one will do, and reuse what a previous step computed. It doesn't have to be the
    fastest possible version, but its cost should be thought about, and the docs should say how settings affect it.

12. **Keep warnings visible.** Preserve upstream warnings in normal runs and tests so users and maintainers see
    deprecations and numerical issues. If a known upstream issue warrants a filter, match the specific warning,
    limit the filter to the affected call or test, and document when it can be removed.

13. **Keep public branches useful to ALF users.** `main` and `development` carry features, docs, and examples for
    people running ALF. Keep research pilots, qualification and benchmark scripts, project data, internal results,
    and site-specific details outside these branches. Use portable placeholders in examples for usernames, paths,
    job IDs, partitions, and accounts.

14. **Prefer reuse and straightforward control flow.** Before introducing a new helper, search the repository for
    an existing implementation of the same operation. Reuse or extend an existing implementation when its
    responsibilities match. Keep one authoritative implementation of shared scientific conventions, validation
    rules, configuration resolution, unit conversions, file identity, and data transformations. Avoid private
    helpers that merely rename another function, forward arguments unchanged, wrap a trivial expression used once,
    or duplicate functionality already provided by Python, NumPy, ASE, upstream libraries, or ALF. Inline simple
    operations when doing so makes the calling code easier to understand. Extract a function when it removes
    meaningful duplication, encapsulates an important convention, isolates a dependency, establishes a useful
    testing boundary, or makes a complex operation substantially easier to understand. Don't introduce a new
    utility module for every shared function; place shared behavior in the existing module that owns the relevant
    concept. When consolidating implementations, identify behavioral differences before choosing a common
    implementation, preserve scientifically meaningful distinctions, and test any intentional change in behavior.
    Prefer fewer, well-defined interfaces over layers of wrappers and convenience functions: a developer should be
    able to follow a scientific operation from configuration to execution without navigating unnecessary
    indirection.

15. **Make tests earn their maintenance cost.** Before adding a test, check whether an existing test can be
    strengthened or parameterized to cover the behavior. Prefer extending an established test over creating
    another nearly identical test function or fixture. Test observable behavior and scientific correctness. Use
    independent expected values wherever practical; don't compute an expected result with the implementation being
    tested. Use distinguishable, asymmetric test data when ordering, indexing, units, signs, atom identity,
    electronic states, or Cartesian components matter. Verify numerical values in addition to shapes, types, and
    finiteness, and check the expected count before iterating over a returned collection. Reuse existing fixtures,
    fake calculators, task implementations, and trained checkpoints when their behavior matches the test's
    requirements; keep specialized fixtures local when sharing them would add complexity. Reserve real model
    training, subprocesses, distributed execution, and external backend calculations for tests that require them,
    mark expensive tests consistently, and keep a fast local suite. Each test should protect an identifiable
    behavior, scientific invariant, or regression. When several tests protect the same behavior through equivalent
    execution paths, consolidate them, preserving distinct scientific conditions and failure modes. When correcting
    a defect, show that the regression test fails with the defective implementation and passes with the fix. Don't
    weaken assertions or loosen numerical tolerances to get a test to pass. Judge test quality by the meaningful
    errors the suite detects, its reliability, runtime, and maintainability; test count and line coverage alone
    don't measure correctness.

## Verification

Exercise changes through the entry point users actually call. ALF's stage checks run one piece of the loop in the
foreground and stop with its error, without a full active-learning campaign (see "Stage Test Commands" in
`docs/source/user_guide/configuration.rst`):

```bash
python -m alframework --master master_config.json --check_config        # settings and executors, no Parsl
python -m alframework --master master_config.json --test_builder --builder_count 4
python -m alframework --master master_config.json --test_qm
python -m alframework --master master_config.json --test_ml
python -m alframework --master master_config.json --test_sampler
```

Use the check for the stage you changed: `--test_builder` for builders, `--test_qm` for labelers, `--test_ml` for
trainers and fine-tuners, `--test_sampler` for samplers, engines and acquisition, and `--check_config` for any new
setting or validation. `examples/simple_water/master_config_cpu.json` runs every stage on a CPU.

When adding a setting, run a representative existing config with the setting omitted and check the affected output
or generated command. Then enable the setting and verify its documented effect. For changes to label
compatibility, check both a compatible resume and a mismatch that must stop before writing. Report which checks
ran and identify any backend or hardware path you could not exercise.

## Project Layout

ALF runs an active-learning loop: builders make structures, a QM labeler labels them, an ML trainer fits an
ensemble, and samplers run the models to find uncertain structures for the next round. A coordinator schedules the
stages as Parsl tasks. A master config names each stage's task by dotted path and points to four stage configs.

- `alframework/builders/`: structure builders.
- `alframework/samplers/`: samplers and acquisition; `samplers/engines/` holds the dynamics engines (ASE,
  TorchSim, ALCHEMI, LAMMPS).
- `alframework/qm_interfaces/`: labelers (`ase/`, `pyscf/`, `teacher_interface.py`, `pyseqm_interface.py`,
  `legacy/`).
- `alframework/ml_interfaces/`: trainers and models (`hippynn/`, `fine_tuning/`, `ntk/`).
- `alframework/tools/`: configuration, tasks, coordinator, label storage and other shared machinery.
- `alframework/testing.py`: public contract checks for builders, labelers, evaluators and engines.
- `alframework/_moved_modules.py`: keeps old module paths importable after a move.
- `docs/source/`: `getting_started/`, `user_guide/` (one page per subsystem) and `examples/`, with one page per
  directory in `examples/`; a new example adds its page. API pages are generated.
- `tests/`: flat `test_<topic>.py` files; shared stand-ins in `tests/helpers/`.
- `.github/workflows/`: unit tests, docs build and deploy, package build.

## Where New Code Goes

- Stage code lives in its stage's package: `alframework/builders/`, `alframework/qm_interfaces/`,
  `alframework/ml_interfaces/` and `alframework/samplers/`. `alframework/tools/` holds machinery that several stages
  or the coordinator share, never code for one stage.
- One topic per module, named for the topic (`surface_builder.py`, `label_settings.py`). Code that needs an optional
  dependency gets its own module, so the rest of ALF imports without it.
- Prefer extending an existing mechanism to adding a task: a calculator config before a labeler module, an engine or
  acquisition option inside the multi-trajectory sampler before a new sampler task, an adapter before a
  model-specific path (principles 6 and 7).
- Model-specific code goes in that model's package when it has one (`alframework/ml_interfaces/hippynn/`), and
  otherwise in a per-model module of the feature (`alframework/ml_interfaces/ntk/mace.py`,
  `alframework/ml_interfaces/fine_tuning/uma.py`).
- Import shared helpers from their defining module, as `docs/source/api_documentation/modules.rst` asks. Move a
  module through `alframework/_moved_modules.py` (see Code Standards).
- Search for an existing implementation before writing a helper (principle 14). Shared checks live with their
  concept: `integer` and `finite_float` for numeric settings, and `load_module_from_string` for dotted names, in
  `alframework/tools/config.py`; `cached_sha256` and `resolve_path` in `alframework/tools/files.py`; `checked_state`
  for charge and multiplicity in `alframework/tools/molecules.py`; `import_rdkit` in
  `alframework/tools/molecular_topology.py`.
- Every new piece arrives with its user-guide section, its contract check from `alframework.testing` where one
  exists, its tests, and an example or preview when users need one to start.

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
- ALF supports HIPPYNN development. Load historical checkpoints through `alframework.ml_interfaces.hippynn.compat`
  so that old electrostatic members can find their screening classes. When updating the pin, verify prediction
  and continued training from older checkpoints. The nightly caller on main also checks the latest development
  head in the HIPPYNN, engines and LAMMPS jobs. One additional MPICH job tests a development revision with
  `MLIAPInterface.atom_properties` until upstream supports it.

## Commands

```bash
python -m pytest -m "not slow and not integration and not real_qm and not real_model"
python -m pytest -m "real_qm or real_model"           # backend checks in the current environment
python -m pytest -m science                           # numerical and physical properties
python -m pytest -m integration                       # real coordinator and Parsl runs
python -m pytest                                      # full suite; optional packages that aren't installed skip
python -m pytest tests/test_ntk.py -k mace
```

The first command runs the fast tier. The markers are defined in `pytest.ini`. Run the fast tier while you
work, then the modules you changed and the full suite before a commit.

Optional dependencies skip when missing, so a local pass covers only what your environment has; the CI jobs are
the full check.

Strict docs build, as CI runs it (from `docs/`):

```bash
rm -f source/api_documentation/alframework*.rst
sphinx-apidoc --separate --implicit-namespaces --module-first -d 5 \
    -o source/api_documentation ../alframework
sphinx-build -W --keep-going -b html source build/html
```

`sphinx-apidoc` skips pages that already exist, so the `rm` clears pages from an earlier build that would miss new
or moved modules. Don't pass `-f` to `sphinx-apidoc`: it overwrites the tracked
`source/api_documentation/modules.rst`. A change that touches only documentation needs only the docs build.

## Existing Code

These standards apply to new code. When you edit existing code, match its surrounding style. Don't reformat or rename
unrelated code; fix a deviation only where you are changing that code anyway, or in a change of its own.

## Code Standards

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
- **Moving a module.** Register the old path in `alframework/_moved_modules.py`, so configs and pickles that name
  it keep working with a `FutureWarning`.
- **Plug-ins.** Builders, labelers, evaluators, engines and fine-tuners follow the contracts in
  `docs/source/user_guide/extending.rst`; check one with `alframework.testing`.
- **Data.** ALF stores eV and Å (forces in eV/Å). `properties_list` maps a result key to
  `[dataset, scope, multiplier]`, and the multiplier is the only unit conversion. Structures travel as
  `MoleculesObject` (`alframework/tools/molecules.py`); label shards are written by `alframework/tools/data_shards.py`.
- **Names.** State-aware code names energies `E0`, `E1`, ..., forces `F0`, `F1`, ... and gaps `dE01`; ground-state
  code keeps `energy` and `forces`. Call the Levine-Coe-Martinez bias "gap-seeking".

## Test Standards

- **Test what ALF's code must preserve, not upstream methods.** Tests catch dependency changes and check ALF's
  wrappers, conversions and I/O, and the physical properties ALF's own code is responsible for: moving one atom of
  a periodic structure by a lattice vector leaves a model's energy and forces unchanged, and replaying a stored
  label for relabeling keeps its charge and spin multiplicity. Defects like these give finite, plausible outputs
  and finish without error, so only a direct test catches them. Use the smallest fixture that shows the property: a
  tiny trained model, a stand-in, or a one-frame shard. Don't revalidate upstream QM methods: no QM finite
  differences, comparisons against a QM code's own results, or convergence-sensitive systems. Use stand-ins with
  known numbers (`tests/helpers/fakes.py`) for units, signs and conventions.
- **One small real run per path.** For each external code path ALF uses, at most one small, well-conditioned real
  calculation, asserting that it runs and returns finite values of the right shape.
- **Finite differences of a model's own outputs are fine**, in its parameters or coordinates; they check ALF's
  wrappers.
- **Stand-ins copy the real API.** A stand-in for a package that isn't installed must match the real package's
  names and signatures.
- **Keep solver and model calls explicit.** Use fixed outputs for bookkeeping, conversion and reporting checks.
  Mark an actual QM solve `real_qm(backend="pyscf")` or use the relevant backend name. Mark tests that build,
  train or evaluate an ML potential `real_model`, including tests of random weights. Shared trained ensembles
  in `tests/conftest.py` mark their consumers. Use `hippynn_only` for expensive tests covered by that PR job
  only when no other optional backend is needed. Keep cross-backend tests in their respective jobs.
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
- **What stays out**: datasets, checkpoints, research pilots, qualification and benchmark scripts, and planning
  notes. They belong in separate repositories or side branches.

## Agent Skills

Agents setting up or running ALF read `skills/alf/SKILL.md` first; it scopes the request and routes to one note per
kind of task. Claude Code finds it through the `.claude/skills/alf` link.

When you edit the skill:

- Keep `SKILL.md` and each note under 500 lines. `SKILL.md` holds only what applies to every request: scoping, the
  installation check, the stage checks, routing, reuse and workspace rules.
- Each note answers the same questions for its area: which docs page, API page and example cover the task; which
  component fits which need; common mistakes; how to check the result.
- Link to the published development docs and to examples on GitHub, not to clone-relative paths.
- Every module, setting and flag a note names must exist; check them before you commit.
- If the docs miss something the skill needs, fix the docs too.
