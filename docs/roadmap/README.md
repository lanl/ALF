# ALF development roadmap

Development focuses on making active learning workflows easier to configure,
verify, and run at scale.

- Improve the first-run experience with runnable examples and configuration
  checks that help users diagnose setup problems.
- Reduce compute and storage costs when sampling, labeling, and training on
  large datasets.
- Improve restart handling on shared and preemptible resources.
- Extend reference labeling, model fine-tuning, and uncertainty-based sampling
  for ground-state and excited-state systems.
- Support pressure-controlled (barostat) sampling in the dynamics engines, with
  stress computed from the models' energies, and training on reference stress.
- Document how to choose and check workflow settings on new systems.

See the [development docs](https://lanl.github.io/ALF/dev/) for supported
workflows and configuration guidance.
