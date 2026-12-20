"""Uncertainty-driven dynamics sampler task."""

from parsl.app.errors import RemoteExceptionWrapper

from alframework.samplers.engines.biases import configured_udd
from alframework.samplers.mlmd_sampling import _validate_mlmd_config, simple_mlmd_sampling_task
from alframework.tools.tasks import alf_task


def _mlmd_config(sampler_config):
    config = dict(sampler_config)
    options = config.get('MLMD_calculator_options')
    weight, _ = configured_udd(options, legacy_weight=config.pop('udd_bias_weight', None))
    if weight is None:
        raise ValueError("simple_udd_sampling_task requires udd_bias_weight in MLMD_calculator_options "
                         "or at the top of the sampler config.")
    config['MLMD_calculator_options'] = dict(options or {}, udd_bias_weight=weight)
    return config


def _validate_udd_config(config, master_config):
    _validate_mlmd_config(_mlmd_config(config), master_config)


@alf_task('sampler', validate_config=_validate_udd_config)
def simple_udd_sampling_task(molecule_object, sampler_config, model_path, current_model_id, gpus_per_node):
    """Run MLMD sampling with uncertainty-driven dynamics enabled.

    This task intentionally reuses the standard MLMD sampling implementation.
    The only UDD-specific behavior is validating and injecting the
    ``udd_bias_weight`` option used by ``MLMD_calculator``.
    """
    result = simple_mlmd_sampling_task.func(
        molecule_object,
        _mlmd_config(sampler_config),
        model_path,
        current_model_id,
        gpus_per_node,
    )
    if isinstance(result, RemoteExceptionWrapper):
        result.reraise()
    return result
