"""Uncertainty-driven dynamics sampler task."""

from parsl.app.errors import RemoteExceptionWrapper

from alframework.samplers.engines.biases import sampler_udd
from alframework.samplers.mlmd_sampling import _validate_mlmd_config, simple_mlmd_sampling_task
from alframework.tools.tasks import alf_task


def _mlmd_config(sampler_config):
    weight, _ = sampler_udd(sampler_config, allow_legacy=True)
    if weight is None:
        raise ValueError("simple_udd_sampling_task requires MLMD_calculator_options.udd_bias_weight "
                         "or a top-level udd_bias_weight.")
    config = dict(sampler_config)
    config.pop('udd_bias_weight', None)
    config['MLMD_calculator_options'] = dict(config.get('MLMD_calculator_options') or {}, udd_bias_weight=weight)
    return config


def _validate_udd_config(config, master_config):
    _validate_mlmd_config(_mlmd_config(config), master_config)


@alf_task('sampler', declares=('MLMD_calculator_options', 'udd_bias_weight'), validate_config=_validate_udd_config)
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
