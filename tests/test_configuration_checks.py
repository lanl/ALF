"""Startup checks of the configuration files: keys that nothing in ALF or the configured tasks reads, and the
shared number checks (``alframework.tools.config.integer``, ``finite_float`` and ``value_range``) that every
setting goes through."""
import importlib
import re
import sys

import numpy as np
import pytest

from alframework.tools.config import finite_float, integer, value_range
from alframework.tools.bootstrap import check_bootstrap_settings
from alframework.tools.config_keys import describe, read_names, unread_keys
from alframework.tools.preflight import check_run_paths


def custom_task_module(tmp_path, monkeypatch, name, source, helper=''):
    """Import a task module written to ``tmp_path``, with an optional ``helpers.py`` beside it."""
    (tmp_path / f'{name}.py').write_text(source)
    if helper:
        (tmp_path / 'helpers.py').write_text(helper)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


def run_paths(directory, **settings):
    return {'status_path': str(directory / 'status.json'), 'h5_path': str(directory / 'h5/data-{:04d}.h5'),
            'model_path': str(directory / 'models/model-{:04d}'), **settings}


@pytest.mark.parametrize('name, path, message', [
    ('model_path', None, 'needs model_path, the path of the trained models'),
    ('status_path', '', 'needs status_path, the path of the file that records'),
    ('model_path', '/run/models/model', r"model_path is '/run/models/model'\. It must hold one field for the number"),
    ('h5_path', '/run/{a}/data-{:04d}.h5', 'h5_path .* no other braces')])
def test_a_run_path_that_is_missing_or_unnumbered_is_named(tmp_path, name, path, message):
    check_run_paths(run_paths(tmp_path))
    with pytest.raises(ValueError, match=message):
        check_run_paths(run_paths(tmp_path, **{name: path}))


@pytest.mark.parametrize('settings, message', [
    ({}, 'needs bootstrap_set, the number of structures to label before'),
    ({'bootstrap_set': '6'}, "bootstrap_set must be a positive number of structures; received '6'"),
    ({'bootstrap_set': 0}, 'bootstrap_set must be a positive number of structures; received 0'),
    ({'bootstrap_set': 6.5, 'finite_bootstrap': True}, r'bootstrap_set must be a positive integer; received 6\.5'),
    ({'bootstrap_set': 6, 'finite_bootstrap': 'false'}, "finite_bootstrap must be true or false; received 'false'")])
def test_a_bootstrap_that_cannot_run_is_refused(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        check_bootstrap_settings(run_paths(tmp_path, **settings))


@pytest.mark.parametrize('made', ['status.json', 'h5/data-0000.h5', 'models/model-0000/member'])
def test_a_run_with_labels_or_a_model_needs_no_bootstrap_set(tmp_path, made):
    file = tmp_path / made
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text('{"current_h5_id": 3, "current_model_id": 1}')
    check_bootstrap_settings(run_paths(tmp_path))
    if made == 'status.json':  # A run stopped during its bootstrap still needs it.
        file.write_text('{"current_h5_id": 0, "current_model_id": -1}')
        with pytest.raises(ValueError, match='needs bootstrap_set'):
            check_bootstrap_settings(run_paths(tmp_path))


def test_a_misspelled_sampler_key_is_named_with_the_setting_it_resembles():
    unread = unread_keys({'sampler': {'min_tme': 0.5, 'Fscut': 0.3}}, read_names())
    assert unread == [('sampler', 'min_tme', 'min_time')]
    master = {'sampler_config_path': '/runs/a/mlmd_config.json'}
    assert describe(unread, master) == [
        "Nothing in ALF or the configured tasks reads these keys in mlmd_config.json (sampler configuration), "
        "so they have no effect: 'min_tme' (did you mean 'min_time'?)."]


def test_a_key_read_by_a_custom_task_module_counts_as_read(tmp_path, monkeypatch):
    module = custom_task_module(tmp_path, monkeypatch, 'my_builders', (
        'def build(moleculeid, builder_config, wobble_amplitude_A=0.1):\n'
        '    return builder_config.get("lattice_seed_file")\n'), helper='SETTING = "helper_only_setting"\n')
    config = {'wobble_amplitude_A': 0.2, 'lattice_seed_file': 'a.cif', 'helper_only_setting': 1, 'qwzx_unused': 2}
    assert unread_keys({'builder': config}, read_names([module.build])) == [('builder', 'qwzx_unused', None)]


def test_a_path_key_counts_as_read_through_its_derived_dir():
    # load_config_file adds library_dir for library_path, and a task may read either.
    config = {'library_path': '/data/lib/x.cfg', 'library_dir': '/data/lib/',
              'qwzx_path': '/data/q/y.cfg', 'qwzx_dir': '/data/q/'}
    assert unread_keys({'builder': config}, {'library_dir'}) == [('builder', 'qwzx_path', None)]


def test_keys_built_when_a_module_is_imported_count_as_read(tmp_path, monkeypatch):
    module = custom_task_module(tmp_path, monkeypatch, 'computed_keys', (
        'KEYS = frozenset(f"{kind}_{axis}_A" for kind in ("lowest", "highest") for axis in "ab")\n'
        'def build(moleculeid, builder_config):\n'
        '    return {key: builder_config.get(key) for key in KEYS}\n'))
    config = {'lowest_a_A': 8.0, 'highest_b_A': 20.0, 'highest_c_A': 9.0}
    unread = unread_keys({'builder': config}, read_names([module.build]))
    assert [(role, key) for role, key, _ in unread] == [('builder', 'highest_c_A')]


def test_a_feature_a_task_declares_counts_as_read():
    from alframework.tools.capabilities import declares

    @declares('qwzx_declared_feature')
    def sampler(molecule_objects, sampler_config):
        return molecule_objects

    assert unread_keys({'sampler': {'qwzx_declared_feature': True}}, read_names([sampler])) == []


def test_integer_settings_take_python_and_numpy_integers_and_nothing_else():
    assert integer(3, 'n', minimum=1) == 3
    assert type(integer(np.int64(3), 'n', minimum=1)) is int
    for value in (True, np.bool_(True), 2.0, '3', None, [3]):
        with pytest.raises(ValueError, match=re.escape(f"n must be an integer; received {value!r}.")):
            integer(value, 'n')
    with pytest.raises(ValueError, match='n must be a positive integer; received 0'):
        integer(0, 'n', minimum=1)
    with pytest.raises(ValueError, match='level must be an integer from 0 to 9; received 10'):
        integer(10, 'level', 0, 9)


def test_finite_float_settings_refuse_booleans_strings_and_non_finite_values():
    assert finite_float(2, 'x') == 2.0 and finite_float(np.float32(1.5), 'x') == 1.5
    for value in (True, '3', float('nan'), float('inf'), None):
        with pytest.raises(ValueError, match='x must be a finite positive number in eV/Å; received'):
            finite_float(value, 'x', positive=True, unit='in eV/Å')
    with pytest.raises(ValueError, match='x must be a finite positive number'):
        finite_float(0, 'x', positive=True)
    assert finite_float(0, 'x', minimum=0) == 0.0
    with pytest.raises(ValueError, match='x must be a finite number from 0 to 1; received 2'):
        finite_float(2, 'x', 0, 1)


def test_a_range_setting_is_one_value_or_a_low_high_pair_checked_end_by_end():
    assert value_range(2, 'chains', integer, minimum=1) == (2, 2)
    assert value_range([0.4, 0.6], 'density', finite_float, positive=True) == (0.4, 0.6)
    with pytest.raises(ValueError, match='density must list its low value first'):
        value_range([0.6, 0.4], 'density', finite_float, positive=True)
    with pytest.raises(ValueError, match='chains must be a positive integer; received 1.5'):
        value_range([1, 1.5], 'chains', integer, minimum=1)


def test_settings_that_used_to_disagree_refuse_the_same_inputs():
    """Batching accepted 2.0 and the acquisition weights accepted '1'; both are refused like everywhere else."""
    from alframework.samplers.acquisition import acquisition_settings
    from alframework.tools.batching import batching_settings
    from alframework.tools.force_screen import SCHEMA, SOURCE, physical_force_exceeds

    with pytest.raises(ValueError, match='batching.batch_size must be a positive integer; received 2.0'):
        batching_settings({'batching': {'batch_size': 2.0}})
    with pytest.raises(ValueError, match="acquisition weight 'energy' must be a finite nonnegative number"):
        acquisition_settings({'acquisition': {'strategy': 'summed', 'weights': {'energy': '1'}}})
    with pytest.raises(ValueError, match='max_force_cutoff must be a finite positive number'):
        physical_force_exceeds({'schema': SCHEMA, 'source': SOURCE, 'Fmeanmax': 1.0}, '16')


def test_one_loader_imports_every_configured_dotted_name_and_names_a_bad_one():
    from alframework.samplers.engines.factory import engine_class
    from alframework.tools.config import load_module_from_config, load_module_from_string
    assert load_module_from_string('alframework.tools.config.integer') is integer
    assert load_module_from_config({'task': 'alframework.tools.config.integer'}, 'task') is integer
    assert engine_class('ase').__name__ == 'ASEEngine'
    for name in ('integer', None, '.integer'):
        with pytest.raises(ValueError, match='is not a dotted Python name'):
            load_module_from_string(name)
