"""Startup checks of the configuration files: keys that nothing in ALF or the configured tasks reads."""
import importlib
import sys

from alframework.tools.config_keys import describe, read_names, unread_keys


def custom_task_module(tmp_path, monkeypatch, name, source, helper=''):
    """Import a task module written to ``tmp_path``, with an optional ``helpers.py`` beside it."""
    (tmp_path / f'{name}.py').write_text(source)
    if helper:
        (tmp_path / 'helpers.py').write_text(helper)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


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
