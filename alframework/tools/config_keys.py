"""Configuration keys that nothing in the workflow reads.

ALF hands settings to tasks by name, and an optional setting keeps its default when no key names it, so a
misspelled key is ignored without a word: ``"min_tme": 0.5`` leaves ``min_time`` at zero. At startup, and with
``--check_config``, ALF warns about the top-level keys of the master, builder, sampler, QM and ML configurations
that neither ALF nor the configured tasks read, and names the closest setting when one is near.

A key counts as read when it is a parameter name or a string in ALF's source, in the source of a configured
task's module or of the Python files beside it, in a module-level collection of strings in one of those modules
(keys built at import time), or a feature a task declares. A ``*path`` key also counts when its ``*dir`` is read,
since ALF derives one from the other. Nested settings, such as a calculator's ``input`` block or a network's
parameters, aren't checked. The check only warns.
"""

import ast
import difflib
import inspect
import sys
from functools import lru_cache
from pathlib import Path

from alframework.tools.capabilities import declared

PACKAGE = Path(__file__).resolve().parents[1]
ROLES = ('master', 'builder', 'sampler', 'QM', 'ML')


@lru_cache(maxsize=None)
def _source_names(path):
    """Every string constant and parameter name in the Python file at ``path``."""
    try:
        tree = ast.parse(Path(path).read_text(), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return frozenset()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            arguments = node.args
            names.update(argument.arg for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs))
    return frozenset(names)


@lru_cache(maxsize=None)
def _package_names():
    names = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        names |= _source_names(str(path))
    return frozenset(names)


def _collection_strings(module):
    """Strings in ``module``'s module-level tuples and sets, such as keys made with f-strings when it was imported.

    Dictionaries and lists are left out: a module's own state can hold the configurations being checked (the
    coordinator's does), and the keys of a constant dictionary are already strings in its source.
    """
    found = set()
    for value in list(vars(module).values()):
        if isinstance(value, (set, frozenset, tuple)) and value and all(isinstance(item, str) for item in value):
            found.update(value)
    return found


def _task_function(task):
    function = getattr(task, 'func', task)
    try:
        return inspect.unwrap(function)
    except ValueError:
        return function


def _within(path, directories):
    return any(path == directory or directory in path.parents for directory in directories)


def read_names(tasks=()):
    """Every name that ALF and the ``tasks`` (Parsl apps or functions) read.

    For a task defined outside ALF, the Python files in its module's directory count too, since a task module
    often reads its settings through helpers beside it.
    """
    names = set(_package_names())
    directories = {PACKAGE}
    for task in tasks:
        names |= declared(task)
        function = _task_function(task)
        try:
            names.update(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            pass
        try:
            source = inspect.getsourcefile(function)
        except TypeError:
            source = None
        if source is not None:
            directory = Path(source).resolve().parent
            if not _within(directory, {PACKAGE}):
                directories.add(directory)
                names.update(*(_source_names(str(path)) for path in sorted(directory.glob('*.py'))))
    for name, module in list(sys.modules.items()):
        location = getattr(module, '__file__', None)
        if name != '__main__' and location and _within(Path(location).resolve().parent, directories):
            names |= _collection_strings(module)
    return names


def _written_keys(config):
    """The keys a person wrote: ``load_config_file`` adds a ``*dir`` key for every ``*path`` key."""
    keys = list(config)
    return [key for key in keys
            if not (key.lower().endswith('dir') and key[:-3] + 'path' in config)
            and key != 'master_directory']


def unread_keys(configs, names):
    """``(role, key, suggestion)`` for each top-level key of ``configs`` (role to configuration) that ``names``
    doesn't include; ``suggestion`` is the closest name, or ``None``."""
    candidates = sorted(name for name in names if name.isidentifier() and len(name) > 2)
    found = []
    for role, config in configs.items():
        for key in _written_keys(config or {}):
            if key in names or (key.lower().endswith('path') and key[:-4] + 'dir' in names):
                continue
            close = difflib.get_close_matches(key, candidates, n=1, cutoff=0.8)
            found.append((role, key, close[0] if close else None))
    return found


def describe(unread, master=None):
    """One warning line for each configuration with unread keys."""
    lines, by_role = [], {}
    for role, key, suggestion in unread:
        by_role.setdefault(role, []).append(repr(key) + (f' (did you mean {suggestion!r}?)' if suggestion else ''))
    for role in sorted(by_role, key=lambda name: ROLES.index(name) if name in ROLES else len(ROLES)):
        path = (master or {}).get(f'{role}_config_path')
        where = f'{Path(path).name} ({role} configuration)' if path else f'the {role} configuration'
        lines.append(f'Nothing in ALF or the configured tasks reads these keys in {where}, so they have no effect: '
                     + ', '.join(by_role[role]) + '.')
    return lines
