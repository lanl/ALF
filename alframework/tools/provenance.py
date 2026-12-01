"""Which ALF a run used: its version and, when ALF runs from a git checkout, the commit.

The coordinator prints this when it starts and appends one line to ``alf_versions.jsonl`` beside the status file,
so a run restarted on newer code records every version it ran with. A line holds the start time (Unix seconds),
``alf_version`` and, from a git checkout, ``alf_commit`` and ``alf_uncommitted_changes`` (tracked files that
differ from the commit). An installed copy of ALF has no commit to record.
"""

import json
import subprocess
import time
from pathlib import Path

import alframework

RECORD_NAME = 'alf_versions.jsonl'
CHECKOUT = Path(alframework.__file__).resolve().parents[1]


def _git(*arguments):
    return subprocess.run(['git', '-C', str(CHECKOUT), *arguments], capture_output=True, text=True, check=True,
                          timeout=30).stdout.strip()


def alf_source():
    """ALF's version, and its commit and whether tracked files differ from it when ALF runs from a git checkout."""
    source = {'alf_version': alframework.__version__}
    if not (CHECKOUT / '.git').exists():
        return source
    try:
        commit = _git('rev-parse', 'HEAD')
        changed = bool(_git('status', '--porcelain', '--untracked-files=no'))
    except (OSError, subprocess.SubprocessError):
        return source
    return dict(source, alf_commit=commit, alf_uncommitted_changes=changed)


def describe(source):
    """``ALF 0.2.0 (commit 1a2b3c4d5e6f)``, noting uncommitted changes."""
    text = f"ALF {source['alf_version']}"
    if source.get('alf_commit'):
        changes = ', with uncommitted changes' if source.get('alf_uncommitted_changes') else ''
        text += f" (commit {source['alf_commit'][:12]}{changes})"
    return text


def record_path(status_path):
    return Path(status_path).resolve().parent / RECORD_NAME


def record_start(status_path, source):
    """Append this start, with ``source`` from :func:`alf_source`, to the run's ``alf_versions.jsonl``."""
    with open(record_path(status_path), 'a') as handle:
        handle.write(json.dumps({'time': time.time(), **source}, sort_keys=True) + '\n')


def read_starts(path):
    """Every recorded start, oldest first; an empty list without a record."""
    if path is None or not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
