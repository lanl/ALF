"""ALF's file helpers (alframework.tools.files), including the one file hash every module uses."""
import pytest



def test_logged_output_copies_both_streams_and_an_uncaught_traceback(tmp_path, capsys):
    import sys
    from alframework.tools.files import logged_output
    path = tmp_path / 'training_log.txt'
    with pytest.raises(RuntimeError, match='boom'):
        with logged_output(path) as log:
            print('to stdout')
            print('to stderr', file=sys.stderr)
            log.write('only the log\n')
            raise RuntimeError('boom')
    text = path.read_text()
    assert 'to stdout' in text and 'to stderr' in text and 'only the log' in text
    assert 'Uncaught exception, logging interrupted.' in text and 'RuntimeError: boom' in text
    seen = capsys.readouterr()
    assert 'to stdout' in seen.out and 'to stderr' in seen.err and 'only the log' not in seen.out + seen.err


def test_working_directory_returns_and_creates_only_as_asked(tmp_path, monkeypatch):
    import os
    from alframework.tools.files import working_directory
    monkeypatch.chdir(tmp_path)
    with working_directory('new', create=True):
        assert os.getcwd() == str(tmp_path / 'new')
    assert os.getcwd() == str(tmp_path)
    with pytest.raises(FileExistsError):
        with working_directory('new', create=True):
            pass
    with pytest.raises(FileNotFoundError):
        with working_directory('missing', create=False):
            pass
    with working_directory('made'):
        pass
    assert (tmp_path / 'made').is_dir()


def test_a_replaced_file_is_whole_or_untouched(tmp_path):
    from alframework.tools.files import replaced_atomically
    path = tmp_path / 'shard.h5'
    path.write_text('old')
    with pytest.raises(OSError):
        with replaced_atomically(path) as temporary:
            temporary.write_text('half')
            raise OSError('disk full')
    assert path.read_text() == 'old' and not list(tmp_path.glob('*.partial'))
    with replaced_atomically(path, suffix='.tmp', sync_directory=True) as temporary:
        assert temporary == tmp_path / 'shard.h5.tmp'
        temporary.write_text('new')
    assert path.read_text() == 'new' and sorted(p.name for p in tmp_path.iterdir()) == ['shard.h5']


@pytest.mark.parametrize('replace', ['unchanged', 'rewrite', 'atomic', 'same_size_same_mtime', 'atomic_same_mtime'])
def test_cached_sha256_follows_every_way_a_file_can_change(tmp_path, monkeypatch, replace):
    """A cached hash is reused only for the same version of the file, however the file was replaced."""
    import hashlib
    import os
    from alframework.tools import files
    monkeypatch.setattr(files, '_HASHES', {})
    path = tmp_path / 'model.pt'
    path.write_bytes(b'weights-A')
    assert files.cached_sha256(path) == hashlib.sha256(b'weights-A').hexdigest()
    before = path.stat()
    reads, read = [], files.file_sha256
    monkeypatch.setattr(files, 'file_sha256', lambda name: reads.append(name) or read(name))
    content = b'weights-A'
    if replace == 'rewrite':
        content = b'weights-B, longer'
        path.write_bytes(content)
    elif replace == 'atomic':
        content = b'weights-B'
        (tmp_path / 'new.pt').write_bytes(content)
        os.replace(tmp_path / 'new.pt', path)
    elif replace == 'same_size_same_mtime':
        content = b'weights-B'
        # In place, until the file system records a new change time, then with the old modified time restored.
        while path.stat().st_ctime_ns == before.st_ctime_ns:
            path.write_bytes(content)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif replace == 'atomic_same_mtime':
        content = b'weights-B'
        (tmp_path / 'new.pt').write_bytes(content)
        os.utime(tmp_path / 'new.pt', ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(tmp_path / 'new.pt', path)
    assert files.cached_sha256(path) == hashlib.sha256(content).hexdigest()
    assert len(reads) == (0 if replace == 'unchanged' else 1)


def test_resolve_path_takes_a_relative_path_from_the_master_directory_and_expands_home(tmp_path, monkeypatch):
    from pathlib import Path
    from alframework.tools.files import resolve_path
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    assert resolve_path('model.pt', tmp_path) == tmp_path / 'model.pt'
    assert resolve_path('/data/model.pt', tmp_path) == Path('/data/model.pt')
    assert resolve_path('~/model.pt', tmp_path) == tmp_path / 'home' / 'model.pt'
    assert resolve_path('model.pt') == Path('model.pt')  # Without a master directory, from the working directory.
    assert resolve_path('model.pt', '~/run') == tmp_path / 'home' / 'run' / 'model.pt'
