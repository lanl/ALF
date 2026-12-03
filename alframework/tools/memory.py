"""Process memory settings for large training jobs."""
import ctypes
import gc
import os
import sys
import time

PR_SET_THP_DISABLE = 41
THP_VARIABLE = 'ALF_THP_DISABLE'


def snapshot_memory_trim(master_config):
    """Return a coordinator callback for releasing free glibc heap pages at snapshot boundaries."""
    enabled = master_config.get('coordinator_trim_after_snapshot', False)
    if not isinstance(enabled, bool):
        raise ValueError('coordinator_trim_after_snapshot must be true or false.')
    if not enabled:
        return None
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None) if sys.platform.startswith('linux') else None
    if trim is None:
        print('Coordinator allocator trim unavailable on this host.', flush=True)
        return None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int

    from alframework.tools.memory_sampler import sample

    def release():
        before = sample(os.getpid())
        started = time.perf_counter()
        gc.collect()
        trim(0)
        elapsed = time.perf_counter() - started
        after = sample(os.getpid())
        change = ''
        if before and after and before[-1] is not None and after[-1] is not None:
            change = f' (PSS {before[-1] / 2**20:.2f} to {after[-1] / 2**20:.2f} GiB)'
        print(f'Coordinator allocator trim after label snapshot took {elapsed:.3f} s{change}.', flush=True)

    return release


# The process that last turned huge pages off, so a worker running many tasks asks the kernel once.
_DISABLED_IN = None


def disable_transparent_huge_pages(reason=THP_VARIABLE):
    """Turn off transparent huge pages for this process and every process it starts. Returns whether it applied.

    Where the system setting is "always", first writes to large new arrays can stall in the kernel's huge-page
    compaction, and copying into fresh arrays can run many times slower than without huge pages. The setting is
    kept across exec and inherited by child processes (Linux prctl PR_SET_THP_DISABLE), and needs no administrator
    rights. Elsewhere it does nothing.
    """
    global _DISABLED_IN
    if _DISABLED_IN == os.getpid():
        return True
    if not sys.platform.startswith('linux'):
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        print(f'{reason}: prctl failed (errno {ctypes.get_errno()}); keeping the system setting', flush=True)
        return False
    _DISABLED_IN = os.getpid()
    return True


FLAG_OFF = ('', '0', 'false', 'no')
FLAG_ON = ('1', 'true', 'yes')


def environment_flag(name, environ=None):
    """An on/off environment variable: unset, ``0``, ``false`` or ``no`` is off, and ``1``, ``true`` or ``yes``
    is on, in any case; anything else raises ``ValueError``."""
    environ = os.environ if environ is None else environ
    value = environ.get(name, '').strip().lower()
    if value not in FLAG_OFF + FLAG_ON:
        raise ValueError(f'{name} must be 1 or 0, not {value!r}')
    return value in FLAG_ON


def disable_transparent_huge_pages_if_requested(environ=None):
    """With ``ALF_THP_DISABLE`` on in the environment (:func:`environment_flag`),
    :func:`disable_transparent_huge_pages`. Every ALF task applies this when it starts (``task_timeline.timed``), so
    set it in the workers' ``worker_init``, for example with ``worker_setup(disable_huge_pages=True)``. Returns
    whether it was applied."""
    if not environment_flag(THP_VARIABLE, environ):
        return False
    return disable_transparent_huge_pages()


def coordinator_huge_pages_setting(master_config):
    disabled = master_config.get('disable_transparent_huge_pages', False)
    if not isinstance(disabled, bool):
        raise ValueError('disable_transparent_huge_pages must be true or false.')
    return disabled


def coordinator_huge_pages(master_config):
    """With the master configuration's ``disable_transparent_huge_pages`` true, turn huge pages off for the
    coordinator before Parsl starts, so its interchanges and other child processes inherit it."""
    disabled = coordinator_huge_pages_setting(master_config)
    if disabled and disable_transparent_huge_pages('disable_transparent_huge_pages'):
        print('Transparent huge pages are off for the coordinator and the processes it starts.', flush=True)
    return disabled
