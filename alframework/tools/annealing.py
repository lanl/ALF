"""Annealing schedules and the MD step plan used by sampling tasks."""

import numbers

import numpy as np


def md_steps(dt, maxt, Ncheck):
    """``(final_step, checks)`` for one MD trajectory of ``maxt`` [ps] with time step ``dt`` [fs], checked every
    ``Ncheck`` steps. A trajectory runs one first step, is checked, and then runs ``Ncheck`` steps between checks,
    up to ``final_step``, the first step at or past ``maxt``, where it is checked once more and stops. Check ``i``
    is at step :func:`check_step`. Both samplers and every engine follow this, so a trajectory's last frame is
    always a checked one."""
    for name, value in (('dt', dt), ('maxt', maxt)):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'Sampler {name} must be a positive number; received {value!r}.')
    if isinstance(Ncheck, bool) or not isinstance(Ncheck, numbers.Integral) or Ncheck < 1:
        raise ValueError(f'Sampler Ncheck must be a positive integer; received {Ncheck!r}.')
    # Rounded first, so that a maxt that is a whole number of steps, such as 0.3 ps at 0.1 fs, isn't one step over.
    final_step = max(1, int(np.ceil(round(1000 * maxt / dt, 9))))
    return final_step, 1 + (final_step - 1 + Ncheck - 1) // Ncheck


def check_step(check, Ncheck, final_step):
    """The step at which check number ``check`` (from 0) of :func:`md_steps` looks at a trajectory."""
    return min(check * Ncheck + 1, final_step)


def annealing_schedule(t, tmax, amp, per, srt, end):
    """Defines the overall temperature profile in the molecular dynamics simulation.

    Args:
        t (float): Current simulation time.
        tmax (float): Total simulation time.
        amp (float): Amplitude of the temperature oscillation.
        per (float): Period of the temperature oscillation.
        srt (float): Initial temperature.
        end (float): Final temperature.

    Returns:
        (float): Temperature at step 't' given the specified annealing schedule.

    """
    linear = t / tmax
    linear_T = (1 - linear) * srt + linear * end

    return amp * np.sin(np.pi * t / per)**2 + linear_T
