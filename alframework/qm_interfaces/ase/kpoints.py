"""Γ-centered k-point meshes from a reciprocal spacing, shared by the labelers that set k-points per structure.

``kpoint_spacing_A_inv`` gives the largest spacing between k-points along each reciprocal lattice vector, in Å⁻¹.
Each structure gets the smallest mesh that meets it, so cells of different sizes are sampled alike. Axes a builder
lists in ``vacuum_axes`` (slabs, periodic nanotubes) get one point.
"""
import numpy as np

CELL_SPACING = 'kpoint_spacing_A_inv'
CELL_AXES = ('a', 'b', 'c')


def checked_spacing(value, setting=CELL_SPACING):
    """``value`` as a finite positive spacing, or an error naming ``setting``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{setting} must be a finite positive number.')
    return float(value)


def check_vacuum_axes(vacuum_axes):
    if (not isinstance(vacuum_axes, (list, tuple))
            or any(not isinstance(axis, str) or axis not in CELL_AXES for axis in vacuum_axes)
            or len(set(vacuum_axes)) != len(vacuum_axes)):
        raise ValueError("vacuum_axes must be a list of distinct lattice axes chosen from 'a', 'b', and 'c'.")


def spacing_kpoints(atoms, setting, spacing, vacuum_axes, *, perpendicular_c=False):
    """The mesh for ``atoms``: one point on each vacuum axis, and enough on the others to meet ``spacing``."""
    cell = atoms.cell
    if not atoms.pbc.all() or not np.isfinite(cell.array).all() or cell.volume == 0:
        raise ValueError(f'{setting} requires a full periodic cell.')
    if perpendicular_c and not np.allclose(cell.angles()[:2], 90, rtol=0, atol=1e-5):
        raise ValueError(f'{setting} requires c to be perpendicular to a and b.')
    check_vacuum_axes(vacuum_axes)
    reciprocal_lengths = 2 * np.pi * np.linalg.norm(cell.reciprocal(), axis=1)
    return [1 if axis in vacuum_axes else max(1, int(np.ceil(length / spacing)))
            for axis, length in zip(CELL_AXES, reciprocal_lengths)]
