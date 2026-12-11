"""A check that a decorated structure keeps the builders' ``vdw_clearance`` between molecules."""

import numpy as np
from ase.data.vdw_alvarez import vdw_radii
from ase.neighborlist import neighbor_list


def assert_vdw_clearance(atoms, records, fraction):
    """Every pair of atoms on different molecules, or on a molecule and its periodic image, is at least ``fraction``
    of their summed van der Waals radii apart, except an anchor and the substrate.

    ``records`` are the builder's adsorbate records, with ``atom_indices`` and ``anchor_atom_index``. Returns the
    shortest anchor-to-substrate distance as a fraction of the pair's summed van der Waals radii.
    """
    group = np.full(len(atoms), -1)
    for index, record in enumerate(records):
        group[record['atom_indices']] = index
    anchor = np.zeros(len(atoms), dtype=bool)
    anchor[[record['anchor_atom_index'] for record in records]] = True
    i, j, distance, shift = neighbor_list('ijdS', atoms, 2 * fraction * np.nanmax(vdw_radii[atoms.numbers]))
    limit = fraction * (vdw_radii[atoms.numbers[i]] + vdw_radii[atoms.numbers[j]])
    involves_ligand = (group[i] >= 0) | (group[j] >= 0)
    other_molecule = (group[i] != group[j]) | shift.any(axis=1)
    anchor_bond = (anchor[i] & (group[j] < 0)) | (anchor[j] & (group[i] < 0))
    checked = involves_ligand & other_molecule & ~anchor_bond
    assert checked.any(), 'no pairs between molecules fall within reach of the clearance'
    closest = np.argmin(distance[checked] / limit[checked])
    assert distance[checked][closest] >= limit[checked][closest] - 1e-8, (
        f'{atoms[i[checked][closest]].symbol}-{atoms[j[checked][closest]].symbol} pair '
        f'{distance[checked][closest]:.3f} Å apart, under {limit[checked][closest]:.3f} Å')
    return float((distance[anchor_bond] / (limit[anchor_bond] / fraction)).min())
