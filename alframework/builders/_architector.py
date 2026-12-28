"""Run Architector in its own Python environment, independent of ALF and Parsl.

Architector changes the process working directory and global random state. Only the selected geometry and
electronic state cross the process boundary. The temporary directory also keeps xTB files private to this call.
"""
import json
import math
from pathlib import Path
import sys


def select_conformer(conformers, draw):
    """Keep successful candidates. Architector may include initial geometries after failed optimizations."""
    keys = [key for key, value in conformers.items() if '_init_only' not in key and math.isfinite(value['energy'])]
    if not keys:
        raise ValueError('Architector returned no successful conformers. Check the core, ligands and spin settings.')
    if draw is None:
        key = min(keys, key=lambda k: conformers[k]['energy'])
    else:
        key = keys[int(draw * len(keys))]
    selected = conformers[key]
    atoms = selected['ase_atoms']
    # The xTB calculation can use a different charge and spin, especially for f-block metals.
    return {'numbers': atoms.numbers.tolist(), 'positions': atoms.positions.tolist(),
            'charge': selected['total_charge'], 'unpaired': selected['calc_n_unpaired_electrons'],
            'metal_ox': selected.get('metal_ox'), 'conformer': key, 'conformers': len(keys)}


def main():
    """Read one request from standard input. Architector writes its own messages to standard output."""
    try:
        from architector import build_complex
    except ImportError as error:
        result = {'import_error': str(error)}
    else:
        request, draw = json.load(sys.stdin)
        result = select_conformer(build_complex(request), draw)
    # Some Architector versions return NumPy scalars for the electronic state.
    Path('result.json').write_text(json.dumps(result, default=lambda scalar: scalar.item()))


if __name__ == '__main__':
    main()
