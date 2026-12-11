"""Build a few structures from each builder configuration here and write them for a viewer.

Run from this directory with ALF installed: ``python preview.py``. The polymer builder and the decorated nanotube's
SMILES ligands need RDKit (the ``topology`` extra); a file whose package is missing is skipped with a note.
"""
import json

from ase.io import write

from alframework.builders.nanotube_builder import build_nanotube
from alframework.builders.polymer_builder import build_polymer_box

BUILDERS = {
    "nanotube_builder.json": build_nanotube,
    "nanotube_builder_finite.json": build_nanotube,
    "nanotube_builder_decorated.json": build_nanotube,
    "polymer_builder.json": build_polymer_box,
    "polymer_cluster_builder.json": build_polymer_box,
}

for filename, build in BUILDERS.items():
    with open(filename) as file:
        config = json.load(file)
    try:
        structures = [build(f"preview-{index}", config) for index in range(3)]
    except ImportError as error:
        print(f"{filename}: skipped, {error}")
        continue
    output = filename.replace(".json", ".extxyz")
    write(output, [structure.get_atoms() for structure in structures])
    for structure in structures:
        atoms, metadata = structure.get_atoms(), structure.get_metadata()
        state = f", charge {metadata['charge']}, multiplicity {metadata['mult']}" if "charge" in metadata else ""
        print(f"{filename}: {atoms.get_chemical_formula()}, {len(atoms)} atoms{state}")
    print(f"  wrote {output}")
