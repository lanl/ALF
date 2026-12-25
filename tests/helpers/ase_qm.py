"""Stand-ins for the PySCF solver and for external QM commands that ASE drives."""

import inspect
import shlex
import sys
import types

import numpy as np

from alframework.qm_interfaces.ase import generic

# The generic ASE task's function, called directly in the worker's process.
label_with_ase = inspect.unwrap(generic.ase_calculator_task.func)

EMT_CONFIG = {"ASE_calculator": "ase.calculators.emt.EMT"}


class FakeSCF:
    """PySCF's energy and gradient interface with controlled results in atomic units."""
    converged, e_tot, e_free, entropy = True, -2.0, None, 0.0

    def __init__(self, gradient=None, stress=None, **attributes):
        self.gradient, self.stress = gradient, stress
        self.__dict__.update(attributes)

    def kernel(self):
        return self.e_tot

    def Gradients(self):
        return types.SimpleNamespace(kernel=lambda: self.gradient, get_stress=lambda: self.stress)


def with_fake_scf(monkeypatch, scf):
    """Exercise ALF's calculator with round unit constants that make each conversion visible."""
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator

    nist = types.SimpleNamespace(HARTREE2EV=27.0, BOHR=0.5)
    fake_pyscf = types.SimpleNamespace(lib=types.SimpleNamespace(num_threads=lambda n: None), __version__="fake")
    monkeypatch.setattr(PySCFCalculator, "_modules", lambda self: (fake_pyscf, nist, None))
    monkeypatch.setattr(PySCFCalculator, "_build", lambda self, kind, charge, mult, pyscf: scf)


def executable(tmp_path, body):
    """A command that runs the Python ``body``, from a path with a space in it."""
    script = tmp_path / "controlled chemistry.py"
    script.write_text(body)
    return shlex.quote(sys.executable) + " " + shlex.quote(str(script))


def distinct_gradient(natoms):
    """A test gradient in Hartree/Bohr with a different magnitude on every atom and axis, and alternating signs, so
    a transposed, permuted, sign-flipped or unconverted force shows."""
    return np.array([[(-1) ** atom * 0.01 * (3 * atom + axis + 1) for axis in range(3)] for atom in range(natoms)])


def qchem_output(natoms=2, positions=None):
    """Q-Chem output with an energy of -2.5 Hartree and :func:`distinct_gradient`, printed as Q-Chem prints it:
    one block of up to six atoms at a time, with a row per Cartesian component. ``positions`` (Å) are the hydrogen
    atoms in the frame Q-Chem reports it used."""
    values = distinct_gradient(natoms)
    rule = " " + "-" * 64
    lines = [] if positions is None else [
        rule, "             Standard Nuclear Orientation (Angstroms)",
        "    I     Atom           X                Y                Z", rule,
        *(f"{index:5d}      H " + "".join(f"{value:17.10f}" for value in atom)
          for index, atom in enumerate(positions, start=1)), rule]
    lines += [" Total energy in the final basis set = -2.5000000000", " Gradient of SCF Energy"]
    for offset in range(0, natoms, 6):
        count = min(6, natoms - offset)
        lines.append("    " + "".join(f"{atom + 1:12d}" for atom in range(offset, offset + count)))
        for axis in range(3):
            lines.append(f"    {axis + 1}" + "".join(f"{values[atom, axis]:12.8f}"
                                                     for atom in range(offset, offset + count)))
    lines.append(" Max gradient component = %.3e" % abs(values).max())
    return "\n".join(lines) + "\n"


def qchem_command(tmp_path, output=None, exit_code=0):
    """ASE's Q-Chem command form, ``<program> PREFIX.inp PREFIX.out``, writing ``output``."""
    output = qchem_output() if output is None else output
    body = ("import sys\nfrom pathlib import Path\n"
            f"Path(sys.argv[2]).write_text({output!r})\nsys.exit({exit_code})\n")
    return executable(tmp_path, body) + " PREFIX.inp PREFIX.out"


def orca_output(normal=True, energy="-2.5", dipole=True):
    """ORCA output for H2: an energy in Hartree, a dipole in atomic units, and normal termination."""
    return ("Number of atoms .... 2\nCARTESIAN COORDINATES (ANGSTROEM)\n-------------------\n"
            "H 0 0 0\nH 0 0 .74\nSum of atomic charges 0.0\n"
            + ("Total Dipole Moment 1.0 2.0 3.0\n" if dipole else "")
            + f"FINAL SINGLE POINT ENERGY {energy}\n"
            + ("ORCA TERMINATED NORMALLY\n" if normal else "interrupted\n"))


def orca_command(tmp_path, *, normal=True, energy="-2.5", dipole=True, gradient=True, exit_code=0):
    """An ORCA stand-in that checks it was given ``orca.inp`` and writes its output and gradient."""
    text = orca_output(normal, energy, dipole)
    # ORCA's engrad lists the gradient atom by atom, x, y and z for each.
    gradient_text = ("# The current gradient\n#\n" + "\n".join(f"{value:.8f}" for value in distinct_gradient(2).ravel())
                     + "\n# The atomic numbers\n")
    return executable(tmp_path,
                      "import sys\nfrom pathlib import Path\n"
                      'assert Path(sys.argv[1]).name == "orca.inp"\n'
                      "assert Path(sys.argv[1]).exists()\n"
                      + (f'Path("orca.engrad").write_text({gradient_text!r})\n' if gradient else "")
                      + f"print({text!r})\nsys.exit({exit_code})\n")
