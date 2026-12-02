"""Coupled cluster energies and forces with PySCF, for molecules: a base term plus basis-set corrections.

``CoupledClusterCalculator`` is an ASE calculator. ALF labels with it through ``ase_calculator_task``::

    {"ASE_calculator": "alframework.qm_interfaces.pyscf.coupled_cluster.CoupledClusterCalculator",
     "input": {"method": "ccsd(t)", "basis": "cc-pvdz",
               "corrections": [{"method": "ccsd", "basis": "cc-pvtz", "from_basis": "cc-pvdz"},
                               {"method": "mp2", "basis": "cc-pvqz", "from_basis": "cc-pvtz"}]}}

The energy is the base term's plus, for each correction, the method's energy in ``basis`` minus its energy in
``from_basis``; the forces combine the same way. Every method runs on an unrestricted Hartree-Fock reference by
default, found by stability analysis and following, so stretched bonds and radicals get a broken-symmetry
reference where one exists. The example above is the UCCSD(T)/QZ* composite of Allen et al., J. Chem. Theory
Comput. 2026, 22, 7286 (https://doi.org/10.1021/acs.jctc.6c00247), whose filters this module also applies.

Unrestricted coupled cluster forces are unreliable near the Coulson-Fischer point, where the Hartree-Fock
solution changes character, so a structure is refused rather than labeled when:

* its ⟨S²⟩ differs between the basis sets by more than ``max_spin_contamination_difference``, a sign that the
  basis sets landed on different references;
* a correction's force has a component larger than that correction's ``max_force_eV_A``;
* its unrestricted reference broke spin symmetry, the restricted composite is lower or within
  ``restricted_check.energy_window_eV``, and the two composites' forces differ by more than
  ``restricted_check.max_force_difference_eV_A``. Without forces, any such structure is refused.

The analytic gradients are PySCF's: MP2, CCSD and CCSD(T), restricted and unrestricted, with or without frozen
core orbitals. They run on the CPU; GPU4PySCF has no coupled cluster or MP2 gradients. ``atoms.info["charge"]``
and ``atoms.info["mult"]`` override the ``charge`` and ``multiplicity`` settings. Results are in eV and eV/Å.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import importlib
import time
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.data import chemical_symbols

METHODS = ("mp2", "ccsd", "ccsd(t)")
REFERENCES = ("unrestricted", "restricted")
PROPERTIES = ("energy", "free_energy", "forces")
RESTRICTED_CHECK_DEFAULTS = {"enabled": True, "energy_window_eV": 0.1, "max_force_difference_eV_A": 1.0}
DEFAULT_SETTINGS = {
    "method": "ccsd(t)", "basis": "cc-pvdz", "corrections": [], "reference": "unrestricted",
    "frozen_core": True, "stability_max_follow": 10, "max_spin_contamination_difference": 0.1,
    "restricted_check": RESTRICTED_CHECK_DEFAULTS, "charge": 0, "multiplicity": 1,
    "scf_conv_tol": 1.0e-10, "scf_max_cycle": 200, "cc_conv_tol": 1.0e-8, "cc_conv_tol_normt": 1.0e-6,
    "cc_max_cycle": 100, "lambda_conv_tol": 1.0e-7, "num_threads": 1, "max_memory_mb": None, "verbosity": 0,
}
# ⟨S²⟩ above this, for a singlet, means the unrestricted reference broke spin symmetry.
BROKEN_SYMMETRY_S2 = 1.0e-3


class CoupledClusterError(ValueError):
    """A coupled cluster label that failed: a reference, amplitude or lambda equation that didn't converge."""


class CoupledClusterScreenError(CoupledClusterError):
    """A structure a filter refused, near the Coulson-Fischer point or with an unreliable correction."""


def _positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return float(value)


def _integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return int(value)


def _method(value, name):
    method = value.lower() if isinstance(value, str) else value
    if method not in METHODS:
        raise ValueError(f"{name} must be one of {list(METHODS)}, not {value!r}.")
    return method


def _basis(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must name a basis set.")
    return value.strip().lower()


def validate_coupled_cluster_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    """Return complete, checked settings for ``CoupledClusterCalculator``."""
    if settings is not None and not isinstance(settings, dict):
        raise TypeError("Coupled cluster settings must be a dictionary.")
    unknown = sorted(set(settings or {}) - set(DEFAULT_SETTINGS))
    if unknown:
        raise ValueError(f"Unknown coupled cluster settings: {unknown}. Known: {sorted(DEFAULT_SETTINGS)}.")
    options = deepcopy(DEFAULT_SETTINGS)
    options.update(deepcopy(settings or {}))
    options["method"] = _method(options["method"], "method")
    options["basis"] = _basis(options["basis"], "basis")
    if options["reference"] not in REFERENCES:
        raise ValueError(f"reference must be one of {list(REFERENCES)}, not {options['reference']!r}.")
    corrections = options["corrections"]
    if not isinstance(corrections, list):
        raise ValueError("corrections must list basis-set corrections.")
    checked = []
    for index, correction in enumerate(corrections):
        name = f"corrections[{index}]"
        if not isinstance(correction, dict) or set(correction) - {"method", "basis", "from_basis", "max_force_eV_A"} \
                or not {"method", "basis", "from_basis"} <= set(correction):
            raise ValueError(f"{name} needs method, basis and from_basis, and may give max_force_eV_A.")
        entry = {"method": _method(correction["method"], f"{name}.method"),
                 "basis": _basis(correction["basis"], f"{name}.basis"),
                 "from_basis": _basis(correction["from_basis"], f"{name}.from_basis"), "max_force_eV_A": None}
        if entry["basis"] == entry["from_basis"]:
            raise ValueError(f"{name} subtracts the same basis set it adds, which changes nothing.")
        if correction.get("max_force_eV_A") is not None:
            entry["max_force_eV_A"] = _positive_number(correction["max_force_eV_A"], f"{name}.max_force_eV_A")
        checked.append(entry)
    options["corrections"] = checked
    if not isinstance(options["frozen_core"], bool):
        raise ValueError("frozen_core must be true or false.")
    options["stability_max_follow"] = _integer(options["stability_max_follow"], "stability_max_follow", 0)
    if options["max_spin_contamination_difference"] is not None:
        options["max_spin_contamination_difference"] = _positive_number(
            options["max_spin_contamination_difference"], "max_spin_contamination_difference")
    check = options["restricted_check"]
    if not isinstance(check, dict) or set(check) - set(RESTRICTED_CHECK_DEFAULTS):
        raise ValueError(f"restricted_check may give {sorted(RESTRICTED_CHECK_DEFAULTS)}.")
    check = dict(RESTRICTED_CHECK_DEFAULTS, **check)
    if not isinstance(check["enabled"], bool):
        raise ValueError("restricted_check.enabled must be true or false.")
    check["energy_window_eV"] = _positive_number(check["energy_window_eV"], "restricted_check.energy_window_eV")
    check["max_force_difference_eV_A"] = _positive_number(check["max_force_difference_eV_A"],
                                                          "restricted_check.max_force_difference_eV_A")
    options["restricted_check"] = check
    options["charge"] = _integer(options["charge"], "charge")
    options["multiplicity"] = _integer(options["multiplicity"], "multiplicity", 1)
    if options["reference"] == "restricted" and options["multiplicity"] != 1:
        raise ValueError("A restricted reference needs a singlet; use reference 'unrestricted'.")
    for key in ("scf_conv_tol", "cc_conv_tol", "cc_conv_tol_normt", "lambda_conv_tol"):
        options[key] = _positive_number(options[key], key)
    for key in ("scf_max_cycle", "cc_max_cycle", "num_threads"):
        options[key] = _integer(options[key], key, 1)
    options["verbosity"] = _integer(options["verbosity"], "verbosity", 0)
    if options["max_memory_mb"] is not None:
        options["max_memory_mb"] = _positive_number(options["max_memory_mb"], "max_memory_mb")
    return options


def _terms(options):
    """Every (method, basis) the composite needs, the base term first."""
    terms = [(options["method"], options["basis"])]
    for correction in options["corrections"]:
        for basis in (correction["basis"], correction["from_basis"]):
            if (correction["method"], basis) not in terms:
                terms.append((correction["method"], basis))
    return terms


def _molecule_state(atoms, options):
    charge = _integer(atoms.info.get("charge", options["charge"]), "charge")
    mult = _integer(atoms.info.get("mult", options["multiplicity"]), "multiplicity", 1)
    electrons = int(atoms.get_atomic_numbers().sum()) - charge
    if (electrons - (mult - 1)) % 2 or electrons < mult - 1:
        raise ValueError(f"Multiplicity {mult} is impossible with {electrons} electrons.")
    return charge, mult


@contextmanager
def _pyscf_environment(options, directory):
    """PySCF's threads and out-of-core files, in the label's directory, for this calculation only."""
    lib = importlib.import_module("pyscf.lib")
    threads, tmpdir = lib.num_threads(), lib.param.TMPDIR
    if options["num_threads"] != threads:
        lib.num_threads(options["num_threads"])
    lib.param.TMPDIR = str(directory)
    try:
        yield
    finally:
        if lib.num_threads() != threads:
            lib.num_threads(threads)
        lib.param.TMPDIR = tmpdir


def _converged(mf, what):
    if not mf.converged:
        raise CoupledClusterError(f"The {what} did not converge.")
    return mf


def _scf(mf, options, dm0=None):
    mf.conv_tol, mf.max_cycle, mf.verbose = options["scf_conv_tol"], options["scf_max_cycle"], options["verbosity"]
    mf.kernel(dm0)
    return mf


def _follow(mf, options, what):
    """Follow internal UHF instabilities until the reference is stable; return it and the number of follows."""
    stability = importlib.import_module("pyscf.scf.stability")
    for follows in range(options["stability_max_follow"] + 1):
        _converged(mf, what)
        mo, stable = stability.uhf_internal(mf, return_status=True, verbose=options["verbosity"])
        if stable:
            return mf, follows
        if follows < options["stability_max_follow"]:
            _scf(mf, options, mf.make_rdm1(mo, mf.mo_occ))
    raise CoupledClusterError(f"The {what} was still unstable after {options['stability_max_follow']} follows.")


def _unrestricted_reference(mol, options, guess=None):
    """The lowest stable UHF solution, after Seeger and Pople.

    A singlet starts from RHF and moves to UHF along an RHF -> UHF instability, if it has one. A guess density
    (another basis set's reference, projected) is tried too, and the lower stable solution kept.
    """
    scf = importlib.import_module("pyscf.scf")
    stability = importlib.import_module("pyscf.scf.stability")
    what = f"UHF reference in {mol.basis}"
    starts = []
    if mol.spin == 0:
        rhf = _converged(_scf(scf.RHF(mol), options), f"RHF reference in {mol.basis}")
        _, mo, _, stable = stability.rhf_stability(rhf, internal=False, external=True, return_status=True,
                                                   verbose=options["verbosity"])
        occupied = (rhf.mo_occ > 0).astype(float)
        density = rhf.make_rdm1()
        starts.append(np.array([density / 2, density / 2]) if stable else
                      scf.UHF(mol).make_rdm1(mo, (occupied, occupied)))
    else:
        starts.append(None)
    if guess is not None:
        starts.append(guess)
    best = None
    for dm0 in starts:
        mf, follows = _follow(_scf(scf.UHF(mol), options, dm0), options, what)
        if best is None or mf.e_tot < best[0].e_tot - 1e-9:
            best = (mf, follows)
    return best


def _correlated(mf, methods, frozen, unrestricted, options, want_forces):
    """``{method: (energy, gradient)}`` in Hartree and Hartree/Bohr for each of ``methods`` on reference ``mf``.

    CCSD and CCSD(T) share one set of CCSD amplitudes; each has its own lambda equations for its gradient.
    """
    results = {}
    if "mp2" in methods:
        mp = importlib.import_module("pyscf.mp")
        mymp = (mp.UMP2 if unrestricted else mp.MP2)(mf, frozen=frozen)
        mymp.verbose = options["verbosity"]
        mymp.kernel()
        gradient = mymp.nuc_grad_method().kernel() if want_forces else None
        results["mp2"] = (float(mymp.e_tot), gradient)
    if not {"ccsd", "ccsd(t)"} & set(methods):
        return results
    cc = importlib.import_module("pyscf.cc")
    mycc = (cc.UCCSD if unrestricted else cc.CCSD)(mf, frozen=frozen)
    mycc.conv_tol, mycc.conv_tol_normt = options["cc_conv_tol"], options["cc_conv_tol_normt"]
    mycc.max_cycle, mycc.verbose = options["cc_max_cycle"], options["verbosity"]
    eris = mycc.ao2mo()
    mycc.kernel(eris=eris)
    if not mycc.converged:
        raise CoupledClusterError(f"The CCSD amplitudes in {mf.mol.basis} did not converge.")
    if "ccsd" in methods:
        gradient = None
        if want_forces:
            mycc.solve_lambda(eris=eris)
            if not mycc.converged_lambda:
                raise CoupledClusterError(f"The CCSD lambda equations in {mf.mol.basis} did not converge.")
            gradient = mycc.nuc_grad_method().kernel(eris=eris)
        results["ccsd"] = (float(mycc.e_tot), gradient)
    if "ccsd(t)" not in methods:
        return results
    e_t = float(mycc.ccsd_t(eris=eris))
    gradient = None
    if want_forces:
        # PySCF only warns when the CCSD(T) lambda equations fail, so solve them here and check.
        name = "uccsd_t" if unrestricted else "ccsd_t"
        lam = importlib.import_module(f"pyscf.cc.{name}_lambda")
        converged, l1, l2 = lam.kernel(mycc, eris, mycc.t1, mycc.t2, max_cycle=options["cc_max_cycle"],
                                       tol=options["lambda_conv_tol"], verbose=options["verbosity"])
        if not converged:
            raise CoupledClusterError(f"The CCSD(T) lambda equations in {mf.mol.basis} did not converge.")
        grad = importlib.import_module(f"pyscf.grad.{name}")
        gradient = grad.Gradients(mycc).kernel(mycc.t1, mycc.t2, l1, l2, eris)
    results["ccsd(t)"] = (float(mycc.e_tot) + e_t, gradient)
    return results


def term_results(atoms, charge, mult, options, *, restricted, want_forces):
    """Every term of the composite, and each basis set's reference.

    Returns ``(terms, references)``: ``terms[(method, basis)] = (energy, gradient)`` in Hartree and Hartree/Bohr
    (gradient ``None`` without forces), and ``references[basis] = {"spin_squared", "stability_follows",
    "frozen_orbitals"}``.
    """
    pyscf = importlib.import_module("pyscf")
    addons = importlib.import_module("pyscf.scf.addons")
    scf = importlib.import_module("pyscf.scf")
    chemcore = importlib.import_module("pyscf.data.elements").chemcore
    atom = [(chemical_symbols[int(z)], tuple(float(x) for x in position))
            for z, position in zip(atoms.get_atomic_numbers(), atoms.get_positions())]
    wanted = _terms(options)
    bases = list(dict.fromkeys(basis for _, basis in wanted))
    terms, references, base = {}, {}, None
    for basis in bases:
        mol = pyscf.M(atom=atom, basis=basis, charge=charge, spin=mult - 1, unit="Angstrom",
                      verbose=options["verbosity"],
                      **({"max_memory": options["max_memory_mb"]} if options["max_memory_mb"] else {}))
        if restricted:
            mf, follows = _converged(_scf(scf.RHF(mol), options), f"RHF reference in {basis}"), 0
            spin_squared = 0.0
        else:
            guess = None if base is None else addons.project_dm_nr2nr(base[0].mol, base[0].make_rdm1(), mol)
            mf, follows = _unrestricted_reference(mol, options, guess)
            spin_squared = max(0.0, float(mf.spin_square()[0]))  # Round-off can make it slightly negative.
            base = base or (mf,)
        frozen = chemcore(mol) if options["frozen_core"] else None
        references[basis] = {"spin_squared": spin_squared, "stability_follows": int(follows),
                             "frozen_orbitals": int(frozen or 0)}
        methods = {method for method, term_basis in wanted if term_basis == basis}
        for method, value in _correlated(mf, methods, frozen, not restricted, options, want_forces).items():
            terms[(method, basis)] = value
    return terms, references


def _eV(energy):
    return energy * float(importlib.import_module("pyscf.data.nist").HARTREE2EV)


def _forces(gradient):
    nist = importlib.import_module("pyscf.data.nist")
    return -np.asarray(gradient, dtype=float) * float(nist.HARTREE2EV) / float(nist.BOHR)


def composite(terms, options, want_forces):
    """The composite energy (eV) and forces (eV/Å), and each correction's own energy and forces."""
    base = terms[(options["method"], options["basis"])]
    energy, forces = _eV(base[0]), (_forces(base[1]) if want_forces else None)
    corrections = []
    for correction in options["corrections"]:
        upper, lower = terms[(correction["method"], correction["basis"])], terms[(correction["method"],
                                                                                   correction["from_basis"])]
        delta_e = _eV(upper[0] - lower[0])
        delta_f = _forces(np.asarray(upper[1]) - np.asarray(lower[1])) if want_forces else None
        energy += delta_e
        if want_forces:
            forces = forces + delta_f
        corrections.append((correction, delta_e, delta_f))
    return energy, forces, corrections


class CoupledClusterCalculator(Calculator):
    """ASE calculator for PySCF's coupled cluster and MP2 composites, for molecules. See the module docstring."""

    implemented_properties = list(PROPERTIES)

    def __init__(self, restart=None, label=None, atoms=None, directory=".", **settings):
        self.options = validate_coupled_cluster_settings(settings)
        Calculator.__init__(self, restart=restart, label=label, atoms=atoms, directory=directory)
        self.metadata: dict[str, Any] = {}

    @classmethod
    def validate_alf_config(cls, options, command, properties=None):
        """Check the settings when ALF starts; ``ase_calculator_task`` calls this."""
        if command is not None:
            raise ValueError("CoupledClusterCalculator runs PySCF in the worker's process; leave QM_run_command "
                             "unset.")
        validate_coupled_cluster_settings(options)
        if properties and set(properties) - set(PROPERTIES):
            raise ValueError(f"CoupledClusterCalculator gives {list(PROPERTIES)}, not "
                             f"{sorted(set(properties) - set(PROPERTIES))}.")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        if np.asarray(self.atoms.get_pbc()).any():
            raise ValueError("CoupledClusterCalculator labels molecules only, with no periodic direction.")
        options = self.options
        charge, mult = _molecule_state(self.atoms, options)
        restricted = options["reference"] == "restricted"
        if restricted and mult != 1:
            raise ValueError(f"A restricted reference needs a singlet, not multiplicity {mult}.")
        want_forces = "forces" in properties
        start = time.time()
        with _pyscf_environment(options, self.directory):
            terms, references = term_results(self.atoms, charge, mult, options, restricted=restricted,
                                             want_forces=want_forces)
            energy, forces, corrections = composite(terms, options, want_forces)
            check = self._restricted_check(charge, mult, references, energy, forces, want_forces)
        self.metadata = {
            "qm_backend": "pyscf", "qm_method": "coupled cluster composite", "charge": charge, "mult": mult,
            "cc_reference": options["reference"],
            "cc_terms": [{"method": method, "basis": basis, "energy_eV": _eV(value[0])}
                         for (method, basis), value in terms.items()],
            "cc_references": references, "cc_restricted_check": check, "qm_seconds": time.time() - start,
            "pyscf_version": str(getattr(importlib.import_module("pyscf"), "__version__", "unknown")),
        }
        self._screen(references, corrections, check)
        self.results["energy"] = self.results["free_energy"] = float(energy)
        if want_forces:
            self.results["forces"] = forces

    def _restricted_check(self, charge, mult, references, energy, forces, want_forces):
        """Compare a broken-symmetry singlet with the restricted composite, as the filters need."""
        check = self.options["restricted_check"]
        broken = any(reference["spin_squared"] > BROKEN_SYMMETRY_S2 for reference in references.values())
        if not check["enabled"] or self.options["reference"] != "unrestricted" or mult != 1 or not broken:
            return {"ran": False}
        terms, _ = term_results(self.atoms, charge, mult, self.options, restricted=True, want_forces=want_forces)
        restricted_energy, restricted_forces, _ = composite(terms, self.options, want_forces)
        result = {"ran": True, "energy_difference_eV": float(restricted_energy - energy)}
        result["flagged"] = result["energy_difference_eV"] < check["energy_window_eV"]
        if want_forces:
            result["max_force_difference_eV_A"] = float(np.abs(restricted_forces - forces).max())
        return result

    def _screen(self, references, corrections, check):
        options = self.options
        limit = options["max_spin_contamination_difference"]
        if limit is not None and options["reference"] == "unrestricted" and len(references) > 1:
            values = [reference["spin_squared"] for reference in references.values()]
            if max(values) - min(values) > limit:
                raise CoupledClusterScreenError(
                    f"⟨S²⟩ differs by {max(values) - min(values):.3f} between the basis sets, more than "
                    f"max_spin_contamination_difference ({limit}), so they may have different references.")
        for correction, _, delta_f in corrections:
            largest = None if delta_f is None else float(np.abs(delta_f).max())
            if correction["max_force_eV_A"] is not None and largest is not None \
                    and largest > correction["max_force_eV_A"]:
                raise CoupledClusterScreenError(
                    f"The {correction['method']} correction from {correction['from_basis']} to "
                    f"{correction['basis']} has a {largest:.2f} eV/Å force component, more than its "
                    f"max_force_eV_A ({correction['max_force_eV_A']}).")
        if check.get("flagged"):
            difference = check.get("max_force_difference_eV_A")
            limit = options["restricted_check"]["max_force_difference_eV_A"]
            if difference is None or difference > limit:
                detail = (f"their forces differ by {difference:.2f} eV/Å, more than {limit}" if difference is not None
                          else "and no forces were computed to compare")
                raise CoupledClusterScreenError(
                    f"The restricted composite is {check['energy_difference_eV']:+.3f} eV from the unrestricted "
                    f"one, near a spin-state crossing, and {detail}.")


__all__ = ["CoupledClusterCalculator", "validate_coupled_cluster_settings", "term_results", "composite",
           "CoupledClusterError", "CoupledClusterScreenError", "DEFAULT_SETTINGS"]
