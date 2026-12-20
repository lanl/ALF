"""The ASE calculators that the single-structure sampler, the reactive sampler and the ASE engine run dynamics with.

:class:`MLMD_calculator` averages an ensemble of ASE calculators and reports their spread (``energy_stdev``,
``forces_stdev_mean``, ``forces_stdev_max``, ``forces_stdev_rms``). It can add a well that keeps a cluster
together (``well_params``) and an uncertainty-driven dynamics bias (``udd_bias_weight``), using the formulas
the packed engines share in :mod:`alframework.samplers.engines.biases`. :class:`Well_Potential` is the restoring
force on its own.
"""

import numpy as np
import sys

from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import Mixer

from alframework.ml_interfaces.ensemble_inference import force_spreads, member_atomic_uncertainty, member_uncertainty
from alframework.samplers.engines.biases import udd_coefficients, udd_settings, well_atom_energies_forces

_FORCE_SPREADS = ('forces_stdev_mean', 'forces_stdev_max', 'forces_stdev_rms')


class Well_Potential(Calculator):
    """ This calculator applies a restoring force to constrain a series of particles.

    This is useful for cluster simulations.

    #TODO: Add cos()**2 switching function.
    #TODO: Add drag term when in the potential to prevent orbits. 
    """
    def __init__(self, r_start, force, origin=[0,0,0], zero_properties=[], mass_weighted=True):
        """
        Args:
            r_start (float): Distance from origin where the potential starts [Angstroms].
            force (float): Magnitude of the restoring force [ev/Angstrom].
            origin (list): Center point [x0, y0, z0] of the spherical well potential.
            zero_properties (list): In order to mix this calculator with other calculators, it must have the same
                                    implemented properties list. This calculator will imitate those properties and
                                    return np.array(0) which shouldn't change other properties mixed with the Mixer.
            mass_weighted (bool): Flag to configure if forces applied to atoms should be mass weighted. Default is
                                  True to make each atom experience the same acceleration (keeping molecules together).
        """
        Calculator.__init__(self)
        self.r_start = r_start
        self.force = force
        self.origin = np.array(origin)
        self.mass_weighted = mass_weighted
        self.zero_properties = zero_properties
        if 'energy' in self.zero_properties:
            self.zero_properties.remove('energy')
        if 'potential_energy' in self.zero_properties:
            self.zero_properties.remove('potential_energy')
        if 'forces' in self.zero_properties:
            self.zero_properties.remove('forces')
        self.implemented_properties = ['energy', 'forces', 'potential_energy'] + zero_properties
    
    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        """Run the calculation with the added well potential.

        Args:
            atoms (ase.Atoms): Atoms object representing the system.
            properties (list): List of results of the calculation to be store.
            system_changes: List of what changed since last calculation, by default we assume everything changed.

        Returns:
            (None)

        """
        Calculator.calculate(self, atoms, properties, system_changes)
        self.atoms = atoms.copy()
        energies, forces = well_atom_energies_forces(
            self.atoms.get_positions(), self.atoms.get_masses(),
            {'r_start': self.r_start, 'force': self.force, 'origin': self.origin, 'mass_weighted': self.mass_weighted})
        self.results['energy'] = np.sum(energies)
        self.results['forces'] = forces
        for current_property in properties:
            if current_property in self.zero_properties:
                self.results[current_property] = np.array(0)
        
class MLMD_calculator(Calculator):
    """This is a calculator that enables MLMD sampling with an ensemble of ML potentials"""
    def __init__(self, models, well_params=None, debug_print=False, udd_bias_weight=None, udd_bias_eps=1e-12):
        """
        Args:
            models (list): A list of ASE calculators that are joined to perform MD.
            well_params (dict): Inputs for the well potential which enables constrained MD simulations.
            debug_print (bool): Print debug information if true.
            udd_bias_weight (float): Signed weight on the energy spread. Negative favors exploration.
            udd_bias_eps (float): Minimum energy standard deviation used before the UDD force bias is zeroed.

        """
        Calculator.__init__(self)
        self.debug_print = debug_print
        self.N_models = len(models)
        # Adding a well must not turn it into a member when the caller reuses this ensemble.
        self.models = list(models)
        self.weights = [1/self.N_models for _ in range(self.N_models)]
        self.udd_bias_weight, self.udd_bias_eps = udd_settings(udd_bias_weight, udd_bias_eps, n_models=self.N_models)
        self.calculator_properties = list(set.intersection(*(set(calc.implemented_properties) for calc in self.models)))
        if debug_print:
            print("calculator properties:" + str(self.calculator_properties))
            sys.stdout.flush()
        #self.implemented_properties = self.calculator_properties.copy()
        
        if well_params is not None:
            zero = set(well_params.get('zero_properties', ())).union(self.calculator_properties)
            self.models.append(Well_Potential(**dict(well_params, zero_properties=list(zero))))
            self.weights.append(1.0)
        
        self.mixer = Mixer(self.models, np.array(self.weights))
        self.implemented_properties = self.mixer.implemented_properties.copy()
            
        if 'energy' in self.implemented_properties:
            self.implemented_properties.append('energy_stdev')
        if 'forces' in self.implemented_properties:
            self.implemented_properties.extend(_FORCE_SPREADS)
        if self.udd_bias_weight is not None:
            self.implemented_properties.extend(['E_en_bias', 'F_en_bias', 'unbiased_energy', 'unbiased_forces'])

    def calculate(self, atoms, properties, system_changes=all_changes):
        """Run the MLMD ensemble calculation.

        Args:
            atoms (ase.Atoms): Atoms object representing the system.
            properties (list): List of results of the calculation to be store.
            system_changes: List of what changed since last calculation, by default we assume everything changed.

        Returns:
            (None)

        """
        Calculator.calculate(self, atoms, properties, system_changes)
        # ASE now caches the new atoms. A rejected structure must not inherit the previous results.
        self.results = {}
        add_properties = properties.copy()

        if 'energy_stdev' in add_properties:
            add_properties.append("energy")

        need_force_spreads = any(name in properties for name in _FORCE_SPREADS)
        if need_force_spreads:
            add_properties.append("forces")

        if self.udd_bias_weight is not None:
            add_properties.extend(["energy", "forces"])

        run_properties = list(set.intersection(set(self.calculator_properties), set(add_properties)))
        self.results = self.mixer.get_properties(run_properties, atoms)

        # Match packed dynamics and acquisition. A float32 mean can create apparent disagreement
        # even for identical members, or distort a small spread on top of a large total energy.
        if 'energy_stdev' in properties or self.udd_bias_weight is not None:
            energies = np.asarray(self.results['energy_contributions'][:self.N_models], dtype=float)
            self.results['energy_stdev'] = np.std(energies)

        if need_force_spreads or self.udd_bias_weight is not None:
            forces = np.asarray(self.results['forces_contributions'][:self.N_models], dtype=float)
        if need_force_spreads:
            force_stdev = np.std(forces, axis=0)
            self.results.update(zip(_FORCE_SPREADS, force_spreads(force_stdev), strict=True))

        # Uncertainty the members report of their own (see ensemble_inference.member_uncertainty).
        member_results = [getattr(model, 'results', {}) for model in self.models[:self.N_models]]
        own = member_uncertainty(member_results)
        if own:
            self.results['alf_uncertainty'] = own
        atomic = member_atomic_uncertainty(member_results, len(atoms))
        if atomic:
            self.results['alf_atomic_uncertainty'] = atomic

        if self.udd_bias_weight is not None:
            self._apply_udd_bias(energies, forces)

    def _apply_udd_bias(self, energy_contributions, force_contributions):
        unbiased_energy = self.results['energy']
        unbiased_forces = self.results['forces'].copy()

        coefficients, energy_bias = udd_coefficients(energy_contributions, self.udd_bias_weight, self.udd_bias_eps)
        force_bias = np.sum(coefficients[:, np.newaxis, np.newaxis]
                            * (force_contributions - np.mean(force_contributions, axis=0)), axis=0)
        self.results['unbiased_energy'] = unbiased_energy
        self.results['unbiased_forces'] = unbiased_forces
        self.results['E_en_bias'] = energy_bias
        self.results['F_en_bias'] = force_bias
        self.results['energy'] = unbiased_energy + energy_bias
        self.results['forces'] = unbiased_forces + force_bias
        
