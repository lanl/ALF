"""The reactive sampler, for reaction pathways.

:func:`reactive_sampling` takes a structure from :func:`alframework.builders.reactive_builder.load_reactive_task`,
whose metadata holds the reaction's reactant, transition state and product. When ``reactive_sampling_method``
includes ``neb``, it runs a nudged elastic band from reactant to product with the ensemble (:func:`neb_sampler`:
``N_neb`` images, ``neb_steps`` optimizer steps), for up to ``max_iter`` rounds, and returns the first image, from
the reactant to the product, whose ensemble spread exceeds ``Escut``, ``Fscut`` or ``Fmmult`` times ``Fscut``. When it includes ``dimer``, and NEB found
no such image, it searches from the transition state with the dimer method (:func:`dimer_sampler`). The task's name
predates the ``_task`` convention and is kept so that configurations naming it keep working.
"""

from copy import deepcopy

from ase import Atoms

from alframework.tools.config import load_module_from_config
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.tasks import alf_task
from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate


from ase.mep import NEB
from ase.optimize import BFGS

# Henkelman and Jonsson's improved tangent, J. Chem. Phys. 113, 9978 (2000). ASE uses it by default from 3.27.1, and
# earlier versions use their own 'aseneb'; naming it builds the same band with every ASE version.
NEB_METHOD = 'improvedtangent'

def _over_cutoff(atoms, Escut, Fscut, Fmmult):
    """Whether the ensemble's spread on ``atoms`` passes a cutoff."""
    atoms.calc.calculate(atoms, properties=['energy_stdev', 'forces_stdev_mean', 'forces_stdev_max'])
    results = atoms.calc.results
    return (results['energy_stdev'] > Escut or results['forces_stdev_mean'] > Fscut
            or results['forces_stdev_max'] > Fmmult * Fscut)


def _unlabeled_copy(atoms):
    """The structure to label, without its calculator, with the charge and multiplicity in its ``info`` and its
    initial magnetic moments."""
    magmoms = atoms.get_initial_magnetic_moments() if atoms.has('initial_magmoms') else None
    return Atoms(atoms.get_chemical_symbols(), positions=atoms.get_positions(wrap=True), cell=atoms.get_cell(),
                 pbc=atoms.get_pbc(), magmoms=magmoms, info=deepcopy(atoms.info))


@alf_task('sampler')
def reactive_sampling(molecule_object, sampler_config,model_path,current_model_id,gpus_per_node, ase_calculator, N_neb, max_iter, neb_steps, reactive_sampling_method, Escut, Fscut, Fmmult=3.0) :
    # Performs reactive sampling with NEB/dimer methods based on input based in the config file.
    # Each of up to max_iter rounds optimizes, then checks every image it gave, so no optimization goes unchecked;
    # a round continues from the previous round's band or saddle-point estimate.

    failed=False

    # NEB runs first and attempts to find structure above uncertainity
    if 'neb' in reactive_sampling_method.lower(): # NEB sampling
        neb_images = None
        for i in range(0,max_iter):
            neb_images = neb_sampler(molecule_object, sampler_config, model_path, current_model_id, N_neb, neb_steps,
                                     gpus_per_node, images=neb_images)
            for neb_im in neb_images:
                if _over_cutoff(neb_im, Escut, Fscut, Fmmult): # If above threshold then breaks loop
                    print('Above critical')
                    last_bad = _unlabeled_copy(neb_im)
                    failed = True
                    break
            if failed:
                break

    # Dimer sampling only occurs if NEB structure not identified or only dimer method passed in config file
    if failed == False and 'dimer' in reactive_sampling_method.lower():
        dimer_struct = None
        for i in range(0,max_iter):
            dimer_struct = dimer_sampler(molecule_object, sampler_config, model_path, current_model_id, N_neb,
                                         neb_steps, gpus_per_node, start=dimer_struct)
            if _over_cutoff(dimer_struct, Escut, Fscut, Fmmult):
                last_bad = _unlabeled_copy(dimer_struct)
                failed = True
                break


    if failed:
        ase_atoms = last_bad
        
        meta_dict = { "chemical_symbols" : ase_atoms.get_chemical_symbols(),
                      "positions" : ase_atoms.get_positions(wrap=True),
                      "cell" : ase_atoms.get_cell(),
                      "reactant":molecule_object.metadata['reactant'],
                      "product": molecule_object.metadata['product'],
                      "ts":molecule_object.metadata['ts']
                     }

        meta_dict.update(molecule_object.get_metadata())
    
        ase_atoms.calc = None  # replace calculator for return

        molecule_object.update_metadata(meta_dict)

        molecule_object.update_atoms(ase_atoms)
        return molecule_object
    else:
        # Else no update
        molecule_object.update_atoms(None)
        return molecule_object
    


def _reactive_device(sampler_config, gpus_per_node):
    """Pick a GPU within the worker's visibility, as simple_mlmd_sampling_task does; CPU is opt-in."""
    device = sampling_device(dict(sampler_config, device=sampler_config.get('device') or 'cuda'), gpus_per_node)
    return use_device(device)


def neb_sampler(molecule_object, sampler_config, model_path, current_model_id, N_neb, neb_steps, gpus_per_node,
                images=None):
    """Optimize a nudged elastic band for ``neb_steps`` steps with the ensemble, and return its images.

    Without ``images``, the band is a linear interpolation of ``N_neb`` images between copies of the reactant and
    product; with them, it continues from those images, which carry their calculators. In a periodic cell, each atom
    moves to the nearest image of its final position. The builder's reactant and product are never modified."""
    if images is None:
        calc_class = load_module_from_config(sampler_config, 'ase_calculator')
        calculator_list = calc_class(model_path.format(current_model_id) + '/',
                                     device=_reactive_device(sampler_config, gpus_per_node))

        # Read initial and final states:
        initial = molecule_object.metadata['reactant'].copy()
        final = molecule_object.metadata['product'].copy()

        # Make a band consisting of N_neb images:
        images = [initial]
        images += [initial.copy() for i in range(N_neb)]
        images += [final]
        neb = NEB(images, method=NEB_METHOD)

        # Interpolate linearly the potisions of the three middle images:
        neb.interpolate(mic=True)  # Without periodic boundaries, this changes nothing.

        # Set calculators:
        for image in neb.images:
            image.calc = MLMD_calculator(calculator_list)
    else:
        neb = NEB(images, method=NEB_METHOD)

    # Optimize:
    optimizer = BFGS(neb)
    optimizer.run(fmax=0.04, steps=neb_steps)

    print('Finished NEB sampler')

    return neb.images

def dimer_sampler(molecule_object, sampler_config, model_path, current_model_id, N_neb, neb_steps, gpus_per_node,
                  start=None):
    """Move toward a saddle point with the dimer method and the ensemble, and return the structure.

    Without ``start``, it begins from a copy of the builder's transition state; with it, it continues from that
    structure, which carries its calculator."""
    if start is None:
        calc_class = load_module_from_config(sampler_config, 'ase_calculator')
        calculator_list = calc_class(model_path.format(current_model_id) + '/',
                                     device=_reactive_device(sampler_config, gpus_per_node))
        ts = molecule_object.metadata['ts'].copy()
        ts.calc = MLMD_calculator(calculator_list)
    else:
        ts = start

    # Set up the dimer                                                                                                                                                                           
    with DimerControl(
        initial_eigenmode_method="gauss",
        displacement_method="vector",
        logfile=None,
    ) as d_control:
        d_atoms = MinModeAtoms(ts, d_control)

	# Converge to a saddle point                                                                                                                                             
        with MinModeTranslate(
            d_atoms, trajectory="dimer_method.traj", logfile='dimer.log'
        ) as dim_rlx:
            dim_rlx.run(fmax=0.01, steps=50)
            
    ts.get_forces()
    
    return ts
