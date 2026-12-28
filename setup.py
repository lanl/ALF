import re

import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

# Read without importing alframework, which sets up the GPU environment when imported.
with open("alframework/__init__.py") as fh:
    version = re.search(r'^__version__ = "([^"]+)"$', fh.read(), re.MULTILINE).group(1)

# Required Dependencies
install_requirements=[
    "parsl",
    # ASE 3.30.0 fails on VASP labels with a charge or a multiplicity, and starts ispin 2 without moments nonmagnetic.
    # test_ase_writes_and_reads_vasp_files_for_each_electronic_state checks a newer release.
    "ase<3.30",
    "matplotlib",
    "h5py",
    "pandas",
    "numpy",
    "scipy",
]

# Documentation Dependencies
doc_requirements = [
    "sphinx",
    "sphinx_rtd_theme",
    "sphinx_autodoc_typehints",
]

# PySCF 2.15.1 falls back to a source distribution missing libxcfun.patch on Apple Silicon.
pyscf_requirements = [
    "pyscf",
    "pyscf!=2.15.1; sys_platform == 'darwin' and platform_machine == 'arm64'",
]

# Extra dependencies
full_requirements = [
    *pyscf_requirements,
    "hippynn @ git+https://github.com/lanl/hippynn@cf978aacf4ff2f8e6e10b13c873d20fb7a63110b",
]

test_requirements = [
    "pytest",
]

# Batched MLMD with driver.engine "torchsim" (sampler worker environment).
# Install the CPU, CUDA, or ROCm torch build for the target hardware first.
torchsim_requirements = [
    "torch-sim-atomistic>=0.6.2",
]

# Training one ensemble member on several GPUs (gpus_per_member above 1), in the ML worker environment.
lightning_requirements = ["pytorch-lightning>=2.0"]

# Vesin's CPU neighbor search, for neighbor_backend "vesin" in the sampler worker environment.
vesin_requirements = ["vesin>=0.6"]

# Qualified separately from TorchSim.
alchemi_requirements = ["nvalchemi-toolkit==0.3.0"]

# Foundation-model teachers label through TorchSim. Install one teacher package per environment,
# since mace-torch and fairchem-core have needed different e3nn versions.
mace_teacher_requirements = ["torch-sim-atomistic>=0.6.2", "mace-torch"]
# Install teacher-uma without full. fairchem-core 2.27 and HIPPYNN require different Torch versions.
# fairchem-core 2.27 reads one row of periodic flags per system, which TorchSim keeps from 0.7 on;
# 2.26 and earlier read TorchSim 0.6's single row.
uma_teacher_requirements = ["torch-sim-atomistic>=0.7", "fairchem-core>=2.27"]

# DFT labels with pyscf_task on the CPU, and the GPU stack for backend "gpu" and gpu4pyscf_excited_state_task.
# The GPU builds are for CUDA 12; install the gpu4pyscf and cupy builds matching the QM workers' CUDA if it differs.
gpu4pyscf_requirements = ["pyscf", "gpu4pyscf-cuda12x", "cupy-cuda12x"]

setuptools.setup(
    name="alf",
    version=version,
    author="",
    author_email="",
    python_requires=">=3.14",
    install_requires=install_requirements,
    extras_require={"docs": doc_requirements, "full": full_requirements, "tests": test_requirements,
                    "torchsim": torchsim_requirements, "vesin": vesin_requirements, "alchemi": alchemi_requirements, "lightning": lightning_requirements, "topology": ["rdkit"],
                    # A separate interpreter can supply the entire stack when xTB needs an older Python.
                    "architector": ["architector>=0.0.10", "numba"],
                    "teacher-mace": mace_teacher_requirements, "teacher-uma": uma_teacher_requirements,
                    "pyscf": pyscf_requirements, "gpu4pyscf": gpu4pyscf_requirements,
                    "ams": ["plams>=2025.101"]},
    license="BSD 3-Clause License",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.14",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Chemistry",
    ],
    description="Active Learning Framework",
    long_description=long_description,
    packages=setuptools.find_packages(exclude=['tests', 'tests.*']),
)
