import re

import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

with open("alframework/__init__.py") as fh:
    version = re.search(r'^__version__ = "([^"]+)"$', fh.read(), re.MULTILINE).group(1)

# Required Dependencies
install_requirements=[
    "parsl",
    "ase",
    "matplotlib",
    "h5py",
    "pandas",
    "numpy",
]

# Documentation Dependencies
doc_requirements = [
    "sphinx",
    "sphinx_rtd_theme",
    "sphinx_autodoc_typehints",
]

# Extra dependencies
full_requirements = [
    "pyscf",
    "hippynn",
]

test_requirements = [
    "pytest",
]

setuptools.setup(
    name="alf",
    version=version,
    author="",
    author_email="",
    python_requires=">3.9",
    install_requires=install_requirements,
    extras_require={"docs": doc_requirements, "full": full_requirements, "tests": test_requirements},
    license="BSD 3-Clause License",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Chemistry",
    ],
    description="Active Learning Framework",
    long_description=long_description,
    packages=setuptools.find_packages(),
)
