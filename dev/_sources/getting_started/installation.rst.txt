Installation
============

ALF is installed as a Python package, but a complete production workflow also
depends on the external QM, ML, scheduler, MPI, and GPU software required.

Prerequisites
-------------

Before installing ALF, use an environment with Python ``>3.9``. ALF's automated
tests run on Python 3.12 and 3.14, and some optional dynamics engines need a recent
Python (see `Optional Scientific Backends`_). A fresh virtual environment or
conda environment is recommended so ALF's Python dependencies do not conflict
with other scientific software stacks.

The Python install includes ALF's core Python dependencies, including Parsl and
ASE. It does not install external executables or site-specific software such as
ORCA, VASP, Q-Chem, scheduler modules, MPI launchers, CUDA/ROCm drivers, or
cluster resource configuration.

Basic Install
-------------

Clone the development branch and install ALF in editable mode:

.. code-block:: bash

   git clone --branch development https://github.com/lanl/ALF.git
   cd ALF
   python -m pip install -e .

For a quick import check:

.. code-block:: bash

   python -c "import alframework; print('ALF import OK')"

Testing Install
---------------

Install the lightweight unit-test dependencies with the ``tests`` extra:

.. code-block:: bash

   python -m pip install -e ".[tests]"
   python -m pytest

These tests run without external QM executables, pre-trained ML models, GPUs, or
a cluster. Tests that exercise the ALF coordinator run real Parsl tasks on local
threads. Tests that need an optional package, such as HIPPYNN or RDKit, are
skipped when it is missing, and pytest prints the reason at the end of its
output. Tests that train models, start processes or take more than about half a second are marked ``slow``, and tests
that drive a real coordinator or Parsl are marked ``integration``. Leave both out for a quick run:

.. code-block:: bash

   python -m pytest -m "not slow and not integration"

``python -m pytest -m science`` runs the tests that check numerical and physical properties, such as unit
conversions, finite differences and periodic invariance, against independent values.

Documentation Install
---------------------

Install the documentation dependencies with the ``docs`` extra:

.. code-block:: bash

   python -m pip install -e ".[docs]"
   rm -f docs/source/api_documentation/alframework*.rst
   sphinx-apidoc --separate --implicit-namespaces --module-first -d 5 \
     -o docs/source/api_documentation alframework
   sphinx-build -W --keep-going -b html docs/source docs/_autobuild/html

The ``sphinx-apidoc`` step generates the API pages that the user guide links to.
It skips pages that already exist, so the ``rm`` step clears those from an earlier
build, which would otherwise miss new or moved modules. Leave out ``-f`` so it
preserves the tracked API index. The build treats warnings as errors, as CI does
for development. The generated HTML pages are written to ``docs/_autobuild/html``.

Optional Scientific Backends
----------------------------

Some workflows need additional packages or external programs. These extras
install the Python packages that ALF can pull in directly:

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - Extra
     - Installs
     - Use it for
   * - ``full``
     - ``pyscf`` and ``hippynn``
     - HIPPYNN training and sampling.
   * - ``topology``
     - ``rdkit``
     - The RDKit builders (``rdkit_condensed_phase_builder_task``,
       ``rdkit_molecule_builder_task``, ``rdkit_collection_builder_task`` and
       ``polymer_builder_task``), SMILES
       collection preparation, SMILES adsorbates in the surface and quantum dot builders,
       and the sampler's ``topology_check``.
   * - ``torchsim``
     - ``torch-sim-atomistic``
     - The TorchSim dynamics engine. Needs Python 3.12 or newer.
   * - ``vesin``
     - ``vesin``
     - Vesin's neighbor search, ``neighbor_backend: "vesin"``, for the pair list of batched HIPPYNN
       sampling; see :doc:`../user_guide/ml_interfaces`.
   * - ``alchemi``
     - ``nvalchemi-toolkit``
     - The ALCHEMI dynamics engine. Needs Python 3.11 or newer.
   * - ``lightning``
     - ``pytorch-lightning``
     - Training one HIPPYNN ensemble member on several GPUs, in the ML worker environment; see
       :ref:`ml-multigpu-members`.
   * - ``pyscf``
     - ``pyscf``
     - DFT labels on the CPU with ``pyscf_task``, for molecules and periodic cells, and coupled cluster labels
       for molecules with ``CoupledClusterCalculator``. ``full`` includes it.
   * - ``gpu4pyscf``
     - ``pyscf``, ``gpu4pyscf-cuda12x``, and ``cupy-cuda12x``
     - DFT labels on a GPU with ``pyscf_task`` and ``gpu4pyscf_excited_state_task``. These builds are for
       CUDA 12; for another CUDA version, install the matching ``gpu4pyscf`` and ``cupy`` builds instead.
       GPU4PySCF needs NVIDIA GPUs.
   * - ``teacher-mace``, ``teacher-uma``
     - ``torch-sim-atomistic`` with ``mace-torch`` or ``fairchem-core``
     - Foundation-model teachers, MACE fine-tuning, and UMA fine-tuning. Install each in its own
       environment; see :doc:`../user_guide/teacher_student`. On Python 3.14, install ``teacher-uma``
       with ``--no-binary lmdb``: ``fairchem-core`` pins an ``lmdb`` release whose only Python 3.14
       package lacks its compiled extension, and the source build includes it.
       ``teacher-uma`` needs ``fairchem-core`` 2.27 or later with ``torch-sim-atomistic`` 0.7 or later; the
       two must agree on how TorchSim stores periodic flags.

For example:

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"

.. _gpu4pyscf-cuda-libraries:

.. note::

   The ``gpu4pyscf`` extra doesn't install the CUDA libraries that GPU4PySCF loads when it is imported,
   such as cuSOLVER. Make a CUDA 12 toolkit's libraries visible to the QM workers, for example by
   loading your site's CUDA module in Parsl's ``worker_init``. CuPy's CUDA wheels
   (``cupy-cuda12x[ctk]``) aren't enough on their own: GPU4PySCF 1.9.3 looks for an unversioned
   ``libcusolver.so``, and the wheel ships only ``libcusolver.so.11``. To check an environment, run
   ``python -c "import gpu4pyscf"`` on a GPU node.

Install the PyTorch build that matches your hardware (CPU, CUDA, or ROCm) before
installing the ``torchsim`` or ``alchemi`` extras. ALCHEMI also needs
``torchvision``, which must come from the same PyTorch index as ``torch``:

.. code-block:: bash

   # CPU example. Pick the index URL for your hardware from pytorch.org.
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -e ".[alchemi]"

HIPPYNN 0.1.3, and e3nn 0.4.4, which ``mace-torch`` requires, call ``torch.jit.script`` when they are imported,
and PyTorch 2.16 doesn't provide it. With either package, install a PyTorch below 2.16 (``"torch<2.16"`` in place
of ``torch`` above) until their releases import without it.

Dynamics engines must be installed in the environment that the sampler workers
use, which :doc:`Parsl's <../user_guide/parsl>` ``worker_init`` setting controls.
That environment can differ from the one running the ALF master process.

Other backends are installed separately:

* **PySEQM:** install from `its repository <https://github.com/lanl/PYSEQM>`__.
  ALF's automated tests run against commit ``52850b4``.
* **GPU4PySCF:** needs ``gpu4pyscf``, ``pyscf``, and a CuPy build that matches the
  worker's CUDA runtime; the ``gpu4pyscf`` extra installs the CUDA 12 builds. Large molecules also need native cuTENSOR, from a wheel
  matching that runtime such as ``cutensor-cu13``, with the wheel's ``cutensor/lib``
  directory on the worker's ``LD_LIBRARY_PATH``. Without it, GPU4PySCF falls back to
  CuPy contractions, which use much more GPU memory.
* **LAMMPS:** the ``lammps`` dynamics engine needs LAMMPS's Python module, built as a shared library
  with the ``ML-IAP``, ``ML-SNAP`` and ``PYTHON`` packages and Python ML-IAP, against the Python that the
  sampler workers use, and the model package's ML-IAP interface: HIPPYNN's ``MLIAPInterface`` or MACE's
  ``LAMMPS_MLIAP_MACE``. On Linux, the conda-forge ``lammps`` package includes Python ML-IAP for the CPU.
  To build LAMMPS from source in the active environment:

  .. code-block:: bash

     python -m pip install cython numpy setuptools
     cmake -S lammps/cmake -B lammps-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
         -DBUILD_MPI=OFF -DPKG_ML-IAP=ON -DPKG_ML-SNAP=ON -DPKG_PYTHON=ON -DMLIAP_ENABLE_PYTHON=ON \
         -DPython_EXECUTABLE="$(command -v python)"
     cmake --build lammps-build --parallel
     cmake --build lammps-build --target install-python

  For the methods of :ref:`samplers-lammps`, add the packages they come from, such as
  ``-DPKG_COLVARS=ON`` for ``fix colvars`` or ``-DPKG_PLUMED=ON -DDOWNLOAD_PLUMED=ON`` for ``fix plumed``;
  conda-forge's package includes both. To run one trajectory over several MPI ranks, build with
  ``-DBUILD_MPI=ON`` and install ``mpi4py`` for the same MPI library.
  KOKKOS (``-DPKG_KOKKOS=ON``) is needed on GPUs, and on the CPU for MACE models with more than one
  interaction layer. KOKKOS's back end is chosen at build time: for the CPU, add
  ``-DPKG_KOKKOS=ON -DKokkos_ENABLE_OPENMP=ON`` (or ``-DKokkos_ENABLE_SERIAL=ON``) to a separate
  build. For NVIDIA GPUs, also install CuPy
  for your CUDA version, and add ``-DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON`` and the KOKKOS
  architecture flag of your GPU, such as ``-DKokkos_ARCH_AMPERE80=ON``. For AMD GPUs, install ROCm builds of
  PyTorch and CuPy, and add ``-DPKG_KOKKOS=ON -DKokkos_ENABLE_HIP=ON``, ``-DCMAKE_CXX_COMPILER=hipcc`` and the
  architecture flag, such as ``-DKokkos_ARCH_AMD_GFX90A=ON``; :doc:`../user_guide/samplers_lammps` lists a change
  that the ML-IAP bridge may need for HIP.
* **ORCA, VASP, and Q-Chem:** install the executables yourself. These and other
  ASE-supported QM engines can also require environment variables,
  pseudopotential paths, and license or module setup.
* **NeuroChem/ANI, MPI, and GPU toolchains:** these are workflow-specific.

See :doc:`../user_guide/ml_interfaces`, :doc:`../user_guide/qm_interfaces`,
:doc:`../user_guide/samplers`, and :doc:`../user_guide/builders` for
backend-specific configuration patterns.

HPC And Parsl Setup
-------------------

ALF installs Parsl as a Python dependency. On a cluster, install ALF in an
environment the compute nodes can see, and describe the machine in the
example's ``parsl_configs.py``. :doc:`first_cluster_run` walks through a first
run step by step.

Next Steps
----------

* :doc:`quickstart` for the recommended first run.
* :doc:`first_cluster_run` for running on a Slurm cluster.
* :doc:`../examples/simple_water` for the full simple-water walkthrough.
* :doc:`../user_guide/parsl` for cluster and executor setup.
* :doc:`../user_guide/ml_interfaces` for HIPPYNN and ML backend setup.
* :doc:`../user_guide/qm_interfaces` for ORCA, VASP, Q-Chem, PySEQM, GPU4PySCF,
  and ASE-backed QM setup.
