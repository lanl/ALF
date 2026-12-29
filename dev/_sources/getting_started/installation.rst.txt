Installation
============

ALF is installed as a Python package, but a complete production workflow also
depends on the external QM, ML, scheduler, MPI, and GPU software required.

Prerequisites
-------------

Use Python 3.14 or newer for the coordinator and all workers. ALF's automated tests
run on Python 3.14. Start with a fresh virtual or conda environment. Use the same
Python minor version and Parsl version across environments in a run.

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
output. For quick checks while editing, exclude slow tests, coordinator and
Parsl integration tests, real QM calculations and neural network models.

.. code-block:: bash

   python -m pytest -m "not slow and not integration and not real_qm and not real_model"

To include coordinator and integration checks with stand-ins, use
``python -m pytest -m "not real_qm and not real_model"``. Tests can still
import an installed backend to check its configuration. Use
``python -m pytest -m "real_qm or real_model"`` for the complementary
selection, including calculations with small randomly initialized models.

``python -m pytest -m science`` runs the tests that check numerical and physical properties, such as unit
conversions, finite differences and periodic invariance, against independent values.

If you use HIPPYNN with Numba, concurrent CPU predictions need a
`thread-safe Numba threading layer <https://numba.readthedocs.io/en/stable/user/threading-layer.html>`__.
On macOS, if Numba falls back to ``workqueue`` and aborts during concurrent predictions,
you can use the OpenMP library bundled with the PyTorch wheel when it includes
``libomp.dylib``. Run the following in the HIPPYNN environment.

.. code-block:: bash

   torch_lib=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
   DYLD_LIBRARY_PATH="$torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" NUMBA_THREADING_LAYER=omp \
       python -m pytest --durations=20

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
     - ``pyscf`` and a pinned HIPPYNN development revision
     - HIPPYNN training and sampling.
   * - ``topology``
     - ``rdkit``
     - The RDKit builders (``rdkit_condensed_phase_builder_task``,
       ``rdkit_molecule_builder_task``, ``rdkit_collection_builder_task`` and
       ``polymer_builder_task``), SMILES
       collection preparation, SMILES adsorbates in the surface and quantum dot builders,
       and the sampler's ``topology_check``.
   * - ``architector``
     - ``architector`` and ``numba``
     - Coordination complexes. Open Babel and the xTB Python bindings are separate requirements.
       See :ref:`Architector installation <architector-install>`.
   * - ``torchsim``
     - ``torch-sim-atomistic``
     - The TorchSim dynamics engine.
   * - ``vesin``
     - ``vesin``
     - Vesin's neighbor search, ``neighbor_backend: "vesin"``, for the pair list of batched HIPPYNN
       sampling; see :doc:`../user_guide/ml_interfaces`.
   * - ``alchemi``
     - ``nvalchemi-toolkit``
     - The ALCHEMI dynamics engine.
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
   * - ``ams``
     - ``plams>=2025.101``
     - AMS input preparation and ASE labeling. The QM workers also need a licensed AMS installation.
       See :ref:`qm-ams`.
   * - ``teacher-mace``, ``teacher-uma``
     - ``torch-sim-atomistic`` with ``mace-torch`` or ``fairchem-core``
     - Foundation-model teachers and fine-tuning. Install each in its own environment.
       See :doc:`../user_guide/teacher_student`.

.. _architector-install:

**Architector.** The metal complex builder starts a separate Python process for each
structure. This isolates Architector's working directory and lets its xTB and Open Babel
bindings use their own Python version. Create the environment and locate its interpreter.

.. code-block:: bash

   conda create -n alf-architector -c conda-forge python=3.13 architector=0.0.10 "ase<3.30"
   conda run -n alf-architector python -c "import sys, architector; print(sys.executable)"

Set ``architector_python`` in the builder configuration to the printed executable on the
worker. ALF itself still requires Python 3.14 or newer. If the worker's Python already
has compatible Open Babel and xTB Python bindings, install ``.[architector]`` there
and omit ``architector_python``. See :ref:`builders-metal-complex`.

.. _model-environments:

**HIPPYNN.** The ``full`` extra fetches a specific commit of
`HIPPYNN development <https://github.com/lanl/hippynn/tree/development>`__ with Git.
It requires PyTorch 2.15 or newer. ALF supports this development code as the runtime.
ALF can read older HIPPYNN 0.1.3 checkpoints, including electrostatic models.
Only load trusted checkpoints, since PyTorch can execute code stored in them.
To include TorchSim for sampling, run the following from the ALF checkout.

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"

**UMA.** Create a separate environment for the workers running UMA. The
``teacher-uma`` extra pairs ``fairchem-core`` 2.27 or later with ``torch-sim-atomistic``
0.7 or later so they agree on how to store periodic flags. Fairchem 2.27 requires
PyTorch 2.13, which conflicts with HIPPYNN's requirement. Leave ``full`` out of
this environment. Build ``lmdb`` from source to include the compiled extension
missing from the Python 3.14 wheel pinned by fairchem.

.. code-block:: bash

   python3.14 -m venv /path/to/uma
   /path/to/uma/bin/python -m pip install -e ".[teacher-uma]" --no-binary lmdb

Use the UMA interpreter for the QM workers when UMA labels structures, or for the ML
and sampler workers when fine-tuning UMA. The :doc:`../examples/polymer_clusters` example
runs a UMA teacher and a HIPPYNN student on one machine.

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

For MACE, install PyTorch below 2.16 (``"torch<2.16"`` in place of ``torch`` above).
The ``e3nn`` 0.4.4 dependency of ``mace-torch`` calls ``torch.jit.script`` at import,
and PyTorch 2.16 doesn't provide it.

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
