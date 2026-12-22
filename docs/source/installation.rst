Installation
============

Installation using git
------------------------

You can clone the package from Github and install the package manually (recommended for development and latest features).

.. code-block:: bash

    git clone https://github.com/eeroqlab/zeroheliumkit.git
    cd zeroheliumkit
    pip install -e ".[all]"

The core install (``pip install -e .``) covers geometry design, plotting and GDS/DXF/SVG
import-export. Optional extras add the simulation features: ``mesh`` (gmsh meshing),
``freefem`` (FreeFEM runs and result parsing), ``notebook`` (interactive plotting),
``all`` (all of these) and ``dev`` (all + pytest).


Installation from PyPI
----------------------

You can install the latest release of ZeroHeliumKit directly from PyPI using pip:

.. code-block:: bash

    pip install zeroheliumkit          # core
    pip install "zeroheliumkit[all]"   # with all simulation features

Check back here for more installation updates.
