FreeFem++
===========

The ``zeroheliumkit.freefem`` package generates FreeFEM++ scripts from a gmsh mesh, runs them and
gathers the results. Install it with ``pip install "zeroheliumkit[freefem]"``, plus FreeFEM++ itself.

Configuration
-------------

.. currentmodule:: zeroheliumkit.freefem.config

.. autosummary::
   :toctree: reference/

   ExtractConfig
   MeshAdaptationConfig
   FFconfigurator

Script generation
-----------------

.. currentmodule:: zeroheliumkit.freefem.edp

.. autosummary::
   :toctree: reference/

   EDPpreparer

Running
-------

.. currentmodule:: zeroheliumkit.freefem.runner

.. autosummary::
   :toctree: reference/

   FreeFEM
   FreeFEMrunner
   FreeFemError

Results
-------

.. currentmodule:: zeroheliumkit.freefem.results

.. autosummary::
   :toctree: reference/

   ResultGatherer
   FreeFemResultParser

Helium surface displacement
---------------------------

Helium surface displacement field, solved on a mesh made by
:class:`~zeroheliumkit.mesh.surface2d.GMSHmaker2D`.

.. currentmodule:: zeroheliumkit.freefem.heliumsurface

.. autosummary::
   :toctree: reference/

   HeliumSurfaceFreeFEM
