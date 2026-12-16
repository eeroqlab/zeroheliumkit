Mesh (gmsh)
===========

The ``zeroheliumkit.mesh`` package builds 3D geometry and meshes with gmsh.
Install it with ``pip install "zeroheliumkit[mesh]"``.

.. currentmodule:: zeroheliumkit.mesh.builder


.. autosummary::
   :toctree: reference/

   GMSHmaker
   ExtrudeSettings
   SurfaceSettings
   PECSettings
   PMCSettings
   MeshSettings
   BoxFieldMeshSettings
   DistanceFieldMeshSettings


2D mesh of the helium surface, used by :class:`~zeroheliumkit.freefem.heliumsurface.HeliumSurfaceFreeFEM`:

.. currentmodule:: zeroheliumkit.mesh.surface2d

.. autosummary::
   :toctree: reference/

   GMSHmaker2D
