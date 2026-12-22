AWS Palace
===========

The ``zeroheliumkit.palace`` package runs `AWS Palace <https://awslabs.github.io/palace/>`_ on a
mesh made by ``GMSHmaker`` / ``build_mesh``. Install it with ``pip install "zeroheliumkit[palace]"``,
plus Palace itself (e.g. with Spack).

A Palace config is a plain dict or YAML file laid out exactly like Palace's
`JSON config file <https://awslabs.github.io/palace/stable/config/config/>`_. In ``Attributes``
the mesh's physical groups can be given by name (``palace_groups`` lists them): volumes under
``Domains``, surfaces under ``Boundaries``. ``solve_palace`` checks the config against the mesh
and the JSON Schema of the installed Palace, fills in ``Model.Mesh`` and ``Problem.Output``, runs
Palace in a run folder and returns its scalar results. See the Palace example notebook.

Steps
-----

.. currentmodule:: zeroheliumkit.palace

.. autosummary::
   :toctree: reference/

   solve_palace
   read_palace
   load_table

Configs
-------

.. autosummary::
   :toctree: reference/

   palace_groups
   palace_template
   check_palace
   write_palace_schema
   PalaceConfigError

Running
-------

.. autosummary::
   :toctree: reference/

   run_palace
   detect_palace
   default_np
   PalaceError

Deprecated config classes
-------------------------

Deprecated in 0.7.0 and removed in 0.8.0: they cover only part of Palace's config. Write the config
as a dict or YAML file instead.

.. currentmodule:: zeroheliumkit.palace.palacer

.. autosummary::
   :toctree: reference/

   PalaceRunner
   PalaceConfig
   SolverConfig
   EigenConfig
   DrivenConfig
   BoundaryConfig
   SurfaceCurrentConfig
   SurfaceCurrentElementConfig
   AbsorbingConfig
   ImpedanceConfig
   LumpedPortConfig
   ElementConfig
   DomainConfig
   PostProProbeConfig
   PostProProbeConfigurator
   PostProEnergyConfig
   MaterialsConfig
   ModelConfig
   ProblemConfig
