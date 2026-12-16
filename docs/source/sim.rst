Pipeline stages (simflow)
=========================

``zeroheliumkit.sim`` has stage functions for pipeline tools such as simflow, each with the
signature ``stage(cfg, inputs, out) -> dict``: the stage's config section, the output folders of
the upstream stages, its own (empty) output folder, and scalar results. They are plain Python
(ZHK does not import simflow), so they can also be called directly.

A typical pipeline::

    design -> gmsh_mesh -> freefem_solve   (or palace_solve)

The design stage builds a design from a function in your project, named by module
(``{builder: "mypackage.devices:make_trap", params: {gate_length: 2.5}}``) or by file
(``{builder: "designs/CQ-D007/design.py:build"}``), or takes an exported design
(``{pickle: devices/dev3.pickle}``). It writes ``design.pickle`` for the mesh stage, a
byte-identical ``design.gds`` and a record, ``design.yaml``. Choose electrodes in the mesh config by an anchor
inside them (``pecs: {gate: {layer: top, at: gate, volume: metal}}``), so a parameter sweep that
reorders a layer's polygons still meshes the right electrodes; two electrodes that end up in one
polygon (touching after a design change) are an error.

The same names work in notebooks: ``ExtrudeSettings("wafer", -5, 5, "DIELECTRIC")`` and
``PECSettings("top", at="gate", z=0)``, with the design given to ``GMSHmaker(..., design=d)``.
Geometry objects still work where a shape is not a layer of the design.

Keys starting with ``_`` in a stage's config are execution details (simflow keeps them out of its
hashes): ``_root``, ``_np``, ``_nt``, ``_launcher``, ``_launcher_args``, ``_executable``,
``_timeout``, ``_retry``, ``_quiet``.

**The project root.** Pipeline tools keep paths relative to a project root and don't change the
current directory, so the design stage takes the root as ``_root``: relative builder files and
``pickle`` paths are relative to it, it is on ``sys.path`` while the builder loads (added only if
missing, removed afterwards only if added), and ``design.yaml`` records the source paths relative
to it, with the absolute paths under ``_execution``. A project copied elsewhere gives the same
fingerprint, ``design.gds`` and ``design.yaml`` (apart from ``_execution``).

**The fingerprint.** ``design_fingerprint(cfg)`` is the design stage's cache key beyond its
config: SHA-256 over the builder's folder (or module file), every project file the builder
imports, directly or through other project files (read with ``ast``; nothing is imported or
built), a pickle, and ``fingerprint_files`` (data files: relative to the builder's folder, or
``root:<path>`` relative to the project root; glob patterns such as
``root:components/data/**/*.csv`` are expanded, and an entry matching no file is an error). The
standard library, installed packages and ZHK itself are left out; imports with computed names and
data files read by project code are not seen, so list those in ``fingerprint_files``.

**Output.** The stages print nothing when stdout is not a terminal: gmsh's progress bar shows
only on an interactive terminal (never with ``_quiet: true``), status messages go to the
``zeroheliumkit`` logger, and warnings stay warnings. The mesh config's ``gmsh`` section takes
``size_factor`` (scales every element size), ``size_min`` and ``size_max``.

**Versions.** ``tool_versions()`` gives Python, ZHK (and the git commit of an editable install,
read from its ``.git`` files), gdstk, shapely, GEOS, numpy, gmsh, FreeFem++ and Palace;
``tool_versions(git_status=True)`` adds ``-dirty`` for uncommitted changes.

.. currentmodule:: zeroheliumkit.sim

.. autosummary::
   :toctree: reference/

   design
   gmsh_mesh
   freefem_solve
   freefem_results
   palace_solve
   palace_results
   design_fingerprint
   tool_versions

The steps they call:

.. currentmodule:: zeroheliumkit

.. autosummary::
   :toctree: reference/

   design.step.build_design
   mesh.step.build_mesh
   mesh.step.settings_from_config
   freefem.step.solve_freefem
   palace.step.solve_palace

A worked example, a trap-radius sweep with these functions, is in the study notebook
(:doc:`notebooks/study`).

The layout backend
------------------

``zeroheliumkit.sim.layout_backend`` (``zeroheliumkit.layout_backend``) is what a tapeout tool
calls: build designs and frames, place them, compose dies, check them and write one GDS file per
die (see :doc:`layout`). A layout is opaque to the tool: it only passes it back to these
functions. ``versions()`` gives the library versions that decide the GDS bytes without running
any program. The tapeout notebook (:doc:`notebooks/tapeout`) is a worked example.

.. currentmodule:: zeroheliumkit.layout_backend

.. autosummary::
   :toctree: reference/

   build
   place
   compose
   anchors
   footprint
   usable_area
   check
   cell_names
   write_gds
   preview
   diff
   versions
