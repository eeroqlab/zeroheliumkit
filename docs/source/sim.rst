Pipeline stages (simflow)
=========================

``zeroheliumkit.sim`` has stage functions for pipeline tools such as simflow, each with the
signature ``stage(cfg, inputs, out) -> dict``: the stage's config section, the output folders of
the upstream stages, its own (empty) output folder, and scalar results. They are plain Python
(ZHK does not import simflow), so they can also be called directly.

A typical pipeline::

    design -> gmsh_mesh -> freefem_solve   (or palace_solve)

The design stage builds a design from a function in your project
(``{builder: "mypackage.devices:make_trap", params: {gate_length: 2.5}}``) or takes an exported
design (``{pickle: devices/dev3.pickle}``). Choose electrodes in the mesh config by an anchor
inside them (``pecs: {gate: {layer: top, at: gate, volume: metal}}``), so a parameter sweep that
reorders a layer's polygons still meshes the right electrodes; two electrodes that end up in one
polygon (touching after a design change) are an error.

The same names work in notebooks: ``ExtrudeSettings("wafer", -5, 5, "DIELECTRIC")`` and
``PECSettings("top", at="gate", z=0)``, with the design given to ``GMSHmaker(..., design=d)``.
Geometry objects still work where a shape is not a layer of the design.

Keys starting with ``_`` in a stage's config are execution details (simflow keeps them out of its
hashes): ``_np``, ``_nt``, ``_launcher``, ``_launcher_args``, ``_executable``, ``_timeout``,
``_retry``, ``_quiet``.

.. currentmodule:: zeroheliumkit.sim

.. autosummary::
   :toctree: reference/

   design
   gmsh_mesh
   freefem_solve
   freefem_results
   palace_solve
   palace_results

The steps they call:

.. autosummary::
   :toctree: reference/

   zeroheliumkit.design.step.build_design
   zeroheliumkit.mesh.step.build_mesh
   zeroheliumkit.mesh.step.settings_from_config
   zeroheliumkit.freefem.step.solve_freefem
   zeroheliumkit.palace.step.solve_palace

A worked example, a trap-radius sweep with these functions, is in the study notebook
(:doc:`notebooks/study`).
