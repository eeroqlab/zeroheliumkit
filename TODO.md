# ZeroHeliumKit TODO

Deferred work. Each entry: what, why it was deferred, where to start.

## Mesh

- [ ] **Electrode / polygon selection by name instead of index.**
  `PECSettings(geometry, indices=[0])`, `SurfaceSettings`, `PMCSettings` pick polygons by their
  index in the layer. The order follows the geometry operations, so indices silently point at a
  different polygon after a design change. Option: name electrodes in the design (one layer per
  electrode, or anchors/labels on polygons) and select by name.
  Start: `mesh/builder.py` (`create_PhysicalSurfaces`), `design/core.py` (Layer).

- [ ] **GMSHmaker does all its work in `__init__`.**
  Construction builds the geometry, meshes and writes files. Kept because every notebook relies
  on it; `build_mesh(...)` wraps it for the step API. Option: `GMSHmaker(...).build()` with
  `__init__` only storing settings, old behaviour behind a flag for one release.

- [ ] **AutomaticMeshSizeField rework on a gmsh without p4est** (deferred 2026-12-11).
  With the source-built gmsh 5.0.0 (MPI + p4est), p4est calls MPI_Finalize after the first use,
  so a second meshing in the same process aborts. Don't work around it (no subprocess meshing,
  no gmsh patching). When reworking `setup_mesh_fields` in `mesh/builder.py`: remove the
  hard-coded hmin/hmax/hbulk and the "here0..3" debug prints, make the field optional (now added
  whenever `mesh=` is given), and extend the repeated-build test in `tests/test_gmsh_session.py`
  to `mesh=...` (geometry-only now).
  Also: the field writes debug files into the **current working directory** (`DFG 3D.p4est`,
  `DFG 3D.data`, `keptEdges.pos`, `medialAxis_toDraw.pos`, `norme.pos`, `nonNorme.pos`,
  `nodalCurvature.txt`), found 2026-12-12. That breaks R1 (nothing outside workdir) and R8 (two
  parallel meshings in one cwd write the same files). Never `os.chdir` to fix it; check whether
  the newer gmsh still writes them or has an option to turn them off. Until then
  `tests/test_mesh_step.py` runs its meshing subprocess with a scratch cwd.

- [ ] **GMSHmaker2D writes no gmsh log** (GMSHmaker writes `logs/gmsh_<name>.log`).
  Its build is spread over `__init__`, `create_mesh()` and `finalize()`, so the logger needs a
  start/stop around those. The notebook's "Boolean fragments skipped" warning comes from here.

- [ ] **Mesh `.msh` format / gmsh options** — no change planned; revisit with the gmsh upgrade.

## Solvers

- [ ] **Palace runner rewrite** — after brief step 5, before step 6 (`zeroheliumkit.sim`).
  Today: opens a Terminal window via osascript, no log, no exit-code check, builds
  `exec_path -np N` itself, paths relative to cwd. Needs: blocking subprocess with log and
  FreeFemError-like exception (R6), launcher `mpirun`/`srun`/none + np (R5), config as a dict that
  mirrors Palace's JSON with ZHK filling only `Model.Mesh` and `Problem.Output` (R5), workdir and
  relative paths (R1, R3). Write the shared subprocess wrapper together with it (FreeFEM's
  `run_edp` is the model). Needs a Palace install/container/cluster to test end to end.

- [ ] **MPI FreeFEM (`ff-mpirun`) launcher** — maybe in a distant future, for large meshes.
  ZHK runs one serial FreeFem++ per electrode now, so no launcher option exists.

## simflow integration

- [ ] **Check where simflow puts its temporary `out` folders** before writing the adapters.
  Run folders reference the mesh folder relatively (`../mesh/...`); that survives the rename only
  if the temporary folder has the same depth as the final one. Otherwise copy the mesh into the
  solve folder. Also note `freefem_relpath` resolves symlinks.
