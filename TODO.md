# ZeroHeliumKit TODO

Deferred work. Each entry: what, why it was deferred, where to start.

## Mesh

- [ ] **Surfaces and PMCs by anchor too.** Electrodes (`PECSettings`) can be chosen with `at=`
  anchors since step 6 (2026-12-12); `SurfaceSettings` still takes whole layers and `PMCSettings`
  volumes, which is fine for now. Revisit if a sweep needs a single polygon there.
  Also consider a separate `Entity.labels` collection if electrode anchors clutter routing anchors
  (every transform method would have to handle it).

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
  The palace notebook cannot run here until then (2026-12-12): its first meshing aborts in
  p4est (`p8est_save DFG 3D.p4est`: "Abort: write quadrants" after refining to 134M quadrants)
  and kills the kernel; its mesh settings are the same as before the Palace rewrite.

- [ ] **GMSHmaker2D writes no gmsh log** (GMSHmaker writes `logs/gmsh_<name>.log`).
  Its build is spread over `__init__`, `create_mesh()` and `finalize()`, so the logger needs a
  start/stop around those. The notebook's "Boolean fragments skipped" warning comes from here.

- [ ] **Mesh `.msh` format / gmsh options** — no change planned; revisit with the gmsh upgrade.
  GMSHmaker writes ASCII MSH 2.2, which Palace 0.14 reads (tested in `tests/test_palace.py`).

## Design

- [ ] **`Skeletone.add` fails on a zero-length segment** (found 2026-12-12): `append_line` takes
  `line2.boundary.geoms[0]`, which is empty for a zero-length LineString (IndexError). The Palace
  notebook (`distance_from_waveguide: 0`) now skips the segment. Option: ignore zero-length lines
  in `append_line`. Start: `design/utils.py`.

## Solvers

- [ ] **Palace parsers for Electrostatic and Probe** (deferred 2026-12-12; FreeFEM covers both
  for now). `read_palace` gives scalars for Eigenmode and Driven only; `load_table` reads any
  table. Electrostatic: `C_<terminal>_<terminal>` from `terminal-C.csv` named by the Terminal's
  group, plus the ground row/column from row sums, same shape as `read_freefem` (then add the
  parallel-plate cross-check against FreeFEM). Probe: E-field at the electron position from
  `probe-E.csv` (with `PostProProbeConfigurator`'s grid). Also `port-EPR.csv` (not produced in the
  tests so far). Start: `palace/results.py`.

- [ ] **Driven scalars** — `read_palace` returns only `n_freq`, `f_min`, `f_max` for Driven runs;
  decide a summary (e.g. resonance frequency and depth of S21) when a study needs one.

- [ ] **Palace field plots** — slices of `postpro/paraview/*.pvd` (E-field at the helium
  surface) need pyvista; an optional extra, later.

- [ ] **Remove the deprecated Palace dataclasses and `PalaceRunner`** in 0.7.

- [ ] **MPI FreeFEM (`ff-mpirun`) launcher** — maybe in a distant future, for large meshes.
  ZHK runs one serial FreeFem++ per electrode now, so no launcher option exists.

## simflow integration

- [x] **simflow's temporary `out` folders** (checked 2026-12-12): `<run>/.<stage>.tmp`, renamed to
  `<run>/<stage>`, the same depth, so the `../mesh/...` paths in run folders hold; cached stages
  are symlinks, which ZHK's relative paths do not resolve. Recheck when simflow changes.
  Also note `freefem_relpath` resolves symlinks.

- [ ] **simflow cache keys don't see code or file changes** (2026-12-12): a stage key is its name,
  `version`, hashed config and upstream keys. A changed design builder or a rewritten pickle keeps
  the old results unless `version` is bumped. ZHK records `builder_sha256` / `pickle_sha256` in
  `design.yaml` so stale results can be found. Fix belongs in simflow: hash the builder's module
  (or declared code files) and input files into the key.

- [ ] **Better error for a missing dielectric constant in FreeFEM** — `dielectric_constants` without
  an entry for a volume (e.g. METAL) fails with a bare `KeyError: 'METAL'` deep in `edp.py`.
