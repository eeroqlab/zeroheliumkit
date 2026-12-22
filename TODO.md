# ZeroHeliumKit TODO

Deferred work. Each entry: what, why it was deferred, where to start.

## Open questions (to decide)

- [ ] **E1: which capacitance method, and when.** The variational charge is tested (see Solvers).
  To decide: default `variational` with `flux` kept as an option, or `both` by default for one
  release; whether `asym_<a>_<b>` keys stay once the default is symmetric; P2 as the recommended
  order; how simflow users learn that capacitances go up ~20% (migration note, report).
- [ ] **ponytail audit (2026-12-14), not applied.** Remove dead code (`generate_random_anchors`,
  `append_geometry`, `get_platform_path`, `PolygonConverterError`, `GeometryError`, the unused
  `FreefemError` in `design/errors.py`, `custom_dict_factory`, `FixedFieldMeshSettings`); drop the
  `alive_progress` dependency (a one-item spinner around one gmsh call; would also remove the
  `progress`/`quiet` plumbing added in round 4); drop `psutil` (`os.cpu_count()` fallback in
  `_steps.available_cores`); merge the two copy-pasted tables in
  `FreeFEM.extract_and_save_convergence`. Also the round-4 review items: the `size_*` checks in
  `MeshSettings.__post_init__`, the re-raising `KeyboardInterrupt` handler in `create_mesh`, the
  unreachable "could not create extruded Polygon" branch.
- [ ] **What goes in 0.8.0.** Announced: the deprecated Palace dataclasses and `PalaceRunner`
  (`palace/palacer.py`), the pre-0.7.0 module paths (`_legacy.py`), the mesh config section
  `mesh` (now `gmsh`), the cwd fallback without `workdir`, the in-place FreeFEM mode. Every
  deprecation message says 0.8.0 (the Palace ones said 0.7 until 2026-12-16).
- [ ] **Electrodes as connected conductors?** (2026-12-16) Holes are meshed as they are now, so
  slicing a plane is no longer needed for the mesher. If designs still get sliced for another
  reason, `at` could select every polygon of the layer touching the chosen one along an edge (one
  anchor per conductor). Only if a design needs it.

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
  Not used until reworked: since 2026-12-12 `setup_mesh_fields` adds it only with
  `automatic_mesh_size_field.enabled: true` (off by default), as before commit 5806861. The
  experiment from that commit (hard-coded hmin/hmax/hbulk, two extra meshing passes, "here0..3"
  prints) was removed; see `git show 5806861` for it.
  With the source-built gmsh 5.0.0 (MPI + p4est) the field breaks when enabled: p4est calls
  MPI_Finalize after the first use (a second meshing in the same process aborts), it writes
  debug files into the **current working directory** (`DFG 3D.p4est`, `DFG 3D.data`, `*.pos`,
  `nodalCurvature.txt`), against R1 and R8, and on the palace notebook it refined to 134M
  quadrants and aborted ("p8est_save ... write quadrants"). Don't work around these (no
  subprocess meshing, no gmsh patching, never `os.chdir`); check whether the newer gmsh still
  writes the files or can turn them off.

- [ ] **GMSHmaker2D (helium surface mesh) has not had the workdir treatment** (2026-12-12):
  it writes into `<savedir>/geo` with `savedir` defaulting to the current directory, has no
  overwrite check and writes no gmsh log (GMSHmaker writes `logs/gmsh_<name>.log`). It is not a
  `zeroheliumkit.sim` stage, so simflow studies don't hit it. Its build is spread over
  `__init__`, `create_mesh()` and `finalize()`, so the logger needs a start/stop around those. The notebook's "Boolean fragments skipped" warning comes from here.

- [ ] **Mesh `.msh` format / gmsh options** — no change planned; revisit with the gmsh upgrade.
  GMSHmaker writes ASCII MSH 2.2, which Palace 0.14 reads (tested in `tests/test_palace.py`).

## Design

- [ ] **`Skeletone.add` fails on a zero-length segment** (found 2026-12-12): `append_line` takes
  `line2.boundary.geoms[0]`, which is empty for a zero-length LineString (IndexError). The Palace
  notebook (`distance_from_waveguide: 0`) now skips the segment. Option: ignore zero-length lines
  in `append_line`. Start: `design/utils.py`.

## Solvers

- [ ] **FreeFEM capacitance: flux charge is asymmetric and biased low** (found 2026-12-13, brief 4
  item E1; to be worked on separately). `script_save_cmatrix` in `freefem/edp.py` takes each
  electrode's charge as the jump of `dielectric * grad(u) . N` evaluated 1e-6 off every face of the
  electrode surface. That reads the per-element gradient at the singular plate edges, on flat
  elements; the error doesn't shrink when only a box around the trap is refined, so C_ab != C_ba
  by 6-11% and the charges of one solve don't cancel (columns summing to zero is only u_gnd =
  1 - u_trap, not charge conservation).
  Tested fix (scratch scripts, not in the code): the variational charge
  `Q_a(b) = int3d(dielectric * Grad(u_b)' * Grad(phi_a))`, with `phi_a[] = varf(on(a, w=1))(0, Vh,
  tgv=1)` (1 on electrode a's nodes, 0 elsewhere). Symmetric for any number of electrodes,
  rows sum to zero with insulating outer boundaries, diagonal = 2W (energy), converges from above.
  On the brief's trap design it is ~20% above the flux values (P2: 149.8 -> 148.3 from 31k to
  343k elements, flux 128-135); a 3-electrode cube test gave the same picture.
  To decide: make it the default (`capacitance_method: variational | flux | both`, `Cflux_*`
  keys), `asym_<a>_<b>` keys, migration note (values go up), a FreeFEM symmetry test, and P2 as
  the recommended order. Start: `freefem/edp.py` `script_save_cmatrix`, `freefem/results.py`,
  `freefem/step.py` `capacitance_keys`.
  The E1 table in `dev/zhk-integration-report-round4.md` comes from scratch scripts; redo it
  with the implemented method when this lands.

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

- [ ] **Remove the deprecated Palace dataclasses and `PalaceRunner`** in 0.8.0 (see Open
  questions).

- [ ] **MPI FreeFEM (`ff-mpirun`) launcher** — maybe in a distant future, for large meshes.
  ZHK runs one serial FreeFem++ per electrode now, so no launcher option exists.

## simflow integration

- [x] **simflow's temporary `out` folders** (checked 2026-12-12): `<run>/.<stage>.tmp`, renamed to
  `<run>/<stage>`, the same depth, so the `../mesh/...` paths in run folders hold; cached stages
  are symlinks, which ZHK's relative paths do not resolve. Recheck when simflow changes.
  Also note `freefem_relpath` resolves symlinks.

- [x] **simflow cache keys don't see code or file changes** (2026-12-12; done in round 3): ZHK's
  `design_fingerprint` (builder folder, followed imports, pickle, `fingerprint_files` with
  `root:` and globs since round 4) goes into simflow's stage key (`stage_key(..., fingerprint)`).

## Docs

- [ ] **Update the Sphinx docs** (to discuss, 2026-12-12; partly done). Done: `sim.rst` (steps,
  `_root`, fingerprint, output, the layout backend), `layout.rst`, `palace.rst`; the old
  `zeroheliumkit.fem` stubs are gone; the docs build without new warnings. Still open:
  `user_manual.rst` is 3 lines while `docs/docs.md` holds the guide (include it with
  `myst-parser`, or split it into pages), and whether the notebooks stay
  `nbsphinx_execute = 'never'`.

## Done recently (for reference)

- 2026-12-16: the mesher meshes polygons with holes as they are (one counter-clockwise loop per
  ring); physical groups follow gmsh's fragment map (split planes, empty VACUUM); an electrode
  with `volume:` uses that volume whatever its physical name, and one with no surfaces raises.
- 2026-12-13 (round 4): quiet steps (progress bar only on a TTY, `zeroheliumkit` logger);
  `gmsh.size_factor` / `size_min` / `size_max`; `root:` and glob entries in `fingerprint_files`.
- Round 3 (0.7.0): project root `_root`, the fingerprint follows imports, GDS cell-name policy,
  `versions()` without running git.
