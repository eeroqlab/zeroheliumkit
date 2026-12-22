# ZeroHeliumKit documentation

ZeroHeliumKit (ZHK) designs planar microfabricated chips in Python and computes their fields:

    design (shapely, Lego-style)  ->  3D geometry and mesh (gmsh)  ->  solve (FreeFem++ or Palace)  ->  results

- **Design:** build layouts from simple shapes and assemble them with anchors and routes; export
  to GDS, DXF and pickle.
- **Mesh:** extrude layers into 3D volumes, mark electrodes and boundaries, refine the mesh
  locally.
- **Solve:** electrostatics with FreeFem++ (capacitance matrix, potentials and fields on planes,
  helium surface curvature) and RF with Palace (eigenmodes, driven S-parameters).
- **Studies:** every step writes into its own folder with a record of how it was made, so
  parameter sweeps, reruns and pipeline tools (such as simflow) work on plain folders.

This document is the hand-written guide: install, quick start, tutorial, concepts, cookbook and a
map of the API. The docstrings are the full reference (`help(name)` or the Sphinx pages). The
example notebooks are in [docs/source/notebooks](source/notebooks/).

Contents

1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [Tutorial](#3-tutorial)
4. [Concepts](#4-concepts)
5. [Cookbook](#5-cookbook)
6. [API map](#6-api-map)
7. [Migrating from 0.6.1](#7-migrating-from-061)
8. [Troubleshooting](#8-troubleshooting)

Code blocks in this document are run by `tests/test_docs.py`, so they stay in step with the code.
Blocks marked `freefem` need FreeFem++; blocks shown as plain text are not run.

---

## 1. Installation

ZHK needs Python 3.11 or newer. Install it from a clone (recommended: latest features, editable):

```bash
git clone https://github.com/eeroqlab/zeroheliumkit.git
cd zeroheliumkit
pip install -e ".[all]"
```

or from PyPI: `pip install zeroheliumkit` (core) or `pip install "zeroheliumkit[all]"`.

### What each extra adds

| Install | Adds | Python packages |
|---|---|---|
| `pip install -e .` | design, plotting, GDS/DXF/SVG/pickle import-export, field analysis | shapely, numpy, matplotlib, scipy, gdstk, ezdxf, svgpathtools, tabulate |
| `[mesh]` | 3D geometry and meshing (`GMSHmaker`, `build_mesh`, `GMSHmaker2D`) | gmsh, alive_progress, PyYAML |
| `[freefem]` | FreeFEM scripts, runs and results (`solve_freefem`, `FreeFEM`) | polars, PyYAML, psutil, ipywidgets |
| `[palace]` | Palace configs, runs and result tables (`solve_palace`) | PyYAML, polars, jsonschema |
| `[notebook]` | interactive matplotlib in Jupyter | ipympl |
| `[all]` | all of the above | |
| `[dev]` | all + pytest, build | |

Importing a feature whose extra is missing raises an error that says which extra to install.
`import zeroheliumkit` itself only loads the design part, so it stays fast.

### External programs

The solvers are separate programs. ZHK finds them as follows, and every solver function also
takes an explicit path.

| Program | Needed for | How ZHK finds it |
|---|---|---|
| [FreeFem++](https://github.com/FreeFem/FreeFem-sources/releases) | `solve_freefem`, `FreeFEM` | `FreeFem++` on `PATH`, or `freefem_path=` (the executable or its folder) |
| [Palace](https://awslabs.github.io/palace/) | `solve_palace`, `run_palace` | `PALACE_PATH`, then `palace` on `PATH`, then Spack installs under `~/spack`; or `executable=` |
| MPI (`mpirun`) | Palace runs | the `palace` launcher script calls it; `launcher=` to use e.g. `srun` |
| gmsh | meshing | the `gmsh` Python package from `[mesh]`; a source build only for the experimental adaptive meshing ([gmsh_build.md](gmsh_build.md)) |

### Check the installation

```python
import zeroheliumkit as zhk

versions = zhk.tool_versions()   # Python, ZHK (+ git commit), gdstk, shapely, GEOS, numpy, gmsh, FreeFem++
print(versions)
```

`tool_versions("palace")` adds the Palace version. A tool that is not found shows as `None`.
`zeroheliumkit_git` is the commit of an editable install, read from its `.git` files without
running `git`; `tool_versions(git_status=True)` also runs `git status` and adds `-dirty` when the
checkout has uncommitted changes.
The same record is written into every mesh and run folder (see [4.3](#43-what-each-step-records)).

Run the test suite with `python -m pytest`. Tests that need FreeFem++ or Palace are skipped when
the program is not found.

---

## 2. Quick start

A gate electrode next to a reservoir electrode on a silicon wafer, meshed and solved for its
capacitance matrix. Lengths are in micrometres.

```python
from zeroheliumkit import Structure, Layer, Anchor, Square, Rectangle

def make_device(gate_length: float = 4.0) -> Structure:
    d = Structure()
    d.add(Layer("wafer", Square(40)))                                   # the chip
    d.add(Layer("top", Rectangle(gate_length, 6, (-gate_length / 2 - 1, 0))))   # gate
    d.top.add(Rectangle(6, 6, (4, 0)))                                  # reservoir
    d.anchors.add([Anchor((-gate_length / 2 - 1, 0), 0, "gate"), Anchor((4, 0), 0, "res")])
    return d

device = make_device()
device.quickplot()
```

The mesh is described by a plain dict that names the design's layers and anchors:

```python
from zeroheliumkit.mesh import build_mesh

MESH = {
    "extrude": {    # 2D layer -> 3D volume
        "wafer":  {"layer": "wafer", "z_base": -10, "height": 10,  "physical_name": "DIELECTRIC"},
        "metal":  {"layer": "top",   "z_base": 0,   "height": 0.2, "physical_name": "METAL"},
        "vacuum": {"layer": "wafer", "z_base": 0,   "height": 20,  "physical_name": "VACUUM",
                   "cut": ["metal"]},
    },
    "pecs": {       # electrodes: the polygon of layer 'top' that contains each anchor
        "gate": {"layer": "top", "at": "gate", "volume": "metal"},
        "res":  {"layer": "top", "at": "res",  "volume": "metal"},
    },
    "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 5, "VIn": 0.5, "VOut": 5, "box": [-10, 10, -8, 8, -3, 3]}]}},
}

summary = build_mesh(device, MESH, "quickstart/mesh")
print(summary)    # n_nodes, n_elements, min/max element size, worst quality, ...
```

Then the solver config, also a plain dict:

```python freefem
from zeroheliumkit.freefem import solve_freefem

SOLVER = {
    "dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
    "ff_polynomial": 2,
    "extract_opt": [{"name": "phi", "quantity": "phi", "plane": "xy",
                     "coordinate1": [-15, 15, 151], "coordinate2": [-10, 10, 101],
                     "coordinate3": 1.0}],
}

C = solve_freefem("quickstart/mesh", SOLVER, "quickstart/freefem")
print(C)          # {'n_electrodes': 2, 'C_gate_gate': ..., 'C_gate_res': ..., ...}
```

The result is a dict of scalars. Everything else is on disk:

    quickstart/mesh/       device.yaml, device.pickle, geo/device.msh, logs/gmsh_device.log
    quickstart/freefem/    freefem.yaml, edp/, logs/, results/phi.parquet, metadata.yaml

From here:
- change `gate_length` and run again into new folders: that is a parameter sweep
  ([5.1](#51-sweep-a-design-parameter));
- plot the potential: [3.4](#34-results-and-field-analysis);
- the same with Palace: [3.5](#35-palace-eigenmodes-and-s-parameters).

---

## 3. Tutorial

The tutorial goes through the pipeline in order: design (3.1), mesh (3.2), FreeFEM (3.3),
results (3.4), Palace (3.5) and studies (3.6). The design part needs only the core install.

### 3.1 Designing

#### 3.1.1 Layers and shapes

Geometry is [shapely](https://shapely.readthedocs.io) polygons. Shape functions return them:

```python
from zeroheliumkit import Rectangle, Square, Circle, Ring, RegularPolygon

r = Rectangle(10, 4)                                  # width, height, centred at (0, 0)
s = Square(6, location=(20, 0), direction=30)         # rotated by 30 degrees
c = Circle(3, location=(0, 15))
ring = Ring(2, 4, location=(20, 15))
hexagon = RegularPolygon(radius=3, num_edges=6, location=(40, 0))
rounded = Rectangle(10, 4, location=(40, 15), round_radius=1.5)
```

A `Layer` is a named set of polygons, merged as they are added. Its methods return the layer, so
they chain:

```python
from zeroheliumkit import Layer

metal = Layer("metal", Rectangle(20, 4))
metal.add(Square(6, (12, 0)))            # union with what is there
metal.cut(Circle(1.5, (12, 0)))          # a hole
metal.move(0, 5).rotate(15)
print(metal.polygons.geom_type, round(metal.polygons.area, 2))
```

#### 3.1.2 Structures

A `Structure` holds layers (as attributes), anchors and a skeleton. Transformations apply to all
of them and return the structure:

```python
from zeroheliumkit import Structure, Anchor

trap = Structure()
trap.add(Layer("wafer", Square(40)))
trap.add(Layer("top", Circle(3)))
trap.top.add(Rectangle(4, 14, (0, -10)))          # the lead to the trap
trap.anchors.add([Anchor((0, 0), 90, "trap"), Anchor((0, -17), -90, "pad")])

trap.move(5, 0).rotate(90, origin=(5, 0))
print(trap.layers, trap.anchors.labels)
print(trap.anchors["trap"])                       # point, direction, label
trap.quickplot(size="medium")
```

`quickplot` colours layers by the structure's colours or by `color_config`, e.g.
`{"wafer": BLUE, "top": YELLOW2, "anchors": RED}` with the colours from
`zeroheliumkit.design.settings`.

Useful operations on a structure: `cut(polygon)` and `crop(polygon)` on all layers,
`mirror("y", keep_original=True)`, `copy()`, `rename("old", "new")`, `remove("layer")`,
`snap_to(point_from, point_to)`.

`left, right = split(trap, line)` (`from zeroheliumkit import split`) cuts a structure in two
along a line: layers, skeleton and anchors. The line (a `LineString` or a list of points) may be
bent; its ends are extended to infinity, so a short line through the design is enough. `left` is
what lies to the left when walking along the line from its first point. Anchors exactly on the
line go to both halves, and the structure itself is not changed. The pieces split on their own
too, with the same rules: `layer.split(line)`, `trap.skeletone.split(line)`,
`trap.anchors.split(line)`, each returning `(left, right)` copies.

`polygon_at(trap, "bottom", "mid")` (`from zeroheliumkit import polygon_at`) returns the polygon
of layer `bottom` at a location: an anchor label (looked up in the structure's anchors), an
`Anchor`, a `Point` or `(x, y)`. It returns `None` when the location is outside every polygon, in
a hole, or exactly on an edge. With `on_edge=True` a polygon whose outline or hole rim passes
within `GRID_SIZE` of the location counts too (the nearest one if several do), but a polygon
that strictly contains it always wins. An unknown layer or label raises `ValueError`. On one
layer: `trap.bottom.polygon_at((x, y), on_edge=False)`. The mesher's `at:` uses the same lookup.

`trap.bottom.remove_at(trap.anchors["mid"], (0, 50))` removes the polygons found the same way
(in place, returns the layer). A location with no polygon raises `ValueError` and nothing is
removed; pass `ignore_missing=True` to skip such locations. `on_edge=True` works as above.
`remove(idx)` still removes by index.

#### 3.1.3 Anchors and assembling

**Anchors** are labelled points with a direction (degrees from +x). They mark where structures
connect, where routes start and end, and which polygon is which electrode when meshing. They
follow every transformation.

**Assembling:** `Structure.append(other, anchoring=("a", "b"))` moves `other` so that its anchor
`b` lands on this structure's anchor `a`; with `direction_snap=True` it is also rotated so the
directions match.

```python
from zeroheliumkit import Fillet

wire = {"metal": 3, "gap": 1}                     # {layer: width}
s1 = Fillet(anchor=(Anchor((5, 3), 0, "a1"), Anchor((40, 20), 60, "a2")), radius=15, layers=wire)
s2 = Fillet(anchor=(Anchor((5, 15), 80, "b1"), Anchor((40, 30), 0, "b2")), radius=15, layers=wire)

assembled = Structure()
assembled.append(s1).append(s2, anchoring=("a2", "b1"), direction_snap=True)
print(assembled.anchors.labels)
assembled.quickplot(size="medium")
```

`remove_anchor=True` drops the two joined anchors; `upd_alabels=[("old", "new")]` renames
anchors of the appended structure, which is needed when appending several copies (anchor labels
must be unique).

To add text before or after the labels instead of listing each one, use `relabel`:

```python
chip = Structure()
for i in range(2):
    copy = s1.copy().move(100 * i, 0)
    copy.anchors.relabel(prefix=f"q{i}_")         # a1, a2 -> q0_a1, q0_a2
    chip.append(copy)
print(chip.anchors.labels)                        # ['q0_a1', 'q0_a2', 'q1_a1', 'q1_a2']

chip.anchors.relabel(suffix="_in", labels=["q0_a1", "q1_a1"])   # only these
chip.anchors["q0_a2"].relabel(suffix="_out")                    # one anchor
```

On a structure's anchors, an unknown label, or a new label that another anchor already has, raises
`ValueError` and nothing is changed.

#### 3.1.4 Parametric structures

Ready-made structures take `layers={layer: width}` and `alabel=(start, end)` for their two
anchors:

```python
from zeroheliumkit import Taper, MicroChannels, IDC, SpiralInductor, StraightLine

taper = Taper(length=200, layers={"metal": (150, 8), "gap": (300, 16)}, alabel=("pad", "cpw"),
              extension_sizes=(300, 10))
channels = MicroChannels(length=80, spacing=20, num=9, angle=0,
                         layers={"metal": 12, "gap": 8}, alabel=("p1", "p2"))
idc = IDC(length=20, spacing=15, num=15, layers={"metal": 2, "gap": 5}, alabel=("c1", "c2"))
spiral = SpiralInductor(size=200, width=4, gap=3, num_turns=6, smallest_section_length=0.5,
                        layers={"metal": 4, "gap": 10}, alabel=("s1", "s2"))
line = StraightLine(lendir=(100, 0), layers={"metal": 4, "gap": 10}, alabel=("l1", "l2"))
print(taper.anchors.labels, idc.anchors.labels)
```

#### 3.1.5 Routing

A `SuperStructure` routes lines between anchors, with fillets of `route_config["radius"]`, and
buffers them into each layer with the given width. Widths may be constant, one per route point,
or given at distances along the route:

```python
import numpy as np
from zeroheliumkit import SuperStructure

ss = SuperStructure({"radius": 30, "num_segments": 20})
ss.anchors.add([Anchor((0, 0), 0, "a1"), Anchor((100, 0), 0, "a2"),
                Anchor((0, 20), 0, "a3"), Anchor((100, 40), 0, "a4"),
                Anchor((0, 40), 0, "a5"), Anchor((100, 80), 0, "a6")])

# constant widths
ss.route(("a5", "a6"), layers={"gnd": 5, "top": 2})
# a width per route point (71 here)
ss.route(("a3", "a4"), layers={"gnd": 7 - 2 * np.cos(18 * np.pi * np.linspace(0, 1, 71)), "top": 2})
# widths w at distances d along the route (normalized to 0..1, or absolute)
ss.route(("a1", "a2"), layers={"top": {"d": [0, 0.49, 0.51, 1], "w": [3, 3, 1, 1], "normalized": True},
                               "gnd": {"d": [0, 49, 51, 100], "w": [5, 5, 10, 10], "normalized": False}})
ss.quickplot(size="medium")
```

The route's centre line is added to `ss.skeletone`. `add_along_skeletone(bound_anchors, structure,
num=...)` places copies of a structure along it, and `route(..., airbridge=structure)` puts a
structure where routes cross.

`ContinuousLineBuilder` builds a line step by step: straight sections, turns and a final route to
an anchor, optionally with objects placed along it:

```python
from zeroheliumkit import ContinuousLineBuilder, RoutingConfig

r = Structure()
r.anchors.add([Anchor((0, 10), 30, "A1"), Anchor((500, 200), -50, "A2")])
builder = ContinuousLineBuilder(routing=RoutingConfig(radius=50, num_segments=10),
                                layers={"metal": 4, "gap": 10})
builder.start(r.anchors["A1"]).go(40, 40).go(120, -50).go(50, 40).routeto(r.anchors["A2"]).build_all()
r.append(builder.structure)
r.quickplot(size="medium")
```

#### 3.1.6 Import and export

```python
from zeroheliumkit import GeomCollection
from zeroheliumkit.design.anchors import GDSSpec, GDSRegistryBase
from zeroheliumkit.design.importing import Reader_GDS, Reader_DXF, Reader_Pickle

class ChipLayers(GDSRegistryBase):      # layer name -> GDS (layer, datatype, kind)
    metal = GDSSpec(2, 0, "metal")
    gap = GDSSpec(1, 0, "dielectric")

spiral.assign_gdsspecs(ChipLayers)
spiral.export_gds("spiral", exclude=[])                  # spiral.gds, every layer
spiral.export_dxf("spiral", ["metal", "gap"])            # spiral.dxf
spiral.export_pickle("spiral")                           # spiral.pickle: layers, anchors, skeleton

from_gds = GeomCollection(Reader_GDS("spiral.gds").extract_geometries("toplevel", ChipLayers))
from_dxf = GeomCollection(Reader_DXF("spiral.dxf").geometries)
from_pickle = Reader_Pickle("spiral.pickle").geometries   # dict: layers, "anchors", "skeletone"
print(from_gds.layers, from_dxf.layers, list(from_pickle))
```

`export_gds` writes each layer with its `gds_spec` (`Layer(..., gds_spec=GDSSpec(...))`, or set
from a registry as above). The pickle keeps anchors and the skeleton, so it is the format to pass
designs to the mesh step. `Reader_SVG(file)` turns SVG paths into polygons.

For a file that must be reproducible (a tapeout, a file under a checksum), use `write_gds`. It
takes the GDS layer numbers for this write only and never falls back to a default:

```python
from zeroheliumkit import write_gds

write_gds(spiral, "spiral_fab.gds", {"metal": (2, 0), "gap": (1, 0)}, top_cell="SPIRAL")
```

- The same design gives a byte-identical file: a fixed timestamp, layers in the design's order,
  polygons in their stored order. This holds for the same versions of ZHK, shapely/GEOS and gdstk.
- A layer with polygons that is missing from the map is a `ValueError` naming it. Extra names in
  the map are fine, so one fab layer map can serve many designs.
- The design is not changed (its `gds_spec`s are not used), and an existing file is a
  `FileExistsError` unless `overwrite=True`.

### 3.2 Meshing

The mesh step extrudes layers into volumes, glues them into one conforming geometry, names the
physical groups and meshes. There are two ways to describe it: Python settings objects (as in the
notebooks) or a plain config (as in the quick start). Both refer to layers by name.

#### 3.2.1 With GMSHmaker

```python
from zeroheliumkit.mesh import (GMSHmaker, ExtrudeSettings, PECSettings, MeshSettings,
                                BoxFieldMeshSettings)

d = Structure()
d.add(Layer("wafer", Square(40)))
d.add(Layer("top", Circle(3)))
d.top.add(Rectangle(6, 6, (10, 0)))
d.anchors.add([Anchor((0, 0), 0, "dot"), Anchor((10, 0), 0, "res")])

metal = ExtrudeSettings("top", z_base=0, height=0.2, physical_name="METAL")
volumes = {
    "wafer":  ExtrudeSettings("wafer", -10, 10, "DIELECTRIC"),
    "metal":  metal,
    "vacuum": ExtrudeSettings("wafer", 0, 20, "VACUUM", cut=("metal",)),
}
electrodes = {
    "dot": PECSettings("top", at="dot", volume=metal),
    "res": PECSettings("top", at="res", volume=metal),
}
mesh = MeshSettings(dim=3, fields={"Box": [BoxFieldMeshSettings(5, 0.5, 5, [-8, 16, -8, 8, -3, 3])]})

maker = GMSHmaker(extrude=volumes, pecs=electrodes, mesh=mesh, design=d,
                  workdir="tutorial/mesh", name="dot", overwrite=True)
print(maker.summary)
print(maker.physicalVolumes.keys(), maker.physicalSurfaces.keys())
```

What happens:
- each extrude entry becomes volumes from its layer's polygons, between `z_base` and
  `z_base + height`; `cut` removes other volumes (here the metal from the vacuum);
- the volumes are fragmented so shared faces are shared in the mesh;
- each electrode is the faces of its polygons at its height (`volume=metal`: the middle of the
  metal, which picks the metal's boundary faces);
- `mesh=None` builds the geometry only (fast; useful to check settings);
- outputs go to `tutorial/mesh/`: `dot.yaml`, `geo/dot.msh`, `geo/dot.geo_unrolled`,
  `logs/gmsh_dot.log`. `open_gmsh=True` opens the result in the gmsh GUI.

The settings objects are not changed by GMSHmaker, so the same dicts can be reused for another
design or folder.

#### 3.2.2 With a config

The same as a config, for `build_mesh` (and for YAML files and pipeline tools):

```python
from zeroheliumkit.mesh import build_mesh

DOT_MESH = {
    "extrude": {
        "wafer":  {"layer": "wafer", "z_base": -10, "height": 10,  "physical_name": "DIELECTRIC"},
        "metal":  {"layer": "top",   "z_base": 0,   "height": 0.2, "physical_name": "METAL"},
        "vacuum": {"layer": "wafer", "z_base": 0,   "height": 20,  "physical_name": "VACUUM",
                   "cut": ["metal"]},
    },
    "pecs": {
        "dot": {"layer": "top", "at": "dot", "volume": "metal"},
        "res": {"layer": "top", "at": "res", "volume": "metal"},
    },
    "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 5, "VIn": 0.5, "VOut": 5, "box": [-8, 16, -8, 8, -3, 3]}]}},
}
print(build_mesh(d, DOT_MESH, "tutorial/mesh2", name="dot"))
```

The config layout, in full:

```yaml
extrude:                       # required; name -> ExtrudeSettings fields, layer by name
  wafer:  {layer: wafer, z_base: -10, height: 10, physical_name: DIELECTRIC}
  vacuum: {layer: wafer, z_base: 0, height: 20, physical_name: VACUUM, cut: [metal]}
surfaces:                      # optional; name -> SurfaceSettings fields
  s0: {layer: gnd, z: 0}
pecs:                          # optional; electrodes
  gate: {layer: top, at: gate, volume: metal}          # anchor label(s); or
  port: {layer: ports, indices: [1], z: 0}             # polygon indices; height z or volume
  lead: {layer: top, at: lead, volume: metal, linked_to: gate}   # same group as 'gate'
pmcs:                          # optional
  p0: {volume: vacuum, magnet_axis: [0, 0, 1]}
gmsh:                          # optional; without it only the geometry is built
  dim: 3
  fields:
    Box: [{Thickness: 4, VIn: 0.8, VOut: 8, box: [-10, 10, -10, 10, -5, 5]}]
    Distance: [{lines: skeletone, base_z: 0, sampling: 100, SizeMin: 1, SizeMax: 8,
                DistMin: 1, DistMax: 3}]        # lines: skeletone, or a layer (its outlines)
  automatic_mesh_size_field: {enabled: false}  # experimental
  size_factor: 1               # optional: scales every element size (0.5: half as large)
  size_min: 0                  # optional: smallest element
  size_max: 1.0e+22            # optional: largest element (default: no limit)
_np: 4                         # keys starting with "_" are ignored
```

#### 3.2.3 Mesh size

Without fields, gmsh chooses element sizes from the geometry. Fields set them locally; with several
fields the smallest size wins:

- **Box:** `VIn` inside the box, `VOut` outside, changing over `Thickness`.
- **Distance:** `SizeMin` within `DistMin` of the lines, growing to `SizeMax` at `DistMax`;
  `sampling` points per line. `lines: skeletone` follows routed lines; a layer name follows the
  outlines of its polygons (gaps between electrodes, for example).

Three global controls act on top of the fields: `size_factor` scales every size (gmsh's
`Mesh.MeshSizeFactor`; `0.5` refines everywhere, fields included, which is the one knob a
convergence study needs), and `size_min` / `size_max` bound the element size. They are recorded
in `device.yaml` under `mesh_settings` and reset before every build.

Check the result with `maker.summary`: `min_size`/`max_size` (element edges) and `min_quality`
(1 is ideal, near 0 is a sliver; below about 0.01 the solvers may struggle).

### 3.3 Electrostatics with FreeFEM

`solve_freefem` writes a FreeFEM script per electrode (that electrode at 1 V, the others at 0 V),
runs them in parallel and collects the capacitance matrix and the requested fields:

```python freefem
from zeroheliumkit.freefem import solve_freefem

DOT_SOLVER = {
    "dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
    "ff_polynomial": 2,                         # FEM order: 1 is fast, 2 is accurate
    "extract_opt": [
        {"name": "phixy", "quantity": "phi", "plane": "xy",
         "coordinate1": [-10, 16, 131], "coordinate2": [-8, 8, 81], "coordinate3": [0.5, 1.0]},
        {"name": "Ezxz", "quantity": "Ez", "plane": "xz",
         "coordinate1": [-10, 16, 131], "coordinate2": [-2, 4, 61], "coordinate3": 0.0},
    ],
}
dot = solve_freefem("tutorial/mesh", DOT_SOLVER, "tutorial/freefem", cores=2)
print(dot)
```

- `dielectric_constants` needs every physical volume name of the mesh, metal included; a missing
  one is a `ValueError` before anything is written, and a name the mesh does not have a warning.
- `extract_opt` saves fields on regular grids. `name` becomes a FreeFEM variable and file name:
  use letters and digits only, starting with a letter, and not a name the scripts already use
  (`u`, `x`, `eps`, ...); `ExtractConfig` raises a `ValueError` otherwise, before anything runs.
  `quantity` is `phi`, `Ex`, `Ey` or `Ez`; `plane` is `xy`, `xz` or `yz`;
  `coordinate1`/`coordinate2` are `[start, stop, points]` along the plane's two axes;
  `coordinate3` is the plane position, or a list of positions.
- Optional: `msh_refinements` (refine the mesh n times with TetGen), `adaptation_config`
  (FreeFEM mesh adaptation, `MeshAdaptationConfig` fields).
- Arguments, not config: `cores` (default: available cores, at most one per electrode; follows
  `SLURM_CPUS_PER_TASK`), `freefem_path`, `timeout` (seconds per script), `retry`.

A failed script raises `FreeFemError` after all scripts finish, naming each failure's log in
`logs/` and quoting its last lines.

**The classes underneath**, for notebooks that want to see each part:

```text
from zeroheliumkit.freefem import FFconfigurator, ExtractConfig, FreeFEM

ffc = FFconfigurator(config_file="tutorial/mesh/dot.yaml",
                     dielectric_constants={"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
                     ff_polynomial=2,
                     extract_opt=[ExtractConfig("phixy", "phi", "xy", (-10, 16, 131), (-8, 8, 81), 1.0)],
                     workdir="tutorial/freefem_classes")
run = FreeFEM(ffc.output_file)
await run.run(cores=2)        # in a notebook (progress per script); run.run_sync(cores=2) elsewhere
```

**Helium surface.** For electrons on helium, `GMSHmaker2D` meshes the helium surface between
electrodes and `HeliumSurfaceFreeFEM` computes its displacement (curvature) for a bulk helium
distance; an `ExtractConfig` can then evaluate fields on that curved surface
(`coordinate3=hsfreefem.get_code_config(...)`). See the `gmshfem` notebook for the full example.

### 3.4 Results and field analysis

The scalars of a run can be read back at any time without rerunning:

```python freefem
import matplotlib.pyplot as plt
from zeroheliumkit.freefem import read_freefem, FreeFemResultParser
from zeroheliumkit.analysis import FieldAnalyzer

assert read_freefem("tutorial/freefem") == dot

parser = FreeFemResultParser("tutorial/freefem", show=False)
print(parser.get_capacitance_matrix())             # rows/columns in electrode order

parser.load_data("tutorial/freefem/results", "phixy")
coupling = parser.get_coupling_constants(slice_value=1.0)   # the z = 1.0 plane
print(coupling.x.shape, coupling.y.shape, list(coupling.data))

fa = FieldAnalyzer(coupling)
fa.set_voltages({"dot": 0.5, "res": -0.2})
fa.plot2D_data(cmap="RdYlBu")                      # potential for these voltages
d.top.plot(ax=plt.gca())                           # electrodes on top
potential = fa.get_data()                          # 2D array, same grid
```

`coupling.data[name]` is the potential on the plane with electrode `name` at 1 V and the others at
0 V. `FieldAnalyzer` sums them for any voltages and plots potentials (`plot2D_data`,
`plot1D_data(slice)`), gradients (`plot2D_gradient("x")`), field vectors (`plot2D_vectorfield`)
and the potential along a path (`plot_along_path`).

### 3.5 Palace: eigenmodes and S-parameters

Palace configs are dicts laid out like Palace's JSON config. ZHK adds three things: physical
groups by name, a check against the mesh and the installed Palace before running, and a run
folder with a record.

```python
from zeroheliumkit.palace import palace_groups, palace_template

print(palace_groups("tutorial/mesh"))      # names to use in Attributes
cfg = palace_template("eigenmode")         # a starting config with Palace's usual settings
print(list(cfg), cfg["Solver"]["Eigenmode"])
```

Edit the template to your mesh (group names, materials, ports, number of modes), then:

```text
from zeroheliumkit.palace import check_palace, solve_palace, read_palace, load_table

cfg["Domains"]["Materials"] = [{"Attributes": ["VACUUM"], "Permittivity": 1.0},
                               {"Attributes": ["DIELECTRIC"], "Permittivity": 11.45, "LossTan": 1e-6}]
cfg["Boundaries"] = {"PEC": {"Attributes": ["METAL", "dot", "res"]}}
cfg["Domains"].pop("Postprocessing")
check_palace(cfg, "tutorial/mesh")          # optional: solve_palace runs the same check first

modes = solve_palace("tutorial/mesh", cfg, "tutorial/eigen", np=8)
modes                                        # {'n_modes': 4, 'f_1': 6.41, 'Q_1': ..., ...}
read_palace("tutorial/eigen") == modes       # the same, from the folder
load_table("tutorial/eigen", "eig")          # Palace's postpro/eig.csv as a polars DataFrame
```

- **Check:** names are resolved to numbers (an unknown name lists the mesh's groups), the config
  is validated against the JSON Schema shipped with the installed Palace, and the `Solver` block
  must match `Problem.Type`. All problems are listed together in a `PalaceConfigError`.
- **Run:** `palace.json`, `logs/palace.log` (Palace's output, also streamed to the screen unless
  `quiet=True`), `postpro/` and `metadata.yaml` in the run folder. `np` defaults to available
  cores minus 2; `launcher="srun"` for SLURM.
- **Results:** Eigenmode: frequencies `f_<m>` (GHz), quality factors `Q_<m>`, port couplings and
  energy participations named by the Postprocessing labels. Driven: `n_freq`, `f_min`, `f_max`;
  the S-parameters are in `load_table(run, "port-S")`.
- A failed run raises `PalaceError` with the log path and Palace's own message (e.g.
  "Verification failed: ...").
- `write_palace_schema("configs/")` copies Palace's schema (with names allowed) for editor
  autocompletion of YAML configs.

The `palace` notebook has full eigenmode and driven examples of a CPW resonator.

### 3.6 Studies: designs from builder functions

For a parameter study, write the design as a function of its parameters in a module, here
`devices.py` next to the notebook or script:

```python file=devices.py
from zeroheliumkit import Anchor, Circle, Layer, Square, Structure


def make_trap(radius: float = 2.0, gap: float = 1.0, size: float = 30.0) -> Structure:
    """A round trap electrode in an opening of a ground plane, on a wafer (um)."""
    d = Structure()
    d.add(Layer("wafer", Square(size)))
    top = Layer("top", Square(size))
    top.cut(Circle(radius + gap))
    top.add(Circle(radius))
    d.add(top)
    d.anchors.add([Anchor((0, 0), 0, "trap"), Anchor((size / 2 - 1, 0), 0, "gnd")])
    return d
```

`build_design` imports the function by name, calls it, and records the function, its parameters
and the SHA-256 of `devices.py`:

```python
from zeroheliumkit.design import build_design

print(build_design({"builder": "devices:make_trap", "params": {"radius": 2.5}}, "study/r2.5/design"))
print(open("study/r2.5/design/design.yaml").read()[:400])

TRAP_MESH = {
    "extrude": {
        "wafer":  {"layer": "wafer", "z_base": -10, "height": 10,  "physical_name": "DIELECTRIC"},
        "metal":  {"layer": "top",   "z_base": 0,   "height": 0.2, "physical_name": "METAL"},
        "vacuum": {"layer": "wafer", "z_base": 0,   "height": 15,  "physical_name": "VACUUM",
                   "cut": ["metal"]},
    },
    "pecs": {"trap": {"layer": "top", "at": "trap", "volume": "metal"},
             "gnd":  {"layer": "top", "at": "gnd",  "volume": "metal"}},
    "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 5, "VIn": 0.5, "VOut": 4, "box": [-6, 6, -6, 6, -2, 2]}]}},
}
```

A pickled design works the same way: `{"pickle": "devices/dev3.pickle"}` (the pickle's SHA-256
is recorded). `TRAP_MESH` above is the mesh config for every point. Then mesh and solve each
point into its own folder:

```python freefem
from pathlib import Path

TRAP_SOLVER = {"dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
               "ff_polynomial": 1, "extract_opt": []}

rows = []
for radius in [1.5, 2.5]:
    run = Path(f"study/r{radius}")
    if not (run / "freefem" / "metadata.yaml").is_file():          # finished points are reused
        build_design({"builder": "devices:make_trap", "params": {"radius": radius}},
                     run / "design", overwrite=True)
        build_mesh(run / "design" / "design.pickle", TRAP_MESH, run / "mesh",
                   save_design=False, overwrite=True)
        solve_freefem(run / "mesh", TRAP_SOLVER, run / "freefem", overwrite=True)
    rows.append({"radius": radius, **read_freefem(run / "freefem")})
print(rows)
```

The `study` notebook does this for five radii with plots. For many points, or on a cluster, a
pipeline tool can run the same steps ([4.7](#47-zeroheliumkitsim-and-pipeline-tools)).

**A builder given by its file.** `builder` may also name a Python file:
`"designs/trap/devices.py:make_trap"` (relative to the project root `_root` if given, else to the
current directory, or absolute). The file is loaded under a name of its own, so two designs that
both keep their builder in a `design.py` do not mix up, and it may import helper modules next to
it (`from helpers import ...`) at its top. Each design gets its own helpers even when they have
the same names.

```python
from zeroheliumkit.design.step import design_fingerprint

FILE_TRAP = {"builder": "devices.py:make_trap", "params": {"radius": 2.0},
             "layer_map": {"wafer": [1, 0], "top": [2, 0]}}
print(build_design(FILE_TRAP, "study/file/design"))      # also writes design.gds with this map
print(design_fingerprint(FILE_TRAP))                     # sha256 of devices.py (and its neighbours)
```

The design step also writes `design.gds`. With `layer_map` the layers get those numbers (a layer
missing from it is an error, before anything is written); without it they are numbered in the
design's order, `[1, 0]`, `[2, 0]`, .... `design.yaml` records the map either way.

`design_fingerprint(config)` hashes the files a design depends on beyond its config, so a pipeline
tool can add it to its cache key and rebuild when the code changes. It reads files only and never
builds or imports the design. It covers:

- for a file builder, every `*.py` file in its folder; for a module builder, the module's file;
  for a pickle, the pickle;
- every **project file the builder imports**, directly or through other project files: a
  `components/` package the designs share, for example. Imports are read from the source with
  `ast`, anywhere in a file (inside functions too), and looked up first in the builder's folder,
  then in the project root (`_root`, else the current directory): `a.b` as `a/b.py` or
  `a/b/__init__.py` with each parent package's `__init__.py`; `from a import c` also as the
  submodule `a/c.py`; relative imports from the importing file's folder. Each file found is
  followed in turn (import cycles end). The standard library, installed packages and ZHK itself
  are left out;
- `fingerprint_files`: data files the builder reads: relative to the builder's or pickle's
  folder, absolute, or `root:<path>` relative to the project root (for data of shared
  components). Glob patterns are expanded and sorted: `root:components/data/*.csv`,
  `root:components/data/**/*.csv` (any depth). Folders are left out; an entry that matches no
  file is an error.

Files in the builder's folder are keyed by their path in it (`design.py`), imported project files
and `root:` entries by `root:<path in the root>` (`root:components/resonators.py`). `design.yaml` lists them all under
`source.fingerprint_files`, so you can see what counted. Not followed: imports with a computed
name (`importlib.import_module(name)`, `__import__`), compiled extensions, and data files read by
project code (list those in `fingerprint_files`).

**A project root.** Pipeline tools keep paths relative to a project root and don't change the
current directory, so the design config takes the root as `_root` (an execution detail, left out
of the tool's hashes). With it, relative builder files and `pickle` paths are relative to the root,
the root is on `sys.path` while the builder loads (added only if missing, and removed afterwards
only if it was added), and `design.yaml` records the source paths relative to the root, with the
absolute ones under `_execution`. The same project copied elsewhere gives the same fingerprint, the
same `design.gds` and the same `design.yaml` apart from `_execution`:

```python
import os

ROOTED = {"builder": "devices.py:make_trap", "params": {"radius": 2.0}, "_root": os.getcwd()}
print(design_fingerprint(ROOTED) == design_fingerprint(FILE_TRAP))   # True: same files, same keys
```

Import helpers from the builder's folder at the top of the file: an import inside the builder
function runs after loading, when that folder is no longer on `sys.path`. Project packages under
the root (`components`) are found there too when the root stays on `sys.path`, as pipeline tools
keep it.


### 3.7 Layouts, dies and tapeouts

A tapeout is a set of dies, each a frame (outline, dicing lanes, markers, a label) with designs
placed on it. ZHK builds and checks the geometry and writes one GDS file per die; the bookkeeping
(IDs, process layer maps, manifests) belongs to the tool that manages the tapeout, which uses ZHK
through `zeroheliumkit.sim.layout_backend`.

The `tapeout` notebook ([docs/source/notebooks/tapeout.ipynb](source/notebooks/tapeout.ipynb))
walks through everything below, step by step and with pictures. The project it uses is in
[docs/source/notebooks/tapeout/](source/notebooks/tapeout/). This section builds the same die:

![The example die: CQ-D007 placed twice (q1, q2), CQ-D009 once (tl), on a 5 mm frame](source/_static/tapeout_die.png)

**The builder convention.** A design is a function `build(**params) -> Structure` that is
*pure* (no files written, no globals, the same params give the same structure) and declares named
anchors: at least `center`, plus its ports and pads. Layers have logical names (`top`, `via`);
GDS numbers are given only when writing. Keep each design in a folder of its own, with its
helpers next to it. Two designs may both have a `helpers.py`; each design's builder imports its
own.

```python file=designs/CQ-D007/helpers.py
GAP = 20.0
```

```python file=designs/CQ-D007/design.py
from zeroheliumkit import Anchor, Circle, Layer, Rectangle, Structure, text_label
from helpers import GAP


def build(gap: float = GAP, pad: float = 200.0) -> Structure:
    """Two pads with a gap between them and a small island above (µm)."""
    s = Structure()
    s.add(Layer("top", Rectangle(pad, pad, (-(pad + gap) / 2, 0))))
    s.top.add(Rectangle(pad, pad, ((pad + gap) / 2, 0)))
    s.top.add(Circle(20, (0, pad)))
    s.append(text_label("CQ-D007", "top", 20, (0, -pad), "top"))   # the design's ID on chip
    s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((pad + gap / 2, 0), 0, "port1")])
    return s
```

```python file=designs/CQ-D009/helpers.py
WIDTH = 10.0
```

```python file=designs/CQ-D009/design.py
from zeroheliumkit import Anchor, Layer, Rectangle, Structure
from helpers import WIDTH


def build(length: float = 800.0, width: float = WIDTH) -> Structure:
    """A straight line with a port at its left end, facing outwards (µm)."""
    s = Structure()
    s.add(Layer("top", Rectangle(length, width, (0, 0))))
    s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((-length / 2, 0), 180, "port1")])
    return s
```

A frame builder is a builder too. This project's frame wraps ZHK's generic `frame` (see
*Frames* below) and puts the label on the metal layer:

```python file=dies.py
from zeroheliumkit.design.frames import frame


def frame_std(size=(5000, 5000), lane=100, label="DIE"):
    return frame(size, lane, label=label, layers={"label": "top"})
```

**A die.** Build the frame and the designs. Place each design with a namespace, which names the
placement. Then compose the die, check the placement and the geometry, and write the GDS file
and the picture above:

```python
from shapely.geometry import Polygon
from zeroheliumkit.sim import layout_backend as B

DESIGNS = {"CQ-D007": "designs/CQ-D007/design.py:build",
           "CQ-D009": "designs/CQ-D009/design.py:build"}
PLAN = {   # what a tapeout tool stores: placement name -> design, params, anchor, position
    "CQ-D007_wide_gap_q1": {"design": "CQ-D007", "params": {"gap": 30}, "anchor": "center",
                            "at": [1200, 800]},
    "CQ-D007_wide_gap_q2": {"design": "CQ-D007", "params": {"gap": 30}, "anchor": "center",
                            "at": [1200, 2400], "rot": 90, "mirror": True},
    "CQ-D009_default_tl": {"design": "CQ-D009", "params": {}, "anchor": "port1",
                           "at": [2500, 3500], "rot": 90},
}

frame = B.build("dies.py:frame_std", {"size": [5000, 5000], "lane": 100, "label": "CQ-T003-A"})
placed = {name: B.place(B.build(DESIGNS[p["design"]], p["params"]), p["anchor"], p["at"],
                        p.get("rot", 0), p.get("mirror", False), namespace=name)
          for name, p in PLAN.items()}
die = B.compose(frame, list(placed.values()), top_cell="CQ-T003_A")

points = B.anchors(die)
print(points["center"], points["CQ-D007_wide_gap_q2/port1"])   # (2500.0, 2500.0) (1200.0, 2615.0)

# placement: every footprint (+20 µm) inside the usable area, no two overlapping
rings = B.usable_area(frame)                  # inside the lanes, minus marker/label keep-outs
usable = Polygon(rings[0], rings[1:])
shapes = [Polygon(B.footprint(p, margin=20)[0]) for p in placed.values()]
print(all(s.within(usable) for s in shapes),
      not any(a.intersects(b) for i, a in enumerate(shapes) for b in shapes[i + 1:]))   # True True

# geometry: light checks, then the GDS file and the picture
LAYER_MAP = {"top": (1, 0), "frame": (10, 0)}
print(B.check(die, LAYER_MAP, {"min_feature": {"top": 0.5}, "min_spacing": {"top": 0.5}}))  # []
B.write_gds(die, "CQ-T003_A.gds", LAYER_MAP, top_cell="CQ-T003_A")
labels = {name.split("_")[-1]: points[f"{name}/center"] for name in PLAN}   # q1, q2, tl
B.preview(die, "CQ-T003_A.png", labels=labels)
```

**Comparing two versions of a die.** `diff` compares two GDS files by geometry. It returns the
XOR area per GDS layer in µm², and with a third argument draws the differences in red:

```python
wider = dict(PLAN["CQ-D007_wide_gap_q1"], params={"gap": 40})
q1 = B.place(B.build(DESIGNS["CQ-D007"], wider["params"]), "center", wider["at"],
             namespace="CQ-D007_wide_gap_q1")
die_b = B.compose(frame, [q1, placed["CQ-D007_wide_gap_q2"], placed["CQ-D009_default_tl"]],
                  top_cell="CQ-T003_A")
B.write_gds(die_b, "CQ-T003_A_gap40.gds", LAYER_MAP, top_cell="CQ-T003_A")
print(B.diff("CQ-T003_A.gds", "CQ-T003_A_gap40.gds", "diff.png"))   # {'1/0': 4000.0, '10/0': 0}
```

- `place` mirrors about the x-axis through the anchor (if asked), rotates counter-clockwise about
  it, then moves the anchor onto `at`. Polygons, anchors (with their directions) and skeletons move
  together; the input is not changed.
- `compose` keeps the frame's anchors as they are (`center`, `ll`, ...) and prefixes every
  placement's with its namespace (`CQ-D007_wide_gap_q2/port1`). Two placements with the same
  namespace are an error.
- `write_gds` writes a top cell with one subcell per placement, `<top_cell>_<namespace>` (and
  `<top_cell>_frame`), so KLayout shows each placement and cell names stay unique when the fab
  merges several dies. The subcells hold the already placed polygons and are referenced without
  a transform. `flatten=True` writes one cell. The same die gives the same bytes; placement order
  does not matter.
- `versions()` gives the versions that decide the GDS bytes (Python, ZHK and its git commit,
  gdstk, shapely, GEOS, numpy) for a release record, without running any program.
- Layers whose names start with `_` are construction layers (the frame's `_usable` area): shown
  dashed in previews, never written or checked.
- `footprint(layout, margin, mode)` gives the occupied area (`bbox`, `hull` or `exact`) for
  overlap and boundary checks; `diff(gds_a, gds_b, png)` gives the XOR area per GDS layer, zero
  when two files have the same geometry whatever their bytes.


**Cell-name rules.** The original GDSII rule allows at most 32 characters from `A–Z a–z 0–9 _ ?
$`, and strict fab flows may refuse hyphens or long names. Pass the fab's rule to `write_gds` as
`cell_names={"charset": "A-Za-z0-9_?$", "max_len": 32}`: every name written is checked before
anything is written, and one `ValueError` lists each name that breaks it. Names are never
changed, so choose namespaces that fit (`<top_cell>_` comes in front of each).
`cell_names(die, top_cell)` returns the names `write_gds` would write, in write order, to check a
die beforehand:

```python
print(B.cell_names(die, "CQ-T003_A"))
try:
    B.write_gds(die, "strict.gds", LAYER_MAP, "CQ-T003_A",
                cell_names={"charset": "A-Za-z0-9_?$", "max_len": 32})
except ValueError as exc:
    print(exc)                           # all 5 names: the hyphen of 'CQ-'
```

**Frames.** `zeroheliumkit.design.frames.frame(size, lane, markers="corners", label=None,
layers=None, marker_size=100, keepout=None)` draws the outline and dicing lanes (inside the die
edge), a cross in each corner (or the markers listed as `{at, size, shape}`), and the label
centred along the bottom edge. Its anchors are `center` and the corners `ll`, `lr`, `ul`, `ur`;
the die's lower-left corner is (0, 0). A project's own frame builders follow the same convention
and declare their usable area as a `_usable` layer.

**What `check` can and cannot find.** Per layer, all cells merged: layers missing from the
layer map; parts narrower than `min_feature` (shrink by half the limit and grow back); gaps
narrower than `min_spacing`, between polygons (exact distance) and within one (notches, slots,
small holes). It does not check rules between layers, approximates curves by their segments,
and reports narrow wedges where strokes meet at sharp angles, as in small text: keep labels at
least about 20 times the smallest rule tall.

---

## 4. Concepts

### 4.1 Steps and folders

Each step is one function call that reads its inputs and writes only into the folder it is given:

| Step | Function | Reads | Writes into its folder |
|---|---|---|---|
| design | `build_design(config, workdir)` | a builder function or a `.pickle` | `design.pickle`, `design.gds`, `design.yaml`, `design.png` |
| mesh | `build_mesh(design, config, workdir)` | a design (object, dict or `.pickle`) | `<name>.yaml`, `<name>.pickle`, `geo/<name>.msh`, `geo/<name>.geo_unrolled`, `logs/gmsh_<name>.log` |
| FreeFEM | `solve_freefem(mesh, config, workdir)` | a mesh folder (or its YAML) | `freefem.yaml`, `edp/`, `logs/`, `results/`, `metadata.yaml` |
| Palace | `solve_palace(mesh, config, workdir)` | a mesh folder or `.msh` | `palace.json`, `logs/palace.log`, `postpro/`, `metadata.yaml` |

Rules that hold for every step:

- **Nothing outside the folder.** No step writes into the current working directory or changes
  it, so several runs can go at the same time in different folders (tested with parallel
  processes).
- **No silent overwrites.** If the outputs exist, the step raises `FileExistsError`; pass
  `overwrite=True` to replace them.
- **Relative paths.** Paths in the written YAML/JSON files are relative to their own folder, so a
  study folder can be moved or copied.
- **Inputs are only read.** A FreeFEM or Palace run never changes the mesh folder, so one mesh can
  serve several solver runs.
- **Same config, same result.** gmsh starts from fixed defaults (personal `~/.gmshrc` settings
  are not read) and physical groups are numbered in the order of the config, so rerunning a
  config gives the same mesh file and the same capacitances.

The classes underneath (`GMSHmaker`, `FFconfigurator`, `FreeFEM`) follow the same rules when they
get a `workdir`. Without one, they keep the pre-0.7.0 behaviour (write into `./dump` or next to
the mesh) with a deprecation warning.

### 4.2 Configs

Step configs are plain mappings: Python dicts, YAML files loaded into dicts, or OmegaConf
`DictConfig`s. They hold no geometry, only names and numbers, so they can be stored, compared and
hashed.

- **Layers by name.** `layer: top` refers to the design's layer `top`; `lines: skeletone` to the
  design's skeleton lines.
- **Electrodes by anchor.** `at: gate` picks the polygon that contains the anchor `gate`. Anchors
  move with the design, so a sweep that reorders a layer's polygons still picks the right ones
  ([4.5](#45-electrodes-and-physical-names)).
- **Volumes by name.** `volume: metal` and `cut: [metal]` refer to entries of `extrude`.
- **Keys starting with `_`** are execution details (number of cores, executable path, timeouts).
  The step functions ignore them; `zeroheliumkit.sim` turns them into arguments, and pipeline
  tools keep them out of their cache keys ([4.7](#47-zeroheliumkitsim-and-pipeline-tools)).

The same names work in the Python API: `ExtrudeSettings("wafer", -10, 10, "DIELECTRIC")` and
`PECSettings("top", at="gate", z=0)`, with the design given to `GMSHmaker(..., design=d)`.
Geometry objects (polygons, layers, lines) still work wherever a shape is not a layer of the
design.

### 4.3 What each step records

Each step writes a YAML file describing how its outputs were made. These are records: later steps
get their inputs passed explicitly and never read another step's record implicitly.

| File | Contents |
|---|---|
| `design.yaml` | `source`: builder, `params`, builder file and its SHA-256 (or the pickle and its SHA-256), `fingerprint` and the files it covers; `design_sha256`; `layers`; `anchors`; `gds` (top cell, layer map and where it came from, SHA-256); `versions` (with gdstk, shapely, GEOS, numpy); with `_root`, `_execution` (the root and absolute source paths) |
| `<name>.yaml` (mesh) | `meshfile`; all settings (`extrude`, `surfaces`, `pecs`, `pmcs`, `mesh_settings`) with layer names and anchor labels; `physicalVolumes` and `physicalSurfaces` (name -> group id); `summary` (node/element counts, element sizes, worst quality); `versions` |
| `freefem.yaml` | the mesh record plus the solver settings, with the mesh referenced relative to the run folder |
| `metadata.yaml` (FreeFEM) | capacitance matrix, electrode order, extracted quantities, `Versions`, `Config File` |
| `metadata.yaml` (Palace) | the config as given, the resolved group numbers, execution settings, versions |

`versions` lists Python, ZHK (and its git commit, marked `-dirty` with uncommitted changes),
gmsh, and FreeFem++ or Palace.

### 4.4 Units and conventions

- **Lengths** are in the units of the design, by convention micrometres. Palace configs set
  `Model.L0 = 1e-6` (metres per mesh unit) accordingly.
- **Capacitances** from FreeFEM are in units of ε₀ · (design length unit): for micrometres,
  1 unit = 8.854 aF. They are named `C_<row>_<column>` by electrode. Electrode names may contain
  `_` (`gate_1` gives `C_gate_1_res`), as long as no two pairs give the same key: electrodes `a_b`,
  `c`, `a` and `b_c` would both give `C_a_b_c`, so `solve_freefem` refuses them before it runs.
- **Sign convention:** FreeFEM's matrix comes out with negative diagonal and positive off-diagonal
  entries (each charge is a surface integral of ε E·n with the mesh's normal orientation); use
  magnitudes when comparing with the usual Maxwell matrix. The two mutual entries
  (`C_a_b`, `C_b_a`) can differ by several percent: mesh resolution and the open outer boundary
  both contribute. Refine the mesh near the electrodes to check.
- **Coupling constants** (`FreeFemResultParser.get_coupling_constants`) are the potential on a plane
  for 1 V on one electrode and 0 V on the others; `FieldAnalyzer` combines them for any voltages.
- **Anchor directions** are in degrees, counter-clockwise from +x.

### 4.5 Electrodes and physical names

The mesh gets named physical groups that the solvers refer to:

- **Volumes** are named by `physical_name` (`DIELECTRIC`, `METAL`, `VACUUM`, `HELIUM`, ...). Several
  extrude entries may share a name; they become one group. Group ids follow the order of
  `extrude`.
- **Electrodes** (PEC surfaces) are named by their key in `pecs` and numbered after the volumes.
  `linked_to: other` merges an electrode into another one (one group, one voltage).

An electrode is a set of polygons of one layer, at one height:

- `at:` anchors (labels, `Anchor` objects or `(x, y)` points) inside the polygons. Recommended.
- `indices:` polygon indices in the layer. Simple, but they change when the design changes.

Give exactly one of the two. The height is `z:` or `volume:` (the middle of that extrude entry).
With `volume:` the electrode is the boundary of that extrude entry's volume at its polygons,
whatever its `physical_name` (a gate layer extruded as `GATE` works like `METAL`); an electrode
that ends up with no surfaces is an error.
GMSHmaker checks electrodes chosen by anchor before building anything:
two electrodes in the same polygon (for example two gates that touch after a design change) raise
an error naming both; polygons of the layer that belong to no electrode give a warning with their
location.

Polygons may have holes: a ground plane with openings for the electrodes stays one polygon, chosen
by one anchor, and needs no slicing (`Layer.slice`, `remove_holes`) before meshing.

FreeFEM needs a dielectric constant for every physical volume name, including `METAL`. Palace
configs may use the names directly in `Attributes`; `palace_groups(mesh)` lists them.

### 4.6 Files you can open without ZHK

- `design.gds` opens in KLayout; its layer numbers are in `design.yaml` (`gds.layer_map`).
- `geo/<name>.msh` (gmsh MSH 2.2, ASCII) opens in gmsh and is read by FreeFEM and Palace.
- `geo/<name>.geo_unrolled` opens in the gmsh GUI with its `.xao`.
- `edp/*.edp` are plain FreeFEM scripts; run them from the run folder:
  `cd run && FreeFem++ edp/ff_gate.edp`.
- `palace.json` runs with `palace -np 8 palace.json` from the run folder.
- `results/*.parquet` and Palace's `postpro/*.csv` are tables (polars, pandas).

### 4.7 zeroheliumkit.sim and pipeline tools

`zeroheliumkit.sim` exposes each step as a function with the signature

```text
stage(cfg, inputs: dict[str, Path], out: Path) -> dict
```

`cfg` is the step's config, `inputs` maps upstream stage names to their folders, `out` is a new,
empty folder, and the returned dict holds the scalars. This is the stage signature of
simflow (a separate package for staged simulation studies; ZHK does not import it).
The functions can also be called directly:

| Stage | Inputs | Calls | Execution keys |
|---|---|---|---|
| `design` | none | `build_design` | |
| `gmsh_mesh` | `design` | `build_mesh` on `design.pickle` | `_quiet` |
| `freefem_solve` | `mesh` | `solve_freefem` | `_np`, `_executable`, `_timeout`, `_retry` |
| `freefem_results` | `freefem` | `read_freefem` | |
| `palace_solve` | `mesh` | `solve_palace` | `_np`, `_nt`, `_launcher`, `_launcher_args`, `_executable`, `_timeout`, `_quiet` |
| `palace_results` | `palace` | `read_palace` | |

With a single input, its name does not matter. The stages never overwrite: a pipeline tool gives
each stage a fresh folder.

`sim.design_fingerprint(cfg)` is the design stage's fingerprint for the tool's cache key
([3.6](#36-studies-designs-from-builder-functions)): it changes when the builder's code, or project
code it imports, changes, which the config alone does not show. Pass the project root as `_root`.

---

## 5. Cookbook

Short recipes. They continue from the tutorial (same names) unless they say otherwise.

### 5.1 Sweep a design parameter

1. Put the design in a builder function in a module ([3.6](#36-studies-designs-from-builder-functions)).
2. Give every point its own folder, named by its parameters: `study/r2.5/{design,mesh,freefem}`.
3. Skip points whose `metadata.yaml` exists, so rerunning only computes what is missing.
4. Collect the scalars with `read_freefem` (or `read_palace`) into a table.

```python freefem
import polars as pl

table = pl.DataFrame([{"radius": float(run.name[1:]), **read_freefem(run / "freefem")}
                      for run in sorted(Path("study").glob("r*"))
                      if (run / "freefem" / "metadata.yaml").is_file()])
print(table.select("radius", "C_trap_trap", "C_trap_gnd"))
```

Keep the mesh and solver configs the same for every point and refer to layers and anchors by
name, so nothing in them depends on the parameter. If the mesh must follow the design (a box
around a feature that moves), compute that part of the config from the same parameters.

### 5.2 Reuse saved designs

A design saved with `export_pickle` (layers, anchors and skeleton) can be meshed directly, or
copied into a design folder with its SHA-256 recorded:

```python
d.export_pickle("dot")                                             # dot.pickle
print(build_design({"pickle": "dot.pickle"}, "saved/design"))
print(build_mesh("saved/design/design.pickle", DOT_MESH | {"gmsh": None}, "saved/mesh"))
```

`"gmsh": None` (or leaving `gmsh` out) builds the geometry only: a quick check that the layer
names and anchors of a config fit a design. Pickles saved with ZHK before 0.7.0 load too.

### 5.3 Pick electrodes that survive design changes

Prefer anchors to indices: an index is the position of a polygon in its layer, which changes when
the design changes; an anchor moves with its polygon.

```python
gates = Structure()
gates.add(Layer("wafer", Square(60)))
gates.add(Layer("top", Rectangle(4, 8, (-10, 0))))
gates.top.add(Rectangle(4, 8, (0, 0)))
gates.top.add(Rectangle(4, 8, (10, 0)))
gates.top.add(Rectangle(30, 4, (0, -12)))
gates.anchors.add([Anchor((-10, 0), 0, "left"), Anchor((0, 0), 0, "mid"),
                   Anchor((10, 0), 0, "right"), Anchor((0, -12), 0, "bus")])
gates.top.plot(show_idx=True)        # polygon indices, if you need them

GATES = {
    "extrude": {"wafer":  {"layer": "wafer", "z_base": -5, "height": 5, "physical_name": "DIELECTRIC"},
                "metal":  {"layer": "top", "z_base": 0, "height": 0.2, "physical_name": "METAL"},
                "vacuum": {"layer": "wafer", "z_base": 0, "height": 10, "physical_name": "VACUUM",
                           "cut": ["metal"]}},
    "pecs": {
        "outer": {"layer": "top", "at": ["left", "right"], "volume": "metal"},   # two polygons, one electrode
        "mid":   {"layer": "top", "at": "mid", "volume": "metal"},
        "bus":   {"layer": "top", "at": [[0, -12]], "volume": "metal"},          # a point works too
    },
}
print(build_mesh(gates, GATES, "gates/mesh"))
```

- Several anchors make one electrode of several polygons (one physical group, one voltage).
  `linked_to: other` does the same for an electrode defined separately.
- If two electrodes end up in the same polygon (gates that touch after a change), GMSHmaker stops
  with an error naming both. A polygon of the layer that is in no electrode gives a warning with
  its position: it is meshed as floating metal.
- In Python: `PECSettings("top", at=["left", "right"], volume=metal)` with
  `GMSHmaker(..., design=gates)`; `at=` also takes `Anchor` objects and `(x, y)` points, which need
  no design.

### 5.4 Refine the mesh where it matters

Fine elements only where the field changes fast (near gaps and small electrodes) keep the mesh
small:

```python
REFINED = DOT_MESH | {"gmsh": {"dim": 3, "fields": {
    "Box": [{"Thickness": 5, "VIn": 1.0, "VOut": 5, "box": [-8, 16, -8, 8, -3, 3]}],
    "Distance": [{"lines": "top", "base_z": 0, "sampling": 200,    # the outlines of layer 'top'
                  "SizeMin": 0.3, "SizeMax": 3, "DistMin": 0.5, "DistMax": 4}],
}}}
coarse = build_mesh(d, DOT_MESH, "refine/coarse", name="dot")
refined = build_mesh(d, REFINED, "refine/fine", name="dot")
print(coarse["n_nodes"], refined["n_nodes"], refined["min_size"])
```

To check convergence, solve with finer meshes (or `ff_polynomial: 2`) until the capacitances stop
changing at the precision you need. `"size_factor": 0.5` in the `gmsh` section refines everything
at once, which is the simplest sweep for that. `lines: skeletone` refines along routed lines instead.

### 5.5 Electrons on helium

Add a helium film as its own volume between the metal and the vacuum; FreeFEM then needs its
dielectric constant:

```text
extrude:
  wafer:  {layer: wafer, z_base: -10, height: 10,  physical_name: DIELECTRIC}
  metal:  {layer: top,   z_base: 0,   height: 0.2, physical_name: METAL}
  helium: {layer: wafer, z_base: 0,   height: 1.0, physical_name: HELIUM, cut: [metal]}
  vacuum: {layer: wafer, z_base: 1.0, height: 20,  physical_name: VACUUM}

dielectric_constants: {DIELECTRIC: 11.7, METAL: 1.0, HELIUM: 1.057, VACUUM: 1.0}
```

Extract the potential on the helium surface (`plane: xy`, `coordinate3: 1.0`). For a curved
surface (helium in channels), compute the curvature with `GMSHmaker2D` and
`HeliumSurfaceFreeFEM` and pass the resulting config as `coordinate3` (see the `gmshfem`
notebook).

### 5.6 Potential for given voltages, along a line

```python freefem
fa.set_voltages({"dot": 0.6, "res": 0.0})
fig, ax = plt.subplots()
fa.plot1D_data(slice=("x", 0.0), ax=ax)      # along x, at y = 0
ax.set_ylabel("potential (V)")
```

`get_data(slice)` returns the numbers instead of plotting; `plot2D_gradient("x")` and
`plot2D_vectorfield()` show the field.

### 5.7 Configs in YAML files

Configs can live in YAML files next to the study, and be loaded with PyYAML:

```yaml file=dot_mesh.yaml
extrude:
  wafer:  {layer: wafer, z_base: -10, height: 10,  physical_name: DIELECTRIC}
  metal:  {layer: top,   z_base: 0,   height: 0.2, physical_name: METAL}
  vacuum: {layer: wafer, z_base: 0,   height: 20,  physical_name: VACUUM, cut: [metal]}
pecs:
  dot: {layer: top, at: dot, volume: metal}
  res: {layer: top, at: res, volume: metal}
```

```python
import yaml

config = yaml.safe_load(open("dot_mesh.yaml"))
print(build_mesh(d, config, "yaml/mesh", name="dot"))
```

OmegaConf configs (`DictConfig`) are accepted as they are, interpolations resolved. For Palace,
`write_palace_schema("configs/")` gives editors (VS Code with the YAML extension, PyCharm)
autocompletion and checking of Palace YAML configs.

### 5.8 Run on a cluster

All steps are blocking calls that write only into their folders, so a SLURM job is a plain
Python script:

```text
#!/bin/bash
#SBATCH --cpus-per-task=16
python run_point.py --radius 2.5          # build_design, build_mesh, solve_freefem for one point
```

- FreeFEM uses `SLURM_CPUS_PER_TASK` (or the CPU affinity) as the core limit when `cores` is not
  given.
- Palace: `solve_palace(..., np=64, launcher="srun", launcher_args="--mpi=pmix")`.
- In notebooks, `await FreeFEM(...).run()` shows progress; scripts use `run_sync()` or the step
  functions.
- The steps print nothing in a batch job: gmsh's progress bar shows only on an interactive
  terminal (and never with `_quiet: true` or `build_mesh(..., quiet=True)`), status messages go
  to the `zeroheliumkit` logger (`logging.basicConfig(level=logging.INFO)` shows them), and
  warnings stay warnings.
- Several points can run at the same time in different folders; nothing is shared.

### 5.9 Check a Palace config without running

```text
from zeroheliumkit.palace import check_palace, PalaceConfigError

try:
    ready = check_palace(cfg, "tutorial/mesh")     # names -> numbers, schema, Solver vs Problem.Type
except PalaceConfigError as e:
    print(e)                                       # every problem, with its place in the config
```

`run_palace(config_file, log_file=..., dry_run=True)` lets Palace itself check a written
`palace.json` (its `--dry-run`) without solving.

### 5.10 Use the steps from a pipeline tool

The `zeroheliumkit.sim` functions take `(cfg, inputs, out)`; calling them by hand shows what a
pipeline tool does:

```python
import shutil
from pathlib import Path
from zeroheliumkit import sim

run = Path("pipeline/r3.0")
shutil.rmtree(run, ignore_errors=True)            # each stage gets a new, empty folder
for stage in ("design", "mesh", "freefem"):
    (run / stage).mkdir(parents=True)

sim.design({"builder": "devices:make_trap", "params": {"radius": 3.0}}, {}, run / "design")
print(sim.gmsh_mesh(TRAP_MESH, {"design": run / "design"}, run / "mesh"))
```

```python freefem
print(sim.freefem_solve(TRAP_SOLVER | {"_np": 2}, {"mesh": run / "mesh"}, run / "freefem"))
```

Keys starting with `_` carry execution settings (`_np`, `_executable`, `_timeout`, ...): a pipeline
tool can keep them out of its cache keys, since they do not change results.

### 5.11 Look at the geometry and the mesh

- `GMSHmaker(..., open_gmsh=True)` opens the gmsh GUI after the build.
- `gmsh tutorial/mesh/geo/dot.msh` from a terminal opens the mesh in the gmsh app.
- `maker.print_physical()` lists the physical groups and their ids; the mesh YAML has the same
  under `physicalVolumes` and `physicalSurfaces`.
- `logs/gmsh_<name>.log` has gmsh's messages, including warnings about the geometry.

### 5.12 Find out how a result was made

```python
import yaml

record = yaml.safe_load(open("tutorial/mesh2/dot.yaml"))
print(record["pecs"]["dot"])          # {'layer': 'top', 'at': ['dot'], 'volume': 'metal', ...}
print(record["versions"])             # python, zeroheliumkit (+ commit), gmsh
```

`design.yaml` has the builder, its parameters, the SHA-256 of its source file and the design's
fingerprint; the FreeFEM and Palace `metadata.yaml` have the solver settings and versions.

---

## 6. API map

One line per name; the docstrings have the details. Names marked † are deprecated.

### 6.1 Design (`zeroheliumkit`, core install)

**Containers**

| Name | What it is |
|---|---|
| `Layer(name, polygons=None, color=..., gds_spec=...)` | named polygons of one layer; `.add`, `.cut`, `.crop`, `.buffer`, `.move`, `.rotate`, `.mirror`, `.scale`, `.remove(idx)`, `.remove_at(*locations)`, `.polygon_at(location)`, `.slice`, `.simplify`, `.add_text`, `.plot`, `.polygons` |
| `Entity()` | a set of layers plus `anchors` and `skeletone`; layers are attributes (`e.top`) |
| `Structure()` | an Entity that can `append` others, snapping anchors together |
| `SuperStructure(route_config)` | a Structure that also routes between anchors (`route`, `add_along_skeletone`, `bufferize_routing_line`, `round_corner`) |
| `GeomCollection(layers)` | a Structure from a dict of layers, e.g. from a reader |
| `Anchor(point, direction=0, label=None)` | a labelled point with a direction; `.move`, `.rotate`, `.offset`, `.distance_to`, `.relabel(prefix, suffix)` |
| `MultiAnchor` | the anchors of an Entity: `d.anchors["label"]`, `.add`, `.remove`, `.modify`, `.relabel(prefix, suffix, labels=None)`, `.has_label`, `.labels` |
| `Skeletone` | the routing lines of an Entity: `.add(line)`, `.remove`, `.buffer`, `.fix`, `.lines` |

**Entity / Structure methods**

| Method | Does |
|---|---|
| `add(layer)`, `remove(name)`, `rename(old, new)`, `get(name)`, `has_layer(name)`, `layers` | manage layers |
| `append(other, anchoring=("a", "b"), direction_snap=False, remove_anchor=False, upd_alabels=None, move_s=None, rotate_s=None)` | add another entity, its anchor `b` placed on this anchor `a` (Structure) |
| `move(dx, dy)`, `rotate(angle, origin)`, `mirror(axis, keep_original=True)`, `scale(xf, yf)`, `snap_to(p_from, p_to)` | transform everything, anchors and skeleton included; return self, so calls chain |
| `cut(geom)`, `crop(geom)`, `slice(lines)`, `clean()` | boolean operations on all layers |
| `split(structure, line) -> (left, right)` | function: two new structures, one each side of a (bent) line: layers, skeleton and anchors; the line is extended at both ends. `Layer`, `Skeletone` and `MultiAnchor` have `.split(line) -> (left, right)` too |
| `polygon_at(structure, layer, location, on_edge=False) -> Polygon \| None` | function: the layer's polygon at an anchor label, `Anchor`, `Point` or `(x, y)`; `None` outside, in a hole or on an edge (unless `on_edge`, tolerance `GRID_SIZE`). `Layer.polygon_at(location, on_edge=False)` for one layer |
| `copy(rename_anchors=False)` | deep copy |
| `quickplot(size="large", color_config=None, zoom=None, show_idx=False, labels=False)` | plot all layers and anchors |
| `export_gds(filename, exclude, cell_name="toplevel")`, `export_dxf(filename, layers)`, `export_pickle(filename)` | write files ([3.1.6](#316-import-and-export)) |
| `assign_gdsspecs(registry)` | set the GDS layer/datatype of each layer from a `GDSRegistryBase` subclass |
| `as_dict()` | layers, anchors and skeleton as a dict |

**Shapes** (functions returning shapely geometry)

| Name | Returns |
|---|---|
| `Rectangle(width, height, location=None, direction=None, round_radius=None)`, `Square(size, ...)` | Polygon |
| `Circle(radius, location=None, num_edges=100)`, `Ring(inner, outer, ...)`, `RingSector(...)`, `CircleSegment(...)`, `RegularPolygon(edge_size or radius, location, num_edges=6)` | Polygon |
| `PinchGate(arm_w, arm_l, length, width)`, `LineExtrudedRectangle(point, width, length, direction)`, `CornerRounder(corner, radius, angle)` | Polygon |
| `ArcLine(cx, cy, radius, start_angle, end_angle)`, `Meander(...)`, `MeanderHalf(...)` | LineString |

**Parametric structures** (Entities with anchors, layers given as `{layer: width}`)

| Name | Builds |
|---|---|
| `StraightLine(anchors=None, lendir=None, layers=..., alabel=...)` | a straight multilayer line |
| `ArbitraryLine(points, layers, alabel)` | a multilayer line along points |
| `Taper(length, layers={"l": (w_in, w_out)}, alabel, extension_sizes)` | a multilayer taper (e.g. CPW launcher) |
| `Fillet(anchor=(a1, a2), radius, layers)` | a rounded connection between two anchors |
| `MicroChannels(length, spacing, num, angle, layers, alabel)` | microchannels (eHe reservoirs) |
| `IDC(length, spacing, num, layers, alabel)` | an interdigitated capacitor |
| `SpiralInductor(size, width, gap, num_turns, smallest_section_length, layers, alabel)` | a spiral inductor |
| `ContinuousLineBuilder(routing=RoutingConfig(...), layers, objs_along=ObjsAlongConfig(...))` | a line built step by step: `.start(anchor).go(length, angle)...routeto(anchor).build_all()` |

**Import / export** (`zeroheliumkit.design.importing`): `Reader_GDS(file)`, `Reader_DXF(file)`,
`Reader_Pickle(file)`, `Reader_SVG(file)`; each has `.geometries`, a dict of layers for
`GeomCollection`. GDS layer numbers: `GDSSpec(layer, datatype, kind)` and `GDSRegistryBase`
in `zeroheliumkit.design.anchors`.

**Helpers:** `zeroheliumkit.design.functions` (distances, boundary anchors),
`zeroheliumkit.design.routing` (`create_route`, Bezier and fillet lines),
`zeroheliumkit.design.utils` (line and polygon utilities: `buffer_along_path`,
`buffer_line_with_variable_width`, `round_polygon`, `mirror`, `polygonize_text`, ...),
`zeroheliumkit.design.plotting` (`plot_geometry`, `ColorHandler`), colours in
`zeroheliumkit.design.settings` (`BLUE`, `YELLOW2`, `RED`, `GRAY`, ...).

**Design step**

| Name | Does |
|---|---|
| `build_design(config, workdir, *, overwrite=False, preview=True) -> dict` | `{builder: "module:function" or "file.py:function", params: {...}}` or `{pickle: path}`, optional `layer_map`, `fingerprint_files`, `_root` -> `design.pickle`, `design.gds`, `design.yaml`, `design.png`; returns `n_layers`, `n_anchors` |
| `design.step.design_fingerprint(config) -> str` | SHA-256 of the builder's files (or the pickle), the project files it imports and `fingerprint_files`; reads files only |
| `write_gds(design, path, layer_map, top_cell="toplevel", *, overwrite=False, flatten=False, cell_names=None)` | a reproducible GDS file; `layer_map` `{name: (layer, datatype)}` must cover every layer with polygons; optional cell-name policy |

### 6.2 Mesh (`zeroheliumkit.mesh`, extra `[mesh]`)

| Name | Does |
|---|---|
| `build_mesh(design, config, workdir, name="device", overwrite=False, save_design=True, quiet=False) -> dict` | the mesh step: a design (Structure, dict or `.pickle` path) and a config -> mesh folder; returns the mesh summary |
| `settings_from_config(design, config) -> dict` | the GMSHmaker keyword arguments for a config (names kept; checked against `design` if given) |
| `GMSHmaker(extrude, surfaces=None, pecs=None, pmcs=None, mesh=None, workdir=None, name="device", overwrite=None, design=None, open_gmsh=False, debug_mode=False)` | builds the 3D geometry and mesh when created; `.summary`, `.physicalVolumes`, `.physicalSurfaces` |
| `ExtrudeSettings(geometry, z_base=0, height=1, physical_name="DIELECTRIC", cut=None, forConstruction=False)` | a layer extruded into a volume; `cut` subtracts other volumes; `forConstruction` volumes only cut |
| `PECSettings(geometry, indices=None, volume=None, z=None, linked_to=None, at=None)` | an electrode surface |
| `SurfaceSettings(geometry, z)` | an extra surface (e.g. for Palace boundaries) |
| `PMCSettings(volume, magnet_axis)` | perfect-magnetic-conductor boundaries of a volume |
| `MeshSettings(dim=3, fields={...}, automatic_mesh_size_field=..., size_factor=1, size_min=0, size_max=1e22)` | meshing: `fields` maps `"Box"`/`"Distance"` to lists of field settings; the sizes scale and bound every element |
| `BoxFieldMeshSettings(Thickness, VIn, VOut, box)` | element size `VIn` inside `box = [xmin, xmax, ymin, ymax, zmin, zmax]`, `VOut` outside, graded over `Thickness` |
| `DistanceFieldMeshSettings(geometry, base_z, sampling, SizeMin, SizeMax, DistMin, DistMax)` | element size growing with distance from lines (`"skeletone"`, a layer name, or lines) |
| `GMSHmaker2D(layout, electrode_config, mesh_config, filename, savedir)` | 2D mesh of the helium surface for `HeliumSurfaceFreeFEM` |

`geometry` arguments take a layer name (with `GMSHmaker(design=...)`), a `Layer`, or shapely
polygons. `AutomaticMeshSizeFieldSettings` (adaptive meshing) is experimental and off unless
`enabled=True`; see [8](#8-troubleshooting).

### 6.3 FreeFEM (`zeroheliumkit.freefem`, extra `[freefem]`)

| Name | Does |
|---|---|
| `solve_freefem(mesh, config, workdir, *, overwrite=False, cores=None, freefem_path=None, timeout=None, retry=0) -> dict` | the FreeFEM step; returns `n_electrodes` and `C_<row>_<column>` |
| `step.capacitance_keys(electrodes) -> dict` (in `zeroheliumkit.freefem.step`) | the `C_<row>_<column>` key of each electrode pair; `ValueError` if two pairs share one |
| `read_freefem(run_dir) -> dict` | the same scalars from a finished run folder |
| `FFconfigurator(config_file, dielectric_constants, ff_polynomial, extract_opt, msh_refinements=None, adaptation_config=None, workdir=None, overwrite=False)` | writes `freefem.yaml` for a mesh; `.output_file` |
| `ExtractConfig(name, quantity, plane, coordinate1, coordinate2, coordinate3)` | a field to save: `quantity` in `phi`, `Ex`, `Ey`, `Ez`; `plane` in `xy`, `xz`, `yz`; `coordinate1/2 = (start, stop, num)`; `coordinate3` the plane position(s), or a helium curvature config |
| `MeshAdaptationConfig(anisotropy, n_adapt, err_target, hmin, hmax, save_mesh)` | FreeFEM mesh adaptation |
| `FreeFEM(config_file, overwrite=None)` | generates the `.edp` scripts (one per electrode); `await .run(cores=...)` in notebooks, `.run_sync(cores=...)` in scripts |
| `FreeFemResultParser(run_dir or metadata.yaml)` | `.get_capacitance_matrix()`, `.load_data(results_dir, name)`, `.get_coupling_constants(slice_value)`, `.print_table()` |
| `HeliumSurfaceFreeFEM(fem_config, save_edp=False)` | helium surface displacement on a `GMSHmaker2D` mesh: `.run_pyfreefem()`, `.get_code_config(...)`, `.plot_results(...)` |
| `FreeFemError` | a FreeFem++ run failed; the message names the log and quotes its end |

### 6.4 Palace (`zeroheliumkit.palace`, extra `[palace]`)

| Name | Does |
|---|---|
| `solve_palace(mesh, config, workdir, *, overwrite=False, np=None, nt=None, launcher=None, launcher_args=None, executable=None, timeout=None, quiet=False) -> dict` | the Palace step: checks the config, writes `palace.json`, runs Palace, returns scalars |
| `read_palace(run_dir) -> dict` | Eigenmode: `n_modes`, `f_<m>`, `Q_<m>`, `Q_ext_<port>_<m>`, `kappa_ext_<port>_<m>`, `p_elec_<label>_<m>`, `p_mag_<label>_<m>`; Driven: `n_freq`, `f_min`, `f_max` |
| `load_table(run_dir, name)` | a `postpro` CSV (`"eig"`, `"port-S"`, `"domain-E"`, ...) as a polars DataFrame |
| `palace_template(kind, path=None)` | a commented starting config, `"eigenmode"` or `"driven"` (optionally written to `path`) |
| `palace_groups(mesh)` | the mesh's physical groups: `{"volumes": {...}, "surfaces": {...}}` |
| `check_palace(config, mesh, executable=None)` | checks names against the mesh and the config against the installed Palace's schema; returns the config with numbers; raises `PalaceConfigError` listing every problem |
| `write_palace_schema(directory)` | Palace's JSON Schema (names allowed) for editor autocompletion of YAML configs |
| `run_palace(config_file, *, log_file, np, nt, launcher, launcher_args, executable, timeout, quiet, dry_run, workdir)` | runs Palace on a written `palace.json` |
| `detect_palace()`, `default_np()` | the `palace` launcher found; default MPI processes (available cores − 2) |
| `PalaceError`, `PalaceConfigError` | a run failed (log path and Palace's message) / a config has problems |
| `PalaceRunner`, `PalaceConfig`, `ProblemConfig`, ... † | the dataclass configs; deprecated, removed in 0.8.0 |

### 6.5 Analysis (`zeroheliumkit.analysis`, core install)

| Name | Does |
|---|---|
| `CouplingConstants(x, y, data)` | potentials on a grid, one array per electrode at 1 V |
| `FieldAnalyzer(coupling_constants)` | `.set_voltages({...})`, `.get_data(slice)`, `.get_gradient(axis, slice)`, `.plot2D_data()`, `.plot2D_gradient()`, `.plot2D_vectorfield()`, `.plot1D_data(slice)`, `.plot_along_path(...)` |

### 6.6 Steps for pipelines (`zeroheliumkit.sim`)

`design`, `gmsh_mesh`, `freefem_solve`, `freefem_results`, `palace_solve`, `palace_results`; see
[4.7](#47-zeroheliumkitsim-and-pipeline-tools). Also `design_fingerprint`, `tool_versions` and
`layout_backend`:

| Name | Does |
|---|---|
| `build(builder, params, *, root=None) -> layout` | calls a builder (`"module:function"` or `"file.py:function"`, relative to `root`); errors name it |
| `write_gds(layout, path, layer_map, top_cell, *, flatten=False, cell_names=None)` | byte-identical GDS; one subcell per placement; unmapped layer: `ValueError`; existing file: `FileExistsError`; names breaking `cell_names`: `ValueError` listing them |
| `cell_names(layout, top_cell, *, flatten=False) -> [name]` | the cell names `write_gds` writes, in write order |
| `preview(layout, path, labels=None)` | a PNG, labels `{text: (x, y)}` |
| `anchors(layout) -> {name: (x, y)}` | placements prefixed `"<namespace>/"` |
| `footprint(layout, margin=0, mode="bbox", layers=None) -> [polygon]` | `bbox`, `hull` or `exact` |
| `place(layout, anchor, at, rot=0, mirror=False, namespace="")` | mirror, rotate about the anchor, move it onto `at` |
| `compose(frame, placed, top_cell)` | one die; duplicate namespaces raise |
| `check(layout, layer_map, rules) -> [violation]` | `{rule, layer, value, limit, location}`; see [3.7](#37-layouts-dies-and-tapeouts) |
| `diff(gds_a, gds_b, path_png=None) -> {"layer/datatype": µm²}` | XOR area per GDS layer |
| `usable_area(frame) -> [ring]` | the first ring the outside, further rings holes |
| `versions() -> {name: version}` | python, ZHK, its git commit, gdstk, shapely, GEOS, numpy; runs no program |

The same functions are in `zeroheliumkit.design.layout`, `.frames` and `.checks`; also
`text_label(text, layer, height, at, anchor="center")` and `frame(...)`.

### 6.7 Other

| Name | Does |
|---|---|
| `zeroheliumkit.tool_versions(*tools, freefem_path=None, palace_path=None, git_status=False)` | versions of Python, ZHK (+ git commit), gdstk, shapely, GEOS, numpy, gmsh, FreeFem++, Palace |
| `zeroheliumkit.physics.resonator_calc.CPW_params`, `CPW_conductorbacked` | analytic CPW parameters (impedance, effective permittivity, L and C per length) |
| `zeroheliumkit.physics.constants` | physical constants |

---

## 7. Migrating from 0.6.1

0.7.0 keeps old code working: old module paths and renamed arguments still work with a
`FutureWarning`, and pickles saved by older versions load. The old names will be removed in
0.8.0, so update when convenient.

**Module paths** (class and function names are unchanged):

| 0.6.1 | 0.7.0 |
|---|---|
| `zeroheliumkit.src` | `zeroheliumkit.design` |
| `zeroheliumkit.helpers` | `zeroheliumkit.physics` |
| `zeroheliumkit.fem.gmsher` | `zeroheliumkit.mesh` (`GMSHmaker`, settings) |
| `zeroheliumkit.fem.heliumsurface` | `zeroheliumkit.mesh` (`GMSHmaker2D`) and `zeroheliumkit.freefem` (`HeliumSurfaceFreeFEM`) |
| `zeroheliumkit.fem.freefemer` | `zeroheliumkit.freefem` (`FFconfigurator`, `ExtractConfig`, `FreeFEM`) |
| `zeroheliumkit.fem.fieldreader` | `zeroheliumkit.freefem` (`FreeFemResultParser`) and `zeroheliumkit.analysis` (`FieldAnalyzer`) |
| `zeroheliumkit.fem.palacer` | `zeroheliumkit.palace` |

After updating, reinstall the editable package once: `pip install -e ".[all]"`. The simulation
parts are now extras ([1](#1-installation)).

**Renamed:** `PMCSetting` → `PMCSettings`; `GMSHmaker2D(electode_config=...)` →
`electrode_config=`.

**Run folders.** Pass `workdir=` (and `name=`) instead of `save={"dir": ..., "filename": ...}`:

```text
# 0.6.1                                              # 0.7.0
GMSHmaker(..., save={"dir": "dump", "filename": "d"})   GMSHmaker(..., workdir="study/mesh", name="d")
FFconfigurator(config_file="dump/d.yaml", ...)       FFconfigurator(config_file="study/mesh/d.yaml", workdir="study/run1", ...)
await FreeFEM("dump/d.yaml").run(cores=4)            FreeFEM(ffc.output_file).run_sync(cores=4)    # or await .run()
```

Without `workdir`, GMSHmaker still writes into `./dump` and FFconfigurator still merges into the
mesh YAML, with a deprecation warning. With `workdir`, existing outputs raise `FileExistsError`
unless `overwrite=True`. FreeFEM now runs in the run folder and its `.edp` files use relative
paths, so results no longer depend on the notebook's working directory.

**Behaviour changes to know about:**

- `GMSHmaker` no longer modifies the settings objects passed to it.
- Physical volume ids follow the order of `extrude` (they used to depend on Python's string
  hashing, so they could differ between sessions). Use names, or read the ids from the mesh YAML,
  rather than hard-coding numbers.
- `PECSettings` needs exactly one of `indices` and `at`.
- gmsh no longer reads `~/.gmshrc`.
- Palace: dict configs with names replace the dataclasses and `PalaceRunner` (deprecated, removed
  in 0.8.0). `PalaceRunner.run` now waits for Palace instead of opening a Terminal window.
- GDS: `export_gds(filename, exclude, ...)` takes the layers *not* to export; GDS layer numbers
  come from each layer's `gds_spec` ([3.1.6](#316-import-and-export)). Reading a GDS file:
  `Reader_GDS(file).extract_geometries(cell, registry)`. New: `write_gds` for reproducible files
  with a strict layer map.
- Mesh configs: the section with `dim` and `fields` is now `gmsh` (it was `mesh`, so a study
  config read `mesh.mesh.dim`). `mesh` still works, with a FutureWarning.
- Mesh YAML: `savedir` is written only without `workdir` (the deprecated `./dump` and `save=`
  modes).
- `design_fingerprint` now also covers the project files a builder imports, keyed
  `root:<path>` ([3.6](#36-studies-designs-from-builder-functions)), so every fingerprint changes
  once: a pipeline tool recomputes cached designs one time after upgrading.
- `tool_versions()` also reports gdstk, shapely, GEOS and numpy. `zeroheliumkit_git` is read from
  the `.git` files without running `git`, so it no longer ends in `-dirty`; pass
  `git_status=True` for that.

**New in 0.7.0:** builders given by file (`"designs/X/design.py:build"`), a project root `_root`,
`design_fingerprint`, `design.gds` from the design step, `write_gds` with a strict layer map and
an optional cell-name policy, and layouts and dies for tapeouts (`zeroheliumkit.sim.layout_backend`:
place designs on a frame, check, write one GDS file per die, compare dies;
[3.7](#37-layouts-dies-and-tapeouts)), `root:` and glob entries in `fingerprint_files`, the mesh
size controls `size_factor` / `size_min` / `size_max`, and quiet steps (no progress bar off a
terminal, status messages on the `zeroheliumkit` logger).

---

## 8. Troubleshooting

**Installation and imports**

| Message | Cause and fix |
|---|---|
| `zeroheliumkit.mesh needs the optional package 'gmsh'` | install the extra it names: `pip install -e ".[mesh]"` (or `[all]`) |
| `FutureWarning: '...' was renamed to '...'` | an old import path or argument name; see [7](#7-migrating-from-061) |
| `FreeFem++ not found ...` / `Palace not found ...` | put it on `PATH`, set `PALACE_PATH`, or pass `freefem_path=` / `executable=`; `zhk.tool_versions()` shows what is found |

**Design to mesh**

| Message | Cause and fix |
|---|---|
| `the design has no layer 'x' (layers: ...)` | a misspelled layer name in a config or settings |
| `... names layer 'x', so GMSHmaker needs design=` | settings with layer names need `GMSHmaker(..., design=d)` |
| `the design has no anchor 'x' (anchors: ...)` | a misspelled anchor label, or the anchor was removed (e.g. by `append(..., remove_anchor=True)`) |
| `anchor 'x' at (x, y) is not inside any polygon` | the anchor is outside the layer's polygons or exactly on an edge; move it inside |
| `electrodes 'a' and 'b' are the same polygon` | two electrodes touch or overlap in this design; change the design, or make them one electrode |
| warning `N polygon(s) of their layer belong to no electrode, at (x, y)` | that metal is meshed but floating; add it to an electrode if it should have a voltage |
| `give exactly one of 'indices' or 'at'` | a `PECSettings` / `pecs` entry with both or neither |
| `FileExistsError` | the folder has outputs of an earlier run: `overwrite=True` or a new folder |
| low `min_quality` in the summary, or a very large mesh | add Box/Distance fields near the small features and coarsen elsewhere ([5.4](#54-refine-the-mesh-where-it-matters)) |

**FreeFEM**

| Message | Cause and fix |
|---|---|
| `ValueError: electrode pairs (...) and (...) both give the result key 'C_...'` | two electrode pairs would share a `C_<row>_<column>` key; rename an electrode, e.g. without `_` |
| `ValueError: dielectric_constants has no value for METAL ...` | every physical volume needs a constant, metal included; the message lists the mesh's volumes, and names that are not volumes (often a misspelling) |
| `ValueError: extract name 'phi_xy': use letters and digits only ...` | extract names become FreeFEM variables: letters and digits, starting with a letter, and not a name FreeFEM or the scripts already use; the message suggests one |
| `FreeFemError` with another message | the log it names (`logs/ff_<electrode>.log`) has FreeFEM's output; run that `.edp` by hand from the run folder to debug |
| capacitances differ from expectations by a sign | see the sign convention in [4.4](#44-units-and-conventions) |
| a notebook cell `await run.run()` fails outside Jupyter | use `run_sync()` in scripts |

**Palace**

| Message | Cause and fix |
|---|---|
| `PalaceConfigError` | the listed problems, each with its place in the config: unknown group names, schema errors, a `Solver` block that does not match `Problem.Type` |
| `PalaceError ... Verification failed: ...` | Palace rejected the config or mesh at run time; the message quotes Palace and names `logs/palace.log` |
| warning `mesh faces with no associated boundary element` | outer faces of the mesh have no boundary condition in the config; Palace adds boundary elements for them and continues with its default. Give them a boundary (`PEC`, `Absorbing`, ...) if they should have one |
| MPI errors at start | check `mpirun` belongs to the MPI Palace was built with; `launcher=` / `launcher_args=` to change it |

**gmsh adaptive meshing (experimental).** `automatic_mesh_size_field: {enabled: true}` uses gmsh's
AutomaticMeshSizeField, which needs a gmsh built with p4est ([gmsh_build.md](gmsh_build.md)). With
the current build it works only once per process (a second meshing aborts) and writes debug files
into the working directory. It is off by default and will be reworked with a newer gmsh.
