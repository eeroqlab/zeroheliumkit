'''
    created by Niyaz B / October 10th, 2022
    for additional functionality look here:
    gmsh python API https://gitlab.onelab.info/gmsh/gmsh/-/tree/master
    some other examples http://jsdokken.com/src/tutorial_gmsh.html
    requirements:
    pip install gmsh
'''

import gmsh
import sys, os, yaml, warnings, copy, logging
import numpy as np

from shapely import Polygon, MultiPolygon, LineString, MultiLineString, Point, get_coordinates, point_on_surface
from alive_progress import alive_it
from dataclasses import dataclass, field, fields, asdict
from collections.abc import Mapping
from tabulate import tabulate
from pathlib import Path

from ..design import Layer, Anchor, MultiAnchor
from ..design.importing import Reader_Pickle
from ..design.utils import polygon_containing
from .session import start_gmsh_session, end_gmsh_session, write_geo_unrolled
from .._workdir import check_overwrite, warn_cwd_fallback, relative_posix
from ..provenance import tool_versions

logger = logging.getLogger(__name__)
from .._legacy import renamed_attribute

EPS = 1e-6


#---------------------------------------------
# some useful functions

def flatten(l):
    return [item for sublist in l for item in sublist]

def make_group(i: int):
    return {'group_id': i, 'tags': []}

def ensure_polygon_list(geometry: Polygon | MultiPolygon):
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    else:
        return [geometry]

def ensure_linestring_list(geometry: LineString | MultiLineString):
    if isinstance(geometry, MultiLineString):
        return list(geometry.geoms)
    else:
        return [geometry]

def custom_dict_factory(data):
    """
    A custom dict_factory to exclude 'geometry' attributes.
    """
    return {k: v for (k, v) in data if k != "geometry"}


def load_design(design):
    """
    The design to mesh: a Structure/Entity or a dict of layers as is, a ``.pickle`` path
    (written by ``Structure.export_pickle``) loaded into a dict of layers.
    """
    if isinstance(design, (str, Path)):
        path = Path(design)
        if not path.is_file():
            raise FileNotFoundError(f"design file not found: {path}")
        layers = Reader_Pickle(str(path)).geometries
        if not layers:
            raise ValueError(f"could not read a design from {path}")
        return layers
    return design


def design_layers(design) -> list[str]:
    """The layer names of a design (Structure/Entity or dict of layers)."""
    if isinstance(design, Mapping):
        return [k for k, v in design.items() if isinstance(v, (Layer, Polygon, MultiPolygon))]
    return list(getattr(design, "layers", []))


def design_polygons(design, layer: str):
    """The polygons of a design's layer."""
    if layer not in design_layers(design):
        raise KeyError(f"the design has no layer {layer!r} (layers: "
                       f"{', '.join(design_layers(design)) or 'none'})")
    item = design[layer] if isinstance(design, Mapping) else getattr(design, layer)
    return item.polygons if hasattr(item, "polygons") else item


def design_lines(design, name: str):
    """``"skeletone"``: the design's skeleton lines; a layer name: the outlines of its polygons."""
    if name == "skeletone":
        skeletone = (design.get("skeletone") if isinstance(design, Mapping)
                     else getattr(design, "skeletone", None))
        if skeletone is None:
            raise KeyError("the design has no skeletone")
        return skeletone.lines
    return design_polygons(design, name).boundary


def design_anchors(design) -> MultiAnchor | None:
    """The design's anchors (None if it has none)."""
    return design.get("anchors") if isinstance(design, Mapping) else getattr(design, "anchors", None)


def mesh_summary(dim: int) -> dict:
    """
    Size of the current gmsh mesh: node and element counts, the shortest and longest element
    edge, and the worst element quality (minSICN: 1 is ideal, <= 0 is an inverted element).
    """
    _, tags, _ = gmsh.model.mesh.getElements(dim)
    tags = np.concatenate(tags) if tags else np.array([], dtype=np.uint64)
    summary = {"n_nodes": int(len(gmsh.model.mesh.getNodes()[0])), "n_elements": int(len(tags))}
    if len(tags):
        summary["min_size"] = float(gmsh.model.mesh.getElementQualities(tags, "minEdge").min())
        summary["max_size"] = float(gmsh.model.mesh.getElementQualities(tags, "maxEdge").max())
        summary["min_quality"] = float(gmsh.model.mesh.getElementQualities(tags, "minSICN").min())
    return summary


#---------------------------------------------
# gmsh configuration dataclasses

@dataclass
class ExtrudeSettings:
    """
    Settings for the extrusion process.

    Args:
        geometry (str | Polygon | MultiPolygon | Layer): Geometry to be extruded, or the name of a
            layer of the design given to GMSHmaker.
        z (float): Z-coordinate or position of the layer.
        d (float): Thickness of the layer.
        physical_name (str): Physical name associated with the layer.
        cut (tuple, optional): Tuple specifying the volumes which will be cut from the main volume.
            Defaults to None.
        forConstruction (bool, optional): Flag indicating if the layer is for construction purposes. Defaults to False.
    """
    geometry: str | Polygon | MultiPolygon | Layer
    z_base: float = 0.0
    height: float = 1.0
    physical_name: str = "DIELECTRIC"
    cut: tuple[str] = None
    forConstruction: bool = False

    def __post_init__(self):
        if isinstance(self.geometry, Layer):
            self.geometry = self.geometry.polygons


@dataclass
class SurfaceSettings:
    """
    Settings for defining additional surfaces on the volumes.

    Args:
        geometry (str | Polygon | MultiPolygon | Layer): Geometry of the surface, or the name of a
            layer of the design given to GMSHmaker.
        z (float): Z-coordinate of the surface.
        index (list[int], optional): List of polygon indices associated with the surface. Defaults to an empty list. Not user defined.
    """
    geometry: str | Polygon | MultiPolygon | Layer
    z: float
    index: list[int] = field(init=False, default_factory=list)

    def __post_init__(self):
        if isinstance(self.geometry, Layer):
            self.geometry = self.geometry.polygons


@dataclass
class PECSettings:
    """
    Settings for defining Perfect Electric Conductor (PEC) boundaries: the electrodes.

    The electrode's polygons are chosen from ``geometry`` either by their index (``indices``) or
    by anchors inside them (``at``), exactly one of the two. Anchors move with the design, so
    ``at`` keeps pointing at the same electrode when a design change reorders the polygons.

    Args:
        geometry (str | Polygon | MultiPolygon | Layer): The layer (or its polygons) the electrode
            is in; a layer name refers to the design given to GMSHmaker.
        indices (list[int], optional): Indices of the electrode's polygons in ``geometry``.
        volume (ExtrudeSettings, optional): Volume identifier associated with the PEC boundary. Defaults to None.
        z (float, optional): Z-coordinate of the PEC boundary. Defaults to None.
        linked_to (str, optional): Identifier of another entity this PEC boundary is linked to. Defaults to None.
        at (list, optional): Anchors inside the electrode's polygons: anchor labels (looked up in
            the anchors of the design given to GMSHmaker), Anchor objects or (x, y) points. A
            single one may be given without a list.
        group_id (int, optional): Group ID for the PEC boundary. Automatically assigned. Not user defined.
        tags (list[int], optional): List of tags associated with the PEC boundary. Automatically assigned. Not user defined.
        prepared_polygons (list[Polygon], optional): The electrode's polygons. Automatically assigned
            (when created, or by GMSHmaker if they depend on the design). Not user defined.
        markers (list[str], optional): The anchor (or index) that selected each prepared polygon. Automatically assigned. Not user defined.
    """
    geometry: str | Polygon | MultiPolygon | Layer
    indices: list[int] = None
    volume: ExtrudeSettings = None
    z: float = None
    linked_to: str = None
    at: list = None
    group_id: int = field(init=False, default_factory=int)
    tags: list[int] = field(init=False, default_factory=list)
    prepared_polygons: list[Polygon] = field(init=False, default_factory=list)
    markers: list[str] = field(init=False, default_factory=list)

    def __post_init__(self):
        if isinstance(self.geometry, Layer):
            self.geometry = self.geometry.polygons
        if (self.z is not None) and (self.volume is not None):
            raise ValueError("PECSettings: Only one of 'z' or 'volume' should be provided initially.")
        if (self.indices is None) == (self.at is None):
            raise ValueError("PECSettings: give exactly one of 'indices' or 'at'.")
        if not isinstance(self.geometry, (str, Polygon, MultiPolygon)):
            raise TypeError("PECSettings: 'geometry' must be a layer name, Polygon or MultiPolygon.")
        if self.at is not None and not (isinstance(self.at, (list, tuple)) and not _is_xy(self.at)):
            self.at = [self.at]
        if self.volume:
            self.z = self.volume.z_base + self.volume.height/2  # center z-coordinate of the volume
        if not self.needs_design:
            self.select()

    @property
    def needs_design(self) -> bool:
        """Whether choosing the polygons needs the design (a layer name or anchor labels)."""
        return isinstance(self.geometry, str) or any(isinstance(m, str) for m in self.at or [])

    def select(self, anchors: MultiAnchor = None) -> None:
        """Chooses the electrode's polygons from ``geometry`` (polygons, not a layer name)."""
        polygons = list(self.geometry.geoms) if isinstance(self.geometry, MultiPolygon) else [self.geometry]
        self.prepared_polygons, self.markers = [], []
        if self.indices is not None:
            for id in self.indices:
                self.prepared_polygons.append(polygons[id] if isinstance(self.geometry, MultiPolygon)
                                              else self.geometry)
                self.markers.append(f"index {id}")
            return
        for marker in self.at:
            label, point = _anchor_point(marker, anchors)
            poly = polygon_containing(self.geometry, point)
            if poly is None:
                raise ValueError(f"PECSettings: anchor {label} at ({point.x:g}, {point.y:g}) is "
                                 f"not inside any polygon of the layer (outside it, or on an edge)")
            if not any(poly.equals(p) for p in self.prepared_polygons):
                self.prepared_polygons.append(poly)
                self.markers.append(label)


def _anchor_point(marker, anchors: MultiAnchor = None) -> tuple:
    if isinstance(marker, str):
        if anchors is None:
            raise ValueError(f"PECSettings: anchor '{marker}' is given by label, so GMSHmaker "
                             f"needs design= (with anchors) to look it up")
        if not anchors.has_label(marker):
            raise ValueError(f"PECSettings: the design has no anchor '{marker}' "
                             f"(anchors: {', '.join(map(str, anchors.labels)) or 'none'})")
        return f"'{marker}'", anchors[marker].point
    if isinstance(marker, Anchor):
        return f"'{marker.label}'", marker.point
    point = marker if isinstance(marker, Point) else Point(*marker)
    return f"({point.x:g}, {point.y:g})", point


def _is_xy(value) -> bool:
    """A single (x, y) point rather than a list of markers."""
    return len(value) == 2 and all(isinstance(v, (int, float)) for v in value)


def _linked(pecs: dict, a: str, b: str) -> bool:
    la, lb = pecs[a].linked_to, pecs[b].linked_to
    return la == b or lb == a or (la is not None and la == lb)


def check_electrodes(pecs: dict) -> None:
    """
    Checks the electrodes chosen with anchors (``PECSettings.at``) on the same layer and height:
    two electrodes in one polygon (e.g. a longer gate now touching its neighbour) is an error;
    polygons of the layer that no electrode uses (e.g. an electrode split in two) give a warning.
    """
    groups = {}
    for name, pec in pecs.items():
        if pec.at is not None:
            groups.setdefault((id(pec.geometry), pec.z, id(pec.volume)), []).append(name)
    for names in groups.values():
        seen = []  # (electrode, anchor, polygon)
        for name in names:
            pec = pecs[name]
            for poly, marker in zip(pec.prepared_polygons, pec.markers):
                for other, other_marker, other_poly in seen:
                    if other != name and not _linked(pecs, name, other) and poly.equals(other_poly):
                        raise ValueError(
                            f"electrodes '{other}' (anchor {other_marker}) and '{name}' (anchor "
                            f"{marker}) are the same polygon: they touch or overlap in the design")
                seen.append((name, marker, poly))
        geometry = pecs[names[0]].geometry
        polygons = list(geometry.geoms) if isinstance(geometry, MultiPolygon) else [geometry]
        unused = [p for p in polygons if not any(p.equals(poly) for _, _, poly in seen)]
        if unused:
            spots = ", ".join(f"({p.x:g}, {p.y:g})" for p in map(point_on_surface, unused))
            warnings.warn(f"electrodes {', '.join(names)}: {len(unused)} polygon(s) of their layer "
                          f"belong to no electrode, at {spots}", stacklevel=3)


@dataclass
class PMCSettings:
    volume: str
    magnet_axis: list[int]
    normals: list[tuple] = field(init=False, default_factory=list)
    surface_currents: list[tuple] = field(init=False, default_factory=list)

    def __post_init__(self):
        if isinstance(self.magnet_axis, list):
            self.magnet_axis = np.asarray(self.magnet_axis)
        self.normals = []
        self.surface_currents = []



@dataclass
class AutomaticMeshSizeFieldSettings:
    """
    Settings for the p4est/Hxt AutomaticMeshSizeField adaptive refinement pass.

    When enabled, a coarse reference mesh is generated first (controlled by
    `ref_clscale`), then Gmsh's AutomaticMeshSizeField computes a p4est
    octree size field from that reference mesh's curvature/feature data.
    That field is then combined with any Box/Distance fields already
    configured and used as the background field for the real mesh.

    Requires a Gmsh build with p4est enabled -- see the module-level NOTE
    at the top of this file. If p4est isn't available, `gmsh.model.mesh.field.add`
    will raise ("Unknown field type") when this is turned on.

    Args:
        enabled (bool): turn the p4est/Hxt adaptive pass on. Defaults to False,
            No behavior change for existing users of GMSHmaker.
        ref_clscale (float): global element size scale used for the coarse
            reference mesh. Smaller = finer reference mesh = more feature data for the size field to work
            with, at the cost of a slower reference-mesh pass. Defaults to 0.2.
        nPointsPerCircle (int): node density around curved features; higher
            = finer resolution on curves. Defaults to 20.
        nPointsPerGap (int): controls how finely narrow gaps between features
            get resolved. Defaults to 25.
        gradation (float): how fast element size is allowed to grow moving
            away from a fine region. Close to 1.0 = gradual/smooth
            transitions (more elements); higher = allows abrupt jumps to
            coarser elements (fewer elements). Defaults to 1.1.
        hBulk (float): target element size for open/background regions far
            from any feature. -1 leaves it to Gmsh's automatic choice.
        hMin (float): hard floor on element size. -1 leaves it automatic.
        hMax (float): hard ceiling on element size. -1 leaves it automatic.
        use_hxt_3d (bool): if True and meshing in 3D, sets
            Mesh.Algorithm3D = 10 (Hxt) for the reference-mesh pass.
            Defaults to True.
    """
    enabled: bool = False
    ref_clscale: float = 0.2
    nPointsPerCircle: int = 20
    nPointsPerGap: int = 25
    gradation: float = 1.1
    hBulk: float = -1
    hMin: float = -1
    hMax: float = -1
    use_hxt_3d: bool = True

@dataclass
class MeshSettings:
    """
    Mesh settings: dimension, size fields and global size controls.

    Args:
        size_factor (float): Scales every element size (gmsh ``Mesh.MeshSizeFactor``): 0.5 gives
            elements half as large everywhere, fields included. Defaults to 1.
        size_min (float): No element smaller than this (``Mesh.MeshSizeMin``). Defaults to 0.
        size_max (float): No element larger than this (``Mesh.MeshSizeMax``). Defaults to 1e22
            (gmsh's default: no limit).
    """
    dim: int = 3
    fields: dict = field(default_factory=dict)
    automatic_mesh_size_field: AutomaticMeshSizeFieldSettings = field(default_factory=AutomaticMeshSizeFieldSettings)
    size_factor: float = 1.0
    size_min: float = 0.0
    size_max: float = 1e22

    def __post_init__(self):
        if not self.size_factor > 0:
            raise ValueError(f"size_factor must be > 0, got {self.size_factor}")
        if not self.size_min >= 0:
            raise ValueError(f"size_min must be >= 0, got {self.size_min}")
        if not self.size_max > self.size_min:
            raise ValueError(f"size_max ({self.size_max}) must be larger than size_min ({self.size_min})")


@dataclass
class BoxFieldMeshSettings:
    Thickness: float
    VIn: float
    VOut: float
    box: list[float]  # [XMin, XMax, YMin, YMax, ZMin, ZMax]

@dataclass
class DistanceFieldMeshSettings:
    """
    A distance (threshold) mesh field around lines.

    Args:
        geometry (str | LineString | MultiLineString): The lines; ``"skeletone"`` (the design's
            skeleton) or a layer name (its outlines) refer to the design given to GMSHmaker.
    """
    geometry: str | LineString | MultiLineString
    base_z: float
    sampling: int
    SizeMin: float
    SizeMax: float
    DistMin: float
    DistMax: float

    def __post_init__(self):
        self.lines = None if isinstance(self.geometry, str) else ensure_linestring_list(self.geometry)

@dataclass
class FixedFieldMeshSettings:
    #TODO: to be implemented
    pass


@dataclass
class BuildPlan:
    build_1: list[str] = field(default_factory=list)
    build_2: list[str] = field(default_factory=list)
    build_3: list[tuple[str, list]] = field(default_factory=list)
    build_4: list[tuple[str, list]] = field(default_factory=list)


def resolve_settings(design, extrude: dict, surfaces: dict = None, pecs: dict = None,
                     mesh: "MeshSettings" = None) -> None:
    """
    Replaces layer names in the settings by the design's polygons (lines for distance fields) and
    chooses the electrodes' polygons, in place. ``design`` may be None if no setting names a layer
    or an anchor label.
    """
    def polygons(kind: str, name: str, layer: str):
        if design is None:
            raise ValueError(f"{kind} '{name}' names layer '{layer}', so GMSHmaker needs design=")
        return design_polygons(design, layer)

    for name, s in extrude.items():
        if isinstance(s.geometry, str):
            s.geometry = polygons("ExtrudeSettings", name, s.geometry)
    for name, s in (surfaces or {}).items():
        if isinstance(s.geometry, str):
            s.geometry = polygons("SurfaceSettings", name, s.geometry)
    for name, s in (pecs or {}).items():
        if s.needs_design:
            if isinstance(s.geometry, str):
                s.geometry = polygons("PECSettings", name, s.geometry)
            s.select(design_anchors(design) if design is not None else None)
    for kind, configs in (mesh.fields.items() if mesh is not None else []):
        for s in configs:
            if isinstance(getattr(s, "geometry", None), str):
                if design is None:
                    raise ValueError(f"{kind} mesh field lines '{s.geometry}' need design=")
                s.geometry = design_lines(design, s.geometry)
                s.lines = ensure_linestring_list(s.geometry)


def settings_record(extrude: dict, surfaces: dict = None, pecs: dict = None, pmcs: dict = None,
                    mesh: "MeshSettings" = None) -> dict:
    """
    The settings as plain data for the mesh YAML: layer names as given (``layer``/``lines``;
    None where geometry was given directly), volumes by their extrude name, anchors by label.
    """
    volume_names = {id(v): k for k, v in extrude.items()}

    def value(v):
        if isinstance(v, ExtrudeSettings):
            return volume_names.get(id(v))
        if isinstance(v, Anchor):
            return v.label
        if isinstance(v, Point):
            return [v.x, v.y]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [value(x) for x in v]
        if isinstance(v, dict):
            return {k: value(x) for k, x in v.items()}
        if hasattr(v, "__dataclass_fields__"):
            return record(v)
        return v

    def record(obj):
        out = {}
        for f in fields(obj):
            if not f.init:
                continue
            v = getattr(obj, f.name)
            if f.name == "geometry":
                key = "lines" if isinstance(obj, DistanceFieldMeshSettings) else "layer"
                out[key] = v if isinstance(v, str) else None
            else:
                out[f.name] = value(v)
        if isinstance(obj, PECSettings) and obj.volume is not None:
            out["z"] = None  # computed from the volume; giving both is an error
        return out

    return {"extrude": {k: record(v) for k, v in extrude.items()},
            "surfaces": {k: record(v) for k, v in (surfaces or {}).items()},
            "pecs": {k: record(v) for k, v in (pecs or {}).items()},
            "pmcs": {k: record(v) for k, v in (pmcs or {}).items()},
            "mesh_settings": record(mesh) if mesh is not None else None}


#---------------------------------------------
# MAIN class, which constructs 3D geometry and mesh

class GMSHmaker():
    """
    GMSHmaker class constructs 3D geometry and mesh using GMSH Python API.
    
    Args:
        layout (Structure | Entity): geometry design
        extrude_config (dict): configuration for extruding 2D polygons into 3D volumes
        electrodes_config (dict): configuration for defining physical surfaces for electrodes
        mesh_params (tuple): parameters for mesh generation
        additional_surfaces (dict, optional): additional surfaces to be included in the geometry. Defaults to None.
        save (dict, optional): deprecated, use ``workdir`` and ``name``. ``{"dir": workdir, "filename": name}``.
        workdir (str | Path, optional): run folder. Writes ``<workdir>/<name>.yaml``,
            ``<workdir>/geo/<name>.msh`` / ``.geo_unrolled`` and the gmsh messages to
            ``<workdir>/logs/gmsh_<name>.log``, and nothing else. If omitted, writes into
            ``./dump`` (deprecated).
        name (str, optional): base name of the written files. Defaults to "device".
        overwrite (bool, optional): write over existing outputs. If False, existing outputs raise
            FileExistsError. Defaults to False with ``workdir``, True with ``save`` or no workdir
            (the pre-0.7.0 behaviour).
        design (Structure | Entity | dict | str | Path, optional): The design, or a ``.pickle`` of
            it. Needed when settings name layers (``ExtrudeSettings("wafer", ...)``), anchors
            (``PECSettings(..., at="gate")``) or ``"skeletone"`` instead of giving geometry.
    """

    def __init__(self,
                 extrude: ExtrudeSettings,
                 surfaces: SurfaceSettings=None,
                 pecs: PECSettings=None,
                 pmcs: PMCSettings=None,
                 mesh: MeshSettings=None,
                 save: dict=None,
                 open_gmsh: bool=False,
                 debug_mode: bool=False,
                 workdir: str | Path=None,
                 name: str="device",
                 overwrite: bool=None,
                 design=None,
                 progress: bool=None):
        
        # work on copies: the build fills in tags and group ids, and the caller's settings must
        # not change (one deepcopy keeps links such as PECSettings.volume -> ExtrudeSettings)
        self.given = (extrude, surfaces, pecs, pmcs, mesh)  # recorded in <name>.yaml
        self.extrude, self.surfaces, self.pecs, self.pmcs, self.mesh = \
            copy.deepcopy((extrude, surfaces, pecs, pmcs, mesh))
        resolve_settings(load_design(design) if design is not None else None,
                         self.extrude, self.surfaces, self.pecs, self.mesh)
        if self.pecs:
            check_electrodes(self.pecs)
        self.summary = {}
        # the progress bar: only on an interactive terminal unless asked for (True) or off (False)
        self.progress = sys.stdout.isatty() if progress is None else bool(progress)

        self.settings_initialize()

        if save is not None:
            if workdir is not None:
                raise TypeError("GMSHmaker: pass workdir= and name=, or the deprecated save=, not both")
            warnings.warn("GMSHmaker(save={'dir': ..., 'filename': ...}) is deprecated; use "
                          "workdir=..., name=... (and overwrite=True to rerun into the same folder)",
                          FutureWarning, stacklevel=2)
            workdir, name = save["dir"], save.get("filename", name)
            legacy = True
        elif workdir is None:
            warn_cwd_fallback("GMSHmaker", "dump")
            workdir, legacy = "dump", True
        else:
            legacy = False

        self.workdir = Path(workdir)
        self.legacy_folder = legacy  # ./dump or save=: the YAML keeps the pre-0.7.0 'savedir'
        self.save = self.workdir / "geo" / name
        self.log_file = self.workdir / "logs" / f"gmsh_{name}.log"
        check_overwrite([self.workdir / f"{name}.yaml", self.save.with_suffix(".msh"),
                         self.save.with_suffix(".geo_unrolled"), self.log_file],
                        legacy if overwrite is None else overwrite)
        self.save.parent.mkdir(parents=True, exist_ok=True)
        
        self.open_gmsh = open_gmsh
        self.debug_mode = debug_mode

        self.make_mesh()


    def settings_initialize(self):
        """
        Initializes the settings for PECs, surfaces, and PMCs by clearing any existing tags and prepared polygons.
        """
        if self.pecs:
            for pec in self.pecs.values():
                pec.tags = []

        if self.surfaces:
            for surf in self.surfaces.values():
                surf.index = []

        if self.pmcs:
            for pmc in self.pmcs.values():
                pmc.normals = []
                pmc.surface_currents = []


    def make_mesh(self):
        """
        Creates the mesh using GMSH.

        Raises:
            e: Exception raised during mesh creation.
        """
        start_gmsh_session()
        gmsh.model.add("DFG 3D")
        gmsh.logger.start()  # independent of General.Terminal, so also with console output off

        if not self.debug_mode:
            self.disable_consoleOutput()
        
        try:
            vols = self.create_gmsh_objects()
            vols = self.fragmentation(vols)
            self.volume_tags = vols  # extrude name -> gmsh volume tags (after fragmentation)
            self.physicalVolumes = self.create_PhysicalVolumes(vols)
            if self.pecs:
                self.physicalSurfaces = self.create_PhysicalSurfaces()
            if self.pmcs:
                self.create_PhysicalSurfaces_for_pmcs()

            if self.mesh is not None:
                self.setup_mesh_fields()
                self.create_mesh(dim=self.mesh.dim)

            self.summary["n_physical_volumes"] = len(self.physicalVolumes)
            self.summary["n_physical_surfaces"] = len(getattr(self, "physicalSurfaces", {}))
            self.export_config()
            self.create_geo()
            
            if self.open_gmsh:
                self.launch_gmsh_gui()
        
        finally:
            self.write_log()
            end_gmsh_session()


    def write_log(self):
        """Writes the gmsh messages of this build to ``log_file`` (progress lines left out)."""
        messages = gmsh.logger.get()
        gmsh.logger.stop()
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.write_text("".join(m + "\n" for m in messages if not m.startswith("Progress:")))


    def build_gmsh_points(self, coordinates: list[tuple[float, float, float]], meshSize: float=0.0) -> list[int]:
        """
        Creates Gmsh points based on the given coordinates.

        Args:
            coordinates (list[tuple[float, float, float]]): List of (x, y, z) tuples defining the points.
            meshSize (float, optional): Mesh size at the points. Defaults to 0.0.

        Returns:
            list[int]: List of IDs of the created Gmsh points.
        """
        points = []
        for xyz in coordinates:
            p = gmsh.model.occ.addPoint(xyz[0], xyz[1], xyz[2], meshSize=meshSize)
            points.append(p)
        return points


    def build_gmsh_lines(self, point_ids: list[int], closed: bool) -> list[int]:
        """
        Creates Gmsh lines connecting the given point IDs.

        Args:
            point_ids (list[int]): List of Gmsh point IDs.
            closed (bool): Whether to close the loop (connect last point to first).

        Returns:
            list[int]: List of IDs of the created Gmsh lines.
        """
        lines = []
        for i in range(len(point_ids)-1):
            l = gmsh.model.occ.addLine(point_ids[i], point_ids[i+1])
            lines.append(l)
        if closed:
            closing_line = gmsh.model.occ.addLine(point_ids[-1], point_ids[0])
            lines.append(closing_line)
        return lines


    def build_gmsh_surface(self, base_polygon: Polygon, base_z: float) -> int:
        """
        Creates a Gmsh surface based on the given base_polygon and z-coordinate: one curve loop
        for the outline and one for each hole, so polygons with any number of holes need no
        slicing.

        Args:
            base_polygon (Polygon): Shapely polygon defining the shape of the surface.
            base_z (float): The z-coordinate of the surface.

        Returns:
            int: The ID of the created Gmsh surface.
        """
        loops = []
        for ring in [base_polygon.exterior, *base_polygon.interiors]:
            # OCC takes the holes as holes only if every ring runs the same way (shapely's own
            # convention, holes opposite to the outline, makes OCC add them to the face)
            coords = ring.coords[:-1] if ring.is_ccw else ring.coords[:0:-1]
            points = self.build_gmsh_points([(x, y, base_z) for x, y in coords])
            loops.append(gmsh.model.occ.addCurveLoop(self.build_gmsh_lines(points, closed=True)))
        return gmsh.model.occ.addPlaneSurface(loops)


    def build_gmsh_volume(self, base_polygon: Polygon, base_z: float, height: float):
        """
        Creates 3D gmsh Volume by extruding shapely Polygon.

        Args:
            base_polygon (Polygon): shapely Polygon
            base_z (float): staring z-coordinate
            height (float): height of the Volume

        Returns:
            gmsh Volume tag
        """

        surface_id = self.build_gmsh_surface(base_polygon, base_z)
        volume_dimTags = gmsh.model.occ.extrude([(2, surface_id)], 0, 0, height)
        
        surfaces = []
        for dim, tag in volume_dimTags:
            if dim == 2:
                surfaces.append(tag)
            elif dim == 3: 
                volume = (3, tag)
            else:
                warnings.warn("could not create extruded Polygon", stacklevel=2)
        
        return volume


    def build_gmsh_volumes_from_plan(
            self,
            plan: list[tuple],
            volume_registry: dict,
            plan_id: int,
            tool_registry: dict=None) -> dict:
        """
        Build multiple Gmsh volumes and register them in the volume registry.
        Populates predefined 'volumes' dict with gmsh 3D objects.
        3D object is created by extruding shapely Polygons.

        Args:
            plan (list): list of tuples with (gmsh layer name, cut_info)
            volume_registry (dict): volumes database
            plan_id (int): defines the construction logic
            tool_registry (dict, optional): volumes database for cutting tools. Defaults to None.

        Returns:
            dict: updated volume registry containing built Gmsh volume IDs.
        """
        
        for layer_name, cut_info in plan:
            config = self.extrude.get(layer_name)
            polygons = ensure_polygon_list(config.geometry)

            # Gather cutting entities (as (dim, tag) pairs) from registries if requested
            if cut_info:
                cut_entities = self.get_gmsh_cut_entities(cut_info, volume_registry)
            if tool_registry:
                # used in the final step of build, if forConstruction volumes are also used for cutting
                temp_cut_entities = self.get_gmsh_cut_entities(cut_info, tool_registry)

            for poly in polygons:
                volume_dimTag = self.build_gmsh_volume(poly, config.z_base, config.height)
                
                match plan_id:
                    case 1 | 2:
                        out_entities = [volume_dimTag]
                    case 3:
                        # used to prepare forConstruction volumes, which will be cut
                        out_entities, _ = gmsh.model.occ.cut([volume_dimTag], cut_entities, removeTool=True)
                    case 4:
                        out_entities, _ = gmsh.model.occ.cut([volume_dimTag], cut_entities, removeTool=False)
                        if tool_registry:
                            # used in the final step of build, if forConstruction volumes are also used for cutting
                            out_entities, _ = gmsh.model.occ.cut(out_entities, temp_cut_entities, removeTool=True)

                for dim, tag in out_entities:
                    if dim == 3:
                        volume_registry[layer_name].append(tag)
        return volume_registry


    def get_gmsh_cut_entities(self, cut_layer_names: tuple, volume_registry: dict) -> list:
        """
        Collects Gmsh 3D entities (dim=3) from specified layers to be used as cutting tools.

        Args:
            cut_layer_names (tuple): Names of layers whose volumes will be used for cutting.
            volume_registry (dict): volumes database, from which gmsh Volumes will be selected

        Returns:
            list: List of (dimension, tag) pairs representing Gmsh volumes to cut with.
        """
        cut_dimTags = [
            (3, volume_id)
            for name in cut_layer_names
            for volume_id in volume_registry.get(name, [])
        ]
        return cut_dimTags


    def build_additional_gmsh_surfaces(self):
        """
        Adds additional surfaces to the Gmsh model based on the provided surface configurations.

        Each entry in `self.surfaces` must define:
            - geometry (Polygon or MultiPolygon)
            - z (float): the z-coordinate of the surface

        The generated Gmsh surface IDs are appended to `config.index`.
        """
        for _, config in self.surfaces.items():
            polygons = ensure_polygon_list(config.geometry)
            for poly in polygons:
                gmsh_id = self.build_gmsh_surface(poly, config.z)
                config.index.append(gmsh_id)

    
    def make_plan(self) -> BuildPlan:
        """
        Prepares four lists of gmsh layer names defining the order of 3D gmsh construction

        Construction logic
        1. build_1 - contains a list of gmsh layer names, which will be constructed first by extruding polygons
        2. build_2 - contains a list of gmsh layer names, 
                    which will be temporarely constructed and but not present in the end geometry
        3. build_3 - temporarely constructed, not present in the end geometry
                    contains cut_info, which is the list of gmsh layers to be cutted
        4. build_4 - list of gmsh layer to be constructed the last
                    contains cut_info, which could be gmsh layer names from 'build_1', 'build_2' and 'build_3' lists

        Returns:
            BuildPlan: 4 lists with gmsh layer names with or without cut_info
        """
        plan = BuildPlan()
        for vol_name, config in self.extrude.items():
            match (config.forConstruction, isinstance(config.cut, tuple)):
                case (False, False):
                    plan.build_1.append((vol_name, None))
                case (True, False):
                    plan.build_2.append((vol_name, None))
                case (True, True):
                    plan.build_3.append((vol_name, config.cut))
                case (False, True):
                    plan.build_4.append((vol_name, config.cut))
        return plan
    
    
    def create_gmsh_objects(self) -> dict:
        """
        Main 3D gmsh constructor function.

        Returns:
            dict: configuration about gmsh layers and constructed Volumes contained in these layers.
        """

        vol_registry, vol_registry_forConstruction = {}, {}
        for name, config in self.extrude.items():
            if config.forConstruction:
                vol_registry_forConstruction[name] = []
            else:
                vol_registry[name] = []

        # Prepare the list of gmsh layers and define the order of the operation
        plan = self.make_plan()

        # first we create gmsh objects by extruding shPolygons
        # which doesn't have forConstruction tag and 'cut' argument
        # returns updated vol_registry dict
        vol_registry = self.build_gmsh_volumes_from_plan(plan.build_1, vol_registry, plan_id=1)

        # next we create gmsh objects forConstruction
        # which have forConstruction tag and doesn't have 'cut' argument
        # returns updated vol_registry_forConstruction dict
        vol_registry_forConstruction = self.build_gmsh_volumes_from_plan(plan.build_2, vol_registry_forConstruction, plan_id=2)

        # next we create gmsh objects forConstruction
        # which have have forConstruction tag and 'cut' argument 
        # 'cut' tuple should contain only gmsh layers with tag forConstruction
        # returns updated volumes_forConstruction dict
        vol_registry_forConstruction = self.build_gmsh_volumes_from_plan(plan.build_3, vol_registry_forConstruction, plan_id=3)

        # finally we create gmsh objects, which have 'cut' only argument.
        # 'cut' tuple can contain gmsh layers with and without forConstruction tag
        # returns updated vol_registry dict
        vol_registry = self.build_gmsh_volumes_from_plan(plan.build_4, vol_registry, tool_registry=vol_registry_forConstruction, plan_id=4)

        # adding additional surfaces
        if self.surfaces:
            self.build_additional_gmsh_surfaces()

        gmsh.model.occ.synchronize()

        if self.debug_mode:
            self.launch_gmsh_gui()

        return vol_registry


    def fragmentation(self, volume_registry: dict) -> dict:
        """
        Gluing all Volumes together. Handles correctly the shared surfaces between Volumes.

        The fragment may renumber or split entities, so the registry (and the extra surfaces'
        ``index``) are rewritten with the tags gmsh reports for each input entity.

        Args:
            volume_registry (dict): dict with gmsh layer and corresponding volumes.

        Returns:
            dict: the registry with the volume tags after fragmentation.
        """
        inputs = [(name, (3, tag)) for name, tags in volume_registry.items() for tag in tags]
        for config in (self.surfaces or {}).values():
            inputs += [(config, (2, tag)) for tag in config.index]

        dimtags = [dimtag for _, dimtag in inputs]
        _, children = gmsh.model.occ.fragment(dimtags[:1], dimtags[1:])
        gmsh.model.occ.synchronize()

        registry = {name: [] for name in volume_registry}
        for config in (self.surfaces or {}).values():
            config.index = []
        for (owner, (dim, _)), parts in zip(inputs, children):
            target = registry[owner] if dim == 3 else owner.index
            target += [tag for d, tag in parts if d == dim and tag not in target]
        return registry


    def create_PhysicalVolumes(self, volumes: dict) -> dict:
        """
        Tags Volumes to Physical Volumes.

        Args:
            volumes (dict): dict with gmsh layer and corresponding volumes.

        Returns:
            dict: key - physical volume names; value - list of Volumes.
        """
        config = self.extrude

        layer_names = []
        volume_names = []
        for name, config in self.extrude.items():
            if not config.forConstruction:
                layer_names.append(name)
                volume_names.append(config.physical_name)
        unique_names = list(dict.fromkeys(volume_names))  # in extrude order: the same ids in every run
        physVolumes_groups = {key: make_group(i + 1) for i, key in enumerate(unique_names)}

        # assigning gmshEntities to 'layer' in paramteres
        for name in layer_names:
            physical_name = self.extrude[name].physical_name
            physVolumes_groups[physical_name]['tags'].extend(volumes[name])

        # assigning volumes to group_ids
        for name in unique_names:
            group_id = physVolumes_groups[name]['group_id']
            gmsh.model.addPhysicalGroup(3, physVolumes_groups[name]['tags'], group_id, name=name)
        
        gmsh.model.occ.synchronize()
        
        return physVolumes_groups

    
    def create_PhysicalSurfaces(self) -> dict:
        """
        Defines the physical Surfaces, where voltages will be applied.

        An electrode with ``volume`` takes the boundary of that extrude entry's volume (whatever its
        physical name) at each of its polygons; one with only ``z`` takes the surface closest to
        each polygon, plus the boundary of a ``METAL`` volume there.

        Returns:
            dict: populated electrodes config dict

        Raises:
            ValueError: if an electrode ends up with no surfaces.
        """
        
        metal_group = self.physicalVolumes.get("METAL")
        metal_volume_tags = metal_group['tags'] if metal_group else []
        volume_names = {id(v): k for k, v in self.extrude.items()}

        allSurfaces = gmsh.model.occ.getEntities(dim=2)

        # populating electrodes with gmshEntities
        for pec_name, config in self.pecs.items():
            if config.volume is not None:
                candidates = self.volume_tags[volume_names[id(config.volume)]]
            else:
                candidates = metal_volume_tags
            for poly in config.prepared_polygons:
                point_inside = point_on_surface(poly)
                for volumetag in candidates:
                    if gmsh.model.isInside(3, volumetag, [point_inside.x, point_inside.y, config.z], parametric=False):
                        _, down = gmsh.model.getAdjacencies(3, volumetag)  # 'down' contains all surface tags the boundary of the volume is made of, 'up' is empty
                        config.tags.extend(down)
                if config.volume is None:
                    outDimTags, _, _ = gmsh.model.occ.getClosestEntities(point_inside.x, point_inside.y, config.z, allSurfaces, n=1)
                    config.tags.append(outDimTags[0][1])
            if not config.tags:
                where = (f"volume '{volume_names[id(config.volume)]}'" if config.volume is not None
                         else f"z = {config.z:g}")
                raise ValueError(f"electrode '{pec_name}' has no surfaces: none of its polygons "
                                 f"lies in {where}")
        
        # assigning self.pecs to group_ids
        offset = len(self.physicalVolumes) # to avoid overlapping group_ids between volumes and surfaces
        unique_electrodes = {}
        for i, (pec_name, config) in enumerate(self.pecs.items()):
            group_id = i + offset + 1    
            if not config.linked_to:
                unique_electrodes[pec_name] = {'group_id': group_id, 'tags': config.tags}
            else:
                new_surfaces = config.tags
                uniques = unique_electrodes[config.linked_to]['tags']
                combined_without_duplicates = uniques + [t for t in dict.fromkeys(new_surfaces) if t not in uniques]
                unique_electrodes[config.linked_to]['tags'] = combined_without_duplicates

        for k, v in unique_electrodes.items():
            gmsh.model.addPhysicalGroup(2, v['tags'], v['group_id'], name=k)
        gmsh.model.occ.synchronize()

        return unique_electrodes


    def create_PhysicalSurfaces_for_pmcs(self) -> dict:
        """
        Defines the physical Surfaces for PMC boundaries.
        """
        offset = len(self.physicalVolumes) # to avoid overlapping group_ids between volumes and surfaces
        if self.pecs:
            offset += len(self.physicalSurfaces)
        group_id = offset

        gmsh.model.occ.synchronize()

        for _, pmcsetting in self.pmcs.items():
            volume_group = self.physicalVolumes.get(pmcsetting.volume)
            
            if volume_group:
                volumTags = volume_group['tags']
            else:
                raise ValueError(f'PMCSettings: volume {pmcsetting.volume} not found in physicalVolumes or empty')

            for volumeTag in volumTags:
                surface_dimTags = gmsh.model.getBoundary([(3, volumeTag)], oriented=True)
                for _, surfTag in surface_dimTags:
                    group_id += 1
                    surf_physicalTag = gmsh.model.addPhysicalGroup(2, [abs(surfTag)], tag=group_id, name="magnet" + str(abs(surfTag)))

                    # this is not a great solution, but it works for now:

                    normal = gmsh.model.getNormal(abs(surfTag), [0,0])

                    com = gmsh.model.occ.getCenterOfMass(2, abs(surfTag))
                    coord = np.asarray(com) + EPS * normal
                    if gmsh.model.isInside(3, volumeTag, coord, parametric=False):
                        normal = -normal

                    pmcsetting.normals.append((surf_physicalTag, normal))
                    pmcsetting.surface_currents.append((surf_physicalTag, np.cross(pmcsetting.magnet_axis, normal)))

                # gmsh.model.occ.remove([(3, volumeTag)])
            # del self.physicalVolumes[pmcsetting.volume]

        gmsh.model.occ.synchronize()


    def get_surfaces_onEdges(self, Btype: str):
        #TODO: to be implemented
        allowed_types = ['x', 'y', 'z']
        if Btype not in allowed_types:
            raise TypeError(f'Btype error: only {allowed_types} is allowed')
        
        #gmsh_ent_points = gmsh.model.occ.getEntities(dim=0)
        #gmsh_ent_onSurf1 = gmsh.model.occ.getEntitiesInBoundingBox(xmin, ymin, zmin, xmax, ymax, zmax, dim=-1)


    def make_box_field_mesh(self, boxes: list[BoxFieldMeshSettings]) -> list[int]:
        """
        Creates box fields for mesh refinement in Gmsh.

        Args:
            boxes (list[BoxFieldMeshSettings]): List of box field configurations.

        Returns:
            list: List of box field IDs created in Gmsh.
        """
        box_field_ids = []
        for config in boxes:
            box_id = gmsh.model.mesh.field.add("Box")
            gmsh.model.mesh.field.setNumber(box_id, "Thickness", config.Thickness)
            gmsh.model.mesh.field.setNumber(box_id, "VIn", config.VIn)
            gmsh.model.mesh.field.setNumber(box_id, "VOut", config.VOut)
            gmsh.model.mesh.field.setNumber(box_id, "XMin", config.box[0])
            gmsh.model.mesh.field.setNumber(box_id, "XMax", config.box[1])
            gmsh.model.mesh.field.setNumber(box_id, "YMin", config.box[2])
            gmsh.model.mesh.field.setNumber(box_id, "YMax", config.box[3])
            gmsh.model.mesh.field.setNumber(box_id, "ZMin", config.box[4])
            gmsh.model.mesh.field.setNumber(box_id, "ZMax", config.box[5])
            box_field_ids.append(box_id)

        return box_field_ids
    

    def setup_distance_field_mesh(self, lines: list[LineString], base_z: float, sampling: int=300) -> int:
        """ Sets up a distance field mesh in GMSH.

        Args:
            lines (list[LineString]): List of shapely LineStrings defining the lines for the distance field.
            base_z (float): The base Z-coordinate for the distance field.
            sampling (int, optional): Number of sampling points along the lines. Defaults to 300.

        Returns:
            int: The ID of the created distance field.
        """
        wires = []
        for l in lines:
            coords = get_coordinates(l)
            points = self.build_gmsh_points([(x, y, base_z) for x, y in coords])
            wire_ids = self.build_gmsh_lines(points, closed=False)
            wires.append(wire_ids)
        wires = flatten(wires)

        field_id = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(field_id, "CurvesList", wires)
        gmsh.model.mesh.field.setNumber(field_id, "Sampling", sampling)

        return field_id


    def setup_threshold_field_mesh(self, distance_field_id: int, SizeMin: float, SizeMax: float, DistMin: float, DistMax: float) -> int:
        """ Sets up a threshold field mesh in GMSH.

        Args:
            distance_field_id (int): The ID of the distance field to base the threshold on.
            SizeMin (float): Minimum mesh size.
            SizeMax (float): Maximum mesh size.
            DistMin (float): Minimum distance for mesh size transition.
            DistMax (float): Maximum distance for mesh size transition.

        Returns:
            int: The ID of the created threshold field.
        """
        field_id = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(field_id, "InField", distance_field_id)
        gmsh.model.mesh.field.setNumber(field_id, "SizeMin", SizeMin)
        gmsh.model.mesh.field.setNumber(field_id, "SizeMax", SizeMax)
        gmsh.model.mesh.field.setNumber(field_id, "DistMin", DistMin)
        gmsh.model.mesh.field.setNumber(field_id, "DistMax", DistMax)
        return field_id


    def make_distance_threshold_field_mesh(self, distances: list[DistanceFieldMeshSettings]) -> list[int]:
        """
        Creates distance and threshold fields for mesh refinement in Gmsh.

        Args:
            distances (list[DistanceFieldMeshSettings]): List of distance field configurations.

        Returns:
            list (int): List of threshold field IDs created in Gmsh.
        """
        field_ids = []
        for config in distances:
            distance_field_id = self.setup_distance_field_mesh(config.lines, config.base_z, config.sampling)
            threshold_field_id = self.setup_threshold_field_mesh(distance_field_id, config.SizeMin, config.SizeMax, config.DistMin, config.DistMax)
            field_ids.append(threshold_field_id)
        return field_ids


    def make_automatic_mesh_size_field(self, dim: int) -> int:
        """
        Runs the p4est-based AutomaticMeshSizeField pass and returns a field id
        that can be combined with other fields (Box/Distance) via Min, same as
        the rest of `setup_mesh_fields`.

        This does three things, all within the current Gmsh session (no CLI /
        file round-trip needed):
        1. Generates a coarse reference mesh at `automatic_mesh_size_field.ref_clscale`,
           since AutomaticMeshSizeField needs an existing mesh to compute
           curvature/feature data from -- it cannot be evaluated on bare
           geometry.
        2. Builds the p4est octree size field from that reference mesh.
        3. Clears the reference mesh so the field (not the reference mesh
           itself) is what drives the real mesh generated later in
           `create_mesh`.

        Requires a Gmsh build with p4est enabled -- see module-level NOTE.

        Args:
            dim (int): mesh dimension (2 or 3) used for the reference pass.

        Returns:
            int: id of the AutomaticMeshSizeField field.
        """
        cfg = self.mesh.automatic_mesh_size_field

        prev_size_factor = gmsh.option.getNumber("Mesh.MeshSizeFactor")
        prev_algo_3d = gmsh.option.getNumber("Mesh.Algorithm3D") if dim == 3 else None

        # 1. coarse reference mesh -- gives AutomaticMeshSizeField
        #    curvature/feature data to compute from
        gmsh.option.setNumber("Mesh.MeshSizeFactor", cfg.ref_clscale)
        if dim == 3 and cfg.use_hxt_3d:
            gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # Hxt
        gmsh.model.mesh.generate(dim)

        # 2. compute the p4est octree size field from the reference mesh
        field_id = gmsh.model.mesh.field.add("AutomaticMeshSizeField")
        gmsh.model.mesh.field.setNumber(field_id, "nPointsPerCircle", cfg.nPointsPerCircle)
        gmsh.model.mesh.field.setNumber(field_id, "nPointsPerGap", cfg.nPointsPerGap)
        gmsh.model.mesh.field.setNumber(field_id, "gradation", cfg.gradation)
        if cfg.hBulk > 0:
            gmsh.model.mesh.field.setNumber(field_id, "hBulk", cfg.hBulk)
        if cfg.hMin > 0:
            gmsh.model.mesh.field.setNumber(field_id, "hMin", cfg.hMin)
        if cfg.hMax > 0:
            gmsh.model.mesh.field.setNumber(field_id, "hMax", cfg.hMax)

        # 3. clear the reference mesh and restore mesh-size options so the
        #    following combined-field generate() call in create_mesh()
        #    is driven purely by the field(s), not leftover options
        gmsh.model.mesh.clear()
        gmsh.option.setNumber("Mesh.MeshSizeFactor", prev_size_factor)
        if prev_algo_3d is not None:
            gmsh.option.setNumber("Mesh.Algorithm3D", prev_algo_3d)

        return field_id


    def setup_mesh_fields(self):
        # TODO: rework mesh adaptation (AutomaticMeshSizeField) on a newer gmsh that does not need
        # p4est. With the current MPI/p4est build it finalizes MPI after its first use (a second
        # meshing in the same process aborts) and writes debug files into the cwd, so it runs only
        # when automatic_mesh_size_field.enabled is set.
        """
        Build and set the background mesh field.

        - Iterates over self.mesh.fields (name -> config)
        - For each recognized field name, calls the corresponding builder
        (e.g., self.make_box_field_mesh).
        - Adds the AutomaticMeshSizeField if ``automatic_mesh_size_field.enabled`` (off by default).
        - If multiple fields are created, combines them with a "Min" field.
        - Sets the resulting field as the background mesh.
        - Sets the global size controls first (size_factor, size_min, size_max), so the
          AutomaticMeshSizeField pass restores the configured factor, not gmsh's default.
        """
        gmsh.option.setNumber("Mesh.MeshSizeFactor", self.mesh.size_factor)
        gmsh.option.setNumber("Mesh.MeshSizeMin", self.mesh.size_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", self.mesh.size_max)
        field_ids = []
        for mesh_field_name, configs in self.mesh.fields.items():
            match mesh_field_name:
                case "Box":
                    field_ids.extend(self.make_box_field_mesh(configs))
                case "Distance":
                    field_ids.extend(self.make_distance_threshold_field_mesh(configs))
                case _:
                    warnings.warn(f"Mesh field '{mesh_field_name}' is not recognized; it is ignored.",
                                  stacklevel=2)

        if self.mesh.automatic_mesh_size_field and self.mesh.automatic_mesh_size_field.enabled:
            field_ids.append(self.make_automatic_mesh_size_field(dim=self.mesh.dim))

        if not field_ids:
            return

        minimum = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", field_ids)
        gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
        gmsh.model.occ.synchronize()


    def create_geo(self):
        write_geo_unrolled(self.save.with_suffix(".geo_unrolled"))


    def create_mesh(self, dim=2):
        """
        Generates a mesh using Gmsh and saves it to the specified directory.

        Args:
            dim (str, optional): The dimension of the mesh to generate ('2' or '3'). Defaults to '2'.

        Raises:
            KeyboardInterrupt: If the mesh generation is interrupted by the user.
        """

        bar = alive_it([0], title='Gmsh generation ', length=3, spinner='elements') if self.progress else [0]
        try:
            for _ in bar:

                if dim == 3: #and self.mesh.automatic_mesh_size_field.enabled and self.mesh.automatic_mesh_size_field.use_hxt_3d:
                    gmsh.option.setNumber("Mesh.Algorithm3D", 10) # Hxt

                else: 
                    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
                gmsh.model.mesh.generate(dim)

                logger.info("mesh is constructed")
                gmsh.model.mesh.setOrder(1)
                self.summary.update(mesh_summary(dim))
                gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
                gmsh.option.setNumber("Mesh.Binary", 0)
                
                path = self.save.with_suffix(".msh")
                gmsh.write(str(path))
                logger.info("mesh saved: %s", path)
        except KeyboardInterrupt:
            logger.warning("mesh generation interrupted by user")
            raise


    def setup_options(self):
        # Mesh > Visibility: draw 2D and 3D element faces
        gmsh.option.setNumber("Mesh.SurfaceFaces", 1)
        gmsh.option.setNumber("Mesh.VolumeFaces", 1)

        # Clipping planes: General.Clip<N>A/B/C/D define plane N as A*x + B*y + C*z + D = 0
        gmsh.option.setNumber("General.Clip0A", 1)
        gmsh.option.setNumber("General.Clip0B", 0)
        gmsh.option.setNumber("General.Clip0C", 0)
        gmsh.option.setNumber("General.Clip0D", 50)

        gmsh.option.setNumber("General.Clip2A", 0)
        gmsh.option.setNumber("General.Clip2B", 0)
        gmsh.option.setNumber("General.Clip2C", -1)
        gmsh.option.setNumber("General.Clip2D", 0.7)

        # "Keep whole elements"
        gmsh.option.setNumber("General.ClipWholeElements", 1)

        # Enable planes 0 and 2 for the mesh: Mesh.Clip is a bitmask, bit N = plane N
        gmsh.option.setNumber("Mesh.Clip", (1 << 0) | (1 << 2))   # = 5


    def launch_gmsh_gui(self):
        """
        Opens the Gmsh graphical user interface with customized color options for geometry points and text.
        """

        gmsh.option.setNumber("General.Verbosity", 99)
        self.setup_options()
        # gmsh.option.setColor("Geometry.Points", 255, 165, 0)
        # gmsh.option.setColor("General.Text", 255, 255, 255)
        #gmsh.option.setColor("Mesh.Points", 255, 0, 0)

        # r, g, b, a = gmsh.option.getColor("Geometry.Points")
        # gmsh.option.setColor("Geometry.Surfaces", r, g, b, a)

        if "-nopopup" not in sys.argv:
            gmsh.fltk.initialize()
            while gmsh.fltk.isAvailable():
                gmsh.fltk.wait()

    
    def disable_consoleOutput(self):
        """
        Disables console output in GMSH by setting the 'General.Terminal' option to 0.
        This method suppresses terminal messages from GMSH, which can be useful for 
        running scripts in environments where console output is not desired.
        """
        gmsh.option.setNumber("General.Terminal", 0)


    def export_config(self):
        """
        Exports the current GMSH configuration to a YAML file.
        The configuration includes the save directory, mesh file name, extrusion settings,
        and mappings of physical surfaces and volumes to their group IDs.
        """

        if self.pecs:
            phys_surfaces = {k: v.get('group_id') for (k, v) in self.physicalSurfaces.items()}
        elif self.pmcs:
            phys_surfaces = {}
        else:
            phys_surfaces = {}

        # paths are relative to this YAML's folder (the workdir), so the folder can be moved
        gmsh_config ={
            # 'savedir' only for the deprecated ./dump and save= modes (pre-0.7.0 readers). With
            # workdir= it would record the folder as given, e.g. a pipeline's temporary folder.
            **({'savedir': str(self.workdir)} if self.legacy_folder else {}),
            'meshfile': relative_posix(self.save.with_suffix(".msh"), self.workdir),
            **settings_record(*self.given),
            'physicalSurfaces': phys_surfaces,
            'physicalVolumes': {k: v.get('group_id') for (k, v) in self.physicalVolumes.items()},
            'summary': self.summary,
            'versions': tool_versions("gmsh"),  # record only; not read by later steps
        }
        with open(self.workdir / f"{self.save.name}.yaml", 'w') as file:
            yaml.safe_dump(gmsh_config, file, sort_keys=False, indent=3)
    

    def print_physical(self):
        """
        Prints tables of physical volumes and surfaces with their corresponding group IDs.
        """

        table = []
        for k, v in self.physicalVolumes.items():
            row = [k, v["group_id"]]
            table.append(row)
        print(tabulate(table, headers=["Volume", "ID"]))

        print("\n #-----------------------------------\n")

        if self.pecs:
            table = []
            for k, v in self.physicalSurfaces.items():
                row = [k, v["group_id"]]
                table.append(row)
            print(tabulate(table, headers=["Surface", "ID"]))
        
        if self.pmcs:
            print("look into .pmcs attribute for normals or surface_currents details")


# pre-0.7.0 name, removed in 0.8.0
__getattr__ = renamed_attribute(globals(), PMCSetting="PMCSettings")
