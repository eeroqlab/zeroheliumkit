"""
step.py

The mesh step for scripts and simflow stages: a design plus a plain config (dict, YAML or
OmegaConf) in, a mesh folder and a small summary out. Layers are referred to by name, so the
config holds no geometry and can be stored and hashed. GMSHmaker remains the API for notebooks
and takes the same names (with ``design=``); this only builds its settings and calls it.

Config layout (keys other than ``layer``/``lines`` are the settings' own field names)::

    extrude:
      wafer:  {layer: wafer,  z_base: -10, height: 10,  physical_name: DIELECTRIC}
      trap:   {layer: bottom, z_base: 0,   height: 0.2, physical_name: METAL}
      vacuum: {layer: wafer,  z_base: 0,   height: 20,  physical_name: VACUUM, cut: [trap]}
    surfaces:                       # optional
      s0: {layer: gnd, z: 0}
    pecs:                           # optional; volume names an extrude entry
      mid: {layer: bottom, at: mid, volume: trap}     # the polygon containing anchor 'mid'
      port: {layer: ports, indices: [1], z: 0}        # or by polygon index
    pmcs:                           # optional
      p0: {volume: vacuum, magnet_axis: [0, 0, 1]}
    gmsh:                           # optional; without it only the geometry is built
      dim: 3
      fields:
        Box: [{Thickness: 4, VIn: 0.8, VOut: 8, box: [-10, 10, -10, 10, -5, 5]}]
        Distance: [{lines: skeletone, base_z: 0, sampling: 100, SizeMin: 1, SizeMax: 8,
                    DistMin: 1, DistMax: 3}]   # lines: "skeletone" or a layer (its outlines)
      automatic_mesh_size_field: {enabled: false}
      size_factor: 1                # optional: scales all sizes (gmsh Mesh.MeshSizeFactor)
      size_min: 0                   # optional: smallest element (Mesh.MeshSizeMin)
      size_max: 1.0e+22             # optional: largest element (Mesh.MeshSizeMax)

Electrodes (``pecs``) are best chosen with ``at``: the label of an anchor inside the electrode's
polygon (or a list of them for an electrode of several polygons). Anchors move with the design,
so a design change that reorders the polygons does not change which polygon is meant. Keys
starting with ``_`` are execution details (simflow keeps them out of its hashes) and are ignored.

The ``gmsh`` section was called ``mesh`` before 0.7.0 (``mesh.mesh.dim`` in a study config);
``mesh`` still works, with a FutureWarning.
"""

import warnings

import copy
import pickle
import shutil
import yaml
from collections.abc import Mapping
from pathlib import Path

from .._workdir import check_overwrite
from .._steps import plain
from .builder import (GMSHmaker, load_design, resolve_settings, ExtrudeSettings, SurfaceSettings, PECSettings, PMCSettings,
                      MeshSettings, BoxFieldMeshSettings, DistanceFieldMeshSettings,
                      AutomaticMeshSizeFieldSettings)

FIELD_TYPES = {"Box": BoxFieldMeshSettings, "Distance": DistanceFieldMeshSettings}


def settings_from_config(design, config: Mapping) -> dict:
    """
    Builds GMSHmaker's settings from a config that refers to the design's layers by name.

    The settings keep the names (``ExtrudeSettings("wafer", ...)``); GMSHmaker resolves them
    with ``design=``. If ``design`` is given here, the names are checked against it right away.

    Args:
        design (Structure | Entity | dict | None): The design (a dict as loaded from a pickle
            works too), only for the check; None skips it.
        config (Mapping): See the module docstring for the layout.

    Returns:
        dict: ``extrude``, ``surfaces``, ``pecs``, ``pmcs`` and ``mesh`` keyword arguments for
        GMSHmaker.
    """
    cfg = {k: v for k, v in plain(config).items() if not str(k).startswith("_")}
    unknown = set(cfg) - {"extrude", "surfaces", "pecs", "pmcs", "gmsh", "mesh"}
    if unknown:
        raise ValueError(f"unknown mesh config sections: {sorted(unknown)}")
    if "mesh" in cfg:
        if "gmsh" in cfg:
            raise ValueError("the mesh config has both 'gmsh' and its old name 'mesh'; keep 'gmsh'")
        warnings.warn("the mesh config section 'mesh' (dim, fields, ...) is now called 'gmsh'; "
                      "'mesh' will be removed in 0.8.0", FutureWarning, stacklevel=3)
        cfg["gmsh"] = cfg.pop("mesh")

    extrude = {}
    for name, c in cfg["extrude"].items():
        c = dict(c)
        if c.get("cut"):
            c["cut"] = tuple(c["cut"])
        extrude[name] = ExtrudeSettings(c.pop("layer"), **c)

    surfaces = None
    if cfg.get("surfaces"):
        surfaces = {name: SurfaceSettings(c["layer"], **{k: v for k, v in c.items() if k != "layer"})
                    for name, c in cfg["surfaces"].items()}

    pecs = None
    if cfg.get("pecs"):
        pecs = {}
        for name, c in cfg["pecs"].items():
            c = dict(c)
            if c.get("volume") is not None:
                if c["volume"] not in extrude:
                    raise KeyError(f"pecs '{name}': no extrude entry {c['volume']!r}")
                c["volume"] = extrude[c["volume"]]
            pecs[name] = PECSettings(c.pop("layer"), **c)

    pmcs = None
    if cfg.get("pmcs"):
        pmcs = {name: PMCSettings(**c) for name, c in cfg["pmcs"].items()}

    mesh = None
    if cfg.get("gmsh") is not None:
        m = dict(cfg["gmsh"])
        fields = {}
        for kind, entries in m.pop("fields", {}).items():
            if kind not in FIELD_TYPES:
                raise ValueError(f"unknown mesh field type {kind!r}; choose from {list(FIELD_TYPES)}")
            fields[kind] = []
            for c in entries:
                c = dict(c)
                if kind == "Distance":
                    c["geometry"] = c.pop("lines")
                fields[kind].append(FIELD_TYPES[kind](**c))
        auto = AutomaticMeshSizeFieldSettings(**m.pop("automatic_mesh_size_field", {}))
        mesh = MeshSettings(fields=fields, automatic_mesh_size_field=auto, **m)

    settings = {"extrude": extrude, "surfaces": surfaces, "pecs": pecs, "pmcs": pmcs, "mesh": mesh}
    if design is not None:  # names checked now, not later inside GMSHmaker
        check = copy.deepcopy(settings)
        resolve_settings(load_design(design), check["extrude"], check["surfaces"], check["pecs"],
                         check["mesh"])
    return settings


def build_mesh(design, config: Mapping, workdir: str | Path, name: str = "device",
               overwrite: bool = False, save_design: bool = True, quiet: bool = False) -> dict:
    """
    The mesh step: builds the geometry and mesh of ``design`` into ``workdir``.

    Writes what GMSHmaker writes (``<name>.yaml``, ``geo/<name>.*``, ``logs/gmsh_<name>.log``),
    adds the config to ``<name>.yaml`` under ``config``, and with ``save_design`` keeps the design
    as ``<name>.pickle`` (a record; later steps read the mesh, not the design).

    Args:
        design (Structure | Entity | dict | str | Path): The design, or a ``.pickle`` file of it.
        config (Mapping): Mesh config referring to layers by name; see the module docstring.
        workdir (str | Path): The mesh folder.
        name (str): Base name of the files. Defaults to "device".
        overwrite (bool): Write over existing outputs. Defaults to False.
        save_design (bool): Keep the design in the mesh folder. Defaults to True.
        quiet (bool): No progress bar. Without it the bar shows only on an interactive terminal
            (``sys.stdout.isatty()``). Defaults to False.

    Returns:
        dict: The mesh summary (n_nodes, n_elements, min_size, max_size, min_quality,
        n_physical_volumes, n_physical_surfaces); only the physical-group counts without ``mesh``.
    """
    workdir = Path(workdir)
    design_file = workdir / f"{name}.pickle"
    if save_design:
        check_overwrite([design_file], overwrite)  # GMSHmaker checks its own outputs

    source = design
    design = load_design(design)
    settings = settings_from_config(None, config)  # GMSHmaker resolves the names with design=
    maker = GMSHmaker(**settings, workdir=workdir, name=name, overwrite=overwrite, design=design,
                      progress=False if quiet else None)

    config_file = workdir / f"{name}.yaml"
    record = yaml.safe_load(config_file.read_text())
    record["config"] = plain(config)
    config_file.write_text(yaml.safe_dump(record, sort_keys=False, indent=3))

    if save_design:
        if isinstance(source, (str, Path)):
            shutil.copyfile(source, design_file)
        elif isinstance(design, Mapping):
            with open(design_file, "wb") as f:
                pickle.dump(dict(design), f)
        else:
            # as_dict() changes the layers it exports (multipolygonize), so export a copy
            copy.deepcopy(design).export_pickle(str(design_file.with_suffix("")))
    return maker.summary
