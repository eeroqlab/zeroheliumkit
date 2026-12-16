"""
step.py

The design step for scripts and simflow stages: a design in a folder of its own, ready for the
mesh step. Two sources, given in a plain config (dict, YAML or OmegaConf)::

    builder: mypackage.devices:make_trap   # "module:function" returning a Structure (or dict of layers)
    params: {gate_length: 2.5}             # keyword arguments of the function

or a builder given by its file (loaded under a name of its own, so two designs that both keep
their builder in a ``design.py`` don't mix up)::

    builder: designs/CQ-D007/design.py:build   # relative to _root (else the current directory), or absolute

or::

    pickle: devices/dev3.pickle            # an exported design (Structure.export_pickle)

Writes ``design.pickle`` (what the mesh step reads), ``design.gds`` (the same design for KLayout
and other tools, byte-identical for the same design), ``design.yaml`` (the source, its content
hashes, the layers and anchors, the GDS layer map, versions) and ``design.png`` (a preview).

Optional ``layer_map``: ``{layer name: [layer, datatype]}`` for ``design.gds``. Without it the
layers are numbered in the design's order, ``[1, 0]``, ``[2, 0]``, ...; ``design.yaml`` records the
map used either way.

Keys starting with ``_`` are execution details (simflow keeps them out of its hashes). One is
read: ``_root``, the project root. Relative builder files and ``pickle`` paths are relative to it
(else to the current directory), the root is on ``sys.path`` while a builder loads, and
``design.yaml`` then records the source paths relative to it, with the absolute paths and the
root under ``_execution``: the same project in another place gives the same ``design.yaml``
apart from ``_execution``, the same fingerprint and the same ``design.gds``.

Optional ``fingerprint_files``: more files whose content the design depends on (relative to the
builder's or pickle's folder, absolute, or ``root:<path>`` relative to the project root; glob
patterns such as ``root:components/data/**/*.csv`` are expanded), for ``design_fingerprint``. The project files a builder
imports are found by themselves (see zeroheliumkit.design.builders).

Cache note: a sweep tool that decides from the config whether a design is up to date cannot see
a change inside the builder's code or a rewritten pickle file. ``design_fingerprint(config)``
hashes those files without building or importing anything, for the tool's cache key, and
``design.yaml`` records the same fingerprint, so stale results can also be found afterwards.
"""

import copy
import inspect
import os
import pickle
import shutil
import warnings
from collections.abc import Mapping
from pathlib import Path

from .._steps import plain
from .._workdir import check_overwrite
from ..provenance import library_versions
from .anchors import Layer, MultiAnchor, Skeletone
from .builders import (builder_source, design_fingerprint, file_sha256, fingerprint_entries,
                       import_builder, load_builder_file, relative_to, resolve_path, root_dir,
                       split_builder)
from .core import Entity, Structure
from .settings import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, VIOLET, YELLOW
from .importing import Reader_Pickle
from .gds import design_layers, normalize_layer_map, write_gds

OUTPUTS = ("design.pickle", "design.gds", "design.yaml", "design.png")
GDS_TOP_CELL = "design"


def as_structure(design) -> Structure:
    """A Structure for plotting, from a Structure/Entity or a dict of layers (as in a pickle)."""
    if isinstance(design, Entity):
        return design
    s = Structure()
    for name, item in design.items():
        if name == "colors" and hasattr(item, "colors"):
            s.colors = item
        elif isinstance(item, MultiAnchor):
            s.anchors = item
        elif isinstance(item, Skeletone):
            s.skeletone = item
        elif isinstance(item, Layer):
            s.add(item)
        elif hasattr(item, "geom_type") and "Polygon" in item.geom_type:
            s.add(Layer(name, item))
    return s


def _layers_and_anchors(design) -> tuple[list[str], list[str]]:
    if isinstance(design, Entity):
        return list(design.layers), list(design.anchors.labels)
    anchors = design.get("anchors")
    layers = [k for k, v in design.items()
              if isinstance(v, Layer) or (hasattr(v, "geom_type") and "Polygon" in v.geom_type)]
    return layers, list(anchors.labels) if isinstance(anchors, MultiAnchor) else []


def gds_layer_map(cfg: Mapping, design) -> tuple[dict, str]:
    """
    The GDS layer map for ``design.gds`` and where it came from: ``cfg["layer_map"]`` (every
    layer with polygons must be in it), else the layers numbered in the design's order.
    """
    layers = design_layers(design)
    if cfg.get("layer_map") is None:
        return ({name: (i + 1, 0) for i, name in enumerate(layers)},
                "design order (no layer_map given)")
    layer_map = normalize_layer_map(cfg["layer_map"])
    missing = [name for name, layer in layers.items()
               if not layer.polygons.is_empty and name not in layer_map]
    if missing:
        raise ValueError(f"layer_map has no GDS layer for {', '.join(missing)} (the design's "
                         f"layers: {', '.join(layers)})")
    return layer_map, "config"


def save_preview(design, path: Path) -> None:
    import matplotlib.pyplot as plt

    structure = as_structure(design)
    palette = [GRAY, BLUE, YELLOW, GREEN, VIOLET, ORANGE, CYAN, RED]
    colors = {name: (palette[i % len(palette)], 0.7) for i, name in enumerate(structure.layers)}
    colors.update({k: tuple(v) for k, v in structure.colors.colors.items() if k in colors})
    fig, ax = plt.subplots(figsize=(8, 6))
    try:
        structure.quickplot(ax=ax, color_config=colors | {"anchors": RED})
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def build_design(config: Mapping, workdir: str | Path, *, overwrite: bool = False,
                 preview: bool = True) -> dict:
    """
    The design step: a design from a builder function or a pickle, saved into ``workdir``.

    Args:
        config (Mapping): ``{builder: "module:function", params: {...}}`` or ``{pickle: path}``;
            see the module docstring.
        workdir (str | Path): The design folder.
        overwrite (bool): Write over the outputs of an earlier run. Defaults to False.
        preview (bool): Save ``design.png``. Defaults to True.

    Returns:
        dict: ``n_layers`` and ``n_anchors``.
    """
    import yaml  # not in the core install

    everything = plain(config)
    root = everything.get("_root")
    cfg = {k: v for k, v in everything.items() if not str(k).startswith("_")}
    if ("builder" in cfg) == ("pickle" in cfg):
        raise ValueError("the design config needs exactly one of 'builder' or 'pickle'")
    kind = "builder" if "builder" in cfg else "pickle"
    unknown = set(cfg) - ({"builder", "params"} if kind == "builder" else {"pickle"}) - {
        "fingerprint_files", "layer_map"}
    if unknown:
        raise ValueError(f"unexpected keys for a {kind} design: {sorted(unknown)}")

    workdir = Path(workdir)
    check_overwrite([workdir / name for name in OUTPUTS], overwrite)
    workdir.mkdir(parents=True, exist_ok=True)
    design_file = workdir / "design.pickle"

    def recorded(path: Path) -> str:
        """A source path for design.yaml: relative to the root when one is given."""
        if root is not None:
            rel = relative_to(path, root_dir(root))
            if rel is not None:
                return rel
        return str(path)

    execution = {"root": str(root_dir(root))} if root is not None else None
    if "builder" in cfg:
        builder = import_builder(cfg["builder"], root)
        params = cfg.get("params") or {}
        design = builder(**params)
        if not isinstance(design, (Entity, Mapping)):
            raise TypeError(f"builder {cfg['builder']!r} returned {type(design).__name__}; "
                            f"expected a Structure, Entity or dict of layers")
        layer_map, map_source = gds_layer_map(cfg, design)  # checked before anything is written
        if isinstance(design, Entity):
            # as_dict() changes the layers it exports (multipolygonize), so export a copy
            copy.deepcopy(design).export_pickle(str(design_file.with_suffix("")))
        else:
            with open(design_file, "wb") as f:
                pickle.dump(dict(design), f)
        try:
            source_file = Path(os.path.abspath(inspect.getsourcefile(builder)))
            source = {"builder": cfg["builder"], "params": params,
                      "builder_file": recorded(source_file) if root is not None
                      else str(source_file.resolve()),
                      "builder_sha256": file_sha256(source_file)}
            if execution is not None:
                execution["builder_file"] = str(source_file)
        except (TypeError, OSError):
            source = {"builder": cfg["builder"], "params": params, "builder_file": None,
                      "builder_sha256": None}
    else:
        src = resolve_path(cfg["pickle"], root)
        if not src.is_file():
            raise FileNotFoundError(f"design pickle not found: {src}")
        design = Reader_Pickle(str(src)).geometries
        if not design:
            raise ValueError(f"could not read a design from {src}")
        layer_map, map_source = gds_layer_map(cfg, design)  # checked before anything is written
        shutil.copyfile(src, design_file)
        source = {"pickle": recorded(src) if root is not None else str(src.resolve()),
                  "pickle_sha256": file_sha256(src)}
        if execution is not None:
            execution["pickle"] = str(src)
    with_root = cfg | ({"_root": root} if root is not None else {})
    source["fingerprint"] = design_fingerprint(with_root)
    source["fingerprint_files"] = fingerprint_entries(with_root)

    layers, anchors = _layers_and_anchors(design)
    write_gds(design, workdir / "design.gds", layer_map, GDS_TOP_CELL, overwrite=overwrite)
    gds = {"file": "design.gds", "top_cell": GDS_TOP_CELL, "layer_map_source": map_source,
           "layer_map": {name: list(spec) for name, spec in layer_map.items()},
           "sha256": file_sha256(workdir / "design.gds")}

    versions = library_versions()
    record = {"source": source, "design_sha256": file_sha256(design_file),
              "layers": layers, "anchors": anchors, "gds": gds, "versions": versions}
    if execution is not None:  # where it ran: machine-dependent, not part of the design's identity
        record["_execution"] = execution
    with open(workdir / "design.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)

    if preview:
        try:
            save_preview(design, workdir / "design.png")
        except Exception as exc:  # a preview must not fail the step
            warnings.warn(f"design preview not saved: {exc}", stacklevel=2)
    return {"n_layers": len(layers), "n_anchors": len(anchors)}
