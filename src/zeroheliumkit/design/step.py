"""
step.py

The design step for scripts and simflow stages: a design in a folder of its own, ready for the
mesh step. Two sources, given in a plain config (dict, YAML or OmegaConf)::

    builder: mypackage.devices:make_trap   # "module:function" returning a Structure (or dict of layers)
    params: {gate_length: 2.5}             # keyword arguments of the function

or a builder given by its file (loaded under a name of its own, so two designs that both keep
their builder in a ``design.py`` don't mix up)::

    builder: designs/CQ-D007/design.py:build   # relative to the current directory, or absolute

or::

    pickle: devices/dev3.pickle            # an exported design (Structure.export_pickle)

Writes ``design.pickle`` (what the mesh step reads), ``design.gds`` (the same design for KLayout
and other tools, byte-identical for the same design), ``design.yaml`` (the source, its content
hashes, the layers and anchors, the GDS layer map, versions) and ``design.png`` (a preview).

Optional ``layer_map``: ``{layer name: [layer, datatype]}`` for ``design.gds``. Without it the
layers are numbered in the design's order, ``[1, 0]``, ``[2, 0]``, ...; ``design.yaml`` records the
map used either way.

Keys starting with ``_`` are execution details (simflow keeps them out of its hashes) and are
ignored.

Optional ``fingerprint_files``: more files whose content the design depends on (relative to the
builder's folder, or absolute), for ``design_fingerprint``.

Cache note: a sweep tool that decides from the config whether a design is up to date cannot see
a change inside the builder's code or a rewritten pickle file. ``design_fingerprint(config)``
hashes those files without building or importing anything, for the tool's cache key, and
``design.yaml`` records the same fingerprint, so stale results can also be found afterwards.
"""

import copy
import hashlib
import importlib
import importlib.util
import inspect
import os
import pickle
import shutil
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path

from .._steps import plain
from .._workdir import check_overwrite
from ..provenance import tool_versions
from .anchors import Layer, MultiAnchor, Skeletone
from .core import Entity, Structure
from .settings import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, VIOLET, YELLOW
from .importing import Reader_Pickle
from .gds import design_layers, normalize_layer_map, write_gds

OUTPUTS = ("design.pickle", "design.gds", "design.yaml", "design.png")
GDS_TOP_CELL = "design"


def split_builder(spec: str) -> tuple[str, str, bool]:
    """``(module or file, function, is_file)`` of a builder spec: ``"package.module:function"``
    or ``"path/to/file.py:function"`` (the last ``:`` splits, so Windows drive letters work)."""
    if not isinstance(spec, str):
        raise ValueError(f"builder must be a string, got {spec!r}")
    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(f"builder must look like 'package.module:function' or "
                         f"'path/to/file.py:function', got {spec!r}")
    return target, attr, target.endswith(".py")


def load_builder_file(path: str | Path):
    """
    A fresh module from the Python file ``path``, under a name made from its absolute path
    (``zhk_builder_<hash>_<stem>``), so files with the same name in different folders (every
    design's ``design.py``) never replace each other.

    The file may import modules next to it (``from helpers import ...``) at its top level: while
    it runs, its folder is first on ``sys.path`` and modules of the same names loaded before
    (another design's ``helpers``) are set aside. Afterwards those local modules are taken out of
    ``sys.modules`` again and the others put back, so every design gets its own helpers. An
    import inside the builder function, run later, does not see the folder.
    """
    path = Path(os.path.abspath(path))
    if not path.is_file():
        raise FileNotFoundError(f"builder file not found: {path}")
    folder = path.parent
    local = {p.stem for p in folder.glob("*.py")} | {
        p.parent.name for p in folder.glob("*/__init__.py")}
    local.discard("__init__")

    def is_local(module_name: str) -> bool:
        return module_name.partition(".")[0] in local

    name = f"zhk_builder_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    set_aside = {k: sys.modules.pop(k) for k in list(sys.modules) if is_local(k)}
    sys.modules[name] = module  # dataclasses, pickling and relative lookups need it registered
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        try:
            sys.path.remove(str(folder))
        except ValueError:
            pass
        for k in [k for k in sys.modules if is_local(k)]:
            del sys.modules[k]
        sys.modules.update(set_aside)
    return module


def import_builder(spec: str):
    """
    The function named by ``"package.module:function"`` or ``"path/to/file.py:function"``
    (``function`` may be dotted). A file is loaded afresh on every call (edits are picked up).
    """
    target, attr, is_file = split_builder(spec)
    try:
        obj = load_builder_file(target) if is_file else importlib.import_module(target)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ImportError(f"builder {spec!r}: could not load {target!r}: "
                          f"{type(exc).__name__}: {exc}") from exc
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise AttributeError(f"builder {spec!r}: {target!r} has no {attr!r}") from None
    if not callable(obj):
        raise TypeError(f"builder {spec!r} is not callable")
    return obj


def builder_source(spec: str) -> Path:
    """
    The source file of a builder, found without importing it: the file itself, or the module's
    file from ``importlib.util.find_spec``. For a dotted module name Python imports the parent
    packages to find it (their ``__init__`` runs), but not the module itself.
    """
    target, _, is_file = split_builder(spec)
    if is_file:
        path = Path(os.path.abspath(target))
        if not path.is_file():
            raise FileNotFoundError(f"builder file not found: {path}")
        return path
    found = importlib.util.find_spec(target)
    if found is None or not found.origin or not Path(found.origin).is_file():
        raise ValueError(f"builder {spec!r}: no source file found for module {target!r}")
    return Path(found.origin)


def fingerprint_entries(config: Mapping) -> dict[str, str]:
    """``{file: sha256}`` of every file ``design_fingerprint`` covers (see there)."""
    cfg = {k: v for k, v in plain(config).items() if not str(k).startswith("_")}
    if ("builder" in cfg) == ("pickle" in cfg):
        raise ValueError("the design config needs exactly one of 'builder' or 'pickle'")
    entries = {}
    if "builder" in cfg:
        source = builder_source(cfg["builder"])
        base = source.parent
        if split_builder(cfg["builder"])[2]:  # a design folder: all its Python files
            files = sorted(p for p in base.glob("*.py") if p.is_file())
        else:  # a module in a package: the module's file
            files = [source]
    else:
        pickle_file = Path(cfg["pickle"]).expanduser()
        if not pickle_file.is_file():
            raise FileNotFoundError(f"design pickle not found: {pickle_file}")
        base, files = pickle_file.parent, [pickle_file]
    extra = cfg.get("fingerprint_files") or []
    if isinstance(extra, (str, Path)):
        extra = [extra]
    for item in extra:
        path = Path(item).expanduser()
        path = path if path.is_absolute() else base / path
        if not path.is_file():
            raise FileNotFoundError(f"fingerprint_files: {item!r} not found (looked at {path})")
        files.append(path)
    for path in files:  # names relative to the base folder: the same design elsewhere, same key
        try:
            key = Path(os.path.relpath(os.path.abspath(path), base)).as_posix()
        except ValueError:  # another drive on Windows
            key = Path(os.path.abspath(path)).as_posix()
        entries[key] = file_sha256(path)
    return dict(sorted(entries.items()))


def design_fingerprint(config: Mapping) -> str:
    """
    SHA-256 over the files a design config depends on beyond the config itself, for a pipeline
    tool's cache key. Cheap: it reads and hashes files, it never builds or imports the design.

    - ``builder: path/to/design.py:build``: every ``*.py`` file in the builder's folder (a
      design's folder holds its helpers), not its subfolders;
    - ``builder: package.module:function``: the module's source file (see builder_source);
    - ``pickle: path``: the pickle file;
    - plus ``fingerprint_files`` (relative to the builder's or pickle's folder, or absolute).

    Files are keyed by their path relative to that folder, so the fingerprint does not change
    when the project is moved. ``params`` are not included: they are part of the config the tool
    hashes anyway.
    """
    h = hashlib.sha256()
    for name, digest in fingerprint_entries(config).items():
        h.update(f"{name}\0{digest}\n".encode())
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def gds_library_versions() -> dict:
    """Versions that decide the GDS bytes besides ZHK itself: gdstk, shapely and GEOS."""
    import shapely
    return {"gdstk": gdstk_version(), "shapely": shapely.__version__,
            "geos": ".".join(map(str, shapely.geos_version))}


def gdstk_version() -> str:
    import gdstk
    return gdstk.__version__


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

    cfg = {k: v for k, v in plain(config).items() if not str(k).startswith("_")}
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

    if "builder" in cfg:
        builder = import_builder(cfg["builder"])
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
            source_file = Path(inspect.getsourcefile(builder)).resolve()
            source = {"builder": cfg["builder"], "params": params,
                      "builder_file": str(source_file), "builder_sha256": file_sha256(source_file)}
        except (TypeError, OSError):
            source = {"builder": cfg["builder"], "params": params, "builder_file": None,
                      "builder_sha256": None}
    else:
        src = Path(cfg["pickle"]).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"design pickle not found: {src}")
        design = Reader_Pickle(str(src)).geometries
        if not design:
            raise ValueError(f"could not read a design from {src}")
        layer_map, map_source = gds_layer_map(cfg, design)  # checked before anything is written
        shutil.copyfile(src, design_file)
        source = {"pickle": str(src.resolve()), "pickle_sha256": file_sha256(src)}
    source["fingerprint"] = design_fingerprint(cfg)
    source["fingerprint_files"] = fingerprint_entries(cfg)

    layers, anchors = _layers_and_anchors(design)
    write_gds(design, workdir / "design.gds", layer_map, GDS_TOP_CELL, overwrite=overwrite)
    gds = {"file": "design.gds", "top_cell": GDS_TOP_CELL, "layer_map_source": map_source,
           "layer_map": {name: list(spec) for name, spec in layer_map.items()},
           "sha256": file_sha256(workdir / "design.gds")}

    versions = {k: v for k, v in tool_versions("gmsh").items() if k != "gmsh"}
    versions |= gds_library_versions()
    record = {"source": source, "design_sha256": file_sha256(design_file),
              "layers": layers, "anchors": anchors, "gds": gds, "versions": versions}
    with open(workdir / "design.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)

    if preview:
        try:
            save_preview(design, workdir / "design.png")
        except Exception as exc:  # a preview must not fail the step
            warnings.warn(f"design preview not saved: {exc}", stacklevel=2)
    return {"n_layers": len(layers), "n_anchors": len(anchors)}
