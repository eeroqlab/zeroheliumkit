"""
step.py

The design step for scripts and simflow stages: a design in a folder of its own, ready for the
mesh step. Two sources, given in a plain config (dict, YAML or OmegaConf)::

    builder: mypackage.devices:make_trap   # "module:function" returning a Structure (or dict of layers)
    params: {gate_length: 2.5}             # keyword arguments of the function

or::

    pickle: devices/dev3.pickle            # an exported design (Structure.export_pickle)

Writes ``design.pickle`` (what the mesh step reads), ``design.yaml`` (the source, its content
hashes, the layers and anchors, versions) and ``design.png`` (a preview).

Keys starting with ``_`` are execution details (simflow keeps them out of its hashes) and are
ignored.

Cache note: a sweep tool that decides from the config whether a design is up to date cannot see
a change inside the builder's code or a rewritten pickle file. ``design.yaml`` records the SHA-256
of the builder's source file and of the pickle, so such stale results can be found afterwards.
"""

import copy
import hashlib
import importlib
import inspect
import pickle
import shutil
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

OUTPUTS = ("design.pickle", "design.yaml", "design.png")


def import_builder(spec: str):
    """The function named by ``"package.module:function"`` (``function`` may be dotted)."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"builder must look like 'package.module:function', got {spec!r}")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"builder {spec!r} is not callable")
    return obj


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
    unknown = set(cfg) - ({"builder", "params"} if kind == "builder" else {"pickle"})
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
        if isinstance(design, Entity):
            # as_dict() changes the layers it exports (multipolygonize), so export a copy
            copy.deepcopy(design).export_pickle(str(design_file.with_suffix("")))
        elif isinstance(design, Mapping):
            with open(design_file, "wb") as f:
                pickle.dump(dict(design), f)
        else:
            raise TypeError(f"builder {cfg['builder']!r} returned {type(design).__name__}; "
                            f"expected a Structure, Entity or dict of layers")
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
        shutil.copyfile(src, design_file)
        design = Reader_Pickle(str(design_file)).geometries
        if not design:
            raise ValueError(f"could not read a design from {src}")
        source = {"pickle": str(src.resolve()), "pickle_sha256": file_sha256(src)}

    layers, anchors = _layers_and_anchors(design)
    versions = {k: v for k, v in tool_versions("gmsh").items() if k != "gmsh"}
    record = {"source": source, "design_sha256": file_sha256(design_file),
              "layers": layers, "anchors": anchors, "versions": versions}
    with open(workdir / "design.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)

    if preview:
        try:
            save_preview(design, workdir / "design.png")
        except Exception as exc:  # a preview must not fail the step
            warnings.warn(f"design preview not saved: {exc}", stacklevel=2)
    return {"n_layers": len(layers), "n_anchors": len(anchors)}
