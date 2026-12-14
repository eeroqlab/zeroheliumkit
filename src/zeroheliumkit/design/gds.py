"""
gds.py

``write_gds``: a reproducible GDS file of a design, with GDS layer numbers from a layer map
given for this write only.

Unlike ``Structure.export_gds`` (which uses each layer's ``gds_spec``, stores the current time
and overwrites silently):

- the same design gives a byte-identical file: a fixed timestamp, layers in the design's order
  and polygons in their stored order (with the same versions of ZHK, shapely/GEOS and gdstk);
- logical layer names are mapped to ``(layer, datatype)`` only here, from ``layer_map``; the
  design's ``gds_spec`` values are neither read nor changed;
- a layer with polygons that is missing from ``layer_map`` is an error naming it;
- an existing file is an error unless ``overwrite=True``.

A die (a ``Layout`` from ``compose``) is written as a top cell referencing one subcell per
placement, named ``<top_cell>_<cell name>`` so that cell names stay unique when the fab merges
several dies' files; the subcells are referenced without transform (``place`` already moved
their polygons). ``flatten=True`` writes everything into the top cell instead. Construction
layers (named ``_...``) are never written.
"""

import copy
import datetime
import os
import re
from collections.abc import Mapping
from pathlib import Path

import gdstk

from .anchors import Layer
from .core import Entity
from .layout import Layout, is_construction

# The time stored in every file, so that the bytes depend on the design only.
GDS_TIMESTAMP = datetime.datetime(2000, 1, 1)


def normalize_layer_map(layer_map: Mapping) -> dict[str, tuple[int, int]]:
    """``{name: (layer, datatype)}`` from a mapping of names to pairs (tuples or YAML lists)."""
    if not isinstance(layer_map, Mapping):
        raise TypeError(f"layer_map must map layer names to (layer, datatype), got {layer_map!r}")
    result = {}
    for name, spec in layer_map.items():
        try:
            layer, datatype = spec
        except (TypeError, ValueError):
            raise ValueError(f"layer_map[{name!r}] must be (layer, datatype), got {spec!r}") from None
        for value in (layer, datatype):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 65535:
                raise ValueError(f"layer_map[{name!r}] must be two integers 0..65535, got {spec!r}")
        result[str(name)] = (layer, datatype)
    return result


def design_layers(design) -> dict[str, Layer]:
    """
    The mask layers of a Structure/Entity or of a dict of layers (a pickle), in their order;
    construction layers (``_...``) are left out.
    """
    if isinstance(design, Entity):
        layers = {name: getattr(design, name) for name in design.layers}
    elif isinstance(design, Mapping):
        layers = {name: item for name, item in design.items() if isinstance(item, Layer)}
    else:
        raise TypeError(f"expected a Structure, Entity or dict of layers, got "
                        f"{type(design).__name__}")
    return {name: layer for name, layer in layers.items() if not is_construction(name)}


def gds_polygons(layer: Layer, gds_layer: int, datatype: int) -> list:
    """gdstk polygons of a layer: holes cut into the outlines, on a copy of the layer."""
    layer = copy.deepcopy(layer)  # remove_holes and multipolygonize change a layer
    layer.remove_holes()
    layer.multipolygonize()
    polygons = []
    for polygon in layer.polygons.geoms:
        points = list(polygon.exterior.coords)
        if len(points) > 1 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) >= 3:
            polygons.append(gdstk.Polygon(points, layer=gds_layer, datatype=datatype))
    return polygons


def gds_cell_names(design, top_cell: str = "toplevel", *, flatten: bool = False) -> list[str]:
    """
    The cell names ``write_gds`` writes for ``design``, in the order it writes them: for a die,
    ``<top_cell>_<cell name>`` per cell sorted by name, then ``top_cell``; for a single design
    or with ``flatten=True``, ``[top_cell]``.
    """
    if isinstance(design, Layout) and not flatten and list(design.cells) != [""]:
        return [f"{top_cell}_{name}" for name in sorted(design.cells)] + [top_cell]
    return [top_cell]


def check_cell_names(names: list[str], policy: Mapping | None) -> None:
    """
    Checks GDS cell names against a policy ``{"charset": "<regex character class>", "max_len":
    int}`` (either key may be left out), e.g. ``{"charset": "A-Za-z0-9_?$", "max_len": 32}`` for
    the original GDSII rule. Names are never changed.

    Raises:
        ValueError: listing every name that breaks a rule, and the rule; or for a malformed
            policy (unknown keys, an invalid character class, a max_len that is not a positive
            integer).
    """
    if policy is None:
        return
    policy = dict(policy)
    unknown = set(policy) - {"charset", "max_len"}
    if unknown:
        raise ValueError(f"cell_names policy: unknown keys {sorted(unknown)}; "
                         f"use 'charset' and 'max_len'")
    charset, max_len = policy.get("charset"), policy.get("max_len")
    if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, int)
                                or max_len < 1):
        raise ValueError(f"cell_names policy: max_len must be a positive integer, got {max_len!r}")
    allowed = None
    if charset is not None:
        if not isinstance(charset, str) or not charset or "]" in charset.replace("\\]", ""):
            raise ValueError(f"cell_names policy: charset must be the inside of a regex character "
                             f"class such as 'A-Za-z0-9_?$', got {charset!r}")
        try:
            allowed = re.compile(f"[{charset}]")
        except re.error as exc:
            raise ValueError(f"cell_names policy: charset {charset!r} is not a valid regex "
                             f"character class ({exc})") from None
    problems = []
    for name in names:
        broken = []
        if allowed is not None:
            bad = sorted({ch for ch in name if not allowed.fullmatch(ch)})
            if bad or not name:
                broken.append(f"characters {''.join(bad)!r} not in [{charset}]" if bad
                              else "empty name")
        if max_len is not None and len(name) > max_len:
            broken.append(f"{len(name)} characters, more than max_len {max_len}")
        if broken:
            problems.append(f"{name!r}: {'; '.join(broken)}")
    if problems:
        raise ValueError(f"{len(problems)} GDS cell name(s) break the cell_names policy:\n  "
                         + "\n  ".join(problems))


def write_gds(design, path: str | Path, layer_map: Mapping, top_cell: str = "toplevel", *,
              overwrite: bool = False, flatten: bool = False,
              cell_names: Mapping | None = None) -> None:
    """
    Writes ``design`` to the GDS file ``path`` (used as given; no suffix is added).

    Args:
        design: A Structure/Entity, a dict of layers (as read from a pickle) or a Layout (a
            die). Not modified.
        path (str | Path): The file to write.
        layer_map (Mapping): ``{layer name: (layer, datatype)}``. Every layer with polygons
            must be in it; names the design does not have are ignored (one map can serve many
            designs). Layers without polygons are left out of the file.
        top_cell (str): Name of the top cell. Defaults to "toplevel".
        overwrite (bool): Replace an existing file. Defaults to False.
        flatten (bool): Write a die's cells into the top cell instead of one subcell each.
        cell_names (Mapping, optional): A policy for every cell name written,
            ``{"charset": "A-Za-z0-9_?$", "max_len": 32}`` (see check_cell_names), checked before
            anything is written. Names are never changed. Defaults to no check.

    Raises:
        ValueError: if a layer with polygons is not in ``layer_map`` (naming it), the map is
            malformed, or cell names break ``cell_names`` (listing all of them).
        FileExistsError: if ``path`` exists and ``overwrite`` is False.
    """
    path = Path(path)
    mapping = normalize_layer_map(layer_map)
    check_cell_names(gds_cell_names(design, top_cell, flatten=flatten), cell_names)
    if isinstance(design, Layout):
        cells = {name: design_layers(cell) for name, cell in sorted(design.cells.items())}
    else:
        cells = {"": design_layers(design)}
    used = {}
    for layers in cells.values():
        for name, layer in layers.items():
            if not layer.polygons.is_empty:
                used.setdefault(name, None)
    missing = [name for name in used if name not in mapping]
    if missing:
        raise ValueError(f"layer_map has no GDS layer for {', '.join(missing)} (the design's "
                         f"layers: {', '.join(used)}; the map's: {', '.join(mapping) or 'none'})")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")

    def polygons_of(layers):
        return [polygon for name, layer in layers.items()
                if not layer.polygons.is_empty
                for polygon in gds_polygons(layer, *mapping[name])]

    library = gdstk.Library()
    top = gdstk.Cell(top_cell)
    if flatten or list(cells) == [""]:  # one cell
        for layers in cells.values():
            top.add(*polygons_of(layers))
    else:  # a die: one subcell per cell, in name order, referenced without transform
        names = [f"{top_cell}_{name}" for name in cells]
        if len(set(names) | {top_cell}) != len(names) + 1:
            raise ValueError(f"cell names {names} clash with the top cell {top_cell!r}")
        for gds_name, layers in zip(names, cells.values()):
            sub = gdstk.Cell(gds_name)
            sub.add(*polygons_of(layers))
            library.add(sub)
            top.add(gdstk.Reference(sub))
    library.add(top)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        library.write_gds(str(temporary), timestamp=GDS_TIMESTAMP)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
