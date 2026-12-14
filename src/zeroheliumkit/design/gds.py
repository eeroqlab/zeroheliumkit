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
"""

import copy
import datetime
import os
from collections.abc import Mapping
from pathlib import Path

import gdstk

from .anchors import Layer
from .core import Entity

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
    """The layers of a Structure/Entity or of a dict of layers (a pickle), in their order."""
    if isinstance(design, Entity):
        return {name: getattr(design, name) for name in design.layers}
    if isinstance(design, Mapping):
        return {name: item for name, item in design.items() if isinstance(item, Layer)}
    raise TypeError(f"expected a Structure, Entity or dict of layers, got {type(design).__name__}")


def write_gds(design, path: str | Path, layer_map: Mapping, top_cell: str = "toplevel", *,
              overwrite: bool = False) -> None:
    """
    Writes ``design`` to the GDS file ``path`` (used as given; no suffix is added).

    Args:
        design: A Structure/Entity, or a dict of layers (as read from a pickle). Not modified.
        path (str | Path): The file to write.
        layer_map (Mapping): ``{layer name: (layer, datatype)}``. Every layer with polygons
            must be in it; names the design does not have are ignored (one map can serve many
            designs). Layers without polygons are left out of the file.
        top_cell (str): Name of the file's only cell. Defaults to "toplevel".
        overwrite (bool): Replace an existing file. Defaults to False.

    Raises:
        ValueError: if a layer with polygons is not in ``layer_map`` (naming it), or the map
            is malformed.
        FileExistsError: if ``path`` exists and ``overwrite`` is False.
    """
    path = Path(path)
    mapping = normalize_layer_map(layer_map)
    layers = design_layers(design)
    used = [name for name, layer in layers.items() if not layer.polygons.is_empty]
    missing = [name for name in used if name not in mapping]
    if missing:
        raise ValueError(f"layer_map has no GDS layer for {', '.join(missing)} (the design's "
                         f"layers: {', '.join(used)}; the map's: {', '.join(mapping) or 'none'})")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")

    cell = gdstk.Cell(top_cell)
    for name in used:
        layer = copy.deepcopy(layers[name])  # remove_holes and multipolygonize change a layer
        layer.remove_holes()
        layer.multipolygonize()
        gds_layer, datatype = mapping[name]
        for polygon in layer.polygons.geoms:
            points = list(polygon.exterior.coords)
            if len(points) > 1 and points[0] == points[-1]:
                points = points[:-1]
            if len(points) >= 3:
                cell.add(gdstk.Polygon(points, layer=gds_layer, datatype=datatype))

    library = gdstk.Library()
    library.add(cell)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        library.write_gds(str(temporary), timestamp=GDS_TIMESTAMP)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
