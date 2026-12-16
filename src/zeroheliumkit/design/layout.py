"""
layout.py

Layouts for chip dies: a design, or a die made of a frame and placed designs.

A ``Layout`` is a set of named cells, each a Structure:

- a design as built: one unnamed cell, ``{"": structure}``;
- a placed design (``place(..., namespace="q1")``): its cells renamed with the namespace;
- a die (``compose(frame, placed, top_cell)``): the frame's cell plus every placed cell.

Writing a layout with named cells gives one GDS subcell per cell under the top cell
(see ``write_gds``), so placements stay separate and traceable. Geometry is always in die
coordinates (µm): ``place`` transforms the polygons themselves, so subcells are referenced
without any transform.

Anchors: those of the base cell (a design's only cell, a die's frame) keep their labels; those of
every other cell are prefixed with the cell name, ``"q1/center"``.

Layers whose name starts with ``_`` are construction layers (e.g. a frame's ``_usable`` area):
they are never written to GDS, checked or counted in footprints.
"""

import copy
import re
from collections.abc import Iterable, Mapping

from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from .core import Entity

CELL_NAME = re.compile(r"[A-Za-z0-9_.$?\-]+")
SEPARATOR = "/"


def is_construction(layer_name: str) -> bool:
    """Layers named ``_...`` describe the layout (usable area, keep-outs); they are not mask data."""
    return str(layer_name).startswith("_")


class Layout:
    """
    Named cells (Structures) in die coordinates, plus which cell's anchors are unprefixed.

    Args:
        cells (Mapping[str, Entity]): ``{cell name: Structure}``; ``""`` for an unnamed design.
        base (str | None): The cell whose anchors keep their labels. Defaults to the only cell
            when there is just one unnamed cell, else None.
        top_cell (str | None): The die's top cell name set by ``compose`` (for reference only;
            ``write_gds`` takes its own).
    """

    __slots__ = ("cells", "base", "top_cell")

    def __init__(self, cells: Mapping[str, Entity], base: str | None = None,
                 top_cell: str | None = None):
        self.cells = dict(cells)
        for name, cell in self.cells.items():
            if not isinstance(cell, Entity):
                raise TypeError(f"cell {name!r} is {type(cell).__name__}, not a Structure")
            if name and not CELL_NAME.fullmatch(name):
                raise ValueError(f"cell name {name!r}: use letters, digits and _ - . $ ?")
        if base is None and list(self.cells) == [""]:
            base = ""
        if base is not None and base not in self.cells:
            raise ValueError(f"base cell {base!r} is not one of the cells {list(self.cells)}")
        self.base = base
        self.top_cell = top_cell

    @classmethod
    def of(cls, design) -> "Layout":
        """A Layout from a Layout (returned as is) or a Structure/Entity (one unnamed cell)."""
        if isinstance(design, Layout):
            return design
        if isinstance(design, Entity):
            return cls({"": design})
        raise TypeError(f"expected a Layout or a Structure, got {type(design).__name__}")

    def __repr__(self) -> str:
        return f"Layout(cells={list(self.cells)}, base={self.base!r})"

    # ------------------------------------------------------------------ queries

    def layer_names(self, construction: bool = False) -> list[str]:
        """Layer names over all cells, in first-seen order."""
        names = {}
        for cell in self.cells.values():
            for name in cell.layers:
                if construction or not is_construction(name):
                    names.setdefault(name, None)
        return list(names)

    def merged(self, layer: str):
        """The union of a layer's polygons over all cells (a shapely geometry, maybe empty)."""
        parts = [getattr(cell, layer).polygons for cell in self.cells.values()
                 if cell.has_layer(layer)]
        return unary_union([p for p in parts if not p.is_empty]) if parts else Polygon()

    def anchor_points(self) -> dict[str, tuple[float, float]]:
        """``{name: (x, y)}``: the base cell's labels as they are, other cells' prefixed."""
        points = {}
        for cell_name, cell in self.cells.items():
            prefix = "" if cell_name == self.base else f"{cell_name}{SEPARATOR}"
            for anchor in cell.anchors.multipoint:
                points[prefix + anchor.label] = (float(anchor.x), float(anchor.y))
        return points

    def anchor(self, name: str):
        """The Anchor object with the qualified ``name`` (see anchor_points)."""
        for cell_name, cell in self.cells.items():
            prefix = "" if cell_name == self.base else f"{cell_name}{SEPARATOR}"
            if name.startswith(prefix):
                label = name[len(prefix):]
                if label in cell.anchors.labels:
                    return cell.anchors[label]
        raise KeyError(f"the layout has no anchor {name!r} (anchors: "
                       f"{', '.join(self.anchor_points()) or 'none'})")


# ---------------------------------------------------------------------- transforms

def place(layout, anchor: str, at: tuple, rot: float = 0, mirror: bool = False,
          namespace: str = "") -> Layout:
    """
    A transformed copy of ``layout``: mirror about the x-axis through ``anchor`` (if
    ``mirror``), then rotate by ``rot`` degrees counter-clockwise about it, then move it so the
    anchor lands on ``at``. Polygons, anchors (positions and directions) and skeletons move
    together. Every cell name gets the ``namespace`` prefix (an unnamed design's cell becomes
    ``namespace``); the input is not changed.
    """
    layout = Layout.of(layout)
    if namespace and not CELL_NAME.fullmatch(namespace):
        raise ValueError(f"namespace {namespace!r}: use letters, digits and _ - . $ ?")
    pivot = layout.anchor(anchor)
    px, py = float(pivot.x), float(pivot.y)
    ax, ay = (float(v) for v in at)

    cells = {}
    for name, cell in layout.cells.items():
        cell = copy.deepcopy(cell)
        cell.move(-px, -py)
        if mirror:
            cell.mirror("x", keep_original=False, update_labels=False)
        if rot:
            cell.rotate(rot, (0, 0))
        cell.move(ax, ay)
        new_name = (f"{namespace}_{name}" if name else namespace) if namespace else name
        cells[new_name] = cell
    base = layout.base if not namespace else None
    return Layout(cells, base=base)


def compose(frame, placed: Iterable, top_cell: str) -> Layout:
    """
    One die: the frame's cell (named ``frame`` if unnamed; its anchors keep their labels) plus
    every cell of the placed layouts (their anchors prefixed with the cell name).

    Raises:
        ValueError: for a placed design without a namespace, or two cells of the same name.
    """
    frame = Layout.of(frame)
    if len(frame.cells) != 1:
        raise ValueError(f"the frame must be one cell, got {list(frame.cells)}")
    ((frame_name, frame_cell),) = frame.cells.items()
    frame_name = frame_name or "frame"
    cells = {frame_name: frame_cell}
    for item in placed:
        item = Layout.of(item)
        for name, cell in item.cells.items():
            if not name:
                raise ValueError("a placed design has no cell name: place it with a namespace")
            if name in cells:
                raise ValueError(f"two cells are named {name!r}: give each placement its own "
                                 f"namespace")
            cells[name] = cell
    return Layout(cells, base=frame_name, top_cell=top_cell)


# ---------------------------------------------------------------------- footprints

def as_point_lists(geometry) -> list[list[tuple[float, float]]]:
    """Exterior outlines of a (multi)polygon as lists of (x, y), without the closing point."""
    if geometry.is_empty:
        return []
    polygons = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
    return [[(float(x), float(y)) for x, y in list(p.exterior.coords)[:-1]] for p in polygons]


def footprint(layout, margin: float = 0, mode: str = "bbox",
              layers: Iterable[str] | None = None) -> list[list[tuple[float, float]]]:
    """
    The area the layout occupies, grown by ``margin`` (µm), as polygons (lists of (x, y)).

    Args:
        mode (str): ``"bbox"``: one rectangle around everything (default); ``"hull"``: the
            convex hull; ``"exact"``: the union of all polygons (outer outlines; holes are not
            returned, so it covers them).
        layers: Only these layers. Defaults to every layer except construction layers.
    """
    layout = Layout.of(layout)
    names = list(layers) if layers is not None else layout.layer_names()
    shapes = unary_union([layout.merged(name) for name in names])
    if shapes.is_empty:
        return []
    if mode == "bbox":
        x0, y0, x1, y1 = shapes.bounds
        return as_point_lists(box(x0 - margin, y0 - margin, x1 + margin, y1 + margin))
    if mode == "hull":
        shape = shapes.convex_hull
    elif mode == "exact":
        shape = shapes
    else:
        raise ValueError(f"footprint mode {mode!r}: choose 'bbox', 'hull' or 'exact'")
    if margin:
        shape = shape.buffer(margin, join_style="mitre")
    return as_point_lists(shape)
