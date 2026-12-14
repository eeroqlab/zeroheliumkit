"""
frames.py

Die frames and on-chip text.

- ``text_label``: text as polygons on one layer (ZHK's built-in stroke font), sized by its
  capital height and positioned by a point of its bounding box.
- ``frame``: a generic die frame: outline, dicing lanes, alignment markers and a text label, with
  anchors at the centre and corners, and its usable area as the construction layer ``_usable``.
- ``usable_area``: that area as outlines, for checking that placements stay inside it.

Frame builders of a project follow the same convention: a function returning a Structure with
anchors ``center`` (and corners as needed) and a ``_usable`` layer. Coordinates are µm, with the
die's lower-left corner at (0, 0).
"""

from collections.abc import Mapping, Sequence

from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from .anchors import Anchor, Layer
from .core import Structure
from .layout import Layout
from .utils import polygonize_text

USABLE = "_usable"
FRAME_LAYERS = {"outline": "frame", "lane": "frame", "marker": "frame", "label": "label"}
TEXT_ANCHORS = ("center", "ll", "lr", "ul", "ur", "left", "right", "top", "bottom")


def _box_point(bounds, anchor: str) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    points = {"center": (xm, ym), "ll": (x0, y0), "lr": (x1, y0), "ul": (x0, y1),
              "ur": (x1, y1), "left": (x0, ym), "right": (x1, ym), "top": (xm, y1),
              "bottom": (xm, y0)}
    if anchor not in points:
        raise ValueError(f"anchor {anchor!r}: choose one of {', '.join(TEXT_ANCHORS)}")
    return points[anchor]


def _cap_height() -> float:
    """Height of a capital H of the stroke font at size 1000."""
    _, y0, _, y1 = polygonize_text("H", size=1000).bounds
    return y1 - y0


def text_geometry(text: str, height: float, at: Sequence[float] = (0, 0),
                  anchor: str = "center"):
    """
    Text as a shapely geometry: capital letters ``height`` µm tall, the point ``anchor`` of its
    bounding box (``center``, ``ll``, ``lr``, ``ul``, ``ur``, ``left``, ``right``, ``top``,
    ``bottom``) at ``at``. Characters: printable ASCII, space and µ; ``\\n`` starts a new line.
    """
    if height <= 0:
        raise ValueError(f"text height must be positive, got {height}")
    shape = polygonize_text(text, size=1000)
    scale = height / _cap_height()
    shape = affinity.scale(shape, scale, scale, origin=(0, 0))
    px, py = _box_point(shape.bounds, anchor)
    return affinity.translate(shape, at[0] - px, at[1] - py)


def text_label(text: str, layer: str, height: float, at: Sequence[float],
               anchor: str = "center") -> Structure:
    """
    A Structure with ``text`` on ``layer`` (see text_geometry), e.g. ``CQ-T003-A`` on a frame or
    ``CQ-D007 wide_gap`` in a design. The same arguments give the same polygons.
    """
    s = Structure()
    s.add(Layer(layer, text_geometry(text, height, at, anchor)))
    return s


def _marker(kind: str, center: Sequence[float], size: float) -> Polygon:
    cx, cy = center
    if kind == "cross":
        arm = size / 5
        return unary_union([box(cx - size / 2, cy - arm / 2, cx + size / 2, cy + arm / 2),
                            box(cx - arm / 2, cy - size / 2, cx + arm / 2, cy + size / 2)])
    if kind == "square":
        return box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
    raise ValueError(f"marker shape {kind!r}: choose 'cross' or 'square'")


def frame(size: float | Sequence[float], lane: float, markers="corners", label=None,
          layers: Mapping[str, str] | None = None, marker_size: float = 100.0,
          keepout: float | None = None, outline_width: float = 2.0) -> Structure:
    """
    A die frame, lower-left corner at (0, 0) (µm).

    Args:
        size: The die size, ``w`` or ``(w, h)``.
        lane: Width of the dicing lane along each edge, inside the die (0: none).
        markers: ``"corners"``: a cross in each corner just inside the lanes (default); ``None``
            or ``[]``: none; or a list of ``{at: (x, y), size: ..., shape: "cross" | "square"}``.
        label: ``None``, a text centred along the bottom edge just inside the lane (clear of
            the corner markers), or ``{text, height, at, anchor}`` (as for text_label; height
            defaults to 50).
        layers: Logical layer per part: ``outline``, ``lane``, ``marker``, ``label``. Defaults to
            ``frame`` for the first three and ``label`` for the text.
        marker_size: Size of the default markers and default for listed ones.
        keepout: Clearance around each marker and the label that placements must keep.
            Defaults to the marker size (and to the text height for the label).
        outline_width: Width of the outline drawn along the die edge.

    Returns:
        Structure: the frame's layers, anchors ``center``, ``ll``, ``lr``, ``ul``, ``ur`` (the
        die corners) and the construction layer ``_usable``: the area inside the lanes, minus
        the keep-outs of the markers and the label.
    """
    w, h = (float(size), float(size)) if isinstance(size, (int, float)) else map(float, size)
    if w <= 0 or h <= 0 or lane < 0 or 2 * lane >= min(w, h):
        raise ValueError(f"frame: size {size} and lane {lane} leave no area inside the lanes")
    roles = dict(FRAME_LAYERS) | dict(layers or {})
    unknown = set(roles) - set(FRAME_LAYERS)
    if unknown:
        raise ValueError(f"frame layers: unknown parts {sorted(unknown)}; "
                         f"choose from {list(FRAME_LAYERS)}")

    parts: dict[str, list] = {}
    die, inner = box(0, 0, w, h), box(lane, lane, w - lane, h - lane)
    if outline_width > 0:
        parts.setdefault(roles["outline"], []).append(
            die.difference(box(outline_width, outline_width, w - outline_width, h - outline_width)))
    if lane > 0:
        parts.setdefault(roles["lane"], []).append(die.difference(inner))

    keepouts = []
    if markers == "corners":
        offset = lane + marker_size
        markers = [{"at": (x, y)} for x, y in ((offset, offset), (w - offset, offset),
                                               (offset, h - offset), (w - offset, h - offset))]
    for m in markers or []:
        msize = float(m.get("size", marker_size))
        shape = _marker(m.get("shape", "cross"), m["at"], msize)
        parts.setdefault(roles["marker"], []).append(shape)
        margin = msize if keepout is None else keepout
        keepouts.append(box(*shape.bounds).buffer(margin, join_style="mitre"))

    if label is not None:
        spec = {"text": label} if isinstance(label, str) else dict(label)
        height = float(spec.get("height", 50.0))
        if "at" in spec:
            text = text_geometry(spec["text"], height, spec["at"], spec.get("anchor", "center"))
        else:
            text = text_geometry(spec["text"], height, (w / 2, lane + height / 2), "bottom")
        parts.setdefault(roles["label"], []).append(text)
        margin = height if keepout is None else keepout
        keepouts.append(box(*text.bounds).buffer(margin, join_style="mitre"))

    s = Structure()
    for name, shapes in parts.items():
        s.add(Layer(name, unary_union(shapes)))
    usable = inner.difference(unary_union(keepouts)) if keepouts else inner
    s.add(Layer(USABLE, usable))
    s.anchors.add([Anchor((w / 2, h / 2), 0, "center"), Anchor((0, 0), 0, "ll"),
                   Anchor((w, 0), 0, "lr"), Anchor((0, h), 0, "ul"), Anchor((w, h), 0, "ur")])
    return s


def usable_area(frame_layout) -> list[list[tuple[float, float]]]:
    """
    The usable area of a frame (its ``_usable`` layer) as rings of (x, y): the first is the
    outside boundary, any further ones are holes (keep-outs inside the area). Coordinates are
    the frame's, which are the die's.

    Raises:
        ValueError: if the frame has no ``_usable`` layer or it is not one connected area.
    """
    layout = Layout.of(frame_layout)
    base = layout.cells.get(layout.base) if layout.base is not None else None
    cell = base if base is not None else next(iter(layout.cells.values()))
    if not cell.has_layer(USABLE) or getattr(cell, USABLE).polygons.is_empty:
        raise ValueError("the frame has no usable area: frame builders declare it as a "
                         f"'{USABLE}' layer")
    area = getattr(cell, USABLE).polygons
    if isinstance(area, MultiPolygon):
        if len(area.geoms) != 1:
            raise ValueError(f"the frame's usable area is {len(area.geoms)} separate parts; "
                             f"usable_area returns one area")
        area = area.geoms[0]
    rings = [area.exterior, *area.interiors]
    return [[(float(x), float(y)) for x, y in list(ring.coords)[:-1]] for ring in rings]
