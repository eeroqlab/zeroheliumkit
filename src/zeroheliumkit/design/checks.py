"""
checks.py

Light layout checks, a GDS comparison and a preview picture. Not a DRC.

``check(layout, layer_map, rules)`` finds, per layer (all cells merged, as on the mask):

- ``layer_map``: a layer with polygons that has no GDS layer in the map;
- ``min_feature``: parts narrower than the limit. Each layer is shrunk by half the limit and
  grown back (a morphological opening with mitred corners); what does not come back is too
  narrow. ``value`` is the short side of the smallest rectangle around that part, an estimate
  of its width;
- ``min_spacing``: gaps narrower than the limit. Between separate polygons, ``value`` is their
  exact distance and ``location`` the middle of the closest points. Within one polygon (a
  notch, a slot, a small hole) the polygon is grown by half the limit and shrunk back (a
  closing); what it fills is reported, ``value`` again estimated as above.

What it cannot do: rules between layers (enclosure, overlap, density), widths or gaps along
curves are approximated by the polygon's segments, and sharp corners (below about 23°) are
reported as too narrow (a convex tip) or too close (a concave notch) even when the rest of the
shape is fine. Parts smaller than 0.1 % of the limit squared are ignored as round-off.
"""

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from .gds import normalize_layer_map
from .layout import Layout, is_construction

RULES = ("min_feature", "min_spacing")
# Mitre joins without a limit: corners grown back after a shrink come back as sharp as they
# were, so sharp tips of text and markers are not reported. (Shapely's default, 5, cuts them.)
MITRE = 1e6


def _parts(geometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [g for g in getattr(geometry, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def _width(part: Polygon) -> float:
    """Short side of the minimum rotated rectangle: the width of a strip-like part."""
    rect = part.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return 0.0
    xs = list(rect.exterior.coords)
    sides = [((xs[i + 1][0] - xs[i][0]) ** 2 + (xs[i + 1][1] - xs[i][1]) ** 2) ** 0.5
             for i in range(len(xs) - 1)]
    return min(sides)


def _point(geometry) -> tuple[float, float]:
    p = geometry.representative_point()
    return (round(float(p.x), 6), round(float(p.y), 6))


def _violation(rule, layer, value, limit, location) -> dict:
    return {"rule": rule, "layer": layer,
            "value": None if value is None else round(float(value), 6),
            "limit": None if limit is None else float(limit), "location": location}


def narrow_parts(shape, limit: float) -> list[dict]:
    """Parts of ``shape`` narrower than ``limit``: ``{value, location}`` each."""
    tol = 1e-3 * limit * limit
    opened = shape.buffer(-limit / 2, join_style="mitre", mitre_limit=MITRE).buffer(limit / 2, join_style="mitre", mitre_limit=MITRE)
    return [{"value": _width(p), "location": _point(p)}
            for p in _parts(shape.difference(opened)) if p.area > tol]


def close_gaps(shape, limit: float) -> list[dict]:
    """Gaps narrower than ``limit``: between separate polygons, and within each one."""
    tol = 1e-3 * limit * limit
    polygons = _parts(shape)
    found = []
    tree = STRtree(polygons)
    for i, a in enumerate(polygons):
        for j in tree.query(a.buffer(limit, join_style="mitre", mitre_limit=MITRE)):
            j = int(j)
            if j <= i:
                continue
            b = polygons[j]
            distance = a.distance(b)
            if 0 < distance < limit * (1 - 1e-9):
                pa, pb = nearest_points(a, b)
                found.append({"value": distance,
                              "location": (round((pa.x + pb.x) / 2, 6), round((pa.y + pb.y) / 2, 6))})
    for a in polygons:
        closed = a.buffer(limit / 2, join_style="mitre", mitre_limit=MITRE).buffer(-limit / 2, join_style="mitre", mitre_limit=MITRE)
        found += [{"value": _width(p), "location": _point(p)}
                  for p in _parts(closed.difference(a)) if p.area > tol]
    return found


def check(layout, layer_map: Mapping, rules: Mapping) -> list[dict]:
    """
    Light checks of a layout (see the module docstring). Each violation is
    ``{rule, layer, value, limit, location: (x, y)}``; an empty list means it passed.

    Args:
        layout: A Layout (a die) or a Structure.
        layer_map: ``{layer name: (layer, datatype)}``; every layer with polygons must be in it.
        rules: ``{"min_feature": {layer: µm}, "min_spacing": {layer: µm}}``. Layers the layout
            does not have are skipped; other rule names are not checked (a warning says so).
    """
    layout = Layout.of(layout)
    mapping = normalize_layer_map(layer_map)
    unknown = sorted(set(rules) - set(RULES))
    if unknown:
        warnings.warn(f"check: rules {unknown} are not checked (it checks {list(RULES)})",
                      stacklevel=2)
    violations = []
    merged = {name: layout.merged(name) for name in layout.layer_names()}
    for name, shape in merged.items():
        if not shape.is_empty and name not in mapping:
            violations.append(_violation("layer_map", name, None, None, _point(shape)))
    for rule, finder in (("min_feature", narrow_parts), ("min_spacing", close_gaps)):
        for name, limit in (rules.get(rule) or {}).items():
            if is_construction(name) or name not in merged or merged[name].is_empty:
                continue
            for found in finder(merged[name], float(limit)):
                violations.append(_violation(rule, name, found["value"], limit, found["location"]))
    return sorted(violations, key=lambda v: (v["rule"], v["layer"], v["location"]))


# ---------------------------------------------------------------------- GDS comparison

def _polygons_by_layer(path) -> dict[tuple[int, int], list]:
    import gdstk
    library = gdstk.read_gds(str(path))
    found: dict[tuple[int, int], list] = {}
    for top in library.top_level():
        flat = top.copy(f"{top.name}__flat", deep_copy=True).flatten()
        for polygon in flat.polygons:
            found.setdefault((polygon.layer, polygon.datatype), []).append(polygon)
    return found


def diff(gds_a: str | Path, gds_b: str | Path, path_png: str | Path | None = None) -> dict[str, float]:
    """
    Per-layer XOR area (µm²) of two GDS files, keyed ``"layer/datatype"``: 0 everywhere means the
    same geometry, whatever the bytes. Every top cell is flattened. With ``path_png``, also a
    picture: file A's outlines in grey, the differences in red.
    """
    import gdstk
    a, b = _polygons_by_layer(gds_a), _polygons_by_layer(gds_b)
    areas, xor_shapes = {}, []
    for key in sorted(set(a) | set(b)):
        xor = gdstk.boolean(a.get(key, []), b.get(key, []), "xor", layer=key[0], datatype=key[1])
        areas[f"{key[0]}/{key[1]}"] = round(sum(p.area() for p in xor), 9)
        xor_shapes += xor
    if path_png is not None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        try:
            for polygons, kw in ((sum(a.values(), []), {"fill": False, "edgecolor": "0.6", "lw": 0.5}),
                                 (xor_shapes, {"facecolor": "red", "edgecolor": "red", "lw": 0.5})):
                for p in polygons:
                    ax.add_patch(plt.Polygon(p.points, closed=True, **kw))
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.set_title("differences (red): " + ", ".join(f"{k}: {v:g}" for k, v in areas.items() if v)
                         if any(areas.values()) else "no differences")
            fig.savefig(path_png, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
    return areas


# ---------------------------------------------------------------------- preview

PALETTE = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3",
           "#8C8C8C", "#CCB974", "#64B5CD")


def preview(layout, path: str | Path, labels: Mapping[str, Sequence[float]] | None = None) -> None:
    """
    A PNG of the layout: each layer in its own colour (half transparent), construction layers
    as dashed outlines, and optional text ``labels`` ``{text: (x, y)}``, e.g. placement names.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    layout = Layout.of(layout)

    def patch(polygon: Polygon, **kw):
        rings = [polygon.exterior, *polygon.interiors]
        verts, codes = [], []
        for ring in rings:
            pts = list(ring.coords)
            verts += pts
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(pts) - 2) + [MplPath.CLOSEPOLY]
        return PathPatch(MplPath(verts, codes), **kw)

    fig, ax = plt.subplots(figsize=(8, 8))
    try:
        names = layout.layer_names(construction=True)
        for i, name in enumerate(names):
            shape = layout.merged(name)
            for polygon in _parts(shape):
                if is_construction(name):
                    ax.add_patch(patch(polygon, fill=False, edgecolor="0.4", lw=0.8, ls="--"))
                else:
                    ax.add_patch(patch(polygon, facecolor=PALETTE[i % len(PALETTE)], alpha=0.6,
                                       edgecolor="black", lw=0.3, label=None))
        for text, (x, y) in (labels or {}).items():
            ax.text(x, y, text, ha="center", va="center", fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE[i % len(PALETTE)], alpha=0.6)
                   for i, n in enumerate(names) if not is_construction(n)]
        if handles:
            ax.legend(handles, [n for n in names if not is_construction(n)], loc="upper right",
                      fontsize=7)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
