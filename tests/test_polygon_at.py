"""polygon_at(structure, layer, location), Layer.polygon_at, Layer.remove_at and Layer.remove by index."""

import pytest
from shapely import MultiPolygon, Point

from zeroheliumkit import Anchor, Circle, Layer, Rectangle, Square, Structure, polygon_at
from zeroheliumkit.design.utils import polygon_containing


def make() -> Structure:
    s = Structure()
    s.add(Layer("top", MultiPolygon([Square(10, (0, 0)), Square(10, (20, 0))])))
    s.top.cut(Circle(2, (20, 0)))                   # the right square has a hole
    s.anchors.add([Anchor((0, 0), 0, "mid"), Anchor((5, 0), 0, "edge"), Anchor((50, 0), 0, "far")])
    return s


def test_each_location_type_finds_the_layers_own_polygon():
    s = make()
    left = polygon_at(s, "top", "mid")
    assert left.contains(Point(0, 0)) and any(left.equals(p) for p in s.top.polygons.geoms)
    assert polygon_at(s, "top", s.anchors["mid"]).equals(left)
    assert polygon_at(s, "top", Point(1, 1)).equals(left)
    assert polygon_at(s, "top", (17, 3)).contains(Point(17, 3))
    assert s.top.polygon_at((17, 3)).equals(polygon_at(s, "top", (17, 3)))


def test_outside_on_edge_and_in_a_hole_give_none():
    s = make()
    assert polygon_at(s, "top", "far") is None
    assert polygon_at(s, "top", "edge") is None      # on the outline
    assert polygon_at(s, "top", (20, 0)) is None     # in the hole


def test_on_edge_accepts_outlines_hole_rims_and_rounding_noise():
    s = make()
    left = polygon_at(s, "top", "mid")
    assert polygon_at(s, "top", "edge", on_edge=True).equals(left)
    assert polygon_at(s, "top", (5 + 1e-12, 0), on_edge=True).equals(left)
    rim = polygon_at(s, "top", (22, 0), on_edge=True)  # on the hole's rim
    assert rim is not None and rim.contains(Point(17, 3))
    assert polygon_at(s, "top", (20, 0), on_edge=True) is None   # inside the hole, far from the rim
    assert polygon_at(s, "top", "far", on_edge=True) is None
    assert polygon_at(s, "top", (1, 1), on_edge=True).equals(left)    # strictly inside: unchanged


def test_on_edge_with_touching_polygons_takes_the_nearest_then_the_first():
    touching = MultiPolygon([Rectangle(2, 2, (-1, 0)), Rectangle(2, 2, (1, 0))])  # share x = 0
    first, second = touching.geoms  # shapely makes new objects per access: compare with equals
    assert polygon_containing(touching, (0, 0), on_edge=True).equals(first)
    assert polygon_containing(touching, (0.5, 0)).equals(second)       # strict containment wins


def test_unknown_layer_or_label_raises():
    s = make()
    with pytest.raises(ValueError, match="no layer 'nope'"):
        polygon_at(s, "nope", (0, 0))
    with pytest.raises(ValueError, match="no anchor 'nope'"):
        polygon_at(s, "top", "nope")


def test_remove_at_removes_each_hit_polygon_once():
    s = make()
    out = s.top.remove_at(s.anchors["mid"], (1, 1), Point(-2, 2))   # all three hit the left square
    assert out is s.top
    assert len(s.top.polygons.geoms) == 1 and s.top.polygon_at((17, 3)) is not None


def test_remove_at_on_edge_and_misses():
    s = make()
    with pytest.raises(ValueError, match=r"layer 'top' has no polygon at \(20, 0\)"):
        s.top.remove_at((17, 3), (20, 0))                    # (20, 0) is in the hole
    assert len(s.top.polygons.geoms) == 2                    # a miss removes nothing
    with pytest.raises(ValueError, match=r"\(5, 0\)"):
        s.top.remove_at(Point(5, 0))                          # on an edge
    s.top.remove_at((20, 0), (50, 0), (17, 3), ignore_missing=True)
    assert len(s.top.polygons.geoms) == 1
    s.top.remove_at(s.anchors["edge"], on_edge=True)
    assert s.top.is_empty


def test_remove_by_index_zero_removes_only_that_polygon():
    s = make()
    s.top.remove(0)
    assert len(s.top.polygons.geoms) == 1 and s.top.polygon_at((17, 3)) is not None
    s.top.remove([])
    assert len(s.top.polygons.geoms) == 1
    single = Layer("one", Square(4))                        # a plain Polygon, not a MultiPolygon
    assert single.remove(1).polygons.area == pytest.approx(16)
    assert single.remove().is_empty
