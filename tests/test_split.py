"""split(structure, line) and Layer/Skeletone/MultiAnchor.split: two halves along a (bent) line."""

import pytest
from shapely import LineString

from zeroheliumkit import (Anchor, Circle, Layer, MultiAnchor, Rectangle, Skeletone, Square,
                           Structure, split)
from zeroheliumkit.design.supercore import GeomCollection


def make() -> Structure:
    s = Structure()
    s.add(Layer("top", Square(20)))
    s.top.cut(Circle(3, (4, 0)))                    # a hole the cut does not touch
    s.add(Layer("gate", Rectangle(2, 2, (-6, 0))))  # entirely on the left
    s.skeletone.add(LineString([(-8, -5), (8, -5)]))
    s.anchors.add([Anchor((-5, 5), 0, "a"), Anchor((5, 5), 45, "b"), Anchor((0, -9), 90, "on")])
    return s


def test_straight_cut_splits_layers_skeletone_and_anchors():
    s = make()
    area = s.top.polygons.area
    left, right = split(s, [(0, -100), (0, 100)])     # walking up: left is x < 0

    assert left.top.polygons.area == pytest.approx(200)
    assert left.top.polygons.area + right.top.polygons.area == pytest.approx(area)
    assert left.gate.polygons.area == pytest.approx(4) and right.gate.polygons.is_empty
    assert left.layers == right.layers == s.layers   # empty layers are kept

    assert left.skeletone.lines.equals(LineString([(-8, -5), (0, -5)]))
    assert right.skeletone.lines.equals(LineString([(0, -5), (8, -5)]))

    assert left.anchors.labels == ["a", "on"] and right.anchors.labels == ["b", "on"]
    assert right.anchors["b"].direction == 45 and left.anchors["on"].direction == 90

    # the original is unchanged
    assert s.top.polygons.area == pytest.approx(area) and s.anchors.labels == ["a", "b", "on"]
    assert s.skeletone.length == pytest.approx(16)


def test_short_line_is_extended_and_direction_decides_left():
    s = make()
    left, right = split(s, LineString([(0, 0), (0, 1)]))   # inside the design, extended both ways
    assert left.anchors.labels == ["a", "on"]
    rleft, rright = split(s, [(0, 1), (0, 0)])              # walking down: sides swap
    assert rleft.anchors.labels == right.anchors.labels
    assert rright.top.polygons.area == pytest.approx(left.top.polygons.area)


def test_bent_line():
    s = make()
    inside, outside = split(s, [(-10, 10), (0, 0), (10, 10)])   # a V: left is inside it
    assert inside.top.polygons.area == pytest.approx(100, abs=0.5)   # minus a sliver of the hole
    assert set(inside.anchors.labels) == {"a", "b"}            # both lie on the V
    assert set(outside.anchors.labels) == {"a", "b", "on"}
    assert inside.skeletone.lines.is_empty                     # the route is below the V


def test_bad_lines():
    s = make()
    with pytest.raises(ValueError, match="two distinct points"):
        split(s, [(0, 0), (0, 0)])
    with pytest.raises(ValueError, match="cross itself"):
        split(s, [(0, 0), (4, 4), (4, 0), (0, 4)])


# ---------------------------------------------------------------- the building blocks

LINE = [(0, -1), (0, 1)]   # extended: the y axis, left is x < 0


def test_layer_split():
    layer = Layer("top", Rectangle(10, 2, (0, 0)), color="red")
    left, right = layer.split(LINE)
    assert left.polygons.area == pytest.approx(10) and right.polygons.area == pytest.approx(10)
    assert left.name == right.name == "top" and left.color == right.color == layer.color
    assert layer.polygons.area == pytest.approx(20)            # unchanged
    assert left is not layer and right is not layer
    only_right, empty_left = Layer("r", Square(2, (5, 0))).split(LINE)[::-1]
    assert empty_left.polygons.is_empty and only_right.polygons.area == pytest.approx(4)


def test_skeletone_split():
    from shapely import MultiLineString
    skeleton = Skeletone(MultiLineString([[(-4, 0), (4, 0)], [(-3, 2), (-1, 2)]]))
    left, right = skeleton.split(LINE)
    assert left.length == pytest.approx(4 + 2) and right.length == pytest.approx(4)
    assert skeleton.length == pytest.approx(10)                # unchanged
    assert Skeletone().split(LINE)[0].lines.is_empty


def test_multianchor_split():
    anchors = MultiAnchor([Anchor((-1, 0), 10, "l"), Anchor((1, 0), 20, "r"), Anchor((0, 5), 30, "on")])
    left, right = anchors.split(LINE)
    assert left.labels == ["l", "on"] and right.labels == ["r", "on"]
    left["on"].move(1, 0)                                      # copies, not shared anchors
    assert right["on"].x == 0 and anchors["on"].x == 0
    assert MultiAnchor().split(LINE)[1].labels == []


def test_split_keeps_the_class_and_skips_nothing():
    g = GeomCollection({"a": Square(4), "b": Square(2, (3, 0))})
    left, right = split(g, LINE)
    assert type(left) is GeomCollection and type(right) is GeomCollection
    assert left.layers == right.layers == ["a", "b"]
    assert left.a.polygons.area == pytest.approx(8) and right.b.polygons.area == pytest.approx(4)
