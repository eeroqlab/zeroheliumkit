"""Anchor.relabel and MultiAnchor.relabel: text added before and/or after anchor labels."""

import pytest

from zeroheliumkit import (Anchor, ContinuousLineBuilder, Layer, MultiAnchor, ObjsAlongConfig,
                           RoutingConfig, Square, Structure)


def anchors(*labels):
    return MultiAnchor([Anchor((i, 0), 0, label) for i, label in enumerate(labels)])


def test_anchor_prefix_and_suffix():
    a = Anchor((1, 2), 30, "port")
    assert a.relabel(prefix="q1_") is a
    assert a.label == "q1_port"
    assert a.relabel(suffix="_in").label == "q1_port_in"
    assert a.relabel("<", ">").label == "<q1_port_in>"
    assert a.relabel().label == "<q1_port_in>"
    assert (a.coords, a.direction) == ((1, 2), 30)
    assert Anchor((0, 0)).relabel("p").label == "p"     # no label yet


def test_multianchor_all_or_some():
    ma = anchors("a", "b", "ab")
    assert ma.relabel(prefix="q_") is ma
    assert ma.labels == ["q_a", "q_b", "q_ab"]
    assert ma.relabel(suffix="_L", labels=["q_a", "q_b"]).labels == ["q_a_L", "q_b_L", "q_ab"]
    assert ma.relabel(suffix="!", labels="q_ab").labels == ["q_a_L", "q_b_L", "q_ab!"]
    assert ma.relabel("x", labels=[]).labels == ["q_a_L", "q_b_L", "q_ab!"]


def test_multianchor_errors_change_nothing():
    ma = anchors("a", "a_1")
    with pytest.raises(ValueError, match="a_1"):
        ma.relabel(suffix="_1", labels=["a"])           # would clash with the other anchor
    with pytest.raises(ValueError, match="nope"):
        ma.relabel(prefix="x", labels=["a", "nope"])
    assert ma.labels == ["a", "a_1"]


def test_copies_of_a_structure_append_without_clashes():
    s = Structure()
    s.add(Layer("top", Square(1)))
    s.anchors.add([Anchor((0, 0), 0, "in"), Anchor((1, 0), 0, "out")])
    chip = Structure()
    for i in range(2):
        q = s.copy().move(10 * i, 0)
        q.anchors.relabel(prefix=f"q{i}_")
        chip.append(q)
    assert chip.anchors.labels == ["q0_in", "q0_out", "q1_in", "q1_out"]
    assert s.anchors.labels == ["in", "out"]
    assert s.copy(rename_anchors=True).anchors.labels == ["in_copy", "out_copy"]


def test_line_builder_numbers_the_anchors_of_placed_objects():
    s = Structure()
    s.add(Layer("m", Square(2)))
    s.anchors.add([Anchor((0, 0), 0, "p"), Anchor((1, 0), 0, "r")])
    line = ContinuousLineBuilder(routing=RoutingConfig(10, 10), layers={"m": 1},
                                 objs_along=ObjsAlongConfig(structure=s, spacing=30))
    line.start(Anchor((0, 0), 0, "a")).forward(60).build_all()
    assert line.structure.anchors.labels == ["p0", "r0", "p1", "r1", "p2", "r2"]
