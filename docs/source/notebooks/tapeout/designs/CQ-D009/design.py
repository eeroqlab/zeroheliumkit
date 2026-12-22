"""CQ-D009: a straight line, with a port at its left end facing outwards (µm)."""

from zeroheliumkit import Anchor, Layer, Rectangle, Structure

from helpers import WIDTH


def build(length: float = 800.0, width: float = WIDTH) -> Structure:
    s = Structure()
    s.add(Layer("top", Rectangle(length, width, (0, 0))))
    s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((-length / 2, 0), 180, "port1")])
    return s
