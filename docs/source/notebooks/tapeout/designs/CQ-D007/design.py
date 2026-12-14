"""
CQ-D007: two square pads with a gap between them and a small island above (µm).

The builder convention: a pure function, parameters in, a Structure out, with named anchors
(at least ``center``) and logical layer names. GDS layer numbers are given only when writing.
"""

from zeroheliumkit import Anchor, Circle, Layer, Rectangle, Structure, text_label

from helpers import GAP


def build(gap: float = GAP, pad: float = 200.0) -> Structure:
    s = Structure()
    s.add(Layer("top", Rectangle(pad, pad, (-(pad + gap) / 2, 0))))
    s.top.add(Rectangle(pad, pad, ((pad + gap) / 2, 0)))
    s.top.add(Circle(20, (0, pad)))
    s.append(text_label("CQ-D007", "top", 20, (0, -pad), "top"))   # the design's ID on chip
    s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((pad + gap / 2, 0), 0, "port1")])
    return s
