"""Pads shared by several designs."""

from zeroheliumkit import Layer, Rectangle, Structure


def pad_pair(pad: float, gap: float, layer: str = "top") -> Structure:
    """Two square pads of side ``pad`` with ``gap`` between them, centred on the origin (µm)."""
    s = Structure()
    s.add(Layer(layer, Rectangle(pad, pad, (-(pad + gap) / 2, 0))))
    getattr(s, layer).add(Rectangle(pad, pad, ((pad + gap) / 2, 0)))
    return s
