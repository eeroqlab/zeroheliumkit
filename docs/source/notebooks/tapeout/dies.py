"""
Frame builders of the project. A frame builder returns a Structure with a ``center`` anchor and
a ``_usable`` layer (the area designs may occupy); ZHK's generic ``frame`` does both.
"""

from zeroheliumkit.design.frames import frame


def frame_std(size=(5000, 5000), lane=100, label="DIE"):
    """The standard 5 x 5 mm die: 100 µm lanes, corner crosses, label on the metal layer."""
    return frame(size, lane, label=label, layers={"label": "top"})
