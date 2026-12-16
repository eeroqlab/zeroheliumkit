"""
Design builders for the study notebook (study.ipynb).

A builder is a plain function: parameters in, a Structure out. ``build_design`` imports it by
name ("study_devices:make_trap"), so the study records which function and parameters made each
design, and the SHA-256 of this file.
"""

from zeroheliumkit import Anchor, Circle, Layer, Square, Structure


def make_trap(radius: float = 2.0, gap: float = 1.0, size: float = 30.0) -> Structure:
    """
    A round trap electrode in an opening of a ground plane, on a wafer (units: um).

    Layers: ``wafer`` (the chip) and ``top`` (the metal: ground plane and trap).
    Anchors: ``trap`` (centre of the trap) and ``gnd`` (on the ground plane), used to pick the
    electrodes in the mesh config, whatever order the polygons of ``top`` end up in.
    """
    d = Structure()
    d.add(Layer("wafer", Square(size)))

    top = Layer("top", Square(size))
    top.cut(Circle(radius + gap))   # the opening in the ground plane
    top.add(Circle(radius))         # the trap inside it
    d.add(top)

    d.anchors.add([Anchor((0, 0), 0, "trap"), Anchor((size / 2 - 1, 0), 0, "gnd")])
    return d
