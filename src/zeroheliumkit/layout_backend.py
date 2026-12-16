"""
layout_backend.py

The layout backend for tools that manage chip designs and tapeouts (simflow loads it as
``zeroheliumkit.sim:layout_backend``). ZHK does all the geometry; the tool keeps records, IDs and
files. ZHK does not import the tool.

A "layout" is a ``zeroheliumkit.design.layout.Layout``: a design as built (one cell) or a die
(a frame plus placed designs, one cell each). It is opaque to the tool: it only passes it back to
these functions. Units are µm, angles degrees (counter-clockwise).

| Function | Does |
|---|---|
| ``build(builder, params, root=None)`` | calls a design or frame builder, ``"module:function"`` or ``"path/file.py:function"`` (relative to ``root``) |
| ``write_gds(layout, path, layer_map, top_cell, cell_names=None)`` | a byte-identical GDS file; one subcell per placement; optional cell-name policy |
| ``cell_names(layout, top_cell)`` | the cell names ``write_gds`` would write, in write order |
| ``preview(layout, path, labels=None)`` | a PNG, with optional text labels |
| ``anchors(layout)`` | ``{name: (x, y)}``; a die's placements prefixed ``"<namespace>/"`` |
| ``footprint(layout, margin=0, mode="bbox")`` | the occupied area as polygons |
| ``place(layout, anchor, at, rot=0, mirror=False, namespace="")`` | a transformed copy |
| ``compose(frame, placed, top_cell)`` | one die |
| ``check(layout, layer_map, rules)`` | light checks: layer map, min feature, min spacing |
| ``diff(gds_a, gds_b, path_png)`` | XOR area per GDS layer, and a picture |
| ``usable_area(frame)`` | the frame's usable area as rings |
| ``versions()`` | python, ZHK (+ git commit), gdstk, shapely, GEOS, numpy; runs no program |

A polygon is a list of (x, y) without the closing point.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from .design.checks import check, diff, preview
from .design.core import Entity
from .design.frames import usable_area
from .design.gds import gds_cell_names
from .design.gds import write_gds as _write_gds
from .design.layout import Layout, compose, footprint, place
from .design.builders import import_builder

__all__ = ["build", "write_gds", "cell_names", "preview", "anchors", "footprint", "place",
           "compose", "check", "diff", "usable_area", "versions"]


def build(builder: str, params: Mapping | None = None, *, root: str | Path | None = None) -> Layout:
    """
    Calls a builder, ``build(**params) -> Structure``, and returns its layout.

    Args:
        builder: ``"package.module:function"`` or ``"path/to/design.py:function"`` (each file
            loaded under its own name, so every design's ``design.py`` stays apart).
        params: Keyword arguments for the builder.
        root: The project root: a relative builder file is relative to it (else to the current
            directory), and it is on ``sys.path`` while the builder loads (added only if missing,
            and removed afterwards only if added).

    Raises:
        Errors from loading or running the builder, with the builder named (a note added to
        the original exception), and TypeError if it does not return a Structure.
    """
    function = import_builder(builder, root)
    try:
        design = function(**dict(params or {}))
    except Exception as exc:
        exc.add_note(f"in builder {builder!r} with params {dict(params or {})!r}")
        raise
    if not isinstance(design, Entity):
        raise TypeError(f"builder {builder!r} returned {type(design).__name__}; "
                        f"expected a Structure")
    return Layout({"": design})


def write_gds(layout, path: str | Path, layer_map: Mapping[str, Sequence[int]],
              top_cell: str, *, flatten: bool = False,
              cell_names: Mapping | None = None) -> None:
    """
    Writes ``layout`` to ``path``: byte-identical for the same layout (with the same ZHK,
    shapely/GEOS and gdstk versions). GDS layer numbers come from ``layer_map`` only; a layer
    with polygons that is not in it raises ValueError naming it. A die gets a top cell
    ``top_cell`` with one subcell per placement, ``<top_cell>_<namespace>`` (``flatten=True``:
    everything in the top cell). Construction layers (``_...``) are not written.

    ``cell_names``, e.g. ``{"charset": "A-Za-z0-9_?$", "max_len": 32}``: every cell name written
    (see cell_names()) must fit; one ValueError lists every name that doesn't, before anything
    is written. Names are never changed.

    Raises:
        FileExistsError: if ``path`` exists.
    """
    _write_gds(layout, path, layer_map, top_cell, flatten=flatten, cell_names=cell_names)


def cell_names(layout, top_cell: str, *, flatten: bool = False) -> list[str]:
    """
    The exact cell names ``write_gds`` writes, in write order: ``<top_cell>_<namespace>`` for
    each placement and ``<top_cell>_frame``, sorted, then ``top_cell``; ``[top_cell]`` for a
    single design or with ``flatten=True``.
    """
    return gds_cell_names(Layout.of(layout), top_cell, flatten=flatten)


def versions() -> dict[str, str | None]:
    """
    Versions that decide a GDS file's bytes, for release manifests: ``python``,
    ``zeroheliumkit``, ``zeroheliumkit_git`` (the commit of an editable install, read from its
    ``.git`` files; None otherwise), ``gdstk``, ``shapely``, ``geos``, ``numpy``. Runs no
    program (no ``git``, gmsh, FreeFEM or Palace).
    """
    from .provenance import library_versions
    return library_versions()


def anchors(layout) -> dict[str, tuple[float, float]]:
    """
    All named anchors in layout coordinates. A die's frame anchors keep their labels
    (``center``), placed designs' are prefixed with their namespace (``q1/port1``).
    """
    return Layout.of(layout).anchor_points()

