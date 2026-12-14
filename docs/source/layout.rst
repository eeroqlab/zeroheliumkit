Layouts, dies and GDS
=====================

A tapeout is a set of dies; each die is a frame (outline, dicing lanes, alignment markers, a
label) with designs placed on it. These functions build, check and write them. Units are µm,
angles degrees counter-clockwise. A worked example is the tapeout notebook
(:doc:`notebooks/tapeout`).

- A *layout* is a set of named cells: a design as built (one cell) or a die (the frame plus one
  cell per placement). ``place`` mirrors about the x-axis through an anchor (if asked), rotates
  about it and moves it onto a point; its ``namespace`` names the placement and prefixes its
  anchors. ``compose`` makes the die.
- ``write_gds`` writes byte-identical files (for the same ZHK, gdstk and shapely/GEOS
  versions). GDS layer numbers come only from the layer map: a layer with polygons that is not in
  it is an error. A die is a top cell with one subcell per placement,
  ``<top_cell>_<namespace>``; an optional ``cell_names={"charset": "A-Za-z0-9_?$", "max_len":
  32}`` policy checks every name before anything is written and lists every offender (names are
  never changed).
- Layers whose names start with ``_`` are construction layers, such as a frame's ``_usable``
  area: drawn dashed in previews, never written or checked.
- ``check`` is a light check, not a DRC: per layer, layers missing from the map, parts narrower
  than ``min_feature`` and gaps narrower than ``min_spacing``.

Pipeline tools use the same functions through :mod:`zeroheliumkit.sim.layout_backend`
(see :doc:`sim`).

.. currentmodule:: zeroheliumkit

Writing GDS
-----------

.. autosummary::
   :toctree: reference/

   write_gds
   design.gds.gds_cell_names
   design.gds.check_cell_names

Layouts and dies
----------------

.. autosummary::
   :toctree: reference/

   design.layout.Layout
   design.layout.place
   design.layout.compose
   design.layout.footprint

Frames and text
---------------

.. autosummary::
   :toctree: reference/

   design.frames.frame
   design.frames.usable_area
   design.frames.text_label

Checks, comparison and preview
------------------------------

.. autosummary::
   :toctree: reference/

   design.checks.check
   design.checks.diff
   design.checks.preview
