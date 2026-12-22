Functions
===========
Functions contains utility functions for geometric operations, such as calculating distances, creating boundary anchors, extracting coordinates from points, and splitting a structure in two along a line (``split``; ``Layer``, ``Skeletone`` and ``MultiAnchor`` have a ``split`` method for their part), and finding the polygon of a layer at a location (``polygon_at``; ``Layer.polygon_at`` for one layer).

.. currentmodule:: zeroheliumkit.design.functions

.. autosummary::
   :toctree: functions/

   get_distance
   extract_coords_from_point
   create_boundary_anchors
   split 
   polygon_at

   