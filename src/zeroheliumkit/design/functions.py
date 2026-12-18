"""
functions.py

This file contains utility functions for geometric operations, such as calculating distances,
    creating boundary anchors, extracting coordinates from points, splitting structures and finding
    the polygon at a location.
"""

from typing import TYPE_CHECKING
from numpy import cos, sin, pi

import gdstk
from shapely import Point, LineString, Polygon, MultiPolygon
from shapely import distance, line_locate_point, unary_union

from .anchors import Anchor, Layer, GDSRegistryBase
from .utils import get_normals_along_line

if TYPE_CHECKING:  # core imports importing, which imports this module
    from .core import Entity


def get_distance(p1: tuple | Point | Anchor, p2: tuple | Point | Anchor) -> float:
    """ 
    Returns the Euclidean distance between two points.

    Args:
        p1 (tuple | Point | Anchor): The coordinates of the first point.
        p2 (tuple | Point | Anchor): The coordinates of the second point.

    Returns:
        float: The Euclidean distance between the two points.

    Example:
        >>> p1 = (0, 0)
        >>> p2 = (3, 4)
        >>> distance = get_distance(p1, p2)
        >>> print(distance)
            5.0
    """
    if isinstance(p1, tuple):
        p1 = Point(p1)
    elif isinstance(p1, Anchor):
        p1 = p1.point
    if isinstance(p2, Point):
        p2 = Point(p2)
    elif isinstance(p2, Anchor):
        p2 = p2.point
    return distance(p1, p2)


def extract_coords_from_point(point_any_type: tuple | Point | Anchor) -> tuple:
    """ 
    Returns coordinates from a point of any type.

    Args:
        point_any_type: A point of type tuple, Point, or Anchor.

    Returns:
        tuple: The coordinates of the point.

    Raises:
        TypeError: If the provided point is not of type tuple, Point, or Anchor.
    """
    if isinstance(point_any_type, Anchor):
        return point_any_type.coords
    if isinstance(point_any_type, Point):
        return list(point_any_type.coords)[0]
    if isinstance(point_any_type, tuple):
        return point_any_type
    raise TypeError("only tuple, Point and Anchor types are supported")


def create_boundary_anchors(polygon: Polygon, locs_cfg: list) -> list:
    """ 
    Returns anchors on the boundary of the polygon with normal to the surface
        orientation and given offset.

    Args:
        polygon (Polygon): anchors will be located on the boundary of this polygon
        locs_cfg (list): list containing config dicts for the new anchors with the following items:
            label (str): anchor label
            loc (tuple): xy coordinates for the point of intersection with boundary line
            dir (str): direction of the anchor
                options are 'top', 'bottom', 'left', and 'right'
            offset (float): distance from the boundary of the anchor

    Returns:
        list: A list of Anchor objects, each containing the point, normal angle, and label

    Raises:
        TypeError: If the direction is not one of the allowed directions.
    """

    allowed_dirs = ["top", "bottom", "right", "left"]

    # properties
    line = polygon.boundary
    xmin, ymin, xmax, ymax = line.bounds
    cm = line.centroid
    x0, y0 = (cm.x, cm.y)

    anchors = []

    for label, loc, dir, offset in locs_cfg:
        if dir == "bottom":
            baseline = LineString([(loc, ymin - 10), (loc, y0)])
        elif dir == "top":
            baseline = LineString([(loc, y0), (loc, ymax + 10)])
        elif dir == "left":
            baseline = LineString([(xmin - 10, loc), (x0, loc)])
        elif dir == "right":
            baseline = LineString([(x0, loc), (xmax + 10, loc)])
        else:
            raise TypeError(f"incorrect {dir} / allowed directions are: {allowed_dirs}")

        pt = line.intersection(baseline)
        pt_loc = line_locate_point(line, pt, normalized=True)
        norm_angle = get_normals_along_line(line, pt_loc)
        pt = Point(pt.x + offset * cos(norm_angle * pi/180),
                   pt.y + offset * sin(norm_angle * pi/180))

        anchors.append(Anchor(pt, norm_angle, label))

    return anchors


def generate_random_anchors(n: int, x_range: tuple, y_range: tuple) -> list:
    """ 
    Generates a list of random Anchor objects within specified x and y ranges.

    Args:
        n (int): Number of random anchors to generate.
        x_range (tuple): Range for x coordinates (min, max).
        y_range (tuple): Range for y coordinates (min, max).

    Returns:
        list: A list of Anchor objects with random coordinates.
    """
    from random import uniform
    return [Anchor(Point(uniform(*x_range), uniform(*y_range)), uniform(0, 360), f"anchor_{i}") for i in range(n)]


def convert_zhk_to_cell(
        cell_name: str,
        named_layers: dict[str, Layer]
    ) -> gdstk.Cell:
    """
    Builds a gdstk.Cell from a dict of zeroheliumkit Layer objects,
    converting each Layer's shapely polygons into gdstk polygons
    using its gds_spec (layer, datatype).
    Skipping the 'skeletone'/'anchors' pseudo-layers.

    Args:
        cell_name (str): cell name
        named_layers (dict): a dictionary of type {"layer_name": Layer,...}
            use Structure().as_dict() method to get it
    
    Returns:
        gdstk.Cell
    """
    cell = gdstk.Cell(cell_name)
    for name, layer in named_layers.items():
        specs = layer.gds_spec._asdict()
        subset = {k: specs[k] for k in ("layer", "datatype")}
        for poly in layer.polygons.geoms:
            points = list(poly.exterior.coords)
            if len(points) > 1 and points[0] == points[-1]:
                points = points[:-1]
            gds_poly = gdstk.Polygon(points, **subset)
            cell.add(gds_poly)
    return cell


def convert_cell_to_zhk(cell: gdstk.Cell, registry: GDSRegistryBase, depth: int=0) -> dict[tuple, Layer]:
    """
    Groups a gdstk.Cell's polygons -- including those from nested references,
    resolved recursively -- by GDS layer number into shapely MultiPolygons.
    """
    LAYER_DATATYPE_TO_SPEC = {
        (gds_spec.layer, gds_spec.datatype): gds_spec.name
        for gds_spec in registry
    }

    base = {}
    for p in cell.get_polygons(depth=depth):
        key = (p.layer, p.datatype)
        if key not in LAYER_DATATYPE_TO_SPEC:
            print(f"gds layer {key} not in registry. Add layer_name: GDSLayerInfo() into registry")
        points = [(float(x), float(y)) for x, y in p.points]
        shp = Polygon(points)
        if shp.is_empty:
            continue
        base.setdefault(LAYER_DATATYPE_TO_SPEC.get(key), []).append(shp)

    named_layers = {}
    for lname, polys in base.items():
        merged = unary_union(polys) if polys else MultiPolygon()
        if merged.geom_type == "Polygon":
            merged = MultiPolygon([merged])
        named_layers[lname] = Layer(lname, merged, gds_spec=registry[lname].value)
    return named_layers


def split(entity: 'Entity', line: LineString | list) -> tuple['Entity', 'Entity']:
    """
    Splits a structure in two by a line: its layers, skeletone and anchors, each with its own
    ``split`` (see Layer.split, Skeletone.split, MultiAnchor.split).

    The line (a LineString or a list of points) is extended to infinity along its first and last
    segments, so it always divides the plane in two; it may be bent but must not cross itself.
    Polygons and skeletone lines crossing it are cut; an anchor exactly on the line goes to both
    halves. The entity is not changed.

    Args:
        entity (Entity): A Structure, SuperStructure, GeomCollection, ...
        line (LineString | list): The cut.

    Returns:
        tuple[Entity, Entity]: ``(left, right)``: copies of ``entity`` (same class, every layer
        kept, a layer may be empty on one side), with what lies to the left and to the right of
        the line, walking along it from its first point.

    Raises:
        ValueError: if the line has fewer than two distinct points or crosses itself.

    Example:
        >>> left, right = split(structure, [(0, -100), (0, 100)])   # left: x < 0, right: x > 0
    """
    left, right = entity.copy(), entity.copy()
    for lname in entity.layers:
        layer_left, layer_right = getattr(entity, lname).split(line)
        setattr(left, lname, layer_left)
        setattr(right, lname, layer_right)
    left.skeletone, right.skeletone = entity.skeletone.split(line)
    left.anchors, right.anchors = entity.anchors.split(line)
    return left, right


def polygon_at(entity: 'Entity', layer: str, location: str | Anchor | Point | tuple,
               on_edge: bool = False) -> Polygon | None:
    """
    The polygon of one of a structure's layers at a location.

    Args:
        entity (Entity): A structure (any Entity).
        layer (str): The layer's name.
        location (str | Anchor | Point | tuple): An anchor label (looked up in the structure's
            anchors), an anchor, a point or ``(x, y)``.
        on_edge (bool): Also accept a polygon whose edge (outline or hole rim) passes within
            ``GRID_SIZE`` of the location. A polygon strictly containing it always wins; among
            edge matches the nearest wins.

    Returns:
        Polygon | None: The polygon, or ``None`` if the location is
        outside every polygon of the layer (or on an edge, unless ``on_edge``).

    Raises:
        ValueError: if the structure has no such layer, or no anchor with that label.

    Example:
        >>> polygon_at(trap, "bottom", "mid")
        >>> polygon_at(trap, "bottom", (0, 50), on_edge=True)
    """
    if layer not in entity.layers:
        raise ValueError(f"no layer '{layer}' (layers: {', '.join(entity.layers) or 'none'})")
    if isinstance(location, str):
        if not entity.anchors.has_label(location):
            raise ValueError(f"no anchor '{location}' "
                             f"(anchors: {', '.join(map(str, entity.anchors.labels)) or 'none'})")
        location = entity.anchors[location]
    return getattr(entity, layer).polygon_at(location, on_edge)
