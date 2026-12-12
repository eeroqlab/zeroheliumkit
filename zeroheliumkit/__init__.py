# --------------------------------------------------------------------------------------
#
# Developed by Niyaz Beysengulov and EeroQ team
# Improvements added by Paulina DePaulo
#
# --------------------------------------------------------------------------------------

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version

try:
    __version__ = _version("zeroheliumkit")  # single source: pyproject.toml
except _PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

from .src import *

# FEM classes need the optional extras (gmsh, polars, ...), so they are imported only on first
# use: `import zeroheliumkit` works with the core install, and `zeroheliumkit.GMSHmaker` still does.
_FEM_NAMES = {
    "GMSHmaker", "ExtrudeSettings", "SurfaceSettings", "PECSettings", "PMCSetting", "MeshSettings",
    "BoxFieldMeshSettings", "DistanceFieldMeshSettings", "FreeFEM", "ExtractConfig", "FieldAnalyzer",
    "GMSHmaker2D", "HeliumSurfaceFreeFEM", "FFconfigurator", "FreeFemResultParser", "CouplingConstants",
}


def __getattr__(name):
    if name in _FEM_NAMES:
        return getattr(_import_module(".fem", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Anchor",
    "MultiAnchor",
    "Skeletone",
    "Layer",
    "Entity",
    "Structure",
    "SuperStructure",
    "GeomCollection",
    "Rectangle", "Square", "Circle", "RegularPolygon", "ArcLine",
    "Meander", "MeanderHalf", "PinchGate",
    "StraightLine", "ArbitraryLine", "Taper", "MicroChannels",
    "SpiralInductor", "IDC", "Fillet", "CircleSegment",
    "Ring", "RingSector", "LineExtrudedRectangle", "CornerRounder"
    ]