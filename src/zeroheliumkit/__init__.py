# --------------------------------------------------------------------------------------
#
# Developed by Niyaz Beysengulov and EeroQ team
# Improvements added by Paulina DePaulo
#
# --------------------------------------------------------------------------------------

import logging as _logging
from importlib import import_module as _import_module

# status messages go to the 'zeroheliumkit' logger (silent unless the application configures
# logging); warnings stay warnings
_logging.getLogger(__name__).addHandler(_logging.NullHandler())
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version

try:
    __version__ = _version("zeroheliumkit")  # single source: pyproject.toml
except _PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

from .design import *
from .provenance import tool_versions

from . import _legacy
_legacy.install()  # pre-0.7.0 module paths (zeroheliumkit.src, .fem, .helpers) keep working

# Simulation classes need the optional extras (gmsh, polars, ...), so they are imported only on
# first use: `import zeroheliumkit` works with the core install, and `zeroheliumkit.GMSHmaker`
# still does. name -> subpackage that defines it
_LAZY = {
    **dict.fromkeys(["GMSHmaker", "ExtrudeSettings", "SurfaceSettings", "PECSettings", "PMCSettings",
                     "MeshSettings", "BoxFieldMeshSettings", "DistanceFieldMeshSettings",
                     "GMSHmaker2D"], ".mesh"),
    **dict.fromkeys(["FreeFEM", "ExtractConfig", "FFconfigurator", "FreeFemResultParser",
                     "HeliumSurfaceFreeFEM"], ".freefem"),
    **dict.fromkeys(["FieldAnalyzer", "CouplingConstants"], ".analysis"),
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(_import_module(_LAZY[name], __name__), name)
    if name in _legacy.LEGACY_PACKAGE_NAMES:  # e.g. zeroheliumkit.src.settings without importing it
        return _import_module(f"{__name__}.{name}")
    if name == "PMCSetting":
        _legacy.warn_renamed(f"{__name__}.PMCSetting", f"{__name__}.PMCSettings")
        return _import_module(".mesh", __name__).PMCSettings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "tool_versions",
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