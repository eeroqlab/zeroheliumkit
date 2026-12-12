"""FreeFEM script generation, runs and result parsing. Needs the ``freefem`` extra."""

from .._extras import raise_missing_extra

try:
    from .freefemer import FreeFEM, ExtractConfig, FFconfigurator
    from .fieldreader import FieldAnalyzer, FreeFemResultParser, CouplingConstants
    from .heliumsurface import GMSHmaker2D, HeliumSurfaceFreeFEM
except ModuleNotFoundError as e:
    raise_missing_extra(e, __name__)

__all__ = [
    "FreeFEM",
    "ExtractConfig",
    "FFconfigurator",
    "FieldAnalyzer",
    "FreeFemResultParser",
    "CouplingConstants",
    "GMSHmaker2D",
    "HeliumSurfaceFreeFEM",
    ]
