"""FreeFEM script generation, runs and result parsing. Needs the ``freefem`` extra."""

from .._extras import raise_missing_extra

try:
    from .config import ExtractConfig, MeshAdaptationConfig, FFconfigurator
    from .runner import FreeFEM, FreeFemError
    from .results import FreeFemResultParser
    from .heliumsurface import HeliumSurfaceFreeFEM
    from .step import solve_freefem, read_freefem
except ModuleNotFoundError as e:
    raise_missing_extra(e, __name__, "freefem")

__all__ = [
    "FreeFEM",
    "FreeFemError",
    "ExtractConfig",
    "MeshAdaptationConfig",
    "FFconfigurator",
    "FreeFemResultParser",
    "HeliumSurfaceFreeFEM",
    "solve_freefem",
    "read_freefem",
    ]
