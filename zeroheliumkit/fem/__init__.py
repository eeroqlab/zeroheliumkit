# optional dependency -> the extra that installs it
_EXTRAS = {
    "gmsh": "mesh", "alive_progress": "mesh",
    "polars": "freefem", "psutil": "freefem", "ipywidgets": "freefem", "IPython": "freefem",
    "yaml": "mesh",
}

try:
    from .gmsher import GMSHmaker, ExtrudeSettings, SurfaceSettings, PECSettings, PMCSetting, MeshSettings, BoxFieldMeshSettings, DistanceFieldMeshSettings
    from .freefemer import FreeFEM, ExtractConfig, FFconfigurator
    from .fieldreader import FieldAnalyzer, FreeFemResultParser, CouplingConstants
    from .heliumsurface import GMSHmaker2D, HeliumSurfaceFreeFEM
except ModuleNotFoundError as e:
    if e.name not in _EXTRAS:
        raise
    raise ModuleNotFoundError(
        f"zeroheliumkit.fem needs the optional package '{e.name}'. "
        f"Install it with: pip install 'zeroheliumkit[{_EXTRAS[e.name]}]' "
        f"(or 'zeroheliumkit[all]' for every simulation feature)",
        name=e.name,
    ) from e

# from .gmsher import GMSHmaker, gmshLayer_info, physSurface_info


__all__ = [
    "GMSHmaker",
    "ExtrudeSettings",
    "SurfaceSettings",
    "PECSettings",
    "PMCSetting",
    "MeshSettings",
    "BoxFieldMeshSettings",
    "DistanceFieldMeshSettings",
    "FreeFEM",
    "ExtractConfig",
    "FieldAnalyzer",
    "GMSHmaker2D",
    "HeliumSurfaceFreeFEM",
    "FFconfigurator",
    "FreeFemResultParser",
    "CouplingConstants",
    ]