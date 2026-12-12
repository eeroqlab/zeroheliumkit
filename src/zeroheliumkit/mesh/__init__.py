"""3D geometry and meshing with gmsh. Needs the ``mesh`` extra."""

from .._extras import raise_missing_extra

try:
    from .builder import (GMSHmaker, ExtrudeSettings, SurfaceSettings, PECSettings, PMCSetting,
                          MeshSettings, BoxFieldMeshSettings, DistanceFieldMeshSettings)
except ModuleNotFoundError as e:
    raise_missing_extra(e, __name__)

__all__ = [
    "GMSHmaker",
    "ExtrudeSettings",
    "SurfaceSettings",
    "PECSettings",
    "PMCSetting",
    "MeshSettings",
    "BoxFieldMeshSettings",
    "DistanceFieldMeshSettings",
    ]
