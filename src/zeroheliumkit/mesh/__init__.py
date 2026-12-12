"""3D geometry and meshing with gmsh. Needs the ``mesh`` extra."""

from .._extras import raise_missing_extra
from .._legacy import renamed_attribute

try:
    from .builder import (GMSHmaker, ExtrudeSettings, SurfaceSettings, PECSettings, PMCSettings,
                          MeshSettings, BoxFieldMeshSettings, DistanceFieldMeshSettings)
    from .surface2d import GMSHmaker2D
    from .step import build_mesh, settings_from_config
except ModuleNotFoundError as e:
    raise_missing_extra(e, __name__, "mesh")

__all__ = [
    "GMSHmaker",
    "ExtrudeSettings",
    "SurfaceSettings",
    "PECSettings",
    "PMCSettings",
    "MeshSettings",
    "BoxFieldMeshSettings",
    "DistanceFieldMeshSettings",
    "GMSHmaker2D",
    "build_mesh",
    "settings_from_config",
    ]

# pre-0.6.2 name, removed in the next release
__getattr__ = renamed_attribute(globals(), PMCSetting="PMCSettings")
