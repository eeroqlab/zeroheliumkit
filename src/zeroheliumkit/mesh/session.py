"""
session.py

One gmsh session per process, reused by every mesh build.

gmsh builds with MPI (e.g. the p4est build needed for AutomaticMeshSizeField) call
MPI_Finalize inside ``gmsh.finalize()``. MPI cannot be started again in the same process, so a
second ``gmsh.initialize()`` aborts the whole process (and a notebook kernel with it). ZHK
therefore initializes gmsh once and, between builds, clears the models and resets the options
it changes instead of finalizing.

``gmsh.option.restoreDefaults()`` is not used: it also deletes the user's ``~/.gmshrc`` and
``~/.gmsh-options``.

gmsh is initialized without reading those config files, so the same inputs give the same mesh
for every user (personal gmsh settings would otherwise change mesh options).
"""

import gmsh

# Every numeric option ZHK sets (tests/test_gmsh_session.py checks this list against the
# code). Their values from the first initialization are restored before each build, so no
# build sees options left over from the previous one.
MANAGED_OPTIONS = (
    "General.Clip0A", "General.Clip0B", "General.Clip0C", "General.Clip0D",
    "General.Clip2A", "General.Clip2B", "General.Clip2C", "General.Clip2D",
    "General.ClipWholeElements",
    "General.Terminal",
    "General.Verbosity",
    "Mesh.Algorithm3D",
    "Mesh.Binary",
    "Mesh.Clip",
    "Mesh.MeshSizeExtendFromBoundary",
    "Mesh.MeshSizeFactor",
    "Mesh.MeshSizeFromCurvature",
    "Mesh.MeshSizeFromPoints",
    "Mesh.MshFileVersion",
    "Mesh.SurfaceFaces",
    "Mesh.VolumeFaces",
)

_defaults: dict[str, float] = {}


def start_gmsh_session():
    """
    Prepares gmsh for a new build: initializes it on first use, otherwise clears all models
    and resets the managed options to the values they had after the first initialization.
    """
    if not gmsh.isInitialized():
        gmsh.initialize(readConfigFiles=False)
        _defaults.clear()
        _defaults.update({name: gmsh.option.getNumber(name) for name in MANAGED_OPTIONS})
    else:
        gmsh.clear()
        for name, value in _defaults.items():
            gmsh.option.setNumber(name, value)


def end_gmsh_session():
    """Releases the models of the finished build. gmsh itself stays initialized."""
    if gmsh.isInitialized():
        gmsh.clear()
