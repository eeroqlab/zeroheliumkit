import shutil
from pathlib import Path

import gmsh
import pytest
import yaml

from zeroheliumkit.freefem.config import ExtractConfig, FFconfigurator
from zeroheliumkit.freefem.runner import detect_freefem
from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session


@pytest.fixture(scope="session")
def freefem_path() -> str:
    path = detect_freefem()
    if path is None:
        pytest.skip("FreeFem++ not installed")
    return path


def make_box_mesh(path: Path, size: float = 10.0, height: float = 2.0, h: float = 2.0) -> None:
    """Parallel-plate capacitor: a vacuum box with electrodes on its bottom and top faces.

    Physical groups: volume VACUUM = 1, surface 'bottom' = 2, surface 'top' = 3.
    """
    start_gmsh_session()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("box")
        vol = gmsh.model.occ.addBox(0, 0, 0, size, size, height)
        gmsh.model.occ.synchronize()

        faces = [tag for _, tag in gmsh.model.getBoundary([(3, vol)], oriented=False)]
        z_of = {f: gmsh.model.occ.getCenterOfMass(2, f)[2] for f in faces}
        bottom = [f for f in faces if abs(z_of[f]) < 1e-9]
        top = [f for f in faces if abs(z_of[f] - height) < 1e-9]

        gmsh.model.addPhysicalGroup(3, [vol], tag=1, name="VACUUM")
        gmsh.model.addPhysicalGroup(2, bottom, tag=2, name="bottom")
        gmsh.model.addPhysicalGroup(2, top, tag=3, name="top")

        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        end_gmsh_session()


@pytest.fixture(scope="session")
def box_mesh(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    make_box_mesh(path)
    return path


BOX_SETTINGS = dict(
    dielectric_constants={"VACUUM": 1.0},
    ff_polynomial=1,
    extract_opt=[ExtractConfig("phi", "phi", "xy", (1, 9, 5), (1, 9, 4), [0.5, 1.0])],
)


@pytest.fixture
def box_mesh_dir(tmp_path, box_mesh) -> Path:
    """A mesh folder laid out the way GMSHmaker(workdir=tmp_path / "mesh", name="box") leaves it.

    Returns the path of its config YAML.
    """
    mesh_dir = tmp_path / "mesh"
    (mesh_dir / "geo").mkdir(parents=True)
    shutil.copy(box_mesh, mesh_dir / "geo" / "box.msh")

    config_file = mesh_dir / "box.yaml"
    config_file.write_text(yaml.safe_dump({
        "savedir": str(mesh_dir),
        "meshfile": "geo/box.msh",
        "physicalSurfaces": {"bottom": 2, "top": 3},
        "physicalVolumes": {"VACUUM": 1},
    }))
    return config_file


@pytest.fixture
def box_config(tmp_path, box_mesh_dir) -> Path:
    """A FreeFEM run folder ``tmp_path / "run"`` next to the mesh folder ``tmp_path / "mesh"``.

    Returns the path of the FreeFEM config YAML in the run folder.
    """
    ffc = FFconfigurator(config_file=str(box_mesh_dir), workdir=tmp_path / "run", **BOX_SETTINGS)
    return ffc.output_file
