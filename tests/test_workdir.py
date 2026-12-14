"""Explicit run folders (workdir), overwrite protection and the pre-0.6.2 cwd fallback."""

import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
import yaml
from shapely import box

from conftest import BOX_SETTINGS
from zeroheliumkit.freefem import FFconfigurator, FreeFEM
from zeroheliumkit.freefem.edp import EDPpreparer
from zeroheliumkit.mesh import GMSHmaker, ExtrudeSettings, PECSettings


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """The caller's cwd: must stay empty when a workdir is given."""
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def build_geometry(**kwargs):
    """Geometry only (mesh=None): enough for the folder checks, and fast."""
    wafer, trap = box(-10, -10, 10, 10), box(-3, -3, 3, 3)
    volumes = {
        "wafer":  ExtrudeSettings(wafer, -5, 5, "DIELECTRIC"),
        "trap":   ExtrudeSettings(trap, 0, 0.2, "METAL"),
        "vacuum": ExtrudeSettings(wafer, 0, 10, "VACUUM", ("trap",)),
    }
    pecs = {"trap": PECSettings(trap, [0], volume=volumes["trap"])}
    return GMSHmaker(extrude=volumes, pecs=pecs, mesh=None, **kwargs)


# ---------------------------------------------------------
# GMSHmaker
# ---------------------------------------------------------

def test_gmshmaker_writes_only_into_workdir(tmp_path, elsewhere, no_warnings):
    build_geometry(workdir=tmp_path / "mesh", name="dev")

    assert list(elsewhere.iterdir()) == []
    written = {p.relative_to(tmp_path / "mesh").as_posix() for p in (tmp_path / "mesh").rglob("*")}
    assert {"dev.yaml", "geo", "geo/dev.geo_unrolled", "logs", "logs/gmsh_dev.log"} <= written
    assert all(p in ("geo", "logs", "logs/gmsh_dev.log") or p.startswith(("dev.", "geo/dev."))
               for p in written), written
    config = yaml.safe_load((tmp_path / "mesh" / "dev.yaml").read_text())
    assert config["meshfile"] == "geo/dev.msh"  # relative to the YAML's folder
    assert "savedir" not in config  # it would record the folder as given (a pipeline's temp folder)
    assert config["versions"]["gmsh"].startswith("5.") or config["versions"]["gmsh"].startswith("4.")
    assert "Info" in (tmp_path / "mesh" / "logs" / "gmsh_dev.log").read_text()


def test_gmshmaker_refuses_to_overwrite(tmp_path):
    build_geometry(workdir=tmp_path, name="dev")
    before = (tmp_path / "dev.yaml").stat().st_mtime_ns

    with pytest.raises(FileExistsError, match="overwrite=True"):
        build_geometry(workdir=tmp_path, name="dev")
    assert (tmp_path / "dev.yaml").stat().st_mtime_ns == before  # nothing written

    build_geometry(workdir=tmp_path, name="dev", overwrite=True)
    build_geometry(workdir=tmp_path, name="other")  # other files in the folder are fine


def test_gmshmaker_old_save_argument_still_reruns(tmp_path):
    for _ in range(2):
        with pytest.warns(FutureWarning, match="workdir"):
            build_geometry(save={"dir": str(tmp_path), "filename": "dev"})
    assert (tmp_path / "geo" / "dev.geo_unrolled").exists()


def test_gmshmaker_without_workdir_falls_back_to_cwd(elsewhere):
    with pytest.warns(FutureWarning, match="current working directory"):
        build_geometry()
    assert (elsewhere / "dump" / "device.yaml").exists()
    assert yaml.safe_load((elsewhere / "dump" / "device.yaml").read_text())["savedir"] == "dump"


def test_gmshmaker_rejects_save_and_workdir(tmp_path):
    with pytest.raises(TypeError):
        build_geometry(save={"dir": str(tmp_path), "filename": "dev"}, workdir=tmp_path)


# ---------------------------------------------------------
# FFconfigurator + FreeFEM in their own folder
# ---------------------------------------------------------

def test_solver_config_goes_to_its_own_folder(tmp_path, box_mesh_dir, elsewhere, no_warnings):
    mesh_yaml = box_mesh_dir.read_bytes()

    ffc = FFconfigurator(config_file=str(box_mesh_dir), workdir=tmp_path / "run", **BOX_SETTINGS)

    assert ffc.output_file == tmp_path / "run" / "freefem.yaml"
    assert box_mesh_dir.read_bytes() == mesh_yaml  # the mesh folder is only read
    config = yaml.safe_load(ffc.output_file.read_text())
    assert config["meshfile"] == "../mesh/geo/box.msh"
    assert config["meshconfig"] == "../mesh/box.yaml"
    assert "savedir" not in config and "workdir" not in config and "overwrite" not in config
    assert config["physicalSurfaces"] == {"bottom": 2, "top": 3}
    assert list(elsewhere.iterdir()) == []


def test_solver_config_keeps_mesh_versions_under_their_own_name(tmp_path, box_mesh_dir):
    config = yaml.safe_load(box_mesh_dir.read_text()) | {"versions": {"gmsh": "5.0.0"}}
    box_mesh_dir.write_text(yaml.safe_dump(config))
    ffc = FFconfigurator(config_file=str(box_mesh_dir), workdir=tmp_path / "run", **BOX_SETTINGS)
    merged = yaml.safe_load(ffc.output_file.read_text())
    assert merged["mesh_versions"] == {"gmsh": "5.0.0"} and "versions" not in merged


def test_solver_config_refuses_to_overwrite(tmp_path, box_config):
    with pytest.raises(FileExistsError):
        FFconfigurator(config_file=str(tmp_path / "mesh" / "box.yaml"), workdir=box_config.parent,
                       **BOX_SETTINGS)
    FFconfigurator(config_file=str(tmp_path / "mesh" / "box.yaml"), workdir=box_config.parent,
                   overwrite=True, **BOX_SETTINGS)


def test_solver_may_share_the_mesh_folder(box_mesh_dir, no_warnings):
    (box_mesh_dir.parent / "logs").mkdir()
    (box_mesh_dir.parent / "logs" / "gmsh_box.log").write_text("Info: ...\n")  # GMSHmaker's log
    ffc = FFconfigurator(config_file=str(box_mesh_dir), workdir=box_mesh_dir.parent, **BOX_SETTINGS)
    assert yaml.safe_load(ffc.output_file.read_text())["meshfile"] == "geo/box.msh"
    FreeFEM(str(ffc.output_file))
    assert (box_mesh_dir.parent / "edp" / "ff_bottom.edp").exists()


def test_freefem_refuses_a_used_run_folder(box_config, elsewhere):
    FreeFEM(str(box_config))  # writes edp/
    with pytest.raises(FileExistsError, match="edp"):
        FreeFEM(str(box_config))
    FreeFEM(str(box_config), overwrite=True)
    assert list(elsewhere.iterdir()) == []


# ---------------------------------------------------------
# pre-0.6.2 single-folder flow
# ---------------------------------------------------------

def test_in_place_config_flow_still_works_and_reruns(box_mesh_dir):
    with pytest.warns(FutureWarning, match="in place"):
        ffc = FFconfigurator(config_file=str(box_mesh_dir), **BOX_SETTINGS)
    assert ffc.output_file == box_mesh_dir
    assert "extract_opt" in yaml.safe_load(box_mesh_dir.read_text())

    for _ in range(2):  # reruns overwrite, as before
        FreeFEM(str(box_mesh_dir))
    assert (box_mesh_dir.parent / "edp" / "ff_top.edp").exists()


def test_in_place_flow_on_a_mesh_yaml_without_savedir(box_mesh_dir):
    """Meshes made with workdir= have no 'savedir'; the deprecated in-place flow still works."""
    config = yaml.safe_load(box_mesh_dir.read_text())
    del config["savedir"]
    box_mesh_dir.write_text(yaml.safe_dump(config))
    with pytest.warns(FutureWarning, match="in place"):
        FFconfigurator(config_file=str(box_mesh_dir), **BOX_SETTINGS)
    FreeFEM(str(box_mesh_dir))
    assert (box_mesh_dir.parent / "edp" / "ff_top.edp").exists()


def test_old_config_with_cwd_relative_paths(tmp_path, box_mesh_dir, monkeypatch):
    # written by an older ZHK from cwd = tmp_path with save={"dir": "mesh", ...}
    config = yaml.safe_load(box_mesh_dir.read_text())
    config |= {"savedir": "mesh", "meshfile": "mesh/geo/box.msh"}
    box_mesh_dir.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)

    with pytest.warns(FutureWarning):
        FFconfigurator(config_file="mesh/box.yaml", **BOX_SETTINGS)
    edps = EDPpreparer("mesh/box.yaml")
    assert edps.meshfile.resolve() == (tmp_path / "mesh" / "geo" / "box.msh").resolve()
    assert edps.workdir.resolve() == (tmp_path / "mesh").resolve()


# ---------------------------------------------------------
# gmsh determinism
# ---------------------------------------------------------

def test_gmsh_ignores_user_config_files(tmp_path):
    (tmp_path / ".gmshrc").write_text("Mesh.MeshSizeFactor = 0.5;\n")
    code = textwrap.dedent("""
        import gmsh
        from zeroheliumkit.mesh.session import start_gmsh_session
        start_gmsh_session()
        print(gmsh.option.getNumber("Mesh.MeshSizeFactor"))
    """)
    env = os.environ | {"HOME": str(tmp_path), "MPLCONFIGDIR": str(tmp_path / "mpl")}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert float(proc.stdout.split()[-1]) == 1.0


def test_helium_surface_mesh_path_is_relative_to_the_run_folder(tmp_path, box_mesh_dir, box_mesh, elsewhere):
    # GMSHmaker2D(savedir="hs") from the notebook's cwd: meshname is cwd-relative
    from zeroheliumkit.freefem import ExtractConfig, HeliumSurfaceFreeFEM
    (elsewhere / "hs" / "geo").mkdir(parents=True)
    (elsewhere / "hs" / "geo" / "surf.msh").write_bytes(box_mesh.read_bytes())
    hs = HeliumSurfaceFreeFEM({"meshname": "hs/geo/surf.msh", "savedir": "hs",
                               "physicalLines": [{"id": 1, "value": 0}]})
    curvature = hs.get_code_config(bulk_helium_distances=[0, 0.01], surface_helium_level=1.0)

    settings = BOX_SETTINGS | {"extract_opt": [ExtractConfig("c", "phi", "xy", (1, 9, 5), (1, 9, 4), curvature)]}
    ffc = FFconfigurator(config_file=str(box_mesh_dir), workdir=tmp_path / "run", **settings)
    code = open(EDPpreparer(str(ffc.output_file)).edp_files[0]).read()

    assert 'gmshload("../elsewhere/hs/geo/surf.msh")' in code
    assert "__HELIUM_SURFACE_MESH__" not in code


# ---------------------------------------------------------
# moved folders (brief R3)
# ---------------------------------------------------------

def test_moved_geo_unrolled_still_opens(tmp_path, elsewhere):
    import shutil
    import gmsh
    from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session

    build_geometry(workdir="mesh", name="dev")  # cwd-relative workdir, as in notebooks
    geo = elsewhere / "mesh" / "geo" / "dev.geo_unrolled"
    assert geo.read_text().splitlines()[0] == 'Merge "dev.geo_unrolled.xao";'

    shutil.move(str(elsewhere / "mesh"), tmp_path / "moved")
    start_gmsh_session()
    try:
        gmsh.open(str(tmp_path / "moved" / "geo" / "dev.geo_unrolled"))
        assert len(gmsh.model.getEntities(3)) == 3  # wafer, trap, vacuum
    finally:
        end_gmsh_session()


def make_square_mesh_2d(path):
    import gmsh
    from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session
    start_gmsh_session()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("square")
        surf = gmsh.model.occ.addRectangle(0, 0, 0, 4, 4)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(1, [t for _, t in gmsh.model.getBoundary([(2, surf)])], tag=1)
        gmsh.model.addPhysicalGroup(2, [surf], tag=1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.mesh.generate(2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        end_gmsh_session()


@pytest.mark.freefem
def test_saved_helium_surface_edp_runs_from_moved_folder(tmp_path, elsewhere, freefem_path):
    import shutil
    from zeroheliumkit.freefem import HeliumSurfaceFreeFEM
    from zeroheliumkit.freefem.runner import run_edp

    make_square_mesh_2d(elsewhere / "hs" / "geo" / "surf.msh")
    HeliumSurfaceFreeFEM({"meshname": "hs/geo/surf.msh", "savedir": "hs",
                          "physicalLines": [{"id": 1, "value": 0}]}, save_edp=True)
    edp = elsewhere / "hs" / "edp" / "surf.edp"
    assert 'gmshload("geo/surf.msh")' in edp.read_text()

    moved = tmp_path / "moved"
    shutil.move(str(elsewhere / "hs"), moved)
    exe = str(Path(freefem_path) / "FreeFem++")
    run_edp(moved / "edp" / "surf.edp", exe, moved, moved / "logs" / "surf.log")
    assert "Helium Surface Calculations are finished" in (moved / "logs" / "surf.log").read_text()
