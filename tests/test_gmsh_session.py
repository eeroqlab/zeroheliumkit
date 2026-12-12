import re
import subprocess
import sys
import textwrap
from pathlib import Path

import gmsh

from zeroheliumkit.fem import gmsh_session
from zeroheliumkit.fem.gmsh_session import MANAGED_OPTIONS, end_gmsh_session, start_gmsh_session

FEM_DIR = Path(gmsh_session.__file__).parent


def test_managed_options_cover_every_option_zhk_sets():
    pattern = re.compile(r'gmsh\.option\.setNumber\(\s*"([^"]+)"')
    used = set()
    for module in ["gmsher.py", "heliumsurface.py"]:
        used |= set(pattern.findall((FEM_DIR / module).read_text()))
    assert used - set(MANAGED_OPTIONS) == set()


def test_options_and_models_are_reset_between_sessions():
    start_gmsh_session()
    default = gmsh.option.getNumber("Mesh.MeshSizeFactor")
    gmsh.option.setNumber("Mesh.MeshSizeFactor", default * 7)
    gmsh.model.add("leftover")
    end_gmsh_session()

    start_gmsh_session()
    assert gmsh.option.getNumber("Mesh.MeshSizeFactor") == default
    assert "leftover" not in gmsh.model.list()
    end_gmsh_session()
    assert gmsh.isInitialized()


REPEATED_BUILD = textwrap.dedent("""
    import sys
    from pathlib import Path
    from shapely import box
    from zeroheliumkit.fem import GMSHmaker, ExtrudeSettings, PECSettings

    wafer, trap = box(-10, -10, 10, 10), box(-3, -3, 3, 3)
    for run in ["a", "b"]:
        volumes = {
            "wafer":  ExtrudeSettings(wafer, -5, 5, "DIELECTRIC"),
            "trap":   ExtrudeSettings(trap, 0, 0.2, "METAL"),
            "vacuum": ExtrudeSettings(wafer, 0, 10, "VACUUM", ("trap",)),
        }
        pecs = {"trap": PECSettings(trap, [0], volume=volumes["trap"])}
        GMSHmaker(extrude=volumes, pecs=pecs, mesh=None,
                  save={"dir": str(Path(sys.argv[1]) / run), "filename": "dev"})
        print("built", run, flush=True)
""")


def test_gmshmaker_runs_twice_in_one_process(tmp_path):
    # In a subprocess: with an MPI build of gmsh, a regression aborts the whole process.
    # Geometry only (mesh=None): GMSHmaker's meshing uses AutomaticMeshSizeField, whose p4est
    # code finalizes MPI itself, so with an MPI gmsh build it works once per process at most.
    proc = subprocess.run([sys.executable, "-c", REPEATED_BUILD, str(tmp_path)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "built b" in proc.stdout
    for run in ["a", "b"]:
        assert (tmp_path / run / "geo" / "dev.geo_unrolled").exists()
        assert (tmp_path / run / "dev.yaml").exists()
