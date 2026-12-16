"""Step 6: electrodes chosen by anchor, the design step, and the stage functions in zeroheliumkit.sim."""

import json
import os
import warnings
from pathlib import Path

import pytest
import yaml

from shapely import Point
from zeroheliumkit import Anchor, Layer, Rectangle, Square, Structure
from zeroheliumkit import sim
from zeroheliumkit.design import build_design
from zeroheliumkit.mesh import build_mesh, settings_from_config
from zeroheliumkit.mesh.builder import PECSettings, check_electrodes, load_design, resolve_settings

TESTS = os.path.dirname(os.path.abspath(__file__))


def make_gates(gate_length: float = 2.0, gap: float = 1.0) -> Structure:
    """Two electrodes in one layer: 'gate' (its length swept) and 'res', with an anchor in each."""
    d = Structure()
    d.add(Layer("wafer", Square(20)))
    gate_x = -gate_length / 2 - gap / 2
    d.add(Layer("top", Rectangle(gate_length, 4, (gate_x, 0))))
    d.top.add(Rectangle(4, 4, (2 + gap / 2, 0)))
    d.anchors.add([Anchor((gate_x, 0), 0, "gate"), Anchor((2 + gap / 2, 0), 0, "res")])
    return d


GEOMETRY = {
    "extrude": {
        "wafer":  {"layer": "wafer", "z_base": -4, "height": 4,   "physical_name": "DIELECTRIC"},
        "metal":  {"layer": "top",   "z_base": 0,  "height": 0.2, "physical_name": "METAL"},
        "vacuum": {"layer": "wafer", "z_base": 0,  "height": 6,   "physical_name": "VACUUM",
                   "cut": ["metal"]},
    },
    "pecs": {"gate": {"layer": "top", "at": "gate", "volume": "metal"},
             "res":  {"layer": "top", "at": ["res"], "volume": "metal"}},
}
MESH = GEOMETRY | {"gmsh": {"dim": 3, "fields": {"Box": [
    {"Thickness": 4, "VIn": 0.8, "VOut": 3.0, "box": [-10, 10, -10, 10, -4, 6]}]}}}


# ---------------------------------------------------------------- electrodes by anchor

def pec_at(design, at, **kwargs) -> PECSettings:
    pec = PECSettings(design.top, at=at, z=0, **kwargs)
    pec.select(design.anchors)
    return pec


def test_pec_at_anchor_label_object_or_point():
    d = make_gates()
    gate = d.top.polygons.geoms[0]
    for at in ("gate", ["gate"], d.anchors["gate"], (-1.5, 0)):
        pec = PECSettings(d.top, at=at, z=0)
        if pec.needs_design:  # labels: chosen with the design's anchors, as GMSHmaker does
            assert pec.prepared_polygons == []
            pec.select(d.anchors)
        assert len(pec.prepared_polygons) == 1 and pec.prepared_polygons[0].equals(gate)
    both = pec_at(d, ["gate", "res"])
    assert both.markers == ["'gate'", "'res'"]
    assert PECSettings("top", at="gate", z=0).needs_design
    assert PECSettings(d.top, [1], z=0).prepared_polygons[0].equals(d.top.polygons.geoms[1])


def test_pec_at_errors():
    d = make_gates()
    d.anchors.add(Anchor((9, 9), 0, "outside"))
    with pytest.raises(ValueError, match="no anchor 'gat' .anchors: gate, res, outside"):
        pec_at(d, "gat")
    with pytest.raises(ValueError, match="anchor 'outside' at .9, 9. is not inside any polygon"):
        pec_at(d, "outside")
    with pytest.raises(ValueError, match="needs design= .with anchors."):
        PECSettings(d.top, at="gate", z=0).select(None)
    with pytest.raises(ValueError, match="exactly one of 'indices' or 'at'"):
        PECSettings(d.top, [0], at="gate", z=0)
    with pytest.raises(ValueError, match="exactly one of 'indices' or 'at'"):
        PECSettings(d.top, z=0)


def test_touching_electrodes_are_an_error_and_unused_polygons_a_warning():
    d = make_gates(gate_length=2.0, gap=1.0)
    pecs = {name: pec_at(d, name) for name in ("gate", "res")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_electrodes(pecs)  # fine

    longer = make_gates(gate_length=2.0, gap=1.0)
    longer.top.add(Rectangle(1.2, 1, (0, 0)))  # the gate now reaches the other electrode
    pecs = {name: pec_at(longer, name) for name in ("gate", "res")}
    with pytest.raises(ValueError, match="electrodes 'gate' .anchor 'gate'. and 'res' .anchor "
                                         "'res'. are the same polygon"):
        check_electrodes(pecs)
    pecs["res"].linked_to = "gate"  # deliberately one electrode: fine
    check_electrodes(pecs)

    with pytest.warns(UserWarning, match="electrodes gate: 1 polygon.s. of their layer belong to "
                                         "no electrode, at"):
        check_electrodes({"gate": pec_at(d, "gate")})


def test_mesh_config_with_anchors_from_structure_or_pickle(tmp_path):
    d = make_gates()
    d.export_pickle(str(tmp_path / "dev"))
    for design in (d, load_design(tmp_path / "dev.pickle")):
        settings = settings_from_config(design, GEOMETRY | {"_np": 4})  # "_" keys are ignored
        resolve_settings(design, settings["extrude"], settings["surfaces"], settings["pecs"])
        assert settings["pecs"]["gate"].prepared_polygons[0].equals(d.top.polygons.geoms[0])
        assert settings["pecs"]["res"].markers == ["'res'"]

    no_anchors = {"top": d.top, "wafer": d.wafer}
    with pytest.raises(ValueError, match="needs design= .with anchors."):
        settings_from_config(no_anchors, GEOMETRY)


def test_build_mesh_with_anchors_and_a_short(tmp_path):
    summary = build_mesh(make_gates(), GEOMETRY, tmp_path / "mesh")
    assert summary == {"n_physical_volumes": 3, "n_physical_surfaces": 2}
    surfaces = yaml.safe_load((tmp_path / "mesh" / "device.yaml").read_text())["physicalSurfaces"]
    assert set(surfaces) == {"gate", "res"}

    shorted = make_gates(gate_length=2.0, gap=1.0)
    shorted.top.add(Rectangle(1.2, 1, (0, 0)))
    with pytest.raises(ValueError, match="are the same polygon"):
        build_mesh(shorted, GEOMETRY, tmp_path / "mesh2")


# ---------------------------------------------------------------- the design step

def test_design_from_builder_and_from_pickle(tmp_path):
    builder = {"builder": "test_sim:make_gates", "params": {"gate_length": 3.0}, "_np": 1}
    assert build_design(builder, tmp_path / "a") == {"n_layers": 2, "n_anchors": 2}
    record = yaml.safe_load((tmp_path / "a" / "design.yaml").read_text())
    assert record["source"]["builder"] == "test_sim:make_gates"
    assert record["source"]["params"] == {"gate_length": 3.0}
    assert record["source"]["builder_file"] == os.path.join(TESTS, "test_sim.py")
    assert len(record["source"]["builder_sha256"]) == 64
    assert record["layers"] == ["wafer", "top"] and record["anchors"] == ["gate", "res"]
    assert (tmp_path / "a" / "design.png").stat().st_size > 1000
    assert load_design(tmp_path / "a" / "design.pickle")["top"].polygons.geoms[0].bounds[0] == -3.5

    assert build_design({"pickle": str(tmp_path / "a" / "design.pickle")}, tmp_path / "b",
                        preview=False) == {"n_layers": 2, "n_anchors": 2}
    record_b = yaml.safe_load((tmp_path / "b" / "design.yaml").read_text())
    assert record_b["source"]["pickle_sha256"] == record["design_sha256"]
    assert not (tmp_path / "b" / "design.png").exists()

    with pytest.raises(FileExistsError):
        build_design(builder, tmp_path / "a")
    build_design(builder, tmp_path / "a", overwrite=True)


@pytest.mark.parametrize("config, error", [
    ({}, "exactly one of 'builder' or 'pickle'"),
    ({"builder": "test_sim:make_gates", "pickle": "x.pickle"}, "exactly one of"),
    ({"pickle": "x.pickle", "params": {}}, r"unexpected keys for a pickle design: \['params'\]"),
    ({"builder": "test_sim.make_gates"}, "must look like 'package.module:function'"),
    ({"builder": "test_sim:GEOMETRY"}, "is not callable"),
    ({"builder": "test_sim:TESTS.upper"}, "returned str"),
])
def test_design_config_errors(tmp_path, config, error):
    with pytest.raises((ValueError, TypeError), match=error):
        build_design(config, tmp_path)


# ---------------------------------------------------------------- stage functions

def test_design_and_mesh_stages_chain(tmp_path):
    design_dir, mesh_dir = tmp_path / "design", tmp_path / "mesh"
    design_dir.mkdir(), mesh_dir.mkdir()  # simflow hands each stage an empty folder
    assert sim.design({"builder": "test_sim:make_gates"}, {}, design_dir)["n_anchors"] == 2
    summary = sim.gmsh_mesh(GEOMETRY | {"_np": 2}, {"design": design_dir}, mesh_dir)
    assert summary["n_physical_surfaces"] == 2
    assert (mesh_dir / "device.yaml").is_file() and not (mesh_dir / "device.pickle").exists()


def test_stage_inputs_by_name_or_single():
    assert sim._upstream({"geometry": "x"}, "design").name == "x"
    assert sim._upstream({"design": "d", "other": "o"}, "design").name == "d"
    with pytest.raises(ValueError, match="one named mesh; got .'a', 'b'."):
        sim._upstream({"a": "1", "b": "2"}, "mesh")


def test_solve_stages_pass_execution_keys(monkeypatch, tmp_path):
    calls = {}
    import zeroheliumkit.freefem.step as ff_step
    import zeroheliumkit.palace.step as pal_step
    monkeypatch.setattr(ff_step, "solve_freefem", lambda *a, **k: calls.setdefault("ff", (a, k)) and {})
    monkeypatch.setattr(pal_step, "solve_palace", lambda *a, **k: calls.setdefault("pal", (a, k)) and {})

    sim.freefem_solve({"ff_polynomial": 2, "_np": 3, "_executable": "/ff", "_timeout": 9},
                      {"mesh": tmp_path}, tmp_path / "out")
    args, kwargs = calls["ff"]
    assert args[0] == tmp_path and args[2] == tmp_path / "out"
    assert kwargs == {"cores": 3, "freefem_path": "/ff", "timeout": 9, "retry": 0}

    sim.palace_solve({"Problem": {}, "_np": 8, "_launcher": "srun", "_launcher_args": "-c 1"},
                     {"mesh": tmp_path}, tmp_path / "out")
    _, kwargs = calls["pal"]
    assert kwargs == {"np": 8, "nt": None, "launcher": "srun", "launcher_args": "-c 1",
                      "executable": None, "timeout": None, "quiet": True}


def test_stage_config_may_be_omegaconf(tmp_path):
    omegaconf = pytest.importorskip("omegaconf")
    cfg = omegaconf.OmegaConf.create({"L": 3.0, "design": {"builder": "test_sim:make_gates",
                                                           "params": {"gate_length": "${L}"}}})
    sim.design(cfg.design, {}, tmp_path)
    assert yaml.safe_load((tmp_path / "design.yaml").read_text())["source"]["params"] == {"gate_length": 3.0}


def run_chain(study: Path, gate_length: float, freefem_path: str) -> dict:
    """design -> gmsh_mesh -> freefem_solve in <study>/{design,mesh,freefem}, as simflow runs them."""
    for stage in ("design", "mesh", "freefem"):
        (study / stage).mkdir(parents=True)
    sim.design({"builder": "test_sim:make_gates", "params": {"gate_length": gate_length}}, {},
               study / "design")
    mesh = sim.gmsh_mesh(MESH, {"design": study / "design"}, study / "mesh")
    solver = {"dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
              "ff_polynomial": 1, "extract_opt": [], "_np": 2, "_executable": freefem_path}
    return {"mesh": mesh, "freefem": sim.freefem_solve(solver, {"mesh": study / "mesh"}, study / "freefem")}


@pytest.mark.freefem
def test_design_mesh_freefem_chain(tmp_path, freefem_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    chain = run_chain(tmp_path / "study", 3.0, freefem_path)
    mesh_summary, result = chain["mesh"], chain["freefem"]
    out = tmp_path / "study" / "freefem"
    assert list(cwd.iterdir()) == []  # nothing written outside the run folders
    assert mesh_summary["n_physical_surfaces"] == 2 and mesh_summary["n_nodes"] > 100

    assert result["n_electrodes"] == 2
    assert set(result) == {"n_electrodes", "C_gate_gate", "C_gate_res", "C_res_gate", "C_res_res"}
    assert sim.freefem_results({}, {"freefem": out}, None) == result


# ---------------------------------------------------------------- settings with layer names

def name_settings(design):
    from zeroheliumkit.mesh import ExtrudeSettings
    metal = ExtrudeSettings("top", 0, 0.2, "METAL")
    extrude = {"wafer": ExtrudeSettings("wafer", -4, 4, "DIELECTRIC"), "metal": metal,
               "vacuum": ExtrudeSettings(design.wafer.polygons, 0, 6, "VACUUM", ("metal",))}
    pecs = {"gate": PECSettings("top", at="gate", volume=metal),
            "res": PECSettings("top", at=[design.anchors["res"]], volume=metal)}
    return extrude, pecs


def test_gmshmaker_with_layer_names_and_design(tmp_path):
    from zeroheliumkit.mesh import GMSHmaker
    d = make_gates()
    d.export_pickle(str(tmp_path / "dev"))
    extrude, pecs = name_settings(d)
    for design in (d, tmp_path / "dev.pickle"):
        out = tmp_path / ("a" if design is d else "b")
        maker = GMSHmaker(extrude=extrude, pecs=pecs, workdir=out, design=design)
        assert maker.summary == {"n_physical_volumes": 3, "n_physical_surfaces": 2}
    assert extrude["metal"].geometry == "top" and pecs["gate"].prepared_polygons == []  # unchanged

    record = yaml.safe_load((tmp_path / "a" / "device.yaml").read_text())
    assert record["extrude"]["metal"] == {"layer": "top", "z_base": 0, "height": 0.2,
                                          "physical_name": "METAL", "cut": None, "forConstruction": False}
    assert record["extrude"]["vacuum"]["layer"] is None  # given as geometry
    assert record["pecs"]["gate"] == {"layer": "top", "indices": None, "volume": "metal", "z": None,
                                      "linked_to": None, "at": ["gate"]}
    assert record["pecs"]["res"]["at"] == ["res"]
    assert record["physicalSurfaces"] == yaml.safe_load(
        (tmp_path / "b" / "device.yaml").read_text())["physicalSurfaces"]


def test_layer_names_need_the_design(tmp_path):
    from zeroheliumkit.mesh import GMSHmaker, ExtrudeSettings
    d = make_gates()
    extrude, pecs = name_settings(d)
    with pytest.raises(ValueError, match="ExtrudeSettings 'wafer' names layer 'wafer', so GMSHmaker "
                                         "needs design="):
        GMSHmaker(extrude=extrude, pecs=pecs, workdir=tmp_path / "a")
    extrude["oops"] = ExtrudeSettings("bottom", 0, 1, "VACUUM")
    with pytest.raises(KeyError, match="no layer 'bottom' .layers: wafer, top."):
        GMSHmaker(extrude=extrude, pecs=pecs, workdir=tmp_path / "b", design=d)
    assert not (tmp_path / "b").exists()  # found before anything is written


# ---------------------------------------------------------------- concurrency and repeatability

def _chain_in_worker(study, gate_length, freefem_path, cwd, barrier):
    os.chdir(cwd)  # the same cwd for both workers: nothing may be written there
    barrier.wait()  # both chains start together
    return run_chain(Path(study), gate_length, freefem_path)


@pytest.mark.freefem
def test_parallel_chains_do_not_interfere_and_rerun_identically(tmp_path, freefem_path, monkeypatch):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(2, mp_context=ctx) as pool:
        barrier = manager.Barrier(2, timeout=300)
        jobs = {L: pool.submit(_chain_in_worker, str(tmp_path / f"L{L}"), L, freefem_path, str(cwd), barrier)
                for L in (2.0, 4.0)}
        parallel = {L: job.result(timeout=900) for L, job in jobs.items()}

    assert list(cwd.iterdir()) == []
    for L, chain in parallel.items():
        run = tmp_path / f"L{L}"
        assert yaml.safe_load((run / "design" / "design.yaml").read_text())["source"]["params"] == {"gate_length": L}
        assert (run / "mesh" / "geo" / "device.msh").is_file() and (run / "mesh" / "logs" / "gmsh_device.log").is_file()
        assert set(chain["freefem"]) == {"n_electrodes", "C_gate_gate", "C_gate_res", "C_res_gate", "C_res_res"}
    # a longer gate: more capacitance to ground, and the resonator is unchanged in size
    # (diagonal entries are negative in ZHK's convention: compare magnitudes)
    assert abs(parallel[4.0]["freefem"]["C_gate_gate"]) > 1.1 * abs(parallel[2.0]["freefem"]["C_gate_gate"])

    # the same config again, alone and in this process: the same mesh and the same capacitances
    monkeypatch.chdir(cwd)
    again = run_chain(tmp_path / "again", 2.0, freefem_path)
    assert again["mesh"] == parallel[2.0]["mesh"]
    assert ((tmp_path / "again" / "mesh" / "geo" / "device.msh").read_bytes()
            == (tmp_path / "L2.0" / "mesh" / "geo" / "device.msh").read_bytes())
    for key, value in parallel[2.0]["freefem"].items():
        assert again["freefem"][key] == pytest.approx(value, rel=1e-9)


def test_physical_volume_ids_follow_extrude_order(tmp_path):
    # not a set of names: its order changes with Python's per-process string hashing
    from zeroheliumkit.mesh import GMSHmaker
    d = make_gates()
    extrude, pecs = name_settings(d)
    GMSHmaker(extrude=extrude, pecs=pecs, workdir=tmp_path, design=d)
    record = yaml.safe_load((tmp_path / "device.yaml").read_text())
    assert record["physicalVolumes"] == {"DIELECTRIC": 1, "METAL": 2, "VACUUM": 3}
    assert record["physicalSurfaces"] == {"gate": 4, "res": 5}


# ---------------------------------------------------------------- quiet output

@pytest.mark.freefem
def test_stages_print_nothing_when_not_a_terminal(tmp_path, freefem_path):
    """design -> gmsh_mesh -> freefem_solve in a fresh process with stdout and stderr piped (no
    TTY): no progress bar, no status lines. Status messages go to the 'zeroheliumkit' logger."""
    import subprocess
    import sys
    script = ("import sys; sys.path.insert(0, %r)\n"
              "from pathlib import Path\n"
              "from test_sim import run_chain\n"
              "run_chain(Path(%r), 3.0, %r)\n") % (TESTS, str(tmp_path / "study"), freefem_path)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          cwd=tmp_path, env=env, timeout=600)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""
    assert done.stderr == ""
    assert (tmp_path / "study" / "freefem" / "metadata.yaml").is_file()


def test_mesh_progress_bar_only_on_a_terminal(tmp_path, monkeypatch):
    """The bar follows sys.stdout.isatty(); quiet (``_quiet``) turns it off on a terminal too."""
    import zeroheliumkit.mesh.builder as builder
    shown = []
    monkeypatch.setattr(builder, "alive_it", lambda items, **kw: shown.append(kw) or items)
    design = make_gates()

    class Tty:
        def __init__(self, tty): self.tty = tty
        def isatty(self): return self.tty
        def write(self, s): return len(s)
        def flush(self): pass

    for tty, quiet, expected in [(False, False, 0), (True, True, 0), (True, False, 1)]:
        monkeypatch.setattr(builder.sys, "stdout", Tty(tty))
        shown.clear()
        build_mesh(design, GEOMETRY | {"gmsh": {"dim": 2}}, tmp_path / f"m{tty}{quiet}",
                   save_design=False, quiet=quiet)
        assert len(shown) == expected, (tty, quiet)


# ---------------------------------------------------------------- polygons with holes

def make_holes(n_holes: int = 2) -> Structure:
    """A ground plane with ``n_holes`` square openings and an electrode in each: no slicing."""
    from zeroheliumkit import Circle
    d = Structure()
    d.add(Layer("wafer", Square(20)))
    top = Layer("top", Square(20))
    anchors = [Anchor((9, 0), 0, "gnd")]
    for i in range(n_holes):
        x = -5 + 10 * i / max(n_holes - 1, 1)
        top.cut(Rectangle(4, 4, (x, 0)))
        top.add(Circle(1, (x, 0)))
        anchors.append(Anchor((x, 0), 0, f"e{i}"))
    d.add(top)
    d.anchors.add(anchors)
    return d


def holes_config(n_holes: int) -> dict:
    pecs = {"gnd": {"layer": "top", "at": "gnd", "volume": "metal"}}
    pecs |= {f"e{i}": {"layer": "top", "at": f"e{i}", "volume": "metal"} for i in range(n_holes)}
    return GEOMETRY | {"pecs": pecs, "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 4, "VIn": 1.0, "VOut": 3.0, "box": [-10, 10, -10, 10, -4, 6]}]}}}


def test_ground_plane_with_holes_is_one_unsliced_electrode(tmp_path):
    """The plane keeps its holes (one polygon, one anchor); its gmsh face has one loop per ring."""
    import gmsh
    design = make_holes(2)
    plane = [p for p in design.top.polygons.geoms if p.contains(Point(9, 0))]
    assert len(plane) == 1 and len(plane[0].interiors) == 2

    build_mesh(design, holes_config(2), tmp_path, save_design=False)
    record = yaml.safe_load((tmp_path / "device.yaml").read_text())
    assert set(record["physicalSurfaces"]) == {"gnd", "e0", "e1"}

    from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session
    start_gmsh_session()
    try:
        gmsh.open(str(tmp_path / "geo" / "device.msh"))
        _, coords = gmsh.model.mesh.getNodesForPhysicalGroup(2, record["physicalSurfaces"]["gnd"])
    finally:
        end_gmsh_session()
    nodes = coords.reshape(-1, 3)
    assert len(nodes) > 100
    for x0 in (-5, 5):  # the openings are 4 x 4 around (+-5, 0): no plane node strictly inside
        inside = (abs(nodes[:, 0] - x0) < 1.99) & (abs(nodes[:, 1]) < 1.99)
        assert not inside.any()


@pytest.mark.freefem
def test_holes_mesh_and_solve(tmp_path, freefem_path):
    """Two holes used to fail ('Curve loop is not closed'); now every electrode has a sensible,
    nonzero capacitance and the two electrodes in their mirror-image holes match."""
    for stage in ("design", "mesh", "freefem"):
        (tmp_path / stage).mkdir()
    sim.design({"builder": "test_sim:make_holes", "params": {"n_holes": 2}}, {},
               tmp_path / "design")
    sim.gmsh_mesh(holes_config(2), {"design": tmp_path / "design"}, tmp_path / "mesh")
    solver = {"dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0},
              "ff_polynomial": 1, "extract_opt": [], "_np": 3, "_executable": freefem_path}
    c = sim.freefem_solve(solver, {"mesh": tmp_path / "mesh"}, tmp_path / "freefem")
    assert c["n_electrodes"] == 3
    for name in ("gnd", "e0", "e1"):
        assert abs(c[f"C_{name}_{name}"]) > 1
    assert c["C_e0_e0"] == pytest.approx(c["C_e1_e1"], rel=0.1)


def make_split() -> Structure:
    """A ground plane cut in two by a slot, with a trap in an opening of the left part."""
    from zeroheliumkit import Circle
    d = Structure()
    d.add(Layer("wafer", Square(20)))
    top = Layer("top", Square(20))
    top.cut(Circle(3))
    top.add(Circle(2))
    top.cut(Rectangle(1, 20, (6, 0)))
    d.add(top)
    d.anchors.add([Anchor((0, 0), 0, "trap"), Anchor((-9, 0), 0, "gnd"), Anchor((8, 0), 0, "aux")])
    return d


def test_fragment_renumbering_keeps_volumes_and_electrodes(tmp_path):
    """Gluing the volumes renumbers them here ('Volume 3 does not exist' before): the physical
    groups follow gmsh's map, so every volume and electrode keeps its own entities."""
    pecs = {name: {"layer": "top", "at": name, "volume": "metal"} for name in ("trap", "gnd", "aux")}
    config = GEOMETRY | {"pecs": pecs, "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 4, "VIn": 1.0, "VOut": 3.0, "box": [-10, 10, -10, 10, -4, 6]}]}}}
    summary = build_mesh(make_split(), config, tmp_path, save_design=False)
    assert summary["n_physical_volumes"] == 3 and summary["n_physical_surfaces"] == 3
    import gmsh
    from zeroheliumkit.mesh.session import end_gmsh_session, start_gmsh_session
    record = yaml.safe_load((tmp_path / "device.yaml").read_text())
    start_gmsh_session()
    try:
        gmsh.open(str(tmp_path / "geo" / "device.msh"))
        faces = {name: set(gmsh.model.getEntitiesForPhysicalGroup(2, tag))
                 for name, tag in record["physicalSurfaces"].items()}
        volumes = {name: gmsh.model.getEntitiesForPhysicalGroup(3, tag)
                   for name, tag in record["physicalVolumes"].items()}
    finally:
        end_gmsh_session()
    assert all(len(v) > 0 for v in volumes.values())  # VACUUM was left empty before
    assert not (faces["trap"] & faces["gnd"]) and not (faces["gnd"] & faces["aux"])


def make_top_gate() -> Structure:
    """A trap in an opening of a ground plane, and a separate gate layer above it."""
    from zeroheliumkit import Circle
    d = Structure()
    d.add(Layer("wafer", Square(20)))
    top = Layer("top", Square(20))
    top.cut(Circle(3))
    top.add(Circle(2))
    d.add(top)
    d.add(Layer("gate", Rectangle(4, 4, (1, 0))))
    d.anchors.add([Anchor((0, 0), 0, "trap"), Anchor((9, 0), 0, "gnd"), Anchor((1, 0), 0, "aux")])
    return d


def top_gate_config(aux: dict) -> dict:
    extrude = dict(GEOMETRY["extrude"])
    extrude["gatev"] = {"layer": "gate", "z_base": 3, "height": 0.5, "physical_name": "GATE"}
    extrude["vacuum"] = dict(extrude["vacuum"], cut=["metal", "gatev"])
    pecs = {"trap": {"layer": "top", "at": "trap", "volume": "metal"},
            "gnd": {"layer": "top", "at": "gnd", "volume": "metal"}, "aux": aux}
    return {"extrude": extrude, "pecs": pecs, "gmsh": {"dim": 3, "fields": {"Box": [
        {"Thickness": 4, "VIn": 1.0, "VOut": 3.0, "box": [-10, 10, -10, 10, -4, 6]}]}}}


@pytest.mark.freefem
def test_electrode_on_a_volume_not_named_metal(tmp_path, freefem_path):
    """An electrode on its own volume (physical name GATE): it used to get no surfaces, and all
    its capacitances were exactly 0 without an error."""
    for stage in ("design", "mesh", "freefem"):
        (tmp_path / stage).mkdir()
    sim.design({"builder": "test_sim:make_top_gate", "params": {}}, {}, tmp_path / "design")
    config = top_gate_config({"layer": "gate", "at": "aux", "volume": "gatev"})
    sim.gmsh_mesh(config, {"design": tmp_path / "design"}, tmp_path / "mesh")
    solver = {"dielectric_constants": {"DIELECTRIC": 11.7, "VACUUM": 1.0, "METAL": 1.0, "GATE": 1.0},
              "ff_polynomial": 1, "extract_opt": [], "_np": 3, "_executable": freefem_path}
    c = sim.freefem_solve(solver, {"mesh": tmp_path / "mesh"}, tmp_path / "freefem")
    assert abs(c["C_aux_aux"]) > 1
    assert abs(c["C_aux_trap"]) > 0.1 and abs(c["C_trap_aux"]) > 0.1  # the gate sees the trap


@pytest.mark.filterwarnings("ignore:electrodes aux")  # the misplaced anchor leaves a polygon unused
def test_electrode_with_no_surfaces_is_an_error(tmp_path):
    """A polygon outside the electrode's volume (the 'gnd' anchor is far from the gate volume)."""
    config = top_gate_config({"layer": "top", "at": "gnd", "volume": "gatev"})
    with pytest.raises(ValueError, match="electrode 'aux' has no surfaces.*volume 'gatev'"):
        build_mesh(make_top_gate(), config, tmp_path, save_design=False)
