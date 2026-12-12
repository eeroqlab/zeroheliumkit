"""The mesh step: layer-name config -> GMSHmaker settings -> mesh folder + summary."""

import json
import subprocess
import sys
import textwrap
from types import MappingProxyType

import pytest
import yaml
from shapely import MultiLineString

from zeroheliumkit import Structure, Layer, Rectangle, Square
from zeroheliumkit.mesh import (GMSHmaker, PECSettings, ExtrudeSettings, build_mesh,
                                settings_from_config)
from zeroheliumkit.mesh.builder import DistanceFieldMeshSettings, load_design, resolve_settings


def make_device() -> Structure:
    device = Structure()
    device.add(Layer("wafer", Square(20)))
    device.add(Layer("bottom", Rectangle(6, 6)))
    device.bottom.add(Rectangle(2, 2, (7, 7)))  # a second polygon: index 1
    device.skeletone.lines = MultiLineString([[(-5, 0), (5, 0)]])
    return device


GEOMETRY_CONFIG = {
    "extrude": {
        "wafer":  {"layer": "wafer",  "z_base": -5, "height": 5,   "physical_name": "DIELECTRIC"},
        "trap":   {"layer": "bottom", "z_base": 0,  "height": 0.2, "physical_name": "METAL"},
        "vacuum": {"layer": "wafer",  "z_base": 0,  "height": 10,  "physical_name": "VACUUM",
                   "cut": ["trap"]},
    },
    "pecs": {"trap": {"layer": "bottom", "indices": [0, 1], "volume": "trap"}},
}
MESH_CONFIG = GEOMETRY_CONFIG | {"mesh": {
    "dim": 3,
    "fields": {"Box": [{"Thickness": 4, "VIn": 1.0, "VOut": 4.0, "box": [-10, 10, -10, 10, -5, 10]}]},
}}


# ---------------------------------------------------------
# config -> settings
# ---------------------------------------------------------

def resolved(design, config) -> dict:
    """The settings from a config, with the layer names resolved as GMSHmaker(design=...) does."""
    s = settings_from_config(design, config)
    resolve_settings(load_design(design), s["extrude"], s["surfaces"], s["pecs"], s["mesh"])
    return s


def test_settings_from_config_keep_layer_names():
    s = settings_from_config(None, MESH_CONFIG)
    assert s["extrude"]["trap"].geometry == "bottom" and s["pecs"]["trap"].geometry == "bottom"
    assert s["pecs"]["trap"].prepared_polygons == []  # chosen by GMSHmaker, from the design


def test_settings_from_config_uses_layers_by_name():
    device = make_device()
    s = resolved(device, GEOMETRY_CONFIG)

    assert s["extrude"]["trap"].geometry.equals(device.bottom.polygons)
    assert s["extrude"]["vacuum"].cut == ("trap",)
    pec = s["pecs"]["trap"]
    assert pec.volume is s["extrude"]["trap"]  # linked by name, like volume=Volumes["trap"]
    assert pec.z == pytest.approx(0.1) and len(pec.prepared_polygons) == 2
    assert s["mesh"] is None and s["surfaces"] is None and s["pmcs"] is None


def test_settings_from_any_mapping_and_pickled_design(tmp_path):
    device = make_device()
    device.export_pickle(str(tmp_path / "dev"))
    layers = load_design(tmp_path / "dev.pickle")  # a dict, as Reader_Pickle gives it

    frozen = MappingProxyType({k: MappingProxyType(v) for k, v in MESH_CONFIG.items()})  # like OmegaConf
    s = resolved(layers, frozen)
    assert s["extrude"]["wafer"].geometry.area == pytest.approx(400)
    assert s["mesh"].fields["Box"][0].box == [-10, 10, -10, 10, -5, 10]


def test_distance_field_lines_from_skeletone_or_layer():
    cfg = GEOMETRY_CONFIG | {"mesh": {"fields": {"Distance": [
        {"lines": "skeletone", "base_z": 0, "sampling": 10, "SizeMin": 1, "SizeMax": 4, "DistMin": 1, "DistMax": 2},
        {"lines": "bottom", "base_z": 0, "sampling": 10, "SizeMin": 1, "SizeMax": 4, "DistMin": 1, "DistMax": 2},
    ]}}}
    d1, d2 = resolved(make_device(), cfg)["mesh"].fields["Distance"]
    assert isinstance(d1, DistanceFieldMeshSettings)
    assert d1.geometry.length == pytest.approx(10)
    assert d2.geometry.length == pytest.approx(4 * 6 + 4 * 2)  # outlines of both polygons


def test_config_errors_name_the_problem():
    with pytest.raises(KeyError, match="no layer 'nope'"):
        settings_from_config(make_device(), {"extrude": {"x": {"layer": "nope"}}})
    with pytest.raises(ValueError, match="sections"):
        settings_from_config(make_device(), GEOMETRY_CONFIG | {"pec": {}})
    with pytest.raises(TypeError):  # misspelled setting
        settings_from_config(make_device(), {"extrude": {"x": {"layer": "wafer", "heigth": 1}}})
    with pytest.raises(ValueError, match="field type"):
        settings_from_config(make_device(), GEOMETRY_CONFIG | {"mesh": {"fields": {"Ball": []}}})


# ---------------------------------------------------------
# GMSHmaker
# ---------------------------------------------------------

def test_gmshmaker_leaves_its_settings_unchanged(tmp_path):
    device = make_device()
    volume = ExtrudeSettings(device.bottom.polygons, 0, 0.2, "METAL")
    extrude = {"wafer": ExtrudeSettings(device.wafer.polygons, -5, 5, "DIELECTRIC"), "trap": volume,
               "vacuum": ExtrudeSettings(device.wafer.polygons, 0, 10, "VACUUM", ("trap",))}
    pecs = {"trap": PECSettings(device.bottom.polygons, [0], volume=volume)}

    for run in ("a", "b"):  # the same settings objects for two builds
        maker = GMSHmaker(extrude=extrude, pecs=pecs, mesh=None, workdir=tmp_path / run)
        assert pecs["trap"].tags == [] and pecs["trap"].group_id == 0
        assert maker.summary == {"n_physical_volumes": 3, "n_physical_surfaces": 1}
    assert (yaml.safe_load((tmp_path / "a" / "device.yaml").read_text())["physicalSurfaces"]
            == yaml.safe_load((tmp_path / "b" / "device.yaml").read_text())["physicalSurfaces"])


# ---------------------------------------------------------
# build_mesh
# ---------------------------------------------------------

def test_build_mesh_geometry_only_from_pickle(tmp_path):
    make_device().export_pickle(str(tmp_path / "dev"))

    summary = build_mesh(tmp_path / "dev.pickle", GEOMETRY_CONFIG, tmp_path / "mesh", name="dev")

    assert summary == {"n_physical_volumes": 3, "n_physical_surfaces": 1}
    record = yaml.safe_load((tmp_path / "mesh" / "dev.yaml").read_text())
    assert record["config"] == GEOMETRY_CONFIG and record["summary"] == summary
    assert (tmp_path / "mesh" / "dev.pickle").read_bytes() == (tmp_path / "dev.pickle").read_bytes()
    with pytest.raises(FileExistsError):
        build_mesh(tmp_path / "dev.pickle", GEOMETRY_CONFIG, tmp_path / "mesh", name="dev")


def test_build_mesh_keeps_the_callers_design_unchanged(tmp_path):
    device = make_device()
    before = type(device.bottom.polygons).__name__
    build_mesh(device, GEOMETRY_CONFIG, tmp_path, save_design=True)
    assert type(device.bottom.polygons).__name__ == before
    from zeroheliumkit.mesh.step import load_design
    assert load_design(tmp_path / "device.pickle")["bottom"].polygons.area == pytest.approx(40)


MESH_IN_SUBPROCESS = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, sys.argv[2])
    from test_mesh_step import make_device, MESH_CONFIG
    from zeroheliumkit.mesh import build_mesh
    print("SUMMARY", json.dumps(build_mesh(make_device(), MESH_CONFIG, sys.argv[1])), flush=True)
""")


def test_build_mesh_returns_mesh_summary(tmp_path):
    # in a subprocess: GMSHmaker's meshing uses AutomaticMeshSizeField (p4est), once per process
    import os
    # AutomaticMeshSizeField writes debug files (DFG 3D.p4est, *.pos) into the cwd: keep them out
    # of the repository (see TODO.md)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = subprocess.run([sys.executable, "-c", MESH_IN_SUBPROCESS, str(tmp_path / "mesh"),
                           os.path.dirname(os.path.abspath(__file__))], capture_output=True,
                          text=True, timeout=600, cwd=cwd)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("SUMMARY "))
    summary = json.loads(line.removeprefix("SUMMARY "))

    assert summary["n_nodes"] > 100 and summary["n_elements"] > 100
    assert 0 < summary["min_size"] < summary["max_size"]
    assert 0 < summary["min_quality"] <= 1
    assert (tmp_path / "mesh" / "geo" / "device.msh").exists()
    assert yaml.safe_load((tmp_path / "mesh" / "device.yaml").read_text())["summary"] == summary
