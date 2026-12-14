"""The mesh step: layer-name config -> GMSHmaker settings -> mesh folder + summary."""

import json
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
MESH_CONFIG = GEOMETRY_CONFIG | {"gmsh": {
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
    cfg = GEOMETRY_CONFIG | {"gmsh": {"fields": {"Distance": [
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
        settings_from_config(make_device(), GEOMETRY_CONFIG | {"gmsh": {"fields": {"Ball": []}}})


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


def test_build_mesh_returns_mesh_summary(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"  # meshing writes nothing outside the mesh folder
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    summary = build_mesh(make_device(), MESH_CONFIG, tmp_path / "mesh")
    assert list(cwd.iterdir()) == []

    assert summary["n_nodes"] > 100 and summary["n_elements"] > 100
    assert 0 < summary["min_size"] < summary["max_size"]
    assert 0 < summary["min_quality"] <= 1
    assert (tmp_path / "mesh" / "geo" / "device.msh").exists()
    assert yaml.safe_load((tmp_path / "mesh" / "device.yaml").read_text())["summary"] == summary


def test_old_section_name_mesh_still_works_with_a_warning():
    new = settings_from_config(make_device(), MESH_CONFIG)
    old_config = {k: v for k, v in MESH_CONFIG.items() if k != "gmsh"} | {"mesh": MESH_CONFIG["gmsh"]}
    with pytest.warns(FutureWarning, match="now called 'gmsh'"):
        old = settings_from_config(make_device(), old_config)
    assert old["mesh"] == new["mesh"]
    with pytest.raises(ValueError, match="both 'gmsh' and its old name 'mesh'"):
        settings_from_config(make_device(), MESH_CONFIG | {"mesh": MESH_CONFIG["gmsh"]})


# ---------------------------------------------------------------- global size controls

def test_size_factor_min_max(tmp_path):
    """gmsh.size_factor / size_min / size_max: recorded in device.yaml; 0.5 refines everywhere;
    reruns are byte-identical and a later build without them is back to gmsh's defaults."""
    from test_sim import GEOMETRY, make_gates
    design = make_gates()
    base = {"dim": 3, "fields": {"Box": [
        {"Thickness": 4, "VIn": 0.8, "VOut": 3.0, "box": [-10, 10, -10, 10, -4, 6]}]}}

    def run(folder, **sizes):
        summary = build_mesh(design, GEOMETRY | {"gmsh": base | sizes}, tmp_path / folder,
                             save_design=False)
        record = yaml.safe_load((tmp_path / folder / "device.yaml").read_text())
        return summary, record, (tmp_path / folder / "geo" / "device.msh").read_bytes()

    default, record, msh_default = run("default")
    assert record["mesh_settings"]["size_factor"] == 1.0 and record["mesh_settings"]["size_max"] == 1e22
    fine, record, msh_fine = run("fine", size_factor=0.5)
    assert record["mesh_settings"]["size_factor"] == 0.5
    assert fine["n_elements"] > 3 * default["n_elements"]
    assert run("fine_again", size_factor=0.5)[2] == msh_fine
    assert run("default_again")[2] == msh_default  # nothing left over from the fine build

    # the box covers the whole design with VIn 0.8: size_min 1 coarsens, size_max 0.6 refines
    coarse, record, _ = run("coarse", size_min=1.0)
    assert record["mesh_settings"]["size_min"] == 1.0
    assert coarse["n_elements"] < default["n_elements"]
    capped, record, _ = run("capped", size_max=0.6)
    assert record["mesh_settings"]["size_max"] == 0.6
    assert capped["n_elements"] > default["n_elements"]


@pytest.mark.parametrize("sizes", [{"size_factor": 0}, {"size_min": -1},
                                   {"size_min": 2, "size_max": 1}])
def test_size_controls_are_checked(sizes):
    from test_sim import GEOMETRY
    with pytest.raises(ValueError, match="size_"):
        settings_from_config(None, GEOMETRY | {"gmsh": {"dim": 3, **sizes}})
