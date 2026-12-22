"""write_gds and design.gds (round 2, A2): reproducible files, strict layer maps."""

import subprocess
import sys
import textwrap

import gdstk
import pytest
import yaml

from zeroheliumkit import Layer, Square, Structure
from zeroheliumkit.design import write_gds
from zeroheliumkit.design.step import build_design

MAP = {"wafer": (1, 0), "top": (2, 0), "gnd": [3, 5]}

DESIGN = textwrap.dedent('''
    from zeroheliumkit import Structure, Layer, Anchor, Square, Circle, Rectangle, Ring
    def make():
        s = Structure()
        s.add(Layer("wafer", Square(40)))
        s.add(Layer("top", Circle(3)))
        s.top.add(Rectangle(6, 6, (12, 0)))
        s.add(Layer("gnd", Ring(4, 8, (0, -15))))   # a polygon with a hole
        s.anchors.add([Anchor((0, 0), 0, "center")])
        return s
    ''')


@pytest.fixture
def design_module(tmp_path, monkeypatch):
    (tmp_path / "gds_devices.py").write_text(DESIGN)
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    return importlib.import_module("gds_devices")


def test_same_design_gives_the_same_bytes_in_two_processes(tmp_path, design_module):
    script = (f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n"
              "from gds_devices import make\nfrom zeroheliumkit.design import write_gds\n"
              f"write_gds(make(), sys.argv[1], {MAP!r}, 'die')\n")
    for name in ("a.gds", "b.gds"):
        subprocess.run([sys.executable, "-c", script, str(tmp_path / name)], check=True)
    assert (tmp_path / "a.gds").read_bytes() == (tmp_path / "b.gds").read_bytes()


def test_append_keeps_the_layer_order(tmp_path):
    """The layer order (GDS bytes, default layer numbers) came from a set: it changed per process."""
    first, second = Structure(), Structure()
    for name in ("wafer", "top", "via", "gnd"):
        first.add(Layer(name, Square(4)))
    for name in ("pad", "top", "bridge", "etch"):
        second.add(Layer(name, Square(2, (10, 0))))
    order = ["wafer", "top", "via", "gnd", "pad", "bridge", "etch"]
    first.append(second)
    assert first.layers == order

    first.export_pickle(str(tmp_path / "d"))
    build_design({"pickle": str(tmp_path / "d.pickle")}, tmp_path / "design", preview=False)
    layer_map = yaml.safe_load((tmp_path / "design" / "design.yaml").read_text())["gds"]["layer_map"]
    assert layer_map == {name: [i, 0] for i, name in enumerate(order, 1)}


def test_read_back_polygons_on_the_mapped_layers(tmp_path, design_module):
    d = design_module.make()
    specs_before = {name: getattr(d, name).gds_spec for name in d.layers}
    hole_area = d.gnd.polygons.area
    write_gds(d, tmp_path / "d.gds", MAP, "die")

    (cell,) = gdstk.read_gds(str(tmp_path / "d.gds")).cells
    assert cell.name == "die"
    by_layer = {}
    for poly in cell.polygons:
        by_layer[(poly.layer, poly.datatype)] = by_layer.get((poly.layer, poly.datatype), 0) + poly.area()
    assert set(by_layer) == {(1, 0), (2, 0), (3, 5)}
    assert by_layer[(1, 0)] == pytest.approx(1600)
    assert by_layer[(3, 5)] == pytest.approx(hole_area, rel=1e-3)  # the hole is cut, not filled

    # the design is not changed: same gds_spec, the ring still has its hole
    assert {name: getattr(d, name).gds_spec for name in d.layers} == specs_before
    assert d.gnd.polygons.area == pytest.approx(hole_area)
    assert any(len(p.interiors) for p in getattr(d.gnd.polygons, "geoms", [d.gnd.polygons]))


def test_unmapped_layer_is_named(tmp_path, design_module):
    with pytest.raises(ValueError, match=r"no GDS layer for gnd .*the map's: wafer, top"):
        write_gds(design_module.make(), tmp_path / "d.gds", {"wafer": (1, 0), "top": (2, 0)})
    assert not (tmp_path / "d.gds").exists()
    # names the design does not have are fine; empty layers need no entry
    d = design_module.make()
    d.add(Layer("unused"))
    write_gds(d, tmp_path / "d.gds", MAP | {"via": (9, 0)})


def test_bad_maps_and_existing_files(tmp_path, design_module):
    d = design_module.make()
    for bad in ({"wafer": 1}, {"wafer": (1, -1)}, {"wafer": (1.5, 0)}, [("wafer", (1, 0))]):
        with pytest.raises((ValueError, TypeError)):
            write_gds(d, tmp_path / "x.gds", bad)
    write_gds(d, tmp_path / "d.gds", MAP)
    with pytest.raises(FileExistsError):
        write_gds(d, tmp_path / "d.gds", MAP)
    write_gds(d, tmp_path / "d.gds", MAP, overwrite=True)
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_design_stage_writes_design_gds(tmp_path, design_module):
    build_design({"builder": "gds_devices:make"}, tmp_path / "default", preview=False)
    gds = yaml.safe_load((tmp_path / "default" / "design.yaml").read_text())["gds"]
    assert gds["layer_map"] == {"wafer": [1, 0], "top": [2, 0], "gnd": [3, 0]}
    assert gds["layer_map_source"].startswith("design order")
    assert gds["top_cell"] == "design" and (tmp_path / "default" / "design.gds").is_file()

    build_design({"builder": "gds_devices:make", "layer_map": MAP}, tmp_path / "mapped",
                 preview=False)
    record = yaml.safe_load((tmp_path / "mapped" / "design.yaml").read_text())
    assert record["gds"]["layer_map"]["gnd"] == [3, 5] and record["gds"]["layer_map_source"] == "config"
    assert {"gdstk", "shapely", "geos"} <= set(record["versions"])

    # from the pickle: the same GDS bytes
    build_design({"pickle": str(tmp_path / "mapped" / "design.pickle"), "layer_map": MAP},
                 tmp_path / "again", preview=False)
    assert ((tmp_path / "again" / "design.gds").read_bytes()
            == (tmp_path / "mapped" / "design.gds").read_bytes())


def test_design_stage_checks_the_map_before_writing(tmp_path, design_module):
    with pytest.raises(ValueError, match="no GDS layer for gnd"):
        build_design({"builder": "gds_devices:make", "layer_map": {"wafer": [1, 0], "top": [2, 0]}},
                     tmp_path / "out", preview=False)
    assert not (tmp_path / "out" / "design.pickle").exists()
