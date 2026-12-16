"""Layouts, dies and the layout backend (round 2, Part B)."""

import math
import sys

import gdstk
import pytest
from shapely.geometry import Polygon

from zeroheliumkit import Anchor, Layer, Rectangle, Structure, sim
from zeroheliumkit.design.frames import frame, text_label, usable_area
from zeroheliumkit.design.layout import Layout

B = sim.layout_backend
MAP = {"top": (1, 0), "frame": (10, 0), "label": (63, 0)}
RULES = {"min_feature": {"top": 0.5}, "min_spacing": {"top": 0.5}}


def device(layer="top") -> Structure:
    """A 4 x 2 pad at the origin and a 1 x 1 square at the port (10, 5), facing +x."""
    s = Structure()
    s.add(Layer(layer, Rectangle(4, 2, (0, 0))))
    getattr(s, layer).add(Rectangle(1, 1, (10, 5)))
    s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((10, 5), 0, "port")])
    return s


def expected(point, at, rot, mirror):
    x, y = point
    if mirror:
        y = -y
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return (at[0] + c * x - s * y, at[1] + s * x + c * y)


# ---------------------------------------------------------------- place

@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_place_moves_anchors_and_polygons_together(rot, mirror):
    at = (100, 200)
    placed = B.place(Layout.of(device()), "center", at, rot=rot, mirror=mirror, namespace="q1")
    points = B.anchors(placed)
    assert set(points) == {"q1/center", "q1/port"}
    assert points["q1/center"] == pytest.approx(at)
    port = expected((10, 5), at, rot, mirror)
    assert points["q1/port"] == pytest.approx(port, abs=1e-9)
    # the square drawn at the port is still at the port
    square = [p for p in placed.cells["q1"].top.polygons.geoms if p.area == pytest.approx(1)]
    assert (square[0].centroid.x, square[0].centroid.y) == pytest.approx(port, abs=1e-9)
    # the anchor's direction turns with it: +x, mirrored (stays +x), then rotated
    direction = placed.anchor("q1/port").direction % 360
    assert direction == pytest.approx(rot % 360)


def test_place_about_another_anchor_and_leaves_the_input_alone():
    d = Layout.of(device())
    placed = B.place(d, "port", (0, 0), rot=90)
    assert B.anchors(placed)["port"] == pytest.approx((0, 0))
    assert B.anchors(placed)["center"] == pytest.approx((5, -10))
    assert B.anchors(d)["port"] == (10.0, 5.0)  # unchanged
    with pytest.raises(KeyError, match="no anchor 'nope'.*center, port"):
        B.place(d, "nope", (0, 0))
    with pytest.raises(ValueError, match="namespace 'a b'"):
        B.place(d, "center", (0, 0), namespace="a b")


# ---------------------------------------------------------------- compose and GDS

def die(order=("q1", "q2", "tl")):
    f = B.build("zeroheliumkit.design.frames:frame", {"size": [2000, 1500], "lane": 50,
                                                      "label": "CQ-T003-A"})
    d = Layout.of(device())
    placements = {"q1": B.place(d, "center", (500, 500), namespace="q1"),
                  "q2": B.place(d, "center", (500, 900), rot=180, namespace="q2"),
                  "tl": B.place(Layout.of(device()), "port", (1400, 700), rot=90, mirror=True,
                                namespace="tl")}
    return B.compose(f, [placements[k] for k in order], top_cell="CQ-T003_A")


def test_same_design_twice_gets_unique_cells_and_prefixed_anchors():
    d = die()
    assert list(d.cells) == ["frame", "q1", "q2", "tl"]
    points = B.anchors(d)
    assert points["center"] == (1000.0, 750.0)                # the frame's own anchors
    assert points["q1/center"] == (500.0, 500.0) and points["q2/center"] == (500.0, 900.0)
    assert points["q2/port"] == pytest.approx((490, 895))      # rotated by 180
    one = B.place(Layout.of(device()), "center", (0, 0), namespace="q1")
    with pytest.raises(ValueError, match="two cells are named 'q1'"):
        B.compose(frame(1000, 50), [one, one], "T")
    with pytest.raises(ValueError, match="place it with a namespace"):
        B.compose(frame(1000, 50), [Layout.of(device())], "T")


def test_die_gds_has_one_subcell_per_placement(tmp_path):
    B.write_gds(die(), tmp_path / "die.gds", MAP, "CQ-T003_A")
    library = gdstk.read_gds(str(tmp_path / "die.gds"))
    (top,) = library.top_level()
    assert top.name == "CQ-T003_A" and top.polygons == []
    assert sorted(r.cell.name for r in top.references) == [
        "CQ-T003_A_frame", "CQ-T003_A_q1", "CQ-T003_A_q2", "CQ-T003_A_tl"]
    assert all(r.origin == (0, 0) and r.rotation == 0 and not r.x_reflection for r in top.references)
    layers = {(p.layer, p.datatype) for c in library.cells for p in c.polygons}
    assert layers == {(1, 0), (10, 0), (63, 0)}  # '_usable' is not written

    B.write_gds(die(), tmp_path / "flat.gds", MAP, "CQ-T003_A", flatten=True)
    (flat,) = gdstk.read_gds(str(tmp_path / "flat.gds")).cells
    assert flat.references == [] and len(flat.polygons) == sum(len(c.polygons) for c in library.cells)
    with pytest.raises(FileExistsError):
        B.write_gds(die(), tmp_path / "die.gds", MAP, "CQ-T003_A")
    with pytest.raises(ValueError, match="no GDS layer for label"):
        B.write_gds(die(), tmp_path / "x.gds", {"top": (1, 0), "frame": (10, 0)}, "T")


def test_placement_order_does_not_change_the_bytes(tmp_path):
    B.write_gds(die(("q1", "q2", "tl")), tmp_path / "a.gds", MAP, "D")
    B.write_gds(die(("tl", "q2", "q1")), tmp_path / "b.gds", MAP, "D")
    assert (tmp_path / "a.gds").read_bytes() == (tmp_path / "b.gds").read_bytes()


# ---------------------------------------------------------------- footprint

def test_footprint_modes_and_margin():
    d = Layout.of(device())   # pad [-2, 2] x [-1, 1], square [9.5, 10.5] x [4.5, 5.5]
    (bbox,) = B.footprint(d)
    assert Polygon(bbox).bounds == (-2, -1, 10.5, 5.5)
    (grown,) = B.footprint(d, margin=1)
    assert Polygon(grown).bounds == (-3, -2, 11.5, 6.5) and len(grown) == 4
    (hull,) = B.footprint(d, mode="hull")
    assert Polygon(hull).area < Polygon(bbox).area
    exact = B.footprint(d, mode="exact")
    assert sorted(Polygon(p).area for p in exact) == pytest.approx([1, 8])
    assert len(B.footprint(d, margin=5, mode="exact")) == 1      # grown together
    assert B.footprint(Layout.of(frame(1000, 50)), layers=["label"]) == []
    with pytest.raises(ValueError, match="footprint mode"):
        B.footprint(d, mode="circle")


# ---------------------------------------------------------------- frames and text

def test_frame_anchors_and_usable_area():
    f = frame((2000, 1500), 50, label="CQ-T003-A")
    assert {a.label: a.coords for a in f.anchors.multipoint} == {
        "center": (1000, 750), "ll": (0, 0), "lr": (2000, 0), "ul": (0, 1500), "ur": (2000, 1500)}
    rings = B.usable_area(Layout.of(f))
    area = Polygon(rings[0], rings[1:])
    inner = Polygon([(50, 50), (1950, 50), (1950, 1450), (50, 1450)])
    assert area.within(inner.buffer(1e-9)) and area.area < inner.area
    # markers (100 µm crosses) and the label are kept out, with their clearance
    assert not area.contains(Polygon([(140, 140), (160, 140), (160, 160)]))   # lower-left marker
    assert area.contains(Polygon([(900, 700), (1100, 700), (1100, 800)]))
    assert usable_area(die()) == rings                                      # from a die too
    # the default label is centred at the bottom, clear of every marker
    lanes = Polygon.from_bounds(0, 0, 2000, 1500).difference(Polygon.from_bounds(50, 50, 1950, 1450))
    markers = f.frame.polygons.difference(lanes)
    assert len(markers.geoms) == 4 and f.label.polygons.distance(markers) > 100
    label_box = Polygon.from_bounds(*f.label.polygons.bounds)
    assert label_box.centroid.x == pytest.approx(1000) and label_box.bounds[1] == pytest.approx(75)

    custom = frame(1000, 0, markers=[{"at": (500, 500), "size": 20, "shape": "square"}],
                   layers={"marker": "top"}, outline_width=0)
    assert custom.layers == ["top", "_usable"]
    holes = usable_area(custom)
    assert len(holes) == 2                       # a marker inside the area is a hole
    assert Polygon(holes[1]).bounds == (470, 470, 530, 530)  # 20 µm marker + 20 µm clearance
    with pytest.raises(ValueError, match="no area inside the lanes"):
        frame(100, 50)
    with pytest.raises(ValueError, match="unknown parts"):
        frame(1000, 50, layers={"logo": "x"})
    with pytest.raises(ValueError, match="no usable area"):
        usable_area(Layout.of(device()))


def test_text_label_size_position_and_repeatability():
    t = text_label("CQ-D007 wide_gap", "top", 20, (100, 50), "ll")
    x0, y0, _, _ = t.top.polygons.bounds
    assert (x0, y0) == pytest.approx((100, 50))
    h = text_label("H", "top", 20, (0, 0)).top.polygons.bounds
    assert h[3] - h[1] == pytest.approx(20)                       # capital height
    again = text_label("CQ-D007 wide_gap", "top", 20, (100, 50), "ll")
    assert t.top.polygons.equals_exact(again.top.polygons, 0)
    with pytest.raises(ValueError, match="anchor 'middle'"):
        text_label("x", "top", 20, (0, 0), "middle")


# ---------------------------------------------------------------- check

def test_check_finds_a_narrow_line_a_small_gap_and_a_notch():
    s = Structure()
    s.add(Layer("top", Rectangle(10, 0.3, (0, 0))))                       # 0.3 wide
    s.top.add(Rectangle(4, 4, (20, 0)))
    s.top.add(Rectangle(4, 4, (24.3, 0)))                                 # 0.3 apart
    s.top.add(Rectangle(10, 10, (40, 0)).difference(Rectangle(0.2, 6, (40, 2))))   # 0.2 slot
    found = B.check(Layout.of(s), MAP, RULES)
    assert [(v["rule"], v["value"]) for v in found] == [
        ("min_feature", 0.3), ("min_spacing", 0.3), ("min_spacing", 0.2)]
    assert found[0]["location"] == (0.0, 0.0) and found[1]["limit"] == 0.5
    assert set(found[0]) == {"rule", "layer", "value", "limit", "location"}


def test_check_passes_clean_layouts_and_reports_unmapped_layers():
    assert B.check(die(), MAP, RULES | {"min_feature": {"top": 0.5, "frame": 1, "label": 1},
                                         "min_spacing": {"top": 0.5, "frame": 1, "label": 1}}) == []
    (v,) = B.check(Layout.of(device()), {"frame": (1, 0)}, {})
    assert v["rule"] == "layer_map" and v["layer"] == "top"
    with pytest.warns(UserWarning, match=r"\['min_density'\] are not checked"):
        B.check(Layout.of(device()), MAP, {"min_density": {"top": 0.2}})


# ---------------------------------------------------------------- diff and preview

def test_diff_and_preview(tmp_path):
    B.write_gds(die(), tmp_path / "a.gds", MAP, "D")
    B.write_gds(die(), tmp_path / "b.gds", MAP, "D", flatten=True)   # other bytes, same shapes
    same = B.diff(tmp_path / "a.gds", tmp_path / "b.gds", tmp_path / "same.png")
    assert set(same) == {"1/0", "10/0", "63/0"} and not any(same.values())

    changed = die()
    changed.cells["q1"].top.add(Rectangle(10, 10, (700, 500)))
    B.write_gds(changed, tmp_path / "c.gds", MAP, "D")
    delta = B.diff(tmp_path / "a.gds", tmp_path / "c.gds", tmp_path / "delta.png")
    assert delta["1/0"] == pytest.approx(100) and delta["10/0"] == 0
    assert (tmp_path / "delta.png").stat().st_size > 1000

    B.preview(die(), tmp_path / "die.png", labels={"q1": (500, 500), "tl": (1400, 700)})
    assert (tmp_path / "die.png").stat().st_size > 1000


# ---------------------------------------------------------------- build and the backend

def test_build_loads_files_and_names_the_builder(tmp_path):
    (tmp_path / "design.py").write_text(
        "from zeroheliumkit import Structure, Layer, Rectangle, Anchor\n"
        "def build(w=2):\n"
        "    s = Structure(); s.add(Layer('top', Rectangle(w, 1)))\n"
        "    s.anchors.add([Anchor((0, 0), 0, 'center')]); return s\n"
        "def broken(w=2):\n    raise ValueError('w too small')\n"
        "def wrong():\n    return 42\n")
    layout = B.build(f"{tmp_path}/design.py:build", {"w": 4})
    assert isinstance(layout, Layout) and B.anchors(layout) == {"center": (0.0, 0.0)}
    with pytest.raises(ValueError, match="w too small") as info:
        B.build(f"{tmp_path}/design.py:broken", {"w": 1})
    assert any("design.py:broken" in note for note in info.value.__notes__)
    with pytest.raises(TypeError, match="returned int"):
        B.build(f"{tmp_path}/design.py:wrong", {})


def test_backend_has_the_functions_and_does_not_import_simflow():
    assert set(B.__all__) == {"build", "write_gds", "cell_names", "preview", "anchors",
                              "footprint", "place", "compose", "check", "diff", "usable_area",
                              "versions"}
    assert all(callable(getattr(B, name)) for name in B.__all__)
    assert "simflow" not in sys.modules


# ---------------------------------------------------------------- cell-name policy (round 3, C4)

STRICT = {"charset": "A-Za-z0-9_?$", "max_len": 32}


def strict_die():
    f = frame(1000, 50)
    d = Layout.of(device())
    return B.compose(f, [B.place(d, "center", (300, 300), namespace="q1"),
                         B.place(d, "center", (600, 600), namespace="q2")], top_cell="T003_A")


def test_cell_names_predict_the_written_cells_in_order(tmp_path):
    names = B.cell_names(strict_die(), "T003_A")
    assert names == ["T003_A_frame", "T003_A_q1", "T003_A_q2", "T003_A"]
    B.write_gds(strict_die(), tmp_path / "d.gds", MAP, "T003_A", cell_names=STRICT)
    assert [c.name for c in gdstk.read_gds(str(tmp_path / "d.gds")).cells] == names
    assert B.cell_names(strict_die(), "T003_A", flatten=True) == ["T003_A"]
    assert B.cell_names(Layout.of(device()), "X") == ["X"]


def test_policy_lists_every_offending_name_before_writing(tmp_path):
    d = Layout.of(device())
    long_ns = "q" * 30                                   # T_ + 30 = 32: fits; T_ + 31 does not
    die = B.compose(frame(1000, 50), [
        B.place(d, "center", (300, 300), namespace="CQ-D007_q1"),        # hyphen
        B.place(d, "center", (500, 500), namespace=long_ns),             # 32 characters: fine
        B.place(d, "center", (700, 700), namespace=long_ns + "x")], top_cell="T")  # 33
    with pytest.raises(ValueError) as info:
        B.write_gds(die, tmp_path / "d.gds", MAP, "T", cell_names=STRICT)
    message = str(info.value)
    assert message.startswith("2 GDS cell name(s) break")
    assert "'T_CQ-D007_q1': characters '-' not in [A-Za-z0-9_?$]" in message
    assert f"'T_{long_ns}x': 33 characters, more than max_len 32" in message
    assert f"'T_{long_ns}':" not in message
    assert not (tmp_path / "d.gds").exists()
    # without a policy, as before
    B.write_gds(die, tmp_path / "d.gds", MAP, "T")


def test_policy_checks_the_top_cell_and_a_flat_file(tmp_path):
    with pytest.raises(ValueError, match=r"'T-1': characters '-'"):
        B.write_gds(strict_die(), tmp_path / "d.gds", MAP, "T-1", flatten=True, cell_names=STRICT)
    from zeroheliumkit import write_gds
    with pytest.raises(ValueError, match="more than max_len 3"):
        write_gds(device(), tmp_path / "s.gds", MAP, "long", cell_names={"max_len": 3})


@pytest.mark.parametrize("policy, message", [
    ({"charset": "A-Z", "maxlen": 3}, "unknown keys"),
    ({"max_len": 0}, "positive integer"),
    ({"charset": "z-a"}, "not a valid regex"),
    ({"charset": "A-Z][0-9"}, "inside of a regex character class"),
])
def test_malformed_policies_raise(tmp_path, policy, message):
    with pytest.raises(ValueError, match=message):
        B.write_gds(strict_die(), tmp_path / "d.gds", MAP, "T", cell_names=policy)
