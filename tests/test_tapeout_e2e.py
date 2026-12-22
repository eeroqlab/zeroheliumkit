"""End to end (round 2, Part B): two designs, one placed twice, on one framed die."""

import json
import subprocess
import sys
import textwrap

import pytest
from shapely.geometry import Polygon

QUBIT = textwrap.dedent('''
    from zeroheliumkit import Structure, Layer, Anchor, Rectangle, Circle
    from zeroheliumkit.design.frames import text_label
    from helpers import GAP

    def build(gap=GAP, pad=200.0):
        s = Structure()
        s.add(Layer("top", Rectangle(pad, pad, (-(pad + gap) / 2, 0))))
        s.top.add(Rectangle(pad, pad, ((pad + gap) / 2, 0)))
        s.top.add(Circle(20, (0, pad)))
        s.append(text_label("CQ-D007", "top", 20, (0, -pad), "top"))
        s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((pad + gap / 2, 0), 0, "port1")])
        return s
    ''')
LINE = textwrap.dedent('''
    from zeroheliumkit import Structure, Layer, Anchor, Rectangle
    from helpers import WIDTH

    def build(length=800.0, width=WIDTH):
        s = Structure()
        s.add(Layer("top", Rectangle(length, width, (0, 0))))
        s.anchors.add([Anchor((0, 0), 0, "center"), Anchor((-length / 2, 0), 180, "port1")])
        return s
    ''')
FRAMES = textwrap.dedent('''
    from zeroheliumkit.design.frames import frame

    def frame_std(size=(5000, 5000), lane=100, label="DIE"):
        return frame(size, lane, label=label, layers={"label": "top"})
    ''')

# a tapeout as simflow would describe it (dies -> frame + placements)
TAPEOUT = {
    "frame": {"builder": "dies.py:frame_std", "params": {"size": [5000, 5000], "lane": 100,
                                                         "label": "CQ-T003-A"}},
    "place": {
        "CQ-D007_wide_gap_q1": {"design": "CQ-D007", "params": {"gap": 30}, "anchor": "center",
                                "at": [1200, 800], "rot": 0},
        "CQ-D007_wide_gap_q2": {"design": "CQ-D007", "params": {"gap": 30}, "anchor": "center",
                                "at": [1200, 2400], "rot": 90, "mirror": True},
        "CQ-D009_default_tl": {"design": "CQ-D009", "params": {}, "anchor": "port1",
                               "at": [2500, 3500], "rot": 90},
    },
}
LAYER_MAP = {"top": [1, 0], "frame": [10, 0]}
RULES = {"min_feature": {"top": 0.5}, "min_spacing": {"top": 0.5}}

SCRIPT = textwrap.dedent('''
    import json, sys
    from zeroheliumkit.sim import layout_backend as B
    project, tapeout, out = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
    designs = {"CQ-D007": f"{project}/designs/CQ-D007/design.py:build",
               "CQ-D009": f"{project}/designs/CQ-D009/design.py:build"}
    frame = B.build(f"{project}/" + tapeout["frame"]["builder"], tapeout["frame"]["params"])
    placed = [B.place(B.build(designs[p["design"]], p["params"]), p["anchor"], p["at"],
                      p.get("rot", 0), p.get("mirror", False), namespace=name)
              for name, p in tapeout["place"].items()]
    die = B.compose(frame, placed, "CQ-T003_A")
    B.write_gds(die, out, {"top": (1, 0), "frame": (10, 0)}, "CQ-T003_A")
    ''')


@pytest.fixture
def project(tmp_path):
    for name, code, helpers in (("CQ-D007", QUBIT, "GAP = 20.0\n"), ("CQ-D009", LINE, "WIDTH = 10.0\n")):
        folder = tmp_path / "designs" / name
        folder.mkdir(parents=True)
        (folder / "design.py").write_text(code)
        (folder / "helpers.py").write_text(helpers)   # same module name in both designs
    (tmp_path / "dies.py").write_text(FRAMES)
    return tmp_path


def test_tapeout_die_end_to_end(project, tmp_path):
    from zeroheliumkit.sim import layout_backend as B

    designs = {"CQ-D007": f"{project}/designs/CQ-D007/design.py:build",
               "CQ-D009": f"{project}/designs/CQ-D009/design.py:build"}
    frame = B.build(f"{project}/" + TAPEOUT["frame"]["builder"], TAPEOUT["frame"]["params"])
    placed = [B.place(B.build(designs[p["design"]], p["params"]), p["anchor"], p["at"],
                      p.get("rot", 0), p.get("mirror", False), namespace=name)
              for name, p in TAPEOUT["place"].items()]
    die = B.compose(frame, placed, "CQ-T003_A")

    # anchors: frame's own, placements' prefixed and where they were put
    points = B.anchors(die)
    assert points["center"] == (2500.0, 2500.0)
    assert points["CQ-D007_wide_gap_q1/port1"] == pytest.approx((1200 + 215, 800))
    assert points["CQ-D007_wide_gap_q2/port1"] == pytest.approx((1200, 2400 + 215))
    assert points["CQ-D009_default_tl/port1"] == pytest.approx((2500, 3500))
    assert points["CQ-D009_default_tl/center"] == pytest.approx((2500, 3900))

    # what simflow checks itself: every placement inside the usable area, no overlaps
    rings = B.usable_area(frame)
    usable = Polygon(rings[0], rings[1:])
    shapes = {name: Polygon(B.footprint(p, margin=20)[0]) for name, p in
              zip(TAPEOUT["place"], placed)}
    assert all(shape.within(usable) for shape in shapes.values())
    names = list(shapes)
    assert not any(shapes[a].intersects(shapes[b]) for i, a in enumerate(names) for b in names[i + 1:])

    # light checks pass
    assert B.check(die, LAYER_MAP, RULES) == []

    # written twice, in two processes: the same bytes; and the same geometry as in-process
    files = []
    for name in ("run1.gds", "run2.gds"):
        subprocess.run([sys.executable, "-c", SCRIPT, str(project), json.dumps(TAPEOUT),
                        str(tmp_path / name)], check=True)
        files.append((tmp_path / name).read_bytes())
    assert files[0] == files[1]
    B.write_gds(die, tmp_path / "here.gds", LAYER_MAP, "CQ-T003_A")
    assert (tmp_path / "here.gds").read_bytes() == files[0]
    assert not any(B.diff(tmp_path / "run1.gds", tmp_path / "here.gds").values())

    # a preview with the placement names
    labels = {name.split("_")[-1]: points[f"{name}/center"] for name in TAPEOUT["place"]}
    B.preview(die, tmp_path / "die.png", labels=labels)
    assert (tmp_path / "die.png").stat().st_size > 1000

    # one subcell per placement, the frame included
    import gdstk
    (top,) = gdstk.read_gds(str(tmp_path / "here.gds")).top_level()
    assert sorted(r.cell.name for r in top.references) == [
        "CQ-T003_A_CQ-D007_wide_gap_q1", "CQ-T003_A_CQ-D007_wide_gap_q2",
        "CQ-T003_A_CQ-D009_default_tl", "CQ-T003_A_frame"]


def test_two_designs_helpers_stay_apart(project):
    from zeroheliumkit.sim import layout_backend as B
    q = B.build(f"{project}/designs/CQ-D007/design.py:build", {})
    t = B.build(f"{project}/designs/CQ-D009/design.py:build", {})
    assert B.anchors(q)["port1"] == pytest.approx((210, 0))      # GAP = 20 from its helpers
    (line,) = B.footprint(t)
    assert Polygon(line).bounds == pytest.approx((-400, -5, 400, 5))   # WIDTH = 10 from its own
