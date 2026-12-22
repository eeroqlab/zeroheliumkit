"""Builders given by file path, and design_fingerprint (round 2, A3)."""

import shutil
import sys

import pytest
import yaml

from zeroheliumkit import sim
from zeroheliumkit.design.step import build_design, design_fingerprint, import_builder

BUILDER = '''
from zeroheliumkit import Structure, Layer, Anchor, Square
from helpers import SIZE

def build(scale=1.0):
    s = Structure()
    s.add(Layer("{layer}", Square(SIZE * scale)))
    s.anchors.add([Anchor((0, 0), 0, "center")])
    return s
'''


def make_design(folder, layer, size=10):
    folder.mkdir(parents=True)
    (folder / "design.py").write_text(BUILDER.format(layer=layer))
    (folder / "helpers.py").write_text(f"SIZE = {size}\n")
    return folder


def test_same_named_builder_files_do_not_mix_up(tmp_path):
    a = make_design(tmp_path / "CQ-D007", "top")
    b = make_design(tmp_path / "CQ-D009", "gnd", size=20)   # its own helpers.py, SIZE = 20
    before = set(sys.modules)

    first = import_builder(f"{a}/design.py:build")()
    second = import_builder(f"{b}/design.py:build")()
    assert first.layers == ["top"] and second.layers == ["gnd"]
    assert first.top.polygons.area == pytest.approx(100) and second.gnd.polygons.area == pytest.approx(400)
    assert "helpers" not in sys.modules and "helpers" not in before

    build_design({"builder": f"{a}/design.py:build"}, tmp_path / "out_a", preview=False)
    build_design({"builder": f"{b}/design.py:build"}, tmp_path / "out_b", preview=False)
    layers = [list(yaml.safe_load((tmp_path / o / "design.yaml").read_text())["layers"])
              for o in ("out_a", "out_b")]
    assert layers == [["top"], ["gnd"]]


def test_builder_file_is_reloaded_after_an_edit(tmp_path):
    a = make_design(tmp_path / "d", "top")
    assert import_builder(f"{a}/design.py:build")().layers == ["top"]
    (a / "design.py").write_text(BUILDER.format(layer="metal"))
    assert import_builder(f"{a}/design.py:build")().layers == ["metal"]


def test_builder_errors_name_the_builder(tmp_path):
    a = make_design(tmp_path / "d", "top")
    with pytest.raises(AttributeError, match=r"design.py:make'.*has no 'make'"):
        import_builder(f"{a}/design.py:make")
    with pytest.raises(FileNotFoundError, match="nothere.py"):
        import_builder(f"{a}/nothere.py:build")
    (a / "broken.py").write_text("raise RuntimeError('boom')\n")
    with pytest.raises(ImportError, match=r"broken.py:build'.*RuntimeError: boom"):
        import_builder(f"{a}/broken.py:build")
    with pytest.raises(ValueError, match="must look like"):
        import_builder("no_function_given")


def test_fingerprint_follows_the_design_folder(tmp_path):
    a = make_design(tmp_path / "proj" / "d", "top")
    cfg = {"builder": f"{a}/design.py:build", "params": {"scale": 2}}
    fp = design_fingerprint(cfg)
    assert len(fp) == 64 and fp == design_fingerprint(cfg)
    assert design_fingerprint(cfg | {"params": {"scale": 3}}) == fp  # params: the tool's own hash

    (a / "notes.txt").write_text("not code")              # not a Python file: no change
    (tmp_path / "proj" / "other.py").write_text("x = 1")  # outside the design folder: no change
    assert design_fingerprint(cfg) == fp

    (a / "design.py").write_text((a / "design.py").read_text() + "\n# edited\n")
    fp2 = design_fingerprint(cfg)
    assert fp2 != fp
    (a / "helpers.py").write_text("SIZE = 11\n")         # a helper next to the builder counts
    fp3 = design_fingerprint(cfg)
    assert fp3 != fp2

    (a / "params.yaml").write_text("a: 1")
    with_file = cfg | {"fingerprint_files": ["params.yaml"]}
    fp4 = design_fingerprint(with_file)
    assert fp4 != fp3
    (a / "params.yaml").write_text("a: 2")
    assert design_fingerprint(with_file) != fp4
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        design_fingerprint(cfg | {"fingerprint_files": ["missing.yaml"]})

    # the same design folder somewhere else: the same fingerprint
    shutil.copytree(tmp_path / "proj", tmp_path / "moved")
    assert design_fingerprint({"builder": f"{tmp_path}/moved/d/design.py:build"}) == fp3


def test_fingerprint_imports_nothing(tmp_path, monkeypatch):
    a = make_design(tmp_path / "d", "top")
    (a / "design.py").write_text("raise RuntimeError('imported')\n")
    before = set(sys.modules)
    design_fingerprint({"builder": f"{a}/design.py:build"})
    assert set(sys.modules) == before

    pkg = tmp_path / "lib" / "fpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "devices.py").write_text("raise RuntimeError('imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    fp = design_fingerprint({"builder": "fpkg.devices:make"})
    assert "fpkg.devices" not in sys.modules
    (pkg / "devices.py").write_text("raise RuntimeError('imported again')\n")
    assert design_fingerprint({"builder": "fpkg.devices:make"}) != fp


def test_pickle_fingerprint_and_the_record(tmp_path):
    a = make_design(tmp_path / "d", "top")
    cfg = {"builder": f"{a}/design.py:build", "fingerprint_files": ["helpers.py"]}
    sim.design(cfg, {}, tmp_path / "out")
    record = yaml.safe_load((tmp_path / "out" / "design.yaml").read_text())["source"]
    assert record["fingerprint"] == sim.design_fingerprint(cfg) == design_fingerprint(cfg)
    assert set(record["fingerprint_files"]) == {"design.py", "helpers.py"}

    pkl = {"pickle": str(tmp_path / "out" / "design.pickle")}
    fp = design_fingerprint(pkl)
    shutil.copyfile(tmp_path / "out" / "design.pickle", tmp_path / "copy.pickle")
    with open(tmp_path / "out" / "design.pickle", "ab") as f:
        f.write(b"\0")
    assert design_fingerprint(pkl) != fp


def test_modules_of_the_same_name_loaded_before_are_put_back(tmp_path, monkeypatch):
    import types
    theirs = types.ModuleType("helpers")
    theirs.SIZE = 999
    monkeypatch.setitem(sys.modules, "helpers", theirs)
    a = make_design(tmp_path / "d", "top")
    assert import_builder(f"{a}/design.py:build")().top.polygons.area == pytest.approx(100)
    assert sys.modules["helpers"] is theirs
