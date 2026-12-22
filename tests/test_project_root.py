"""Paths relative to a project root (round 3, C2) and the fingerprint following imports (C3)."""

import shutil
import sys

import pytest
import yaml

from zeroheliumkit.design.builders import fingerprint_entries
from zeroheliumkit.design.step import build_design, design_fingerprint
from zeroheliumkit.sim import layout_backend as B

DESIGN = '''
from zeroheliumkit import Structure, Layer, Anchor, Rectangle
from components import resonators
from helpers import WIDTH


def build(length=100.0):
    from components.late import FACTOR          # an import inside the function
    s = Structure()
    s.add(Layer("top", Rectangle(length * FACTOR, WIDTH * resonators.SCALE)))
    s.anchors.add([Anchor((0, 0), 0, "center")])
    return s
'''
FILES = {
    "designs/CQ-D007/design.py": DESIGN,
    "designs/CQ-D007/helpers.py": "WIDTH = 10.0\n",
    "components/__init__.py": "",
    "components/resonators.py": "import json\nimport numpy\nfrom .b import B_VALUE\nSCALE = 1.0\n",
    "components/b.py": "from components import resonators  # a cycle back\nB_VALUE = 2\n",
    "components/late.py": "FACTOR = 1.0\n",
    "components/unused.py": "UNUSED = 1\n",
}
BUILDER = "designs/CQ-D007/design.py:build"
PROJECT_MODULES = ("components", "helpers")


@pytest.fixture(autouse=True)
def forget_project_modules():
    """Each test's project has its own 'components': drop the previous test's from sys.modules."""
    def purge():
        for name in [m for m in sys.modules if m.partition(".")[0] in PROJECT_MODULES]:
            del sys.modules[name]
    purge()
    yield
    purge()


def make_project(root, files=FILES):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def fingerprint(root, **extra):
    return design_fingerprint({"builder": BUILDER, "_root": str(root)} | extra)


# ---------------------------------------------------------------------- C2: the root

def test_moved_project_gives_the_same_fingerprint_gds_and_record(tmp_path, monkeypatch):
    a = make_project(tmp_path / "a" / "project")
    b = tmp_path / "elsewhere" / "copy"
    shutil.copytree(a, b)
    monkeypatch.chdir(tmp_path)                          # neither root
    assert fingerprint(a) == fingerprint(b)

    for root, out in ((a, "out_a"), (b, "out_b")):
        build_design({"builder": BUILDER, "params": {"length": 50}, "_root": str(root)},
                     tmp_path / out, preview=False)
        for name in PROJECT_MODULES:                     # the next build gets its own project
            sys.modules.pop(name, None)
        for name in [m for m in sys.modules if m.startswith("components.")]:
            del sys.modules[name]
    assert (tmp_path / "out_a/design.gds").read_bytes() == (tmp_path / "out_b/design.gds").read_bytes()

    rec_a, rec_b = (yaml.safe_load((tmp_path / o / "design.yaml").read_text())
                    for o in ("out_a", "out_b"))
    exec_a, exec_b = rec_a.pop("_execution"), rec_b.pop("_execution")
    assert rec_a == rec_b                                # only _execution differs
    assert rec_a["source"]["builder_file"] == "designs/CQ-D007/design.py"
    assert exec_a == {"root": str(a), "builder_file": str(a / "designs/CQ-D007/design.py")}
    assert exec_b["root"] == str(b)


def test_relative_builder_resolves_against_root_not_cwd(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    monkeypatch.chdir(tmp_path)                          # designs/ is not here
    layout = B.build(BUILDER, {"length": 40}, root=root)
    assert B.anchors(layout) == {"center": (0.0, 0.0)}
    with pytest.raises(FileNotFoundError, match="builder file not found"):
        B.build(BUILDER, {})                             # without root: the cwd, as before


def test_without_root_paths_are_relative_to_cwd_as_before(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root))               # as a script run from the root has it
    assert fingerprint(root) == design_fingerprint({"builder": BUILDER})
    build_design({"builder": BUILDER}, tmp_path / "out", preview=False)
    record = yaml.safe_load((tmp_path / "out/design.yaml").read_text())
    assert "_execution" not in record
    assert record["source"]["builder_file"] == str((root / "designs/CQ-D007/design.py").resolve())


def test_root_already_on_sys_path_stays_there(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(root))               # simflow keeps the root first
    before = list(sys.path)
    B.build(BUILDER, {}, root=root)
    assert sys.path == before and sys.path[0] == str(root)


def test_root_is_on_sys_path_only_while_the_builder_loads(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    monkeypatch.chdir(tmp_path)
    before = list(sys.path)
    B.build(BUILDER, {}, root=root)                      # imports components from the root
    assert sys.path == before
    assert str(root) not in sys.path and str(root / "designs/CQ-D007") not in sys.path


def test_pickle_and_fingerprint_files_paths(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    (root / "designs/CQ-D007/params.yaml").write_text("a: 1\n")
    monkeypatch.chdir(tmp_path)
    layout = B.build(BUILDER, {}, root=root)
    layout.cells[""].export_pickle(str(root / "designs/CQ-D007/frozen"))

    config = {"pickle": "designs/CQ-D007/frozen.pickle", "_root": str(root),
              "fingerprint_files": ["params.yaml"]}   # relative to the pickle's folder
    assert set(fingerprint_entries(config)) == {"frozen.pickle", "params.yaml"}
    build_design(config, tmp_path / "out", preview=False)
    record = yaml.safe_load((tmp_path / "out/design.yaml").read_text())
    assert record["source"]["pickle"] == "designs/CQ-D007/frozen.pickle"
    assert record["_execution"]["pickle"] == str(root / "designs/CQ-D007/frozen.pickle")


# ---------------------------------------------------------------------- C3: imports

def test_fingerprint_lists_the_imported_project_files(tmp_path):
    root = make_project(tmp_path / "project")
    assert list(fingerprint_entries({"builder": BUILDER, "_root": str(root)})) == [
        "design.py", "helpers.py",
        "root:components/__init__.py", "root:components/b.py", "root:components/late.py",
        "root:components/resonators.py"]               # not unused.py, json or numpy


@pytest.mark.parametrize("edited, changes", [
    ("components/resonators.py", True),       # imported by design.py
    ("components/b.py", True),                # design.py -> resonators.py -> b.py (relative)
    ("components/late.py", True),             # imported inside build()
    ("components/__init__.py", True),         # the package's own __init__
    ("designs/CQ-D007/helpers.py", True),     # the design's folder
    ("components/unused.py", False),          # not imported
])
def test_editing_a_file_changes_the_fingerprint_only_if_it_is_imported(tmp_path, edited, changes):
    root = make_project(tmp_path / "project")
    before = fingerprint(root)
    (root / edited).write_text((root / edited).read_text() + "\n# edited\n")
    assert (fingerprint(root) != before) is changes


def test_transitive_chain_through_absolute_imports(tmp_path):
    root = make_project(tmp_path / "project", FILES | {
        "components/resonators.py": "from components.a import X\nSCALE = 1.0\n",
        "components/a.py": "import components.b2\nX = 1\n",
        "components/b2.py": "Y = 2\n"})
    before = fingerprint(root)
    (root / "components/b2.py").write_text("Y = 3\n")
    assert fingerprint(root) != before


def test_import_cycle_ends(tmp_path):
    root = make_project(tmp_path / "project", FILES | {
        "components/resonators.py": "from . import b\nSCALE = 1.0\n",
        "components/b.py": "from . import resonators\nfrom .b import B_VALUE\nB_VALUE = 1\n"})
    entries = fingerprint_entries({"builder": BUILDER, "_root": str(root)})
    assert "root:components/b.py" in entries and "root:components/resonators.py" in entries


def test_stdlib_and_installed_packages_add_nothing(tmp_path):
    plain = FILES | {"designs/CQ-D007/design.py": DESIGN.replace(
        "from components import resonators\n", "")}
    with_libs = FILES | {"designs/CQ-D007/design.py": "import os, json, numpy, shapely\n"
                         "from zeroheliumkit.design import frames\n" + plain["designs/CQ-D007/design.py"]}
    a = make_project(tmp_path / "a", plain)
    b = make_project(tmp_path / "b", with_libs)
    keys = lambda root: [k for k in fingerprint_entries({"builder": BUILDER, "_root": str(root)})
                         if k.startswith("root:")]
    assert keys(a) == keys(b) == ["root:components/__init__.py", "root:components/late.py"]


def test_zhk_under_the_root_is_left_out(tmp_path):
    import zeroheliumkit
    from pathlib import Path
    root = make_project(tmp_path / "project", FILES | {
        "designs/CQ-D007/design.py": "from zeroheliumkit.design import frames\n" + DESIGN})
    (root / "zeroheliumkit").symlink_to(Path(zeroheliumkit.__file__).parent)  # a ZHK checkout
    entries = fingerprint_entries({"builder": BUILDER, "_root": str(root)})
    assert not any("zeroheliumkit" in k for k in entries)


def test_project_inside_site_packages_is_still_hashed(tmp_path):
    root = make_project(tmp_path / "lib/python3.13/site-packages/project")
    entries = fingerprint_entries({"builder": BUILDER, "_root": str(root)})
    assert "root:components/resonators.py" in entries


def test_keys_of_same_named_files_do_not_collide(tmp_path):
    root = make_project(tmp_path / "project", FILES | {
        "helpers.py": "WIDTH = 99\n",                       # a root-level helpers.py too
        "components/resonators.py": "import helpers\nSCALE = 1.0\n"})
    entries = fingerprint_entries({"builder": BUILDER, "_root": str(root)})
    assert "helpers.py" in entries                  # the design's own (found first from its folder)
    assert entries["helpers.py"] != "" and "root:helpers.py" not in entries
    (root / "designs/CQ-D007/helpers.py").unlink()   # now the root's is the one imported
    entries = fingerprint_entries({"builder": BUILDER, "_root": str(root)})
    assert "root:helpers.py" in entries and "helpers.py" not in entries


def test_module_builder_follows_imports_too(tmp_path):
    root = make_project(tmp_path / "project", FILES | {
        "designs/__init__.py": "", "designs/CQ-D007/__init__.py": ""})   # a package
    config = {"builder": "designs.cqd.design:build", "_root": str(root)}
    shutil.move(root / "designs/CQ-D007", root / "designs/cqd")
    entries = fingerprint_entries(config)
    assert "design.py" in entries and "root:components/resonators.py" in entries


def test_nothing_is_imported_while_fingerprinting(tmp_path, monkeypatch):
    root = make_project(tmp_path / "project")
    monkeypatch.chdir(tmp_path)
    before, path_before = set(sys.modules), list(sys.path)
    fingerprint(root)
    new = set(sys.modules) - before
    assert not [m for m in new if m.partition(".")[0] in PROJECT_MODULES or "zhk_builder" in m]
    assert sys.path == path_before


# ---------------------------------------------------------------------- round 4, E4: root: and globs

def data_project(root):
    make_project(root)
    for rel in ("components/data/a.csv", "components/data/b.csv", "components/data/deep/c.csv",
                "designs/CQ-D007/table.csv"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(rel + "\n")
    (root / "components/data/folder.csv").mkdir()  # a folder matching the glob is left out
    return root


def test_root_and_glob_fingerprint_files(tmp_path):
    root = data_project(tmp_path / "project")
    globbed = {"fingerprint_files": ["root:components/data/*.csv", "*.csv"]}
    keys = set(fingerprint_entries({"builder": BUILDER, "_root": str(root)} | globbed))
    assert {"root:components/data/a.csv", "root:components/data/b.csv", "table.csv"} <= keys
    assert not any("deep" in k or "folder" in k for k in keys)

    deep = {"fingerprint_files": ["root:components/data/**/*.csv"]}
    keys = set(fingerprint_entries({"builder": BUILDER, "_root": str(root)} | deep))
    assert {"root:components/data/a.csv", "root:components/data/deep/c.csv"} <= keys

    # a root: entry inside the builder's folder is keyed by the root, as written
    keys = set(fingerprint_entries({"builder": BUILDER, "_root": str(root),
                                    "fingerprint_files": ["root:designs/CQ-D007/table.csv"]}))
    assert "root:designs/CQ-D007/table.csv" in keys and "table.csv" not in keys


def test_glob_fingerprint_follows_edits_new_files_and_not_moves(tmp_path):
    root = data_project(tmp_path / "project")
    extra = {"fingerprint_files": ["root:components/data/**/*.csv"]}
    first = fingerprint(root, **extra)

    (root / "components/data/deep/c.csv").write_text("edited\n")
    edited = fingerprint(root, **extra)
    assert edited != first

    (root / "components/data/new.csv").write_text("new\n")
    added = fingerprint(root, **extra)
    assert added != edited

    moved = tmp_path / "elsewhere" / "project"
    shutil.move(root, moved)
    assert fingerprint(moved, **extra) == added


def test_root_entry_without_root_is_relative_to_cwd(tmp_path, monkeypatch):
    root = data_project(tmp_path / "project")
    monkeypatch.chdir(root)
    keys = fingerprint_entries({"builder": BUILDER,
                                "fingerprint_files": ["root:components/data/*.csv"]})
    assert "root:components/data/a.csv" in keys


@pytest.mark.parametrize("entry", ["root:components/data/*.txt", "root:nowhere/**/*.csv",
                                   "missing.csv", "root:components/data/missing.csv"])
def test_fingerprint_entry_matching_nothing_raises(tmp_path, entry):
    root = data_project(tmp_path / "project")
    with pytest.raises(FileNotFoundError, match="fingerprint_files"):
        fingerprint(root, fingerprint_files=[entry])
