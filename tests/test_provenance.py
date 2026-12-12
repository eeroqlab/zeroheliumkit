import subprocess
from pathlib import Path

import pytest

import zeroheliumkit
from zeroheliumkit import tool_versions


def test_versions_of_python_and_zeroheliumkit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    v = tool_versions("gmsh")
    assert set(v) == {"python", "zeroheliumkit", "zeroheliumkit_git", "gmsh"}
    assert v["zeroheliumkit"] == zeroheliumkit.__version__
    assert list(tmp_path.iterdir()) == []


def test_git_commit_of_editable_install():
    package = Path(zeroheliumkit.__file__).resolve().parent
    if package.parent.name != "src" or not (package.parent.parent / ".git").exists():
        pytest.skip("not an editable install from the repository")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package, capture_output=True,
                          text=True).stdout.strip()
    assert tool_versions("gmsh")["zeroheliumkit_git"].removesuffix("-dirty") == head


def test_unknown_tool_raises():
    with pytest.raises(ValueError, match="palace"):
        tool_versions("comsol")


def test_missing_palace_is_none(tmp_path):
    assert tool_versions("palace", palace_path=tmp_path)["palace"] is None


def test_missing_freefem_is_none(tmp_path):
    assert tool_versions("freefem", freefem_path=tmp_path)["freefem"] is None


@pytest.mark.freefem
def test_freefem_version(freefem_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert tool_versions("freefem", freefem_path=freefem_path)["freefem"].startswith("FreeFem++ v")
    assert list(tmp_path.iterdir()) == []  # runs in a temporary folder
