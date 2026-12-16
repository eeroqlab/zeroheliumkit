import subprocess
from pathlib import Path

import pytest

import zeroheliumkit
from zeroheliumkit import tool_versions


def test_versions_of_python_and_zeroheliumkit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    v = tool_versions("gmsh")
    assert set(v) == {"python", "zeroheliumkit", "zeroheliumkit_git", "gdstk", "shapely", "geos",
                      "numpy", "gmsh"}
    assert all(isinstance(v[k], str) for k in set(v) - {"gmsh", "zeroheliumkit_git"})
    assert v["zeroheliumkit"] == zeroheliumkit.__version__
    assert list(tmp_path.iterdir()) == []


def test_git_commit_of_editable_install():
    package = Path(zeroheliumkit.__file__).resolve().parent
    if package.parent.name != "src" or not (package.parent.parent / ".git").exists():
        pytest.skip("not an editable install from the repository")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package, capture_output=True,
                          text=True).stdout.strip()
    assert tool_versions("gmsh")["zeroheliumkit_git"] == head           # read from .git, no -dirty
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=package, capture_output=True, text=True).stdout.strip())
    assert tool_versions("gmsh", git_status=True)["zeroheliumkit_git"] == head + "-dirty" * dirty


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


def test_layout_backend_versions_run_no_program():
    """A fresh process: versions() must not call subprocess, nor import gmsh."""
    import sys
    script = (
        "import subprocess, sys\n"
        "def refuse(*a, **k):\n"
        "    raise AssertionError('subprocess called')\n"
        "subprocess.run = subprocess.Popen = subprocess.check_output = refuse\n"
        "from zeroheliumkit.sim import layout_backend as B\n"
        "v = B.versions()\n"
        "keys = {'python', 'zeroheliumkit', 'zeroheliumkit_git', 'gdstk', 'shapely', 'geos', 'numpy'}\n"
        "assert set(v) == keys, v\n"
        "assert all(isinstance(v[k], str) for k in keys - {'zeroheliumkit_git'}), v\n"
        "assert 'gmsh' not in sys.modules\n"
        "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr


def test_commit_from_a_worktree_and_packed_refs(tmp_path, monkeypatch):
    from zeroheliumkit import provenance
    git = tmp_path / "repo.git"
    (git / "worktrees/wt").mkdir(parents=True)
    (git / "packed-refs").write_text("# pack-refs with: peeled\n" + "a" * 40 + " refs/heads/main\n")
    (git / "worktrees/wt/HEAD").write_text("ref: refs/heads/main\n")
    (git / "worktrees/wt/commondir").write_text("../..\n")
    checkout = tmp_path / "wt"
    checkout.mkdir()
    (checkout / ".git").write_text(f"gitdir: {git / 'worktrees/wt'}\n")
    monkeypatch.setattr(provenance, "_zhk_repository", lambda: (checkout, git / "worktrees/wt"))
    assert provenance._zhk_git_commit() == "a" * 40
    (git / "worktrees/wt/HEAD").write_text("b" * 40 + "\n")               # detached
    assert provenance._zhk_git_commit() == "b" * 40
