"""
provenance.py

Versions of ZeroHeliumKit and the external tools it runs, for recording next to results.
Needs only the core install: a tool that is not installed is reported as None.
"""

import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

TOOLS = ("gmsh", "freefem", "palace")


def tool_versions(*tools: str, freefem_path: str | Path = None,
                  palace_path: str | Path = None) -> dict:
    """
    Versions of Python, ZeroHeliumKit and the external tools.

    Args:
        *tools (str): Tools to include, from ``"gmsh"``, ``"freefem"`` and ``"palace"``. Defaults
            to all.
        freefem_path (str | Path, optional): FreeFem++ executable or the folder containing it, as
            given to FreeFEM.run. Defaults to the auto-detected installation.
        palace_path (str | Path, optional): The ``palace`` script or its folder. Defaults to the
            auto-detected installation.

    Returns:
        dict: e.g. ``{"python": "3.12.4", "zeroheliumkit": "0.6.2", "zeroheliumkit_git":
        "1e72f5b...-dirty", "gmsh": "5.0.0-git-29726e723", "freefem": "FreeFem++ v4.15 (...)",
        "palace": "v0.14.0"}``.
        ``zeroheliumkit_git`` is the commit of an editable install (``-dirty`` with uncommitted
        changes), else None. A tool that is not installed is None.
    """
    unknown = set(tools) - set(TOOLS)
    if unknown:
        raise ValueError(f"unknown tools {sorted(unknown)}; choose from {TOOLS}")
    tools = tools or TOOLS

    versions = {
        "python": platform.python_version(),
        "zeroheliumkit": _zhk_version(),
        "zeroheliumkit_git": _zhk_git_commit(),
    }
    if "gmsh" in tools:
        versions["gmsh"] = _gmsh_version()
    if "freefem" in tools:
        versions["freefem"] = _freefem_version(freefem_path)
    if "palace" in tools:
        versions["palace"] = _palace_version(palace_path)
    return versions


def _zhk_version() -> str | None:
    try:
        return version("zeroheliumkit")
    except PackageNotFoundError:
        return None


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _zhk_git_commit() -> str | None:
    """The commit of an editable install, i.e. when the package is the repo's src/zeroheliumkit."""
    package = Path(__file__).resolve().parent
    top = _git(["rev-parse", "--show-toplevel"], package)
    if top is None or Path(top).resolve() / "src" / "zeroheliumkit" != package:
        return None  # installed copy, possibly inside some other repository
    commit = _git(["rev-parse", "HEAD"], package)
    if commit and _git(["status", "--porcelain", "--untracked-files=no"], package):
        commit += "-dirty"
    return commit


def _gmsh_version() -> str | None:
    try:
        import gmsh
    except ImportError:
        return None
    if gmsh.isInitialized():
        return gmsh.option.getString("General.Version")  # includes the git commit of the build
    return gmsh.__version__


def _freefem_executable(freefem_path: str | Path = None) -> Path | None:
    exe_name = "FreeFem++.exe" if sys.platform.startswith("win") else "FreeFem++"
    if freefem_path is None:
        try:
            from .freefem.runner import detect_freefem
            freefem_path = detect_freefem()
        except ImportError:  # freefem extra not installed
            freefem_path = shutil.which(exe_name)
        if freefem_path is None:
            return None
    path = Path(freefem_path)
    exe = path / exe_name if path.is_dir() else path
    return exe if exe.exists() else None


def _freefem_version(freefem_path: str | Path = None) -> str | None:
    """
    FreeFem++ has no version option; its first output line is a banner with the version
    (``-- FreeFem++ v4.15 (<build date> - git <commit>)``). It is run once on a file that does not
    exist, in a temporary folder, so nothing is written anywhere else.
    """
    exe = _freefem_executable(freefem_path)
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([str(exe), "-ns", "-nw", "no_such_file.edp"], cwd=tmp,
                                  capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
    for line in (proc.stdout + proc.stderr).splitlines():
        if "FreeFem++ v" in line:
            return line.strip().removeprefix("--").strip()
    return None


def _palace_version(palace_path: str | Path = None) -> str | None:
    """Asks the Palace program (``palace-<arch>.bin``, next to the ``palace`` script) directly."""
    try:
        from .palace.runner import palace_binary
        binary = palace_binary(palace_path)
    except (ImportError, FileNotFoundError):
        return None
    if binary is None:
        return None
    try:
        proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (proc.stdout + proc.stderr).splitlines():
        if "version" in line.lower():
            return line.split(":", 1)[-1].strip()
    return None
