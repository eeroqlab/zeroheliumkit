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


def library_versions(*, git_status: bool = False) -> dict:
    """
    Versions of Python, ZeroHeliumKit and the libraries that decide a GDS file's bytes, without
    running any program: ``python``, ``zeroheliumkit``, ``zeroheliumkit_git``, ``gdstk``,
    ``shapely``, ``geos``, ``numpy``.

    ``zeroheliumkit_git`` is the commit of an editable install, read from the repository's
    ``.git`` files (no ``git`` call), else None. It cannot tell whether the checkout has
    uncommitted edits; ``git_status=True`` runs ``git status`` once and adds ``-dirty`` if it has.
    """
    import gdstk
    import numpy
    import shapely
    commit = _zhk_git_commit()
    if commit and git_status and _zhk_dirty():
        commit += "-dirty"
    return {
        "python": platform.python_version(),
        "zeroheliumkit": _zhk_version(),
        "zeroheliumkit_git": commit,
        "gdstk": gdstk.__version__,
        "shapely": shapely.__version__,
        "geos": ".".join(map(str, shapely.geos_version)),
        "numpy": numpy.__version__,
    }


def tool_versions(*tools: str, freefem_path: str | Path = None,
                  palace_path: str | Path = None, git_status: bool = False) -> dict:
    """
    Versions of Python, ZeroHeliumKit, the GDS libraries (see library_versions) and the external
    tools.

    Args:
        *tools (str): Tools to include, from ``"gmsh"``, ``"freefem"`` and ``"palace"``. Defaults
            to all.
        freefem_path (str | Path, optional): FreeFem++ executable or the folder containing it, as
            given to FreeFEM.run. Defaults to the auto-detected installation.
        palace_path (str | Path, optional): The ``palace`` script or its folder. Defaults to the
            auto-detected installation.
        git_status (bool): Run ``git status`` on an editable install and add ``-dirty`` to
            ``zeroheliumkit_git`` if it has uncommitted changes. Defaults to False (no ``git``
            call).

    Returns:
        dict: e.g. ``{"python": "3.12.4", "zeroheliumkit": "0.7.0", "zeroheliumkit_git":
        "1e72f5b...", "gdstk": "0.9.61", "shapely": "2.0.7", "geos": "3.11.4", "numpy": "2.2.4",
        "gmsh": "5.0.0-git-29726e723", "freefem": "FreeFem++ v4.15 (...)", "palace": "v0.14.0"}``.
        ``zeroheliumkit_git`` is None for an installed (not editable) copy. A tool that is not
        installed is None.
    """
    unknown = set(tools) - set(TOOLS)
    if unknown:
        raise ValueError(f"unknown tools {sorted(unknown)}; choose from {TOOLS}")
    tools = tools or TOOLS

    versions = library_versions(git_status=git_status)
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


def _zhk_repository() -> tuple[Path, Path] | None:
    """``(checkout, git folder)`` of an editable install (the package is the repo's
    src/zeroheliumkit), else None. A worktree's ``.git`` is a file naming its git folder."""
    package = Path(__file__).resolve().parent
    if package.parent.name != "src":
        return None
    checkout = package.parent.parent
    dot_git = checkout / ".git"
    if dot_git.is_dir():
        return checkout, dot_git
    if dot_git.is_file():
        text = dot_git.read_text().strip()
        if text.startswith("gitdir:"):
            git_dir = Path(text.removeprefix("gitdir:").strip())
            git_dir = git_dir if git_dir.is_absolute() else checkout / git_dir
            if git_dir.is_dir():
                return checkout, git_dir
    return None


def _zhk_git_commit() -> str | None:
    """The commit of an editable install, read from the git files: HEAD, then the branch's ref
    file or ``packed-refs`` (in the common git folder for a worktree)."""
    found = _zhk_repository()
    if found is None:
        return None
    _, git_dir = found
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head or None  # a detached HEAD holds the commit itself
        ref = head.removeprefix("ref:").strip()
        common = git_dir
        if (git_dir / "commondir").is_file():
            common_text = (git_dir / "commondir").read_text().strip()
            common = Path(common_text) if Path(common_text).is_absolute() else git_dir / common_text
        for folder in dict.fromkeys([git_dir, common]):
            if (folder / ref).is_file():
                return (folder / ref).read_text().strip() or None
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and not line.startswith(("#", "^")):
                    return parts[0]
    except OSError:
        return None
    return None


def _zhk_dirty() -> bool:
    """Whether an editable install has uncommitted changes to tracked files (runs git)."""
    found = _zhk_repository()
    if found is None:
        return False
    try:
        proc = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                              cwd=found[0], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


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
