"""Helpers for functions that write into a run folder (``workdir``)."""

import os
import warnings
from pathlib import Path


def check_overwrite(targets: list[Path], overwrite: bool):
    """
    Raises FileExistsError if any target exists and ``overwrite`` is false.

    A target folder counts as existing only if it has files in it.

    Args:
        targets (list[Path]): Files and folders a step is about to write.
        overwrite (bool): Whether existing targets may be written over.
    """
    if overwrite:
        return
    existing = [p for p in map(Path, targets) if p.is_file() or (p.is_dir() and any(p.iterdir()))]
    if existing:
        raise FileExistsError(
            "These outputs exist already: " + ", ".join(str(p) for p in existing)
            + ". Pass overwrite=True to write over them, or use a new workdir.")


def warn_cwd_fallback(call: str, default: str):
    """FutureWarning for a call that relies on the current working directory."""
    warnings.warn(
        f"{call} without workdir= writes into '{default}' relative to the current working "
        f"directory and overwrites earlier results. Pass workdir= (and overwrite=True to rerun "
        f"into the same folder); the cwd fallback will be removed in the next release.",
        FutureWarning, stacklevel=3)


def relative_posix(path: str | Path, start: str | Path) -> str:
    """``path`` relative to ``start``, with forward slashes. Symlinks are not resolved."""
    return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(start))).as_posix()


def resolve_config_path(path: str | Path, config_dir: str | Path) -> Path:
    """
    Resolves a path stored in a config YAML.

    Since 0.6.2 such paths are relative to the YAML's folder. Older YAMLs store them relative to
    the working directory at the time, so that is the fallback if the path is not found next to
    the YAML.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    candidate = Path(config_dir) / p
    if candidate.exists() or not p.exists():
        return candidate
    return p
