"""Helpers shared by the mesh, FreeFEM and Palace steps (``build_mesh``, ``solve_*``)."""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path


def plain(value):
    """
    ``value`` with every mapping turned into a dict and every sequence into a list, so configs
    given as OmegaConf ``DictConfig``/``ListConfig`` (as simflow passes them) can be written to
    YAML or JSON. Interpolations are resolved when the values are read.
    """
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [plain(v) for v in value]
    return value


def find_mesh_config(mesh: str | Path) -> Path:
    """
    The mesh config YAML: ``mesh`` itself if it is a file, else the one GMSHmaker wrote in the
    folder ``mesh`` (the only YAML there with a ``meshfile``).
    """
    import yaml  # not in the core install

    mesh = Path(mesh)
    if mesh.is_file():
        return mesh
    if not mesh.is_dir():
        raise FileNotFoundError(f"mesh folder or config not found: {mesh}")
    found = [p for p in sorted(mesh.glob("*.yaml"))
             if isinstance(cfg := yaml.safe_load(p.read_text()), dict) and "meshfile" in cfg]
    if len(found) != 1:
        raise ValueError(f"expected one mesh config (*.yaml with 'meshfile') in {mesh}, found "
                         f"{[p.name for p in found]}; pass the YAML path instead")
    return found[0]


def available_cores() -> int:
    """
    Number of CPU cores this process may use.

    Uses the SLURM allocation (``SLURM_CPUS_PER_TASK``) when running under SLURM, then the
    process CPU affinity where the OS provides it (Linux), and otherwise the machine's
    physical core count.
    """
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return int(slurm)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        physical = None
    return physical or os.cpu_count() or 1
