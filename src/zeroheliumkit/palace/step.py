"""
step.py

The Palace step for scripts and simflow stages:

- ``solve_palace``: a mesh folder plus a Palace config (dict, YAML or OmegaConf, laid out like
  Palace's JSON config) in, a run folder and scalar results out.
- ``read_palace``: the same scalars from an existing run folder (see results.py).

Run folder layout::

    palace.json       the config Palace ran (group numbers, mesh path relative to this folder)
    logs/palace.log   Palace's output
    postpro/          Palace's results (CSV tables, ParaView files)
    metadata.yaml     problem type, groups, the config as given, execution settings, versions;
                      written last, so it marks a finished run

Keys starting with ``_`` are execution details (simflow keeps them out of its hashes) and are
ignored here; pass ``np``, ``launcher`` etc. as arguments instead.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import yaml

from .._workdir import check_overwrite, relative_posix
from ..provenance import tool_versions
from .config import check_palace, load_config, mesh_file, palace_groups
from .results import read_palace
from .runner import default_np, palace_executable, run_palace


def energy_labels(config: dict) -> dict:
    """``{Index: label}`` of the Energy postprocessing entries; see read_palace."""
    entries = (config.get("Domains", {}).get("Postprocessing", {}) or {}).get("Energy", []) or []
    labels = {}
    for entry in entries:
        attrs = entry.get("Attributes", [])
        single_name = len(attrs) == 1 and isinstance(attrs[0], str)
        labels[int(entry["Index"])] = attrs[0] if single_name else int(entry["Index"])
    return labels


def solve_palace(mesh: str | Path, config: Mapping | str | Path, workdir: str | Path, *,
                 overwrite: bool = False, np: int = None, nt: int = None, launcher: str = None,
                 launcher_args: str = None, executable: str | Path = None,
                 timeout: float = None, quiet: bool = False) -> dict:
    """
    The Palace solve step: checks the config (check_palace), runs Palace and returns its scalar
    results. Writes ``palace.json``, ``logs/``, ``postpro/`` and ``metadata.yaml`` into
    ``workdir``; the mesh folder is only read.

    Args:
        mesh (str | Path): The mesh folder (from build_mesh / GMSHmaker), its YAML, or a ``.msh``.
        config (Mapping | str | Path): The Palace config, laid out like Palace's JSON config,
            with group names or numbers in ``Attributes``; or a YAML/JSON file with it.
            ``Model.Mesh`` and ``Problem.Output`` are set by this function.
        workdir (str | Path): The run folder.
        overwrite (bool): Write over the outputs of an earlier run (its ``postpro`` is removed
            first). Defaults to False.
        np (int): MPI processes. Defaults to the available cores minus two (at least one).
        nt (int): OpenMP threads per process (OpenMP builds of Palace only).
        launcher (str): MPI launcher, e.g. ``"srun"``. Defaults to Palace's (``mpirun``).
        launcher_args (str): Extra launcher arguments.
        executable (str | Path): The ``palace`` script or its folder. Defaults to detect_palace().
        timeout (float): Seconds before Palace is stopped. Defaults to no limit.
        quiet (bool): Do not print Palace's output while it runs (it is always logged).

    Returns:
        dict: See :func:`read_palace`.

    Raises:
        PalaceConfigError: if the config does not fit the mesh or Palace's schema (before
            anything is written).
        PalaceError: if Palace failed, with its log path and last lines.
    """
    workdir = Path(workdir)
    outputs = [workdir / "palace.json", workdir / "postpro", workdir / "logs" / "palace.log",
               workdir / "metadata.yaml"]
    check_overwrite(outputs, overwrite)

    given = load_config(config)
    ready = check_palace(given, mesh, executable)
    meshfile, mesh_config = mesh_file(mesh)
    ready["Model"]["Mesh"] = relative_posix(meshfile, workdir)

    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "metadata.yaml").unlink(missing_ok=True)
    shutil.rmtree(workdir / "postpro", ignore_errors=True)  # no stale tables from another config
    (workdir / "palace.json").write_text(json.dumps(ready, indent=2))

    np = np or default_np()
    run_palace(workdir / "palace.json", log_file=workdir / "logs" / "palace.log", np=np, nt=nt,
               launcher=launcher, launcher_args=launcher_args, executable=executable,
               timeout=timeout, quiet=quiet)

    kind = ready["Problem"]["Type"]
    metadata = {
        "problem": kind,
        "n_modes": ready["Solver"][kind].get("N") if kind == "Eigenmode" else None,
        "energy_labels": energy_labels(given),
        "mesh": relative_posix(meshfile, workdir),
        "mesh_config": relative_posix(mesh_config, workdir) if mesh_config else None,
        "groups": palace_groups(meshfile),
        "config": given,
        "execution": {"np": np, "nt": nt, "launcher": launcher, "launcher_args": launcher_args},
        "versions": tool_versions("palace", palace_path=palace_executable(executable)),
    }
    with open(workdir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f, sort_keys=False, allow_unicode=True)
    return read_palace(workdir)
