"""
step.py

The FreeFEM steps for scripts and simflow stages, chaining FFconfigurator, FreeFEM and the
result files:

- ``solve_freefem``: a mesh folder plus a plain config (dict, YAML or OmegaConf) in, a run
  folder and the capacitance matrix as scalars out.
- ``read_freefem``: the same scalars from an existing run folder, without running anything.

Config layout (FFconfigurator's own field names; ``extract_opt`` entries are ExtractConfig
fields)::

    dielectric_constants: {DIELECTRIC: 11.0, VACUUM: 1.0}
    ff_polynomial: 2
    extract_opt:
      - {name: phi, quantity: phi, plane: xy, coordinate1: [-10, 10, 201],
         coordinate2: [-10, 10, 201], coordinate3: [0.5, 1.0]}
    msh_refinements: null          # optional
    adaptation_config: null        # optional, MeshAdaptationConfig fields

Keys starting with ``_`` are execution details (simflow keeps them out of its hashes) and are
ignored here; pass ``cores``, ``freefem_path`` and ``timeout`` as arguments instead.
"""

from collections.abc import Mapping
from pathlib import Path

import yaml

from .config import ExtractConfig, MeshAdaptationConfig, FFconfigurator
from .runner import FreeFEM, available_cores


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) or type(value).__name__ == "ListConfig":
        return [_plain(v) for v in value]
    return value


def find_mesh_config(mesh: str | Path) -> Path:
    """
    The mesh config YAML: ``mesh`` itself if it is a file, else the one GMSHmaker wrote in the
    folder ``mesh`` (the only YAML there with a ``meshfile``).
    """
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


def solver_settings(config: Mapping) -> dict:
    """FFconfigurator keyword arguments from a plain config (see the module docstring)."""
    cfg = {k: v for k, v in _plain(config).items() if not k.startswith("_")}
    extract = cfg.get("extract_opt", [])
    if isinstance(extract, dict):
        extract = [extract]
    # YAML has no tuples; ExtractConfig requires them for the two in-plane coordinates
    cfg["extract_opt"] = [ExtractConfig(**(e | {k: tuple(e[k]) for k in ("coordinate1", "coordinate2")
                                                if k in e}))
                          for e in extract]
    if cfg.get("adaptation_config") is not None:
        adapt = dict(cfg["adaptation_config"])
        for k in ("err_target", "hmin", "hmax"):  # MeshAdaptationConfig requires floats; YAML gives 500
            if isinstance(adapt.get(k), int) and not isinstance(adapt[k], bool):
                adapt[k] = float(adapt[k])
        cfg["adaptation_config"] = MeshAdaptationConfig(**adapt)
    return cfg


def solve_freefem(mesh: str | Path, config: Mapping, workdir: str | Path, *,
                  overwrite: bool = False, cores: int = None, freefem_path: str = None,
                  timeout: float = None, retry: int = 0) -> dict:
    """
    The FreeFEM solve step: writes ``freefem.yaml``, ``edp/``, ``logs/``, ``results/`` and
    ``metadata.yaml`` into ``workdir``; the mesh folder is only read.

    Args:
        mesh (str | Path): The mesh folder (from build_mesh / GMSHmaker) or its config YAML.
        config (Mapping): Solver config; see the module docstring.
        workdir (str | Path): The run folder.
        overwrite (bool): Write over the outputs of an earlier run. Defaults to False.
        cores (int): FreeFem++ processes run at the same time (one per electrode). Defaults to
            the cores available to this process, at most one per electrode.
        freefem_path (str): FreeFem++ executable or its folder. Defaults to auto-detection.
        timeout (float): Seconds per FreeFem++ process. Defaults to no limit.
        retry (int): Extra attempts after a timeout. Defaults to 0.

    Returns:
        dict: See :func:`read_freefem`.

    Raises:
        FreeFemError: if a FreeFem++ run failed, with its log path and last lines.
    """
    ffc = FFconfigurator(config_file=str(find_mesh_config(mesh)), workdir=workdir,
                         overwrite=overwrite, **solver_settings(config))
    run = FreeFEM(ffc.output_file, overwrite=overwrite)
    if cores is None:
        cores = max(1, min(available_cores(), len(run.ffrunner.edp_files)))
    run.run_sync(cores=cores, freefem_path=freefem_path, timeout=timeout, retry=retry)
    return read_freefem(workdir)


def read_freefem(run_dir: str | Path) -> dict:
    """
    The scalar results of a finished FreeFEM run folder; reads ``metadata.yaml`` only.

    Returns:
        dict: ``n_electrodes`` and the capacitance matrix as ``C_<row>_<column>`` entries named
        by electrode (units of eps0 * um, i.e. 8.854e-18 F for geometry in um). Field results
        stay in ``results/``; load them with FreeFemResultParser.
    """
    metadata_file = Path(run_dir) / "metadata.yaml"
    if not metadata_file.is_file():
        raise FileNotFoundError(f"no finished FreeFEM run in {run_dir} (metadata.yaml is missing)")
    metadata = yaml.safe_load(metadata_file.read_text())
    electrodes = metadata["Control Electrodes"]
    scalars = {"n_electrodes": len(electrodes)}
    for row_name, row in zip(electrodes, metadata["Capacitance Matrix"]):
        for col_name, value in zip(electrodes, row):
            scalars[f"C_{row_name}_{col_name}"] = float(value)
    return scalars
