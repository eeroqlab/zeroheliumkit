"""
sim.py

Stage functions for pipeline tools such as simflow. Each has the stage signature

    stage(cfg, inputs, out) -> dict

- ``cfg``: the stage's config section (dict or OmegaConf). Keys starting with ``_`` are execution
  details, kept out of the tool's hashes: ``_np``, ``_nt``, ``_launcher``, ``_launcher_args``,
  ``_executable``, ``_timeout``, ``_retry``, ``_quiet``.
- ``inputs``: ``{upstream stage name: its output folder}``. A stage with one upstream stage takes
  it whatever its name; with several, it looks for the names given below.
- ``out``: the stage's output folder (empty).
- returns scalar results for the tool's results table.

ZHK does not import simflow; the functions are plain Python and can be called directly::

    design(cfg["design"], {}, Path("study/design"))
    gmsh_mesh(cfg["mesh"], {"design": Path("study/design")}, Path("study/mesh"))
    freefem_solve(cfg["freefem"], {"mesh": Path("study/mesh")}, Path("study/freefem"))

A typical pipeline: ``design -> gmsh_mesh -> freefem_solve`` (or ``palace_solve``).
"""

from collections.abc import Mapping
from pathlib import Path

from ._steps import plain
from .provenance import tool_versions
from . import layout_backend  # the layout backend: zeroheliumkit.sim:layout_backend

__all__ = ["design", "design_fingerprint", "gmsh_mesh", "freefem_solve", "freefem_results",
           "palace_solve", "palace_results", "tool_versions", "layout_backend"]


def _upstream(inputs: Mapping, *names: str) -> Path:
    """The upstream folder: the only one, else the first of ``names`` present."""
    inputs = dict(inputs or {})
    if len(inputs) == 1:
        return Path(next(iter(inputs.values())))
    for name in names:
        if name in inputs:
            return Path(inputs[name])
    raise ValueError(f"expected one upstream stage, or one named {' or '.join(names)}; "
                     f"got {sorted(inputs) or 'none'}")


def _settings(cfg) -> dict:
    return plain(cfg) if cfg is not None else {}


def design(cfg, inputs, out) -> dict:
    """
    The design stage: ``cfg`` is ``{builder: "module:function", params: {...}}`` or
    ``{pickle: path}``; writes ``design.pickle``, ``design.yaml``, ``design.png``. No inputs.

    Returns:
        dict: ``n_layers``, ``n_anchors``.
    """
    from .design.step import build_design
    return build_design(_settings(cfg), out)


def design_fingerprint(cfg) -> str:
    """
    The fingerprint of the design stage's ``cfg`` for the pipeline's cache key: SHA-256 over the
    builder's files (or the pickle) and ``fingerprint_files``, without building or importing the
    design. Changes when the builder's code changes, which the config alone does not show.
    See zeroheliumkit.design.step.design_fingerprint.
    """
    from .design.step import design_fingerprint as fingerprint
    return fingerprint(_settings(cfg))


def gmsh_mesh(cfg, inputs, out) -> dict:
    """
    The mesh stage: meshes ``design.pickle`` of the upstream design stage (``inputs["design"]``)
    with the layer-name mesh config ``cfg`` (see zeroheliumkit.mesh.step); writes ``device.yaml``,
    ``geo/`` and ``logs/``. Execution: ``_quiet`` (no progress bar; without it the bar shows only
    on an interactive terminal).

    Returns:
        dict: The mesh summary (n_nodes, n_elements, min_size, max_size, min_quality, ...).
    """
    from .mesh.step import build_mesh
    design_dir = _upstream(inputs, "design")
    c = _settings(cfg)
    return build_mesh(design_dir / "design.pickle", c, out, name="device",
                      save_design=False, quiet=bool(c.get("_quiet", False)))


def freefem_solve(cfg, inputs, out) -> dict:
    """
    The FreeFEM stage: solves the upstream mesh (``inputs["mesh"]``) with the solver config
    ``cfg`` (FFconfigurator's field names); execution: ``_np`` (cores), ``_executable``
    (FreeFem++ or its folder), ``_timeout``, ``_retry``.

    Returns:
        dict: ``n_electrodes`` and ``C_<row>_<column>``.
    """
    from .freefem.step import solve_freefem
    c = _settings(cfg)
    return solve_freefem(_upstream(inputs, "mesh"), c, out, cores=c.get("_np"),
                         freefem_path=c.get("_executable"), timeout=c.get("_timeout"),
                         retry=c.get("_retry", 0))


def freefem_results(cfg, inputs, out) -> dict:
    """The scalars of a finished FreeFEM stage (``inputs["freefem"]``); writes nothing."""
    from .freefem.step import read_freefem
    return read_freefem(_upstream(inputs, "freefem", "freefem_solve"))


def palace_solve(cfg, inputs, out) -> dict:
    """
    The Palace stage: solves the upstream mesh (``inputs["mesh"]``) with the Palace config
    ``cfg`` (Palace's JSON layout, group names allowed); execution: ``_np``, ``_nt``,
    ``_launcher``, ``_launcher_args``, ``_executable``, ``_timeout``, ``_quiet`` (default True:
    Palace's output goes to ``logs/palace.log`` only).

    Returns:
        dict: See zeroheliumkit.palace.read_palace.
    """
    from .palace.step import solve_palace
    c = _settings(cfg)
    return solve_palace(_upstream(inputs, "mesh"), c, out, np=c.get("_np"), nt=c.get("_nt"),
                        launcher=c.get("_launcher"), launcher_args=c.get("_launcher_args"),
                        executable=c.get("_executable"), timeout=c.get("_timeout"),
                        quiet=c.get("_quiet", True))


def palace_results(cfg, inputs, out) -> dict:
    """The scalars of a finished Palace stage (``inputs["palace"]``); writes nothing."""
    from .palace.results import read_palace
    return read_palace(_upstream(inputs, "palace", "palace_solve"))
