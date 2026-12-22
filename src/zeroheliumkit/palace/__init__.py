"""
Palace: configs as plain dicts laid out like Palace's JSON config, checked against the mesh and
Palace's schema, run in a run folder, results read back.

    >>> from zeroheliumkit.palace import palace_groups, palace_template, solve_palace
    >>> palace_groups("study/mesh")          # names to use in Attributes
    >>> cfg = palace_template("eigenmode")   # edit, then:
    >>> solve_palace("study/mesh", cfg, workdir="study/eigen")
    {'n_modes': 4, 'f_1': 6.41, 'Q_1': 1.2e6, ...}

The dataclass configs and PalaceRunner are deprecated and will be removed in 0.8.0.
"""

from .runner import PalaceError, detect_palace, run_palace, default_np
from .config import (PalaceConfigError, check_palace, palace_groups, palace_template,
                     write_palace_schema)
from .results import load_table, read_palace
from .step import solve_palace
from .palacer import (PalaceRunner, PalaceConfig, ProblemConfig, ModelConfig, MaterialsConfig,
                      PostProEnergyConfig, PostProProbeConfigurator, PostProProbeConfig,
                      DomainConfig, ElementConfig, LumpedPortConfig, ImpedanceConfig,
                      AbsorbingConfig, SurfaceCurrentElementConfig, SurfaceCurrentConfig,
                      BoundaryConfig, DrivenConfig, EigenConfig, SolverConfig)

__all__ = [
    "solve_palace",
    "read_palace",
    "load_table",
    "check_palace",
    "palace_groups",
    "palace_template",
    "write_palace_schema",
    "run_palace",
    "detect_palace",
    "default_np",
    "PalaceError",
    "PalaceConfigError",
    # deprecated, removed in 0.8.0
    "PalaceRunner",
    "PalaceConfig",
    "ProblemConfig",
    "ModelConfig",
    "MaterialsConfig",
    "PostProEnergyConfig",
    "PostProProbeConfigurator",
    "PostProProbeConfig",
    "DomainConfig",
    "ElementConfig",
    "LumpedPortConfig",
    "ImpedanceConfig",
    "AbsorbingConfig",
    "SurfaceCurrentElementConfig",
    "SurfaceCurrentConfig",
    "BoundaryConfig",
    "DrivenConfig",
    "EigenConfig",
    "SolverConfig",
    ]
