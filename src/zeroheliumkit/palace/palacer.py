"""
palacer.py

Deprecated since 0.7.0, to be removed in 0.8.0: Palace configs are plain dicts (or YAML) laid out
like Palace's JSON config, run with ``solve_palace``. These dataclasses cover only part of
Palace's config; ``PalaceRunner.run`` now runs Palace in the current folder and waits for it.
"""

import os
import json
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path

from .runner import run_palace

DEPRECATION = ("{} is deprecated and will be removed in ZeroHeliumKit 0.8.0: write the Palace "
               "config as a dict or YAML file laid out like Palace's JSON config (start from "
               "palace_template()) and run it with solve_palace()")


@dataclass
class ProblemConfig:
    Type: str = "Driven"
    Verbose: int = 2
    Output: str="postpro/"

    def __post_init__(self):
        if self.Type not in ["Eigenmode", "Driven", "Transient", "Electrostatic", "Magnetostatic"]:
            raise ValueError("Problem Type must be 'Eigenmode', 'Driven', 'Transient', 'Electrostatic', or 'Magnetostatic'.")

@dataclass
class ModelConfig:
    Refinement: dict
    Mesh: str = "mesh/meshfile.msh"
    L0: float = 1.0e-6

@dataclass
class MaterialsConfig:
    Attributes: list[int]
    Permeability: float = 1.0
    Permittivity: float = 1.0
    LossTan: float | list[float] = 0.0
    # Conductivity: float = 0.0
    # LondonDepth: float = 0.0

@dataclass
class PostProEnergyConfig:
    Index: int=1
    Attributes: list[int]=field(default_factory=lambda: [1])

@dataclass
class PostProProbeConfigurator:
    xlist: list[float]
    ylist: list[float]
    zlist: list[float]
    config: list[dict]=field(default_factory=list)
    schema: tuple=field(default_factory=tuple)

    def __post_init__(self):
        index = 0
        self.schema = (len(self.zlist), len(self.ylist), len(self.xlist))
        for z in self.zlist:
            for y in self.ylist:
                for x in self.xlist:
                    index += 1
                    self.config.append({
                        "Index": index,
                        "Center": [x, y, z]
                    })

@dataclass
class PostProProbeConfig:
    Index: int=1
    Center: list[float]=field(default_factory=lambda: [0,0,0])

@dataclass
class DomainConfig:
    Materials: list
    Postprocessing: dict

@dataclass
class ElementConfig:
    Attributes: list[int]
    Direction: str

@dataclass
class LumpedPortConfig:
    Index: int = 1
    R: float = 50.0
    Excitation: bool = True
    Elements: list[ElementConfig] = field(default_factory=list)

@dataclass
class ImpedanceConfig:
    Attributes: list[int]
    Rs: float = 0.0
    Ls: float = 0.0
    Cs: float = 0.0

@dataclass
class AbsorbingConfig:
    Attributes: list[int]
    Order: int = 1

@dataclass
class SurfaceCurrentElementConfig:
    Attributes: list[int]
    Direction: list[float]
    CoordinateSystem: str="Cartesian"

@dataclass
class SurfaceCurrentConfig:
    Index: int
    Elements: list[SurfaceCurrentElementConfig]

@dataclass
class BoundaryConfig:
    PEC: dict=None
    Absorbing: AbsorbingConfig=None
    LumpedPort: list[LumpedPortConfig]=None
    Impedance: list[ImpedanceConfig]=None
    SurfaceCurrent: list[SurfaceCurrentConfig]=None

    def __post_init__(self):
        self.__dataclass_fields__ = {
            k: v for k, v in self.__dataclass_fields__.items()
            if getattr(self, k) is not None
        }

@dataclass
class DrivenConfig:
    MinFreq: float=1        # GHz
    MaxFreq: float=10       # GHz
    FreqStep: float=0.1     # GHz
    Save: list=field(default_factory=lambda: [1,10])
    AdaptiveTol: float=1.0e-3

@dataclass
class EigenConfig:
    N: int=6
    Tol: float=1.0e-8
    Target: float=5.0  # GHz
    Save: int=6

@dataclass
class SolverConfig:
    Order: int = 1
    Device: str = "CPU"
    Driven: DrivenConfig = None
    Eigenmode: EigenConfig = None
    Magnetostatic: dict = None
    Linear: dict = None

    def __post_init__(self):
        if self.Magnetostatic is not None:
            self.Linear = {
                "Type": "AMS",
                "KSPType": "CG",
                "Tol": 1.0e-6,
                "MaxIts": 100
            }

        self.__dataclass_fields__ = {
            k: v for k, v in self.__dataclass_fields__.items()
            if getattr(self, k) is not None
        }
        

@dataclass
class PalaceConfig:
    Problem: ProblemConfig
    Model: ModelConfig
    Domains: DomainConfig
    Boundaries: BoundaryConfig
    Solver: SolverConfig

    def __post_init__(self):
        warnings.warn(DEPRECATION.format("PalaceConfig"), FutureWarning, stacklevel=3)


class PalaceRunner:
    """
    A class to run Palace simulations.
    """

    def __init__(self, json_name: str, config: PalaceConfig, exec_path: str):
        warnings.warn(DEPRECATION.format("PalaceRunner"), FutureWarning, stacklevel=2)
        self.json_name = json_name
        self.config = config
        self.exec_path = exec_path
        self.json_path = self.config.Problem.Output + json_name + '.json'
        self.save_json(self.json_path)

    def save_json(self, path: str = 'palace.json'):
        """
        Save the Palace configuration to a JSON file.
        """
        with open(path, 'w') as f:
            json.dump(asdict(self.config), f, indent=2)
    
    def run(self, multicore: int = None):
        """
        Runs Palace in the current folder (where the paths in the config are relative to) and
        waits for it to finish, streaming its output here and to ``<Output><json_name>.log``.
        Until 0.7.0 this opened a new Terminal window and returned at once.

        Args:
            multicore (int, optional): MPI processes. Defaults to 1.

        Raises:
            PalaceError: if Palace failed, with its log path and last lines.
        """
        log_file = Path(self.config.Problem.Output) / f"{self.json_name}.log"
        run_palace(self.json_path, log_file=log_file, np=multicore or 1,
                   executable=self.exec_path, workdir=os.getcwd())
