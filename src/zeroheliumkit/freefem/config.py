"""
config.py

Configuration of FreeFEM runs: what to extract (ExtractConfig), mesh adaptation
(MeshAdaptationConfig), and FFconfigurator, which adds them to the GMSHmaker config YAML.
"""

import yaml

from dataclasses import dataclass, asdict


axis_ordering = {'xy':   'ax1,ax2,ax3',
                 'xz':   'ax1,ax3,ax2',
                 'yz':   'ax3,ax1,ax2'
}


config_quantity = {'phi': 'u',
                   'Ex': 'dx(u)',
                   'Ey': 'dy(u)',
                   'Ez': 'dz(u)'}


@dataclass
class MeshAdaptationConfig():
    """
    Dataclass for storing mesh adaptation configuration parameters.

    Args:
        anisotropy (bool): Whether to use anisotropic adaptation. Default is False.
        n_adapt (int): Number of adaptation iterations. Default is 3.
        err_target (float): Interpolation error target for mshmet. Default is 0.01.
        hmin (float): Divisor for computing hmin from domain size. Default is 500.0.
        hmax (float): Divisor for computing hmax from domain size. Default is 5.0.
        save_mesh (bool): Whether to save the adapted mesh to disk. Default is False.
    """
    anisotropy: bool = False
    n_adapt: int = 3
    err_target: float = 0.01
    hmin: float = 500.0
    hmax: float = 5.0
    save_mesh: bool = False

    def __post_init__(self):
        if not isinstance(self.anisotropy, bool):
            raise TypeError("'anisotropy' must be a boolean")
        if not isinstance(self.n_adapt, int) or self.n_adapt < 1:
            raise ValueError("'n_adapt' must be a positive integer")
        if not isinstance(self.err_target, float) or self.err_target <= 0:
            raise ValueError("'err_target' must be a positive float")
        if not isinstance(self.hmin, float) or self.hmin <= 0:
            raise ValueError("'hmin_scale' must be a positive float")
        if not isinstance(self.hmax, float) or self.hmax <= 0:
            raise ValueError("'hmax_scale' must be a positive float")
        if not isinstance(self.save_mesh, bool):
            raise TypeError("'save_adapted_mesh' must be a boolean")


@dataclass
class ExtractConfig():
    """
    Dataclass for storing extraction configuration parameters.

    Args:
        name (str): The name of the extract config; acts as a label for the data configuration.
        quantity (str): The quantity to be extracted (e.g., 'phi', 'Ex', 'Ey', 'Ez', 'Cm').
        plane (str): The plane for extraction (e.g., 'xy', 'yz', 'xz', 'xyZ').
        coordinate1 (tuple): A tuple containing the start and end coordinates and the number of points for the first coordinate.
        coordinate2 (tuple): A tuple containing the start and end coordinates and the number of points for the second coordinate.
        coordinate3 (float | list | dict): User can input a float, list, or dictionary depending on their desired configuration. All inputs are converted to a list.
    """ 
    name: str 
    quantity: str
    plane: str
    coordinate1: tuple
    coordinate2: tuple
    coordinate3: int | float | list | dict
    curvature_config: dict = None

    def __post_init__(self):
        if self.quantity not in config_quantity.keys():
            raise KeyError(f'unsupported extract quantity. Supported quantity types are {config_quantity}')
        if self.plane not in axis_ordering.keys():
            raise KeyError(f'Wrong plane! choose from {axis_ordering.keys()}')
        if not isinstance(self.coordinate1, tuple):
            raise TypeError("'coordinate1' parameter must be a tuple (x1, x2, num)")
        if not isinstance(self.coordinate2, tuple):
            raise TypeError("'coordinate2' parameter must be a tuple (y1, y2, num)")

        if isinstance(self.coordinate3, (float, int)):
            self.coordinate3 = [self.coordinate3]
        elif isinstance(self.coordinate3, dict):
            self.curvature_config = self.coordinate3
            self.coordinate3 = self.curvature_config['bulk_helium_distances']
        elif not isinstance(self.coordinate3, list):
            raise TypeError("'coordinate3' parameter must be a list, float, or helium curvature config dict")


@dataclass
class FFconfigurator():
    """
    Dataclass to create the FreeFEM config yaml file.

    Args:
        config_file (str): Path to the FreeFEM config yaml file.
        dielectric_constants (dict): Dictionary containing the dielectric constants for different physical volumes.
        ff_polynomial (int): Polynomial order for the FreeFEM script.
        extract_opt (list[ExtractConfig] | dict): List of ExtractConfig objects or a dictionary containing extraction options.
        msh_refinements (int): The number of iterations over which to refine the GMSH meshfile using TetGen.
            If no number is provided, will default to None and not iterate at all.
        adaptation_config (MeshAdaptationConfig): Configuration object for mesh adaptation settings.
            If None, no mesh adaptation is used. Default is None.
    """
    config_file: str
    dielectric_constants: dict
    ff_polynomial: int
    extract_opt: list[ExtractConfig, dict] | dict | ExtractConfig
    msh_refinements: int = None
    adaptation_config: MeshAdaptationConfig = None

    def __post_init__(self):
        with open(self.config_file, 'r') as file:
            gmsh_config = yaml.safe_load(file)
        with open(self.config_file, 'w') as file:
            mergeddict = gmsh_config | self.__dict__
            if isinstance(self.extract_opt, list):
                mergeddict["extract_opt"] = [asdict(e) if isinstance(e, ExtractConfig) else e for e in self.extract_opt]
            elif isinstance(self.extract_opt, ExtractConfig):
                mergeddict["extract_opt"] = [asdict(self.extract_opt)]
            elif isinstance(self.extract_opt, dict):
                mergeddict["extract_opt"] = [self.extract_opt]

            del mergeddict["config_file"]

            if isinstance(self.adaptation_config, MeshAdaptationConfig):
                mergeddict['adaptation_config'] = asdict(self.adaptation_config)
            yaml.safe_dump(mergeddict, file, sort_keys=False, indent=3)
