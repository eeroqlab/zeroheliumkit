""" 
freefemer.py

This module contains functions and a class for creating freefem files. Created by Niyaz B / January 10th, 2023.
"""

import os
import yaml
import sys
import asyncio
import psutil
import shutil
import subprocess
import polars as pl
import numpy as np
import ipywidgets as widgets

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import List, Optional
from IPython.display import display

from ..design.errors import *
from ..physics.constants import rho, g, alpha


axis_ordering = {'xy':   'ax1,ax2,ax3',
                 'xz':   'ax1,ax3,ax2',
                 'yz':   'ax3,ax1,ax2'
}
config_quantity = {'phi': 'u',
                   'Ex': 'dx(u)',
                   'Ey': 'dy(u)',
                   'Ez': 'dz(u)'}


def scaling_size(bulk_helium_distance: float=1e-1):
    """
    Calculates the scaling size for the helium curvature displacement based on the bulk helium distance.

    Args
        bulk_helium_distance (float): The distance between the bulk helium atoms in meters. Default is 1e-1 m.

    Returns
        lengthscale (float): The scaling size in micrometers.
    """
    lengthscale = (rho * g * bulk_helium_distance)/alpha * 1e-6      
    return lengthscale


def headerFrame(header: str) -> str:
    """
    Creates a header frame for the FreeFEM script.

    Args
        header (str): The header text to be included in the frame.

    Returns
        edp (str): A formatted string containing the header frame.
    """
    edp = '\n//////////////////////////////////////////////////////////\n'
    edp += '//\n'
    edp += '//    ' + header + '\n'
    edp += '//\n'
    edp += '//////////////////////////////////////////////////////////\n\n'
    return edp

def get_dict_by_name(items: list[dict], name: str) -> dict | None:
    """
    Return the first dictionary from the list where dict['name'] == name.
    If not found, return None.
    """
    return next((item for item in items if item.get("name") == name), None)


def freefem_relpath(path: str | Path, workdir: str | Path) -> str:
    """
    Path of ``path`` relative to ``workdir``, written with forward slashes.

    FreeFEM scripts are run with ``workdir`` as their current directory, so every path written
    into a script is relative to it. The run folder can then be moved or reached through a
    symlink and its scripts still find their files. Forward slashes work on every platform and
    need no escaping inside FreeFEM string literals.

    Args:
        path (str | Path): The file to reference from a script.
        workdir (str | Path): The run folder the script is executed in.

    Returns:
        str: The relative path, e.g. ``"geo/device.msh"``.
    """
    return Path(os.path.relpath(Path(path).resolve(), Path(workdir).resolve())).as_posix()


class FreeFemError(Exception):
    pass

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



# ============================================================
# Automatic Discovery of FreeFem Installation
# ============================================================

def detect_freefem() -> Optional[str]:
    """
    Returns the directory containing FreeFem++ or None.
    Works on Windows, macOS, Linux.
    """

    candidates = []

    if sys.platform.startswith("win"):
        # standard Windows installs
        candidates += [
            r"C:\Program Files\FreeFem++",
            r"C:\Program Files (x86)\FreeFem++",
        ]
    elif sys.platform == "darwin":
        # macOS standard locations
        candidates += [
            "/Applications/FreeFem++.app/Contents/MacOS",
            "/usr/local/bin",
            "/opt/homebrew/bin",
        ]
    else:
        # Linux
        candidates += [
            "/usr/bin",
            "/usr/local/bin",
            "/snap/bin",
        ]

    exe_names = ["FreeFem++", "FreeFem++.exe"]

    for d in candidates:
        d = Path(d)
        for exe in exe_names:
            if (d / exe).exists():
                return str(d)

    # Try PATH
    for exe in exe_names:
        if shutil.which(exe):
            return str(Path(shutil.which(exe)).parent)

    return None




class EDPpreparer():
    """
    Class for creating and running FreeFEM scripts.

    Args:
        config (str): filepath containing FreeFEM config yaml file.
    """
    
    def __init__(self, config_file: str):

        with open(config_file, 'r') as file:
            self.config = yaml.safe_load(file)

        self.workdir = Path(self.config["savedir"])
        self.savedir = self.workdir / "edp"
        self.savedir.mkdir(parents=True, exist_ok=True)

        self.physicalVols = self.config.get('physicalVolumes')
        self.physicalSurfs = self.config.get('physicalSurfaces')

        self.edp_files = []
        self.result_files = {config["name"]: [] for config in self.config["extract_opt"]}
        self.result_files["cm"] = []
        self.num_electrodes = len(self.physicalSurfs)

        if isinstance(self.config.get('extract_opt'), dict):
            self.config['extract_opt'] = [self.config['extract_opt']]

        self.write_edpScript()


    def add_helium_curvature_edp(self, extract_cfg: ExtractConfig) -> str:
        """
        Adds the helium curvature script to the FreeFEM script if the curvature configuration is provided.

        Args:
            extract_cfg (dict): Dictionary containing the extraction configuration.

        Returns:
            code (str): code containing the helium curvature script.
        """
        code  = headerFrame("HELIUM CURVATURE")
        code += extract_cfg.get('curvature_config')["script"]
        code += headerFrame("HELIUM CURVATURE")
        return code
    

    def write_edpScript(self):
        # TODO: split the logic for caseA (coupling constants only) and caseB (Greens function extraction) into separate functions for better readability and maintainability
        """
        Creates the main FreeFEM script based on the configuration and physical surfaces.
        """
        for electrode in self.physicalSurfs.keys():
            code = self.make_edp_content(electrode)
            path = str(self.savedir / f"ff_{electrode}.edp")
            self.edp_files.append(path)
            with open(path, 'w') as file:
                file.write(code)


    def make_edp_content(self, electrode_name: int) -> str:
        """
        Returns the contents of an electrode_k.edp file with the desired electrode name in the place of 'k'.

        Args:
            electrode_name (str): Name of the electrode to generate .edp file content for.

        Returns:
            code (str): code containing the entire edp content written for electrode_name.
        """

        adapt_cfg = self.config.get('adaptation_config')

        code = ''
        for c in self.config.get('extract_opt'):
            if c.get('curvature_config'):
                code += self.add_helium_curvature_edp(c)
                break
        code += self.script_create_savefiles(electrode_name)
        code += self.script_load_packages_and_mesh()
        code += self.script_declare_variables()
        code += self.script_create_coupling_const_matrix()
        code += self.script_problem_definition(electrode_name, mesh_adaptation=True if adapt_cfg else False)
        
        if adapt_cfg:
            code += self.script_mesh_adaptation(electrode_name, MeshAdaptationConfig(**adapt_cfg))

        code += self.script_save_cmatrix(electrode_name)

        for extract_config in self.config.get('extract_opt'):
            code += self.script_save_data(extract_config)

        return code


    def script_create_savefiles(self, electrode_name: str):
        """
        Creates the necessary files for saving results based on the configuration and electrode index.

        Args:
            electrode_name (str): Name of the electrode for which the files are being created.

        Returns:
            code (str): string containing the necessary lines of code to save the data.
        """
        code = "\n"

        for econfig in self.config.get('extract_opt'):
            name = econfig['name']
            code += f"ofstream {name}"
            name += f"_{electrode_name}"

            path = self.savedir / f"{name}.npy"
            self.result_files[econfig['name']].append((electrode_name, str(path)))

            code += f"""("{freefem_relpath(path, self.workdir)}", binary);\n"""
        
        return code


    def script_load_packages_and_mesh(self) -> str:
        """
        Loads the necessary FreeFEM packages and the mesh file into the script.

        Returns:
            code (str): code containing the necessary FreeFEM packages and mesh file declarations.
        """
        code = """load "msh3"\n"""
        code += """load "gmsh"\n"""
        code += """load "medit"\n"""
        code += """load "mshmet"\n"""
        code += """load "tetgen"\n"""
        code += "\n"
        path = freefem_relpath(self.config["meshfile"], self.workdir)
        code += f"""mesh3 Th = gmshload3("{path}");\n"""
        code += 'cout << "=== Initial mesh: " << Th.nv << " vertices, " << Th.nt << " tetrahedra ===" << endl;\n'
        return code


    def script_declare_variables(self) -> str:
        """
        Declares the necessary variables for the FreeFEM script, including physical surfaces and volumes.

        Returns:
            code (str): code containing the necessary variable declarations.
        """

        code = "\n"
        code += "int n1, n2, n3;\n"
        code += "real xmin, xmax, ymin, ymax, ax3;\n"

        return code


    def script_create_coupling_const_matrix(self) -> str:
        """
        Creates the coupling constant matrix for the FreeFEM script, which is used to define the interaction between electrodes.

        Returns:
            code (str): code containing the coupling constant matrix.
        """
        number_of_electrodes = len(list(self.physicalSurfs.keys()))
        electrode_list = list(self.physicalSurfs.values())

        code = "\n"

        code += f"int numV = {number_of_electrodes};\n"
        code += "\n"
        code += f"real[int] electrodeid = {electrode_list};"
        code += "\n"

        return code


    def _script_dielectric(self, var_name: str, space_name: str = "FunctionRegion") -> str:
        """
        EDP helper to declare the Dielectric Region Function

        Returns:
            code(str): code containing the dielectric constant
        """

        sp26 = ' ' * 26
        epsilon = self.config["dielectric_constants"]
        code = f"{space_name} {var_name} =\n"
        for k, v in self.physicalVols.items():
            code += sp26 + f"+ {epsilon[k]} * (region == {v})\n"
        code += sp26 + ";\n"
        return code


    def _script_electrode_bcs(self, electrode_name: str, var_name: str, indented: int = 0) -> str:
        """
        EDP helper to define correct Boundary conditions
        Helper function

        Returns:
            code(str): code contsining the electrode names, and grounded ones
        """
        sp4, sp16 = ' ' * 4 * indented, ' ' * 16
        main_electrode = self.physicalSurfs.get(electrode_name)
        ground_electrodes = [v for v in self.physicalSurfs.values() if v != main_electrode]
        code = sp4 + sp16 + f"+ on({main_electrode}, {var_name} = 1.0)\n"
        for v in ground_electrodes:
            code += sp4 + sp16 + f"+ on({v}, {var_name} = 0.0)\n"
        return code
    
    def _script_macros(self) -> str:
        """
        Defines the FreeFEM macros used in the problem formulation.

        Returns:
            code (str): code containing the norm, Grad, and field macro definitions.
        """
        code = "macro norm [N.x,N.y,N.z] //\n"
        code += "macro Grad(u) [dx(u),dy(u),dz(u)] //\n"
        code += "macro field(u,x,y,z) [dx(u)(x,y,z),dy(u)(x,y,z),dz(u)(x,y,z)] //\n \n"
        return code


    def script_problem_definition(
            self,
            electrode_name: str,
            mesh_adaptation: bool = False,
            declare_globals: bool = True,
            indented: int = 0) -> str:
        """
        Defines the problem for the electrostatic potential in FreeFEM, including the finite element space and the dielectric constants.

        Args:
            electrode_name (str): Name of the electrode for which the problem is being defined.
            mesh_adaptation (bool): If True, skips the final Electro; call so that
                script_mesh_adaptation() can call it on the adapted mesh instead. Default is False.
            declare_globals (bool): If True, emits the eps constant and macro definitions.
                Set to False when these have already been declared earlier in the script
                (e.g. during the final solve of mesh adaptation). Default is True.

        Returns:
            code (str): code containing the problem definition.
        """

        sp4, sp16 = ' ' * 4 * indented, ' ' * 16

        polynomial = self.config["ff_polynomial"]

        code = "\n"

        if polynomial == 1:
            femSpace = 'P13d'
        elif polynomial == 2:
            femSpace = 'P23d'
        else:
            raise Exception("Wrong polynomial order! Choose between 1 or 2")

        if declare_globals:
            code += sp4 + "real eps = 1e-6;\n"
            code += sp4 + self._script_macros()

        if not mesh_adaptation:
            if 'periodic_BC' in self.config:
                code += sp4 + f"""fespace Vh(Th,{femSpace}, periodic=[[{self.config.get('periodic_BC')[0]}, x, y], [{self.config.get('periodic_BC')[1]}, x, y]]);\n"""
            else:
                code += sp4 + f"""fespace Vh(Th,{femSpace});\n"""

            code += sp4 + "fespace FunctionRegion(Th,P03d);\n"
            code += sp4 + "Vh u,v;\n"
            code += sp4 + self._script_dielectric("dielectric")

            code += sp4 + "problem Electro(u,v,solver=CG) =\n"
            code += sp4 + sp16 + "int3d(Th)(dielectric * Grad(u)' * Grad(v))\n"
            code += self._script_electrode_bcs(electrode_name, "u", indented)
            code += sp4 + sp16 + ";\n"
            code += sp4 + "Electro;\n"

        return code


    def script_include_charge(self, coordinate: list | tuple):
        pass


    def script_save_data(self, config: dict) -> str:
        """
        Generates a code block for extracting 2D slice data based on the provided configuration.

        Returns:
            str: A string containing the generated code block for 2D slice data extraction.
        """

        sp4, sp8, sp12 = ' '  * 4, ' ' * 8, ' ' * 12

        xyz = axis_ordering[config.get('plane')]

        code  = headerFrame("2D SLICES DATA EXTRACTION BLOCK START")
        code += "{\n"
        
        code += f"n1 = {config['coordinate1'][2]};\n"
        code += f"n2 = {config['coordinate2'][2]};\n"
        code += f"xmin = {config['coordinate1'][0]};\n"
        code += f"xmax = {config['coordinate1'][1]};\n"
        code += f"ymin = {config['coordinate2'][0]};\n"
        code += f"ymax = {config['coordinate2'][1]};\n"
        code += f"n3 = {len(config['coordinate3'])};\n"

        if config.get('curvature_config'):
            bulkHelevels = np.asarray(config.get('curvature_config')["bulk_helium_distances"])
            scaling = scaling_size(bulkHelevels)
            surfaceHelevel = config.get('curvature_config')["surface_helium_level"]
            code += f"real[int] bulkHeliumLevels = {np.array2string(bulkHelevels, separator=', ')};\n"
            code += f"real[int] bulkHeliumLevelDispScales = {np.array2string(scaling, separator=', ')};\n"
        else:
            code += f"real[int] zcoords = {config['coordinate3']};\n"

        # first for loop, going over the slices
        code += "for(int m = 0; m < n3; m++){\n"
        if not config.get('curvature_config'):
            code += sp4 + "real ax3 = zcoords[m];\n"
        # second for loop
        code += sp4 + "for(int j = 0; j < n2; j++){\n"
        code += sp8 + "real ax2 = ymin + j*(ymax-ymin)/(n2-1);\n"
        # third for loop
        code += sp8 + "for(int i = 0; i < n1; i++){\n"
        code += sp12 + "real ax1 = xmin + i*(xmax-xmin)/(n1-1);\n"
        if config.get('curvature_config'):
            code += sp12 + f"real ax3 = {surfaceHelevel} - bulkHeliumLevelDispScales[m] * {config.get('curvature_config')['displacement']}(ax1,ax2);\n"
        
        quantity = config_quantity.get(config['quantity'])

        code += sp12 + f"""{config['name']} << {quantity}({xyz}) << endl;\n"""
        code += sp12 + """}\n"""
        code += sp8 + """}\n"""
        code += sp4 + "}\n"
        code += "}\n"

        code += headerFrame("2D SLICES DATA EXTRACTION BLOCK END")

        return code


    def script_save_cmatrix(self, electrode_name: str) -> str:
        """
        Saves the capacitance matrix based on the provided parameters and the FreeFEM object name.
        
        Args:
            electrode_name (str): Name of the electrode for the capacitance matrix extraction.

        Returns:
            code (str): code containing the Capacitance Matrix.
        """

        sp4, sp42 = ' ' * 4, ' ' * 42
        path = self.savedir / f"cm_{electrode_name}.txt"
        self.result_files["cm"].append((electrode_name, str(path)))

        code = headerFrame("START / Calculate Capacitance Matrix")
        code += f"""ofstream cmextract("{freefem_relpath(path, self.workdir)}");\n"""
        code += "\n"
        code += "for(int i = 0; i < numV; i++){\n"
        code += sp4 + f"real charge = int2d(Th,electrodeid[i])((dielectric(x + eps*N.x, y + eps*N.y, z + eps*N.z) * field(u, x + eps*N.x, y + eps*N.y, z + eps*N.z)' * norm\n"
        code += sp42 + f"- dielectric(x - eps*N.x, y - eps*N.y, z - eps*N.z) * field(u, x - eps*N.x, y - eps*N.y, z - eps*N.z)' * norm));\n"
        code += sp4 + f"cmextract << charge << endl;\n"
        code += "}\n"
        code += headerFrame("END / Calculate Capacitance Matrix")

        return code


    def script_mesh_adaptation(self, electrode_name: str, adaptation_config: MeshAdaptationConfig) -> str:
        """
        Generates mesh adaptation loop code using mshmet and tetgen.
        Solves iteratively on progressively refined meshes, concentrating
        elements in regions of high field gradient, then performs a final
        solve on the adapted mesh.

        Args:
            electrode_name (str): Name of the active electrode.
            adaptation_config (MeshAdaptationConfig): mesh adaptation configuration dataclass

        Returns:
            code (str): FreeFEM code containing the mesh adaptation loop.
        """
        
        sp4, sp8, sp9 = ' ' * 4, ' ' * 8, ' ' * 9

        polynomial = self.config["ff_polynomial"]
        femSpace = 'P23d' if polynomial == 2 else 'P13d'

        code = headerFrame("MESH ADAPTATION PARAMETERS")

        # Parameters
        code += f"int nAdapt = {adaptation_config.n_adapt};        // number of adaptation iterations\n"
        code += f"real errTarget = {adaptation_config.err_target}; // interpolation error target\n\n"

        # Estimate hmin/hmax from mesh bounding box
        code += "// Estimate hmin/hmax from mesh bounding box\n"
        code += "real bbxmin = Th(0).x, bbxmax = Th(0).x;\n"
        code += "real bbymin = Th(0).y, bbymax = Th(0).y;\n"
        code += "real bbzmin = Th(0).z, bbzmax = Th(0).z;\n"
        code += "for (int i = 1; i < Th.nv; i++) {\n"
        code += sp4 + "bbxmin = min(bbxmin, Th(i).x); bbxmax = max(bbxmax, Th(i).x);\n"
        code += sp4 + "bbymin = min(bbymin, Th(i).y); bbymax = max(bbymax, Th(i).y);\n"
        code += sp4 + "bbzmin = min(bbzmin, Th(i).z); bbzmax = max(bbzmax, Th(i).z);\n"
        code += "}\n"
        code += "real domainSize = max(bbxmax - bbxmin, max(bbymax - bbymin, bbzmax - bbzmin));\n"
        code += f"real hmin = domainSize / {adaptation_config.hmin};  // fine near features\n"
        code += f"real hmax = domainSize / {adaptation_config.hmax};    // coarse far from features\n\n"

        code += 'cout << "Domain bounding box: ["\n'
        code += '     << bbxmin << ", " << bbxmax << "] x ["\n'
        code += '     << bbymin << ", " << bbymax << "] x ["\n'
        code += '     << bbzmin << ", " << bbzmax << "]" << endl;\n'
        code += 'cout << "hmin = " << hmin << ", hmax = " << hmax << endl;\n\n'

        code += headerFrame("MESH ADAPTATION LOOP")

        # Track energy convergence
        code += "// Track energy convergence\n"
        code += f"real[int] energyHistory(nAdapt);\n"
        code += "real energyPrev = 0.0;\n\n"

        # Adaptation iterations: solve, compute metric, remesh
        code += "// Adaptation iterations: solve, compute metric, remesh\n"
        code += "for (int iter = 0; iter < nAdapt - 1; iter++) {\n"
        code += sp4 + 'cout << "=== Adaptation iteration " << iter+1 << " / " << nAdapt << " ===" << endl;\n'
        code += sp4 + 'cout << "  Mesh: " << Th.nv << " vertices, " << Th.nt << " tetrahedra" << endl;\n\n'

        code += self.script_problem_definition(electrode_name, mesh_adaptation=False, declare_globals=False, indented=1) 

        # Track electrostatic energy
        code += sp4 + "// Track electrostatic energy\n"
        code += sp4 + "real energy = int3d(Th)(dielectric * Grad(u)' * Grad(u));\n"
        code += sp4 + "energyHistory[iter] = energy;\n"
        code += sp4 + "real relChange = (iter > 0) ? abs(energy - energyPrev) / abs(energyPrev) * 100.0 : 100.0;\n"
        code += sp4 + 'cout << "  Energy = " << energy << "  (change = " << relChange << "%)" << endl;\n'
        code += sp4 + "energyPrev = energy;\n\n"

        # Compute metric (edge-length field) based on solution Hessian
        code += sp4 + "// Compute metric (edge-length field) based on solution Hessian\n"
        code += sp4 + "fespace Vh1(Th, P13d);\n"
        code += sp4 + "Vh1 h;\n"
        code += sp4 + "h[] = mshmet(Th, u,\n"
        code += sp8 + "normalization = 1,\n"
        code += sp8 + f"aniso = {int(adaptation_config.anisotropy)},\n"
        code += sp8 + "nbregul = 1,\n"
        code += sp8 + "hmin = hmin,\n"
        code += sp8 + "hmax = hmax,\n"
        code += sp8 + "err = errTarget\n"
        code += sp4 + ");\n\n"

        # Convert edge-length metric to volume constraint and remesh
        code += sp4 + "// Convert edge-length metric to volume constraint and remesh\n"
        code += sp4 + 'Th = tetgreconstruction(Th, switch="raAQ",\n'
        code += sp8 + "sizeofvolume = h * h * h / 6.0);\n"
        code += "}\n\n"

        # Final solve on adapted mesh
        code += "// Final solve on adapted mesh (u stays in scope for data extraction)\n"
        code += 'cout << "=== Final solve (iteration " << nAdapt << " / " << nAdapt << ") ===" << endl;\n'
        code += 'cout << "  Mesh: " << Th.nv << " vertices, " << Th.nt << " tetrahedra" << endl;\n'
        code += self.script_problem_definition(electrode_name, declare_globals=False)
        code += "\n"

        # Final energy
        code += "// Final energy\n"
        code += "real energyFinal = int3d(Th)(dielectric * Grad(u)' * Grad(u));\n"
        code += "energyHistory[nAdapt - 1] = energyFinal;\n"
        code += "real relChangeFinal = abs(energyFinal - energyPrev) / abs(energyPrev) * 100.0;\n\n"
        code += 'cout << "=== Final mesh: " << Th.nv << " vertices, " << Th.nt << " tetrahedra ===" << endl;\n'
        code += 'cout << "  Energy = " << energyFinal << "  (change = " << relChangeFinal << "%)" << endl;\n\n'

        # Print convergence summary
        code += "// Print convergence summary\n"
        code += 'cout << endl << "=== ENERGY CONVERGENCE SUMMARY ===" << endl;\n'
        code += "for (int i = 0; i < nAdapt; i++) {\n"
        code += sp4 + "real relCh = (i > 0) ? abs(energyHistory[i] - energyHistory[i-1]) / abs(energyHistory[i-1]) * 100.0 : 0.0;\n"
        code += sp4 + 'cout << "  Iteration " << i + 1 << ": energy = " << energyHistory[i]\n'
        code += sp9 + '<< "  change = " << relCh << "%" << endl;\n'
        code += "}\n"
        code += "if (relChangeFinal < 1.0)\n"
        code += sp4 + 'cout << "  >> Mesh adaptation CONVERGED (final change < 1%)" << endl;\n'
        code += "else\n"
        code += sp4 + 'cout << "  >> Mesh adaptation NOT converged - consider increasing nAdapt" << endl;\n'
        code += 'cout << "===================================" << endl;\n\n'

        if adaptation_config.save_mesh:
            mesh_path = freefem_relpath(self.workdir / "geo" / f"{electrode_name}_adapted.mesh", self.workdir)
            code += f'savemesh(Th, "{mesh_path}");\n'
            code += f'cout << "Saved adapted mesh to {mesh_path}" << endl;\n'

        return code


# ============================================================
# FreeFEM Runner
# ============================================================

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
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1


def _log_tail(log_path: Path, n: int = 20) -> str:
    """Last ``n`` lines of a log file, or an empty string if it does not exist."""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    return "\n".join(lines[-n:])


def run_edp(
        edp_file: str | Path,
        exe: str,
        workdir: str | Path,
        log_path: str | Path,
        timeout: Optional[float] = None,
        retry: int = 0
    ) -> None:
    """
    Runs one FreeFEM script and streams its output to a log file.

    The script runs with ``workdir`` as its current directory, so the relative paths written
    into it resolve inside the run folder. The calling process's current directory is not
    changed.

    Args:
        edp_file (str | Path): The FreeFEM script to run.
        exe (str): Full path to the FreeFem++ executable.
        workdir (str | Path): The run folder; the script's current directory.
        log_path (str | Path): File that receives FreeFEM's stdout and stderr (overwritten).
        timeout (float, optional): Seconds before the run is stopped. Default is no limit.
        retry (int): How many times to rerun the script after a timeout. Default is 0.

    Raises:
        FreeFemError: on timeout, a non-zero exit code, or output that does not end with
            FreeFEM's ``Ok: Normal End``. The message includes the log path and its last lines.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-ns", str(Path(edp_file).resolve())]

    for attempt in range(retry + 1):
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=workdir, timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            if attempt == retry:
                raise FreeFemError(
                    f"Timeout after {timeout} s (attempt {attempt + 1}/{retry + 1}) running {edp_file}\n"
                    f"log: {log_path}\n{_log_tail(log_path)}"
                ) from None

    lines = [line for line in _log_tail(log_path).splitlines() if line.strip()]
    if proc.returncode != 0 or not lines or lines[-1].strip() != "Ok: Normal End":
        raise FreeFemError(
            f"FreeFEM failed (exit code {proc.returncode}) running {edp_file}\n"
            f"log: {log_path}\n{_log_tail(log_path)}"
        )


class FreeFEMrunner:
    """
    Runs FreeFEM scripts of one run folder in parallel.

    Each script runs with ``workdir`` as its current directory and writes its output to
    ``workdir/logs/<script name>.log``.

    Args:
        edp_files (list[str]): The scripts to run.
        workdir (str | Path): The run folder.
    """
    def __init__(self, edp_files: List[str], workdir: str | Path):
        self.edp_files = edp_files
        self.workdir = Path(workdir)

    def log_path(self, edp_file: str | Path) -> Path:
        return self.workdir / "logs" / f"{Path(edp_file).stem}.log"

    # ---------------------------------------------------------
    # Build correct FreeFem executable path
    # ---------------------------------------------------------

    def _resolve_freefem_exe(self, freefem_path: Optional[str]) -> str:
        """Return full path to FreeFem executable based on OS. Auto-detects it if not given."""

        if freefem_path is None:
            freefem_path = detect_freefem()
            if not freefem_path:
                raise FileNotFoundError(
                    "FreeFem++ not found automatically. "
                    "Specify freefem_path manually."
                )

        d = Path(freefem_path)

        if d.is_file():
            return str(d)

        exe = d / ("FreeFem++.exe" if sys.platform.startswith("win") else "FreeFem++")
        if exe.exists():
            return str(exe)

        raise FileNotFoundError(
            f"FreeFem++ not found in {freefem_path}. "
            "Provide the directory OR full path to executable."
        )

    def _check_cores(self, cores: int):
        sys_cores = available_cores()
        if cores > sys_cores:
            raise ValueError(f"Input core count ({cores}) is greater than the cores available to this process ({sys_cores}).")

    def _print_log(self, edp_file: str):
        print(self.log_path(edp_file).read_text(encoding="utf-8", errors="replace"))

    @staticmethod
    def _raise_failures(failures: list[Exception]):
        if failures:
            raise FreeFemError(f"{len(failures)} FreeFEM run(s) failed:\n\n" + "\n\n".join(str(e) for e in failures))

    # ---------------------------------------------------------
    # Synchronous execution (scripts, SLURM jobs, simflow stages)
    # ---------------------------------------------------------

    def run_sync(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0
    ):
        """
        Runs all FreeFEM scripts in parallel and blocks until they finish.

        All scripts run to completion even if some fail; the failures are then raised together.

        Raises:
            FreeFemError: if any script failed or timed out.
        """
        exe = self._resolve_freefem_exe(freefem_path)
        self._check_cores(cores)

        failures = []
        with ThreadPoolExecutor(max_workers=cores) as pool:
            futures = {
                pool.submit(run_edp, f, exe, self.workdir, self.log_path(f), timeout, retry): f
                for f in self.edp_files
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except FreeFemError as e:
                    failures.append(e)
                if print_log:
                    self._print_log(futures[future])

        self._raise_failures(failures)

    # ---------------------------------------------------------
    # Asynchronous execution with progress widgets (Jupyter)
    # ---------------------------------------------------------

    async def run(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0
    ):
        """
        Runs all FreeFEM scripts in parallel, showing one progress line per script.

        Same behaviour as :meth:`run_sync`, for use with ``await`` in a notebook.

        Raises:
            FreeFemError: if any script failed or timed out.
        """
        exe = self._resolve_freefem_exe(freefem_path)
        self._check_cores(cores)
        semaphore = asyncio.Semaphore(cores)

        async def run_one(edp_file: str):
            progress = widgets.HTML(f"<b>⏳ Running:</b> {edp_file}", layout=widgets.Layout(margin="4px 0"))
            display(progress)
            async with semaphore:
                try:
                    await asyncio.to_thread(
                        run_edp, edp_file, exe, self.workdir, self.log_path(edp_file), timeout, retry
                    )
                    progress.value = f"<b>✅ Done:</b> {edp_file}"
                except FreeFemError:
                    progress.value = f"<b>❌ Error:</b> {edp_file} (log: {self.log_path(edp_file)})"
                    raise
                finally:
                    if print_log:
                        self._print_log(edp_file)

        results = await asyncio.gather(*(run_one(f) for f in self.edp_files), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException) and not isinstance(r, FreeFemError):
                raise r
        self._raise_failures([r for r in results if isinstance(r, FreeFemError)])


class ResultGatherer():

    def __init__(
            self,
            savedir: str | Path,
            result_files: dict,
            extract_opt: list[dict],
            remove_files: bool=False
            ):
        self.savedir = savedir
        self.result_files = result_files   
        self.extract_opt = extract_opt             
        self.gather_results(remove_files)


    def __make_header(self, result_name: str) -> dict:
        opt = get_dict_by_name(self.extract_opt, result_name)
        data = {}
        data['Quantity'] = opt['quantity']
        data['Plane'] = opt['plane']
        data['X Min'] = opt['coordinate1'][0]
        data['X Max'] = opt['coordinate1'][1]
        data['X Num'] = opt['coordinate1'][2]
        data['Y Min'] = opt['coordinate2'][0]
        data['Y Max'] = opt['coordinate2'][1]
        data['Y Num'] = opt['coordinate2'][2]
        data['Slices'] = len(opt['coordinate3'])
        data['Slice Values'] = opt['coordinate3']
        data['Curved Surface'] = bool(opt['curvature_config'])
        data['Schema'] = str((len(opt['coordinate3']), opt['coordinate2'][2], opt['coordinate1'][2]))
        return data


    def __create_polarsdf(
            self,
            filename: str,
            result_files: list,
            remove: bool=False
        ):
        dataframe = pl.DataFrame({})
        for elname, fname in result_files:
            data = pl.read_csv(source=fname,
                               has_header=False,
                               new_columns=[elname],
                               schema_overrides={elname: pl.Float64})

            dataframe = pl.concat([dataframe, data], how="horizontal")
            if remove:
                os.remove(fname)
        path = self.savedir / Path(filename)
        dataframe.write_parquet(path.with_suffix(".parquet"), compression="zstd")


    def gather_results(self, remove: bool=False):
        """
        Gathers results for all electrodes into one polars DataFrame for each extract config. Redirected to .parquet files for easy parsing.

        Args:
            remove (bool): Whether or not to remove the .npy files in the user's file system. Defaults to True.
        """
        yaml_data = {}

        for result_name, files in self.result_files.items():
            if result_name != "cm":
                self.__create_polarsdf(result_name, files, remove)
                yaml_data[result_name] = self.__make_header(result_name)

        yaml_data['Capacitance Matrix'] = self.gather_cm_results(remove)
        yaml_data['Control Electrodes'] = [ename for ename, _ in self.result_files["cm"]]

        with open(self.savedir.parent / "metadata.yaml", 'w') as f:
            yaml.dump(yaml_data, f, sort_keys=False, default_flow_style=False)
    

    def gather_cm_results(self, remove: bool=True) -> list:
        """
        Gathers the capacitance matrix results from the saved text files into a 2D list.
        
        Returns:
            capacitance_matrix (list): 2D list containing the capacitance matrix values.
        """

        capacitance_matrix = []

        for ename, file in self.result_files["cm"]:
            row = np.loadtxt(file)
            row = row.reshape(len(self.result_files["cm"])).tolist()
            capacitance_matrix.append(row)
            if remove:
                os.remove(file)

        return capacitance_matrix


class FreeFEM():
    """
    Generates the FreeFEM scripts for a run folder, runs them, and gathers their results.

    Args:
        config_file (str): The config YAML written by GMSHmaker and completed by FFconfigurator.
            Its ``savedir`` is the run folder; all outputs go inside it.
    """
    def __init__(self, config_file: str):

        edps = EDPpreparer(config_file)
        self.workdir = edps.workdir
        self.savedir = self.workdir / "results"
        self.savedir.mkdir(exist_ok=True)
        self.result_files = edps.result_files
        self.extract_opt = edps.config['extract_opt']
        self.ffrunner = FreeFEMrunner(edps.edp_files, self.workdir)


    async def run(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0,
        remove: bool=True
        ):
        """
        Runs all scripts with a progress line per script (use with ``await`` in a notebook),
        then gathers the results into ``results/`` and ``metadata.yaml``.

        Raises:
            FreeFemError: if any script failed or timed out. No results are gathered then.
        """
        await self.ffrunner.run(cores, print_log, freefem_path, timeout, retry)
        self._gather(remove)

    def run_sync(
        self,
        cores: int = 4,
        print_log: bool = False,
        freefem_path: Optional[str] = None,
        timeout: Optional[float] = None,
        retry: int = 0,
        remove: bool=True
        ):
        """
        Blocking version of :meth:`run`, for scripts, SLURM jobs and simflow stages.

        Raises:
            FreeFemError: if any script failed or timed out. No results are gathered then.
        """
        self.ffrunner.run_sync(cores, print_log, freefem_path, timeout, retry)
        self._gather(remove)

    def _gather(self, remove: bool):
        ResultGatherer(self.savedir, self.result_files, self.extract_opt, remove_files=remove)
        self.extract_and_save_convergence()

    def extract_and_save_convergence(self):
        """
        Parses the log files for each electrode and extracts energy convergence data.
        Saves a summary to convergence_matrix.log in the logs directory.
        """
        log_dir = self.savedir.parent / "logs"
        output_path = log_dir / "convergence_matrix.log"

        data = {}

        for electrode in self.result_files["cm"]:
            electrode_name = electrode[0]
            log_file = log_dir / f"ff_{electrode_name}.log"

            if not log_file.exists():
                continue

            data[electrode_name] = {"energy": [], "change": []}
            with open(log_file, "r") as f:
                for line in f:
                    if "Energy =" in line:
                        parts = line.strip().split("Energy =")[1]
                        energy_part = parts.split("(change =")[0].strip()
                        change_part = parts.split("(change =")[1].replace("%)", "").strip()
                        data[electrode_name]["energy"].append(float(energy_part))
                        data[electrode_name]["change"].append(float(change_part))

        electrodes = list(data.keys())
        n_iterations = max((len(data[e]["energy"]) for e in electrodes), default=0)
        if n_iterations == 0:
            return

        with open(output_path, "w") as f:
            
            f.write("ENERGY MATRIX\n")
            f.write(f"{'Iteration':<12}" + "".join(f"{e:<16}" for e in electrodes) + "\n")
            f.write("-" * (12 + 16 * len(electrodes)) + "\n")
            for i in range(n_iterations):
                f.write(f"{i+1:<12}")
                for e in electrodes:
                    val = data[e]["energy"][i] if i < len(data[e]["energy"]) else ""
                    f.write(f"{val:<16}")
                f.write("\n")

            f.write("\n")

            f.write("CHANGE MATRIX (%)\n")
            f.write(f"{'Iteration':<12}" + "".join(f"{e:<16}" for e in electrodes) + "\n")
            f.write("-" * (12 + 16 * len(electrodes)) + "\n")
            for i in range(n_iterations):
                f.write(f"{i+1:<12}")
                for e in electrodes:
                    val = data[e]["change"][i] if i < len(data[e]["change"]) else ""
                    f.write(f"{val:<16}")
                f.write("\n")

        print(f"Convergence matrix saved to {output_path}")
