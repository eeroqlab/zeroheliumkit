"""
edp.py

Generation of FreeFEM (.edp) scripts, one per electrode. Created by Niyaz B / January 10th, 2023.
"""

import os
import yaml
import numpy as np

from pathlib import Path

from ..physics.constants import rho, g, alpha
from .._workdir import resolve_config_path
from .heliumsurface import MESH_PLACEHOLDER
from .config import MeshAdaptationConfig, ExtractConfig, axis_ordering, config_quantity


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


def freefem_relpath(path: str | Path, workdir: str | Path) -> str:
    """
    Path of ``path`` relative to ``workdir``, written with forward slashes.

    FreeFEM scripts are run with ``workdir`` as their current directory, so every path written
    into a script is relative to it. The run folder can then be moved or reached through a
    symlink and its scripts still find their files. Symlinks are not resolved: an upstream
    folder reached through a symlink (a cached stage) is referenced through that symlink, as in
    the run's YAML, never as its target inside another run's folder. Forward slashes work on every platform and
    need no escaping inside FreeFEM string literals.

    Args:
        path (str | Path): The file to reference from a script.
        workdir (str | Path): The run folder the script is executed in.

    Returns:
        str: The relative path, e.g. ``"geo/device.msh"``.
    """
    return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(workdir))).as_posix()


class EDPpreparer():
    """
    Class for creating and running FreeFEM scripts.

    Args:
        config (str): filepath containing FreeFEM config yaml file. Its folder is the run folder:
            scripts go to ``edp/`` in it.
    """
    
    def __init__(self, config_file: str):

        with open(config_file, 'r') as file:
            self.config = yaml.safe_load(file)

        # the run folder is where the config is, also for pre-0.7.0 configs (GMSHmaker wrote
        # them into their 'savedir'), so the folder can be moved
        self.workdir = Path(config_file).parent
        self.meshfile = resolve_config_path(self.config["meshfile"], self.workdir)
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
        curvature = extract_cfg.get('curvature_config')
        script = curvature["script"]
        if "meshfile" in curvature:  # since 0.7.0 the mesh path is filled in here
            meshfile = resolve_config_path(curvature["meshfile"], self.workdir)
            script = script.replace(MESH_PLACEHOLDER, freefem_relpath(meshfile, self.workdir))
        code  = headerFrame("HELIUM CURVATURE")
        code += script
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
        path = freefem_relpath(self.meshfile, self.workdir)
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
