"""
config.py

Configuration of FreeFEM runs: what to extract (ExtractConfig), mesh adaptation
(MeshAdaptationConfig), and FFconfigurator, which adds them to the GMSHmaker config YAML.
"""

import re
import warnings
import yaml

from dataclasses import dataclass, asdict
from pathlib import Path

from .._workdir import check_overwrite, relative_posix, resolve_config_path


axis_ordering = {'xy':   'ax1,ax2,ax3',
                 'xz':   'ax1,ax3,ax2',
                 'yz':   'ax3,ax1,ax2'
}


config_quantity = {'phi': 'u',
                   'Ex': 'dx(u)',
                   'Ey': 'dy(u)',
                   'Ez': 'dz(u)'}


# Extract names become FreeFEM variables in the .edp scripts (``ofstream <name>(...)``), so they
# must be FreeFEM identifiers and must not be a name the scripts or FreeFEM already use.
FREEFEM_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9]*")
SCRIPT_NAMES = frozenset({  # declared by the scripts ZHK generates (edp.py)
    "Electro", "FunctionRegion", "Grad", "Th", "Vh", "Vh1", "u", "v", "i", "j", "m",
    "ax1", "ax2", "ax3", "n1", "n2", "n3", "xmin", "xmax", "ymin", "ymax", "zcoords",
    "numV", "electrodeid", "eps", "norm", "field", "dielectric", "charge", "cmextract",
    "bbxmin", "bbxmax", "bbymin", "bbymax", "bbzmin", "bbzmax", "domainSize", "hmin", "hmax",
    "errTarget", "nAdapt", "iter", "energy", "energyPrev", "energyFinal", "energyHistory",
    "relCh", "relChange", "relChangeFinal", "bulkHeliumLevels", "bulkHeliumLevelDispScales",
})
FREEFEM_WORDS = frozenset({  # FreeFEM keywords and built-ins
    "x", "y", "z", "N", "P", "pi", "label", "region", "nuTriangle", "nuEdge", "hTriangle",
    "lenEdge", "area", "volume", "dx", "dy", "dz", "int1d", "int2d", "int3d", "on", "plot",
    "if", "else", "for", "while", "break", "continue", "return", "end", "true", "false",
    "int", "real", "complex", "bool", "string", "func", "macro", "load", "include", "problem",
    "solve", "varf", "fespace", "mesh", "mesh3", "meshS", "meshL", "matrix", "ofstream",
    "ifstream", "cout", "cin", "endl", "exec", "version", "verbosity",
})


def check_freefem_name(name, what: str = "extract name") -> None:
    """Raises ValueError unless ``name`` can be a FreeFEM variable of the generated scripts."""
    if not isinstance(name, str) or not FREEFEM_IDENTIFIER.fullmatch(name):
        suggestion = re.sub(r"[^A-Za-z0-9]", "", str(name)).lstrip("0123456789")
        hint = f", e.g. {suggestion!r}" if suggestion else ""
        raise ValueError(f"{what} {name!r}: use letters and digits only, starting with a letter"
                         f"{hint} (it becomes a FreeFEM variable; FreeFEM rejects '_' and other "
                         f"characters with a syntax error)")
    if name in SCRIPT_NAMES or name in FREEFEM_WORDS:
        raise ValueError(f"{what} {name!r} is already a name in the FreeFEM scripts or in "
                         f"FreeFEM itself; choose another (e.g. {name + 'map'!r})")


def check_extract_names(extract_opt) -> None:
    """Checks the names of FFconfigurator's ``extract_opt`` (ExtractConfigs or dicts): valid, distinct."""
    entries = extract_opt if isinstance(extract_opt, list) else [extract_opt]
    names = [e.name if isinstance(e, ExtractConfig) else e.get("name") for e in entries]
    for name in names:
        check_freefem_name(name)
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"extract names must be distinct; repeated: {', '.join(repeated)}")


def check_dielectric_constants(constants, volumes) -> None:
    """
    Checks ``dielectric_constants`` against the mesh's physical volumes: every volume needs a
    number (the FreeFEM scripts sum ``eps * (region == id)`` over all of them, metal included).

    Raises ValueError for a missing volume or a non-numeric value; warns about names the mesh does
    not have (fine when one solver config serves several meshes, else usually a misspelling).
    """
    volumes = list(volumes or {})
    if not isinstance(constants, dict):
        raise ValueError(f"dielectric_constants must map volume names to numbers, got {constants!r}")
    unknown = [name for name in constants if name not in volumes]
    missing = [name for name in volumes if name not in constants]
    if missing:
        hint = f"; these names are not volumes of the mesh: {', '.join(map(str, unknown))}" if unknown else ""
        raise ValueError(f"dielectric_constants has no value for {', '.join(missing)} (the mesh's "
                         f"physical volumes: {', '.join(volumes)}; every volume needs one, metal "
                         f"included){hint}")
    bad = {k: v for k, v in constants.items()
           if isinstance(v, bool) or not isinstance(v, (int, float))}
    if bad:
        raise ValueError(f"dielectric_constants must be numbers: {bad}")
    if unknown:
        warnings.warn(f"dielectric_constants names {', '.join(map(str, unknown))}, which the mesh "
                      f"does not have (its physical volumes: {', '.join(volumes)}); ignored",
                      stacklevel=4)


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
        name (str): The name of the extract config: the results file is ``results/<name>.parquet``.
            Letters and digits only, starting with a letter (it becomes a FreeFEM variable), and
            not a name the FreeFEM scripts already use (e.g. ``u``, ``x``, ``eps``).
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
        check_freefem_name(self.name)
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

    With ``workdir``, writes ``<workdir>/freefem.yaml``: the mesh config merged with these
    settings, with the mesh file referenced relative to ``workdir``. The mesh folder is only
    read. Pass ``output_file`` to :class:`~zeroheliumkit.freefem.FreeFEM`.

    Without ``workdir`` (deprecated), merges the settings into ``config_file`` itself, and the
    FreeFEM run writes into the mesh folder.

    Args:
        config_file (str): Path to the mesh config yaml file written by GMSHmaker.
        dielectric_constants (dict): Relative permittivity of each physical volume of the mesh, by
            name; every volume needs one, metal included (e.g. ``{"DIELECTRIC": 11.7,
            "VACUUM": 1.0, "METAL": 1.0}``). Checked against the mesh before anything is written.
        ff_polynomial (int): Polynomial order for the FreeFEM script.
        extract_opt (list[ExtractConfig] | dict): List of ExtractConfig objects or a dictionary containing extraction options.
        msh_refinements (int): The number of iterations over which to refine the GMSH meshfile using TetGen.
            If no number is provided, will default to None and not iterate at all.
        adaptation_config (MeshAdaptationConfig): Configuration object for mesh adaptation settings.
            If None, no mesh adaptation is used. Default is None.
        workdir (str | Path): The FreeFEM run folder. May be the mesh folder itself.
        overwrite (bool): Write over an existing ``freefem.yaml`` in ``workdir``. Default is False.

    Attributes:
        output_file (Path): The config file written.
    """
    config_file: str
    dielectric_constants: dict
    ff_polynomial: int
    extract_opt: list[ExtractConfig, dict] | dict | ExtractConfig
    msh_refinements: int = None
    adaptation_config: MeshAdaptationConfig = None
    workdir: str | Path = None
    overwrite: bool = False

    def __post_init__(self):
        check_extract_names(self.extract_opt)  # before anything is written
        with open(self.config_file, 'r') as file:
            gmsh_config = yaml.safe_load(file)

        if 'physicalVolumes' in gmsh_config:  # before anything is written
            check_dielectric_constants(self.dielectric_constants, gmsh_config['physicalVolumes'])

        mesh_dir = Path(self.config_file).parent
        if 'versions' in gmsh_config:  # the record of the mesh step, kept under its own name
            gmsh_config['mesh_versions'] = gmsh_config.pop('versions')
        if self.workdir is None:
            warnings.warn("FFconfigurator without workdir= rewrites the mesh config in place and the "
                          "FreeFEM run then writes into the mesh folder. Pass workdir= to keep the "
                          "run in its own folder; the in-place mode will be removed in the next release.",
                          FutureWarning, stacklevel=3)
            self.output_file = Path(self.config_file)
            # 'savedir' marks a config of the single-folder flow (see FreeFEM's overwrite)
            gmsh_config.setdefault('savedir', str(mesh_dir))
        else:
            workdir = Path(self.workdir)
            self.output_file = workdir / "freefem.yaml"
            check_overwrite([self.output_file], self.overwrite)
            workdir.mkdir(parents=True, exist_ok=True)
            gmsh_config.pop('savedir', None)
            meshfile = resolve_config_path(gmsh_config['meshfile'], mesh_dir)
            gmsh_config['meshfile'] = relative_posix(meshfile, workdir)
            gmsh_config['meshconfig'] = relative_posix(self.config_file, workdir)  # record only

        with open(self.output_file, 'w') as file:
            mergeddict = gmsh_config | {k: v for k, v in self.__dict__.items()
                                        if k not in ('workdir', 'overwrite', 'output_file')}
            if isinstance(self.extract_opt, list):
                mergeddict["extract_opt"] = [asdict(e) if isinstance(e, ExtractConfig) else e for e in self.extract_opt]
            elif isinstance(self.extract_opt, ExtractConfig):
                mergeddict["extract_opt"] = [asdict(self.extract_opt)]
            elif isinstance(self.extract_opt, dict):
                mergeddict["extract_opt"] = [self.extract_opt]

            del mergeddict["config_file"]

            # helium surface mesh of a curvature config: relative to this YAML's folder, like meshfile
            out_dir = self.output_file.parent
            for i, extract in enumerate(mergeddict["extract_opt"]):
                curvature = extract.get("curvature_config")
                if curvature and "meshfile" in curvature:
                    curvature = dict(curvature, meshfile=relative_posix(curvature["meshfile"], out_dir))
                    mergeddict["extract_opt"][i] = dict(extract, curvature_config=curvature)

            if isinstance(self.adaptation_config, MeshAdaptationConfig):
                mergeddict['adaptation_config'] = asdict(self.adaptation_config)
            yaml.safe_dump(mergeddict, file, sort_keys=False, indent=3)
