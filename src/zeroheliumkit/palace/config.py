"""
config.py

Palace configs are plain dicts (or YAML) laid out exactly like Palace's JSON config file; see
https://awslabs.github.io/palace/stable/config/config/. This module adds what ZHK knows about
the mesh:

- ``palace_groups``: the physical group names and numbers of a mesh.
- ``check_palace``: physical group names in ``Attributes`` replaced by their numbers, and the
  config checked against the mesh and against the JSON Schema of the installed Palace.
- ``palace_template``: commented starting configs for the common problem types.
- ``write_palace_schema``: a copy of Palace's schema for editor autocompletion in YAML files.

In ``Attributes`` (and ``DonorAttributes``/``ReceiverAttributes``) a physical group can be given
by name or by number. Under ``Domains`` names refer to volumes, under ``Boundaries`` to surfaces.
"""

import copy
import json
import shutil
import warnings
from pathlib import Path

import yaml

from .._steps import find_mesh_config, plain
from .._workdir import resolve_config_path
from .runner import palace_executable

SECTIONS = ("Problem", "Model", "Domains", "Boundaries", "Solver")
GROUP_DIM = {"Domains": 3, "Boundaries": 2}
GROUP_KIND = {3: "volume", 2: "surface"}
PROBLEM_TYPES = ("Eigenmode", "Driven", "Transient", "Electrostatic", "Magnetostatic")


class PalaceConfigError(ValueError):
    """A Palace config has problems; the message lists each with its place in the config."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem{'s' * (len(problems) != 1)} in the Palace "
                         "config:\n" + "\n".join(f"  {p}" for p in problems))


# ------------------------------------------------------------------ mesh and physical groups

def mesh_file(mesh: str | Path) -> tuple[Path, Path | None]:
    """
    The mesh file and its config YAML (None for a bare mesh file) from a mesh folder (written
    by build_mesh / GMSHmaker), its YAML, or a ``.msh`` file.
    """
    mesh = Path(mesh)
    if mesh.is_file() and mesh.suffix != ".yaml":
        return mesh, None
    config_file = find_mesh_config(mesh)
    meshfile = yaml.safe_load(config_file.read_text())["meshfile"]
    return resolve_config_path(meshfile, config_file.parent), config_file


def read_physical_names(msh: str | Path) -> list[tuple[int, int, str]]:
    """``(dimension, number, name)`` of each named physical group in a Gmsh ``.msh`` file."""
    groups = []
    with open(msh, "rb") as f:
        for raw in f:
            line = raw.strip()
            if line == b"$PhysicalNames":
                count = int(f.readline())
                for _ in range(count):
                    dim, tag, name = f.readline().decode().strip().split(maxsplit=2)
                    groups.append((int(dim), int(tag), name.strip('"')))
                break
            if line in (b"$Entities", b"$Nodes"):  # $PhysicalNames comes before these
                break
    return groups


def palace_groups(mesh: str | Path) -> dict:
    """
    The physical groups of a mesh that Palace configs can refer to.

    Args:
        mesh (str | Path): A mesh folder (from build_mesh / GMSHmaker), its YAML, or a ``.msh``.

    Returns:
        dict: ``{"volumes": {name: number}, "surfaces": {name: number}}``. Volumes are used
        under ``Domains``, surfaces under ``Boundaries``.
    """
    meshfile, _ = mesh_file(mesh)
    groups = {"volumes": {}, "surfaces": {}}
    for dim, tag, name in read_physical_names(meshfile):
        if dim in GROUP_KIND:
            groups[GROUP_KIND[dim] + "s"][name] = tag
    return groups


def _path(keys) -> str:
    out = ""
    for k in keys:
        out += f"[{k}]" if isinstance(k, int) else (f".{k}" if out else str(k))
    return out


def resolve_attributes(config: dict, groups: dict) -> tuple[dict, list[str]]:
    """
    A copy of ``config`` with group names in ``*Attributes`` lists replaced by their numbers,
    and the problems found (unknown names, numbers that are not in the mesh, wrong dimension).
    """
    config = copy.deepcopy(config)
    problems = []

    def visit(node, keys, dim):
        if isinstance(node, dict):
            for k, v in node.items():
                if k.endswith("Attributes") and isinstance(v, list):
                    node[k] = [resolve(item, keys + [k, i], dim) for i, item in enumerate(v)]
                else:
                    visit(v, keys + [k], dim)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                visit(v, keys + [i], dim)

    def resolve(item, keys, dim):
        kind = GROUP_KIND[dim]
        known = groups[kind + "s"]
        other = groups[GROUP_KIND[5 - dim] + "s"]
        if isinstance(item, str):
            if item in known:
                return known[item]
            hint = (f"; '{item}' is a {GROUP_KIND[5 - dim]}" if item in other else "")
            problems.append(f"{_path(keys)}: '{item}' is not a {kind} in the mesh{hint} "
                            f"({kind}s: {', '.join(known) or 'none'})")
        elif isinstance(item, int) and not isinstance(item, bool):
            if item in known.values():
                return item
            problems.append(f"{_path(keys)}: no {kind} with number {item} in the mesh "
                            f"({kind}s: {', '.join(f'{n}={t}' for n, t in known.items()) or 'none'})")
        else:
            problems.append(f"{_path(keys)}: {item!r} is not a group name or number")
        return item

    for section, dim in GROUP_DIM.items():
        if section in config:
            visit(config[section], [section], dim)
    return config, problems


# ------------------------------------------------------------------ JSON Schema of Palace

def palace_schema_dir(executable: str | Path = None) -> Path | None:
    """The ``schema`` folder of the Palace installation (None if it has none)."""
    folder = palace_executable(executable).resolve().parent / "schema"
    return folder if (folder / "config-schema.json").is_file() else None


def schema_problems(config: dict, schema_dir: Path) -> list[str]:
    """Problems found by checking ``config`` against Palace's JSON Schema, section by section."""
    from jsonschema import Draft202012Validator

    top = json.loads((schema_dir / "config-schema.json").read_text())
    problems = [f"{k}: unknown section (sections: {', '.join(top['properties'])})"
                for k in config if k not in top["properties"]]
    problems += [f"{k}: missing section" for k in top.get("required", []) if k not in config]
    for section, ref in top["properties"].items():
        if section not in config:
            continue
        schema = json.loads((schema_dir / ref["$ref"]).read_text())
        for err in sorted(Draft202012Validator(schema).iter_errors(config[section]),
                          key=lambda e: list(map(str, e.absolute_path))):
            keys = [section, *err.absolute_path]
            if err.validator == "additionalProperties":
                fields = list(err.schema.get("properties", {}))
                for extra in sorted(set(err.instance) - set(fields)):
                    problems.append(f"{_path(keys + [extra])}: unknown field "
                                    f"({_path(keys)} fields: {', '.join(fields)})")
            else:
                problems.append(f"{_path(keys)}: {err.message}")
    return problems


def extra_problems(config: dict) -> list[str]:
    """Checks the schema cannot express."""
    problems = []
    kind = config.get("Problem", {}).get("Type")
    solver = config.get("Solver", {})
    if kind in PROBLEM_TYPES and isinstance(solver, dict) and kind not in solver:
        problems.append(f"Solver: Problem.Type is {kind}, so Solver needs the '{kind}' block "
                        f"(found: {', '.join(k for k in solver if k in PROBLEM_TYPES) or 'none'})")
    return problems


def check_palace(config: dict, mesh: str | Path, executable: str | Path = None) -> dict:
    """
    Checks a Palace config against a mesh and the installed Palace, and returns it ready for
    Palace: group names replaced by numbers, ``Model.Mesh`` set to the mesh file (absolute) and
    ``Problem.Output`` to ``"postpro"``. Keys starting with ``_`` are dropped. ``solve_palace``
    calls this before every run.

    Checks: group names and numbers exist in the mesh with the right dimension, the config
    follows the JSON Schema of the installed Palace (field names, types, allowed values; skipped
    with a warning if Palace or ``jsonschema`` is not installed), and ``Solver`` has the block
    that ``Problem.Type`` needs.

    Args:
        config (dict): The Palace config; a dict, YAML file path or OmegaConf config.
        mesh (str | Path): A mesh folder (from build_mesh / GMSHmaker), its YAML, or a ``.msh``.
        executable (str | Path): The ``palace`` script or its folder, for its schema. Defaults
            to detect_palace().

    Raises:
        PalaceConfigError: listing every problem found, each with its place in the config.
    """
    config = load_config(config)
    meshfile, _ = mesh_file(mesh)
    for section, key, value in (("Model", "Mesh", str(Path(meshfile).resolve())),
                                ("Problem", "Output", "postpro")):
        part = config.setdefault(section, {})
        if isinstance(part, dict):
            if key in part and part[key] != value:
                warnings.warn(f"{section}.{key} is set by ZHK; the value in the config is "
                              f"ignored", stacklevel=2)
            part[key] = value

    config, problems = resolve_attributes(config, palace_groups(meshfile))
    try:
        schema_dir = palace_schema_dir(executable)
        import jsonschema  # noqa: F401
    except (ImportError, FileNotFoundError) as exc:
        schema_dir = None
        reason = exc
    else:
        reason = "the Palace installation has no schema folder"
    if schema_dir is None:
        warnings.warn(f"Palace config not checked against Palace's schema ({reason})",
                      stacklevel=2)
    else:
        reported = {p.split(": ", 1)[0] for p in problems}  # group names not found: once is enough
        problems += [p for p in schema_problems(config, schema_dir)
                     if p.split(": ", 1)[0] not in reported]
    problems += extra_problems(config)
    if problems:
        raise PalaceConfigError(problems)
    return config


def load_config(config) -> dict:
    """A plain dict from a dict, an OmegaConf config or a YAML/JSON file; ``_`` keys dropped."""
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).read_text())
    return {k: v for k, v in plain(config).items() if not str(k).startswith("_")}


# ------------------------------------------------------------------ templates and schema copy

TEMPLATES = {
"eigenmode": """\
# Palace eigenmode run: resonance frequencies, Q factors and energy participation.
# Reference: https://awslabs.github.io/palace/stable/config/config/
# Group names come from palace_groups(mesh): volumes under Domains, surfaces under Boundaries.
# Model.Mesh and Problem.Output are filled in by solve_palace().
Problem:
  Type: Eigenmode
  Verbose: 2
Model:
  L0: 1.0e-6                       # mesh length unit in metres (ZHK designs are in um)
Domains:
  Materials:                       # one entry per volume
    - {Attributes: [VACUUM], Permittivity: 1.0}
    - {Attributes: [DIELECTRIC], Permittivity: 11.45, LossTan: 1.0e-6}
  Postprocessing:
    Energy:                        # energy participation of these volumes -> p_elec_<name>_<mode>
      - {Index: 1, Attributes: [DIELECTRIC]}
Boundaries:
  PEC: {Attributes: [METAL]}       # perfect conductors (the metal surfaces)
  LumpedPort:                      # optional; gives Q_ext and kappa_ext per mode
    - Index: 1
      R: 50.0                      # ohm
      Elements:                    # the port's two surfaces and the direction across each
        - {Attributes: ["port1+"], Direction: "+Y"}
        - {Attributes: ["port1-"], Direction: "-Y"}
Solver:
  Order: 2                         # finite element order; 2 is a good default
  Eigenmode:
    N: 4                           # number of modes
    Target: 6.0                    # GHz; modes above this frequency are found
    Tol: 1.0e-8
    Save: 2                        # modes written for ParaView (0: none)
  Linear: {Type: Default, Tol: 1.0e-8, MaxIts: 200}
""",
"driven": """\
# Palace driven (frequency sweep) run: S-parameters at the lumped ports.
# Reference: https://awslabs.github.io/palace/stable/config/config/
# Group names come from palace_groups(mesh): volumes under Domains, surfaces under Boundaries.
# Model.Mesh and Problem.Output are filled in by solve_palace().
Problem:
  Type: Driven
  Verbose: 2
Model:
  L0: 1.0e-6                       # mesh length unit in metres (ZHK designs are in um)
Domains:
  Materials:                       # one entry per volume
    - {Attributes: [VACUUM], Permittivity: 1.0}
    - {Attributes: [DIELECTRIC], Permittivity: 11.45, LossTan: 1.0e-6}
Boundaries:
  PEC: {Attributes: [METAL]}       # perfect conductors (the metal surfaces)
  LumpedPort:
    - Index: 1
      R: 50.0                      # ohm
      Excitation: true             # the port that is driven
      Elements:                    # the port's two surfaces and the direction across each
        - {Attributes: ["port1+"], Direction: "+Y"}
        - {Attributes: ["port1-"], Direction: "-Y"}
    - Index: 2
      R: 50.0
      Elements:
        - {Attributes: ["port2+"], Direction: "+Y"}
        - {Attributes: ["port2-"], Direction: "-Y"}
Solver:
  Order: 2                         # finite element order; 2 is a good default
  Driven:
    MinFreq: 5.0                   # GHz
    MaxFreq: 7.0                   # GHz
    FreqStep: 0.01                 # GHz
    SaveStep: 0                    # write fields for ParaView every n steps (0: none)
    AdaptiveTol: 1.0e-3            # adaptive fast sweep; remove for a plain sweep
  Linear: {Type: Default, Tol: 1.0e-8, MaxIts: 200}
""",
}


def palace_template(kind: str, path: str | Path = None) -> dict:
    """
    A commented starting config. Replace the group names with those of your mesh
    (``palace_groups``) and adjust the values.

    Args:
        kind (str): ``"eigenmode"`` or ``"driven"``.
        path (str | Path, optional): Also write the commented YAML here (not overwritten if it
            exists).

    Returns:
        dict: The template as a plain dict.
    """
    if kind not in TEMPLATES:
        raise ValueError(f"unknown template '{kind}'; choose from {sorted(TEMPLATES)}")
    if path is not None:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} exists already")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TEMPLATES[kind])
    return yaml.safe_load(TEMPLATES[kind])


def write_palace_schema(directory: str | Path, executable: str | Path = None) -> Path:
    """
    Copies the installed Palace's JSON Schema into ``<directory>/palace-schema``, changed so
    that group names are accepted in ``Attributes`` and ``Model.Mesh`` may be left out. Point a
    YAML file at it for autocompletion and checks in editors that support JSON Schema (e.g. VS
    Code with the YAML extension) by starting the file with::

        # yaml-language-server: $schema=palace-schema/config-schema.json

    Returns:
        Path: The copied ``config-schema.json``.
    """
    source = palace_schema_dir(executable)
    if source is None:
        raise FileNotFoundError("the Palace installation has no schema folder")
    target = Path(directory) / "palace-schema"
    shutil.copytree(source, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.jl"))
    for file in (target / "config").glob("*.json"):
        schema = json.loads(file.read_text())
        for name, definition in schema.get("$defs", {}).items():
            if name.endswith("Attributes") and definition.get("items") == {"type": "integer"}:
                definition["items"] = {"type": ["integer", "string"]}
        if file.name == "model.json":
            schema["required"] = [r for r in schema.get("required", []) if r != "Mesh"]
        file.write_text(json.dumps(schema, indent=2))
    return target / "config-schema.json"
