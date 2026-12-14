"""
builders.py

Design builders given by name, and the fingerprint of the files a design depends on.

A builder is ``"package.module:function"`` or ``"path/to/design.py:function"`` (the last ``:``
splits, so Windows drive letters work). A relative file path is resolved against the project
root when one is given (``root=``, the ``_root`` config key), otherwise against the current
directory.

Loading a builder file:

- the file gets a module name of its own (``zhk_builder_<hash>_<stem>``), so every design's
  ``design.py`` stays apart, and it is loaded afresh on every call;
- while it runs, its folder and then the root are on ``sys.path``, each added only if it is not
  there already and afterwards only what was added is removed;
- modules next to it (``from helpers import ...``) are its own: same-named modules of another
  design are set aside while it runs, and its own are taken out of ``sys.modules`` afterwards.
  Import them at the top of the file: an import inside the builder function, run later, does not
  see the builder's folder (project packages under the root, such as ``components``, do when the
  root stays on ``sys.path``, as simflow keeps it).

The fingerprint (``design_fingerprint``) hashes, without importing or building anything:

- the builder's folder: every ``*.py`` file in it (a design folder holds its helpers), or a
  module builder's own file;
- every project file the builder imports, directly or through other project files (see
  ``imported_files``), keyed ``root:<path relative to the root>``;
- a pickle design's file;
- ``fingerprint_files``: data files the builder reads, relative to the builder's (or pickle's)
  folder, or absolute; an entry starting with ``root:`` is relative to the project root (keyed
  ``root:<path>``). Glob patterns (``*``, ``?``, ``**`` for any depth) are expanded and sorted;
  folders are left out. An entry that matches no file is an error.

Files in the builder's folder are keyed by their path relative to it, so a project gives the same
fingerprint wherever it is.
"""

import ast
import contextlib
import glob
import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from .._steps import plain

PACKAGE_DIR = Path(os.path.abspath(Path(__file__).parent.parent))   # zeroheliumkit itself
INSTALL_DIRS = {"site-packages", "dist-packages"}
ROOT_KEY = "root:"


# ---------------------------------------------------------------------- paths

def root_dir(root: str | Path | None = None) -> Path:
    """The project root as an absolute path: ``root``, or the current directory (not resolved)."""
    return Path(os.path.abspath(Path(root).expanduser() if root is not None else os.getcwd()))


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    """``path`` made absolute: as given if absolute, else relative to the root (symlinks kept)."""
    path = Path(path).expanduser()
    return Path(os.path.abspath(path if path.is_absolute() else root_dir(root) / path))


def relative_to(path: Path, base: Path) -> str | None:
    """``path`` relative to ``base`` (posix), or None if it is not inside it."""
    try:
        rel = os.path.relpath(path, base)
    except ValueError:  # another drive on Windows
        return None
    return None if rel == ".." or rel.startswith(".." + os.sep) else Path(rel).as_posix()


@contextlib.contextmanager
def on_sys_path(*folders: Path):
    """
    ``folders`` on ``sys.path``, in this order before what is there: each added only if it is
    not already on it, and afterwards only what was added is removed (a root the caller keeps on
    ``sys.path`` stays).
    """
    added = []
    position = 0
    for folder in folders:
        entry = str(folder)
        if entry in sys.path:
            continue
        sys.path.insert(position, entry)
        added.append(entry)
        position += 1
    try:
        yield
    finally:
        for entry in added:
            try:
                sys.path.remove(entry)
            except ValueError:
                pass


# ---------------------------------------------------------------------- builders

def split_builder(spec: str) -> tuple[str, str, bool]:
    """``(module or file, function, is_file)`` of a builder spec: ``"package.module:function"``
    or ``"path/to/file.py:function"`` (the last ``:`` splits, so Windows drive letters work)."""
    if not isinstance(spec, str):
        raise ValueError(f"builder must be a string, got {spec!r}")
    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(f"builder must look like 'package.module:function' or "
                         f"'path/to/file.py:function', got {spec!r}")
    return target, attr, target.endswith(".py")


def load_builder_file(path: str | Path, root: str | Path | None = None):
    """
    A fresh module from the Python file ``path`` (see the module docstring). ``root``, when
    given, is on ``sys.path`` after the file's folder while it runs.
    """
    path = Path(os.path.abspath(path))
    if not path.is_file():
        raise FileNotFoundError(f"builder file not found: {path}")
    folder = path.parent
    local = {p.stem for p in folder.glob("*.py")} | {
        p.parent.name for p in folder.glob("*/__init__.py")}
    local.discard("__init__")

    def is_local(module_name: str) -> bool:
        return module_name.partition(".")[0] in local

    name = f"zhk_builder_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    set_aside = {k: sys.modules.pop(k) for k in list(sys.modules) if is_local(k)}
    sys.modules[name] = module  # dataclasses, pickling and relative lookups need it registered
    folders = [folder] + ([root_dir(root)] if root is not None else [])
    try:
        with on_sys_path(*folders):
            spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        for k in [k for k in sys.modules if is_local(k)]:
            del sys.modules[k]
        sys.modules.update(set_aside)
    return module


def import_builder(spec: str, root: str | Path | None = None):
    """
    The function named by ``"package.module:function"`` or ``"path/to/file.py:function"``
    (``function`` may be dotted). A file is loaded afresh on every call (edits are picked up); a
    relative file path is relative to ``root``, else the current directory. With ``root``, a
    module is imported with the root on ``sys.path``.
    """
    target, attr, is_file = split_builder(spec)
    try:
        if is_file:
            obj = load_builder_file(resolve_path(target, root), root)
        else:
            with on_sys_path(*([root_dir(root)] if root is not None else [])):
                obj = importlib.import_module(target)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ImportError(f"builder {spec!r}: could not load {target!r}: "
                          f"{type(exc).__name__}: {exc}") from exc
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise AttributeError(f"builder {spec!r}: {target!r} has no {attr!r}") from None
    if not callable(obj):
        raise TypeError(f"builder {spec!r} is not callable")
    return obj


def builder_source(spec: str, root: str | Path | None = None) -> Path:
    """
    The source file of a builder, found without importing it: the file itself, a module under
    the root, or else the module's file from ``importlib.util.find_spec`` (which imports the
    parent packages of a dotted name, but not the module itself).
    """
    target, _, is_file = split_builder(spec)
    if is_file:
        path = resolve_path(target, root)
        if not path.is_file():
            raise FileNotFoundError(f"builder file not found: {path}")
        return path
    files = module_files(target, [root_dir(root)])
    if files:
        return files[-1]
    with on_sys_path(*([root_dir(root)] if root is not None else [])):
        found = importlib.util.find_spec(target)
    if found is None or not found.origin or not Path(found.origin).is_file():
        raise ValueError(f"builder {spec!r}: no source file found for module {target!r}")
    return Path(os.path.abspath(found.origin))


# ---------------------------------------------------------------------- the import follower

def _walk(base: Path, parts: list[str]) -> list[Path] | None:
    """
    The files of module ``parts`` under folder ``base``, as Python's path finder looks for them:
    each parent package's ``__init__.py`` (if any), then the module's ``__init__.py`` or ``.py``.
    None if the top-level name is not in ``base``. A namespace package (a folder without
    ``__init__.py``) contributes no file of its own.
    """
    files, folder = [], base
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        package, module = folder / part, folder / f"{part}.py"
        if (package / "__init__.py").is_file():
            files.append(package / "__init__.py")
            folder = package
        elif module.is_file() and last:
            files.append(module)
        elif module.is_file():  # a module, not a package: a.b with a.py cannot be imported
            return files
        elif package.is_dir():
            folder = package
        else:
            return None if i == 0 else files
    return files


def module_files(name: str, search: list[Path]) -> list[Path] | None:
    """
    The files of module ``name`` (dotted) in the first folder of ``search`` that has its
    top-level name, or None if none has it (the standard library, installed packages).
    """
    parts = name.split(".")
    for base in search:
        files = _walk(base, parts)
        if files is not None:
            return files
    return None


def is_installed(path: Path, base: Path) -> bool:
    """
    A file of ZHK itself (also through a symlink) or of an installed package below the search
    folder ``base`` (a ``site-packages``/``dist-packages`` folder under it): never part of a
    project's fingerprint. A project that itself lies in such a folder is not excluded.
    """
    if relative_to(path.resolve(), PACKAGE_DIR.resolve()) is not None:
        return True
    below = relative_to(path, base)
    return below is not None and any(part in INSTALL_DIRS for part in below.split("/"))


def _imports(path: Path) -> list[tuple[int, str | None, list[str]]]:
    """``(level, module, names)`` of every import statement anywhere in a file."""
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, OSError):
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(0, alias.name, []) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module, [a.name for a in node.names if a.name != "*"]))
    return found


def _files_of_import(path: Path, level: int, module: str | None, names: list[str],
                     search: list[Path]) -> list[Path]:
    """The files one import statement in ``path`` brings in."""
    if level:  # relative: from the importing file's package
        base = path.parent
        for _ in range(level - 1):
            base = base.parent
        parts = module.split(".") if module else []
        files = (_walk(base, parts) or []) if parts else []
        target = base.joinpath(*parts)
        for name in names:  # from . import b / from .a import b: b may be a submodule
            files += _walk(target, [name]) or []
        return files
    files = module_files(module, search) or []
    for name in names:  # from a import c: c may be a submodule
        files += module_files(f"{module}.{name}", search) or []
    return files


def imported_files(start: Path, search: list[Path]) -> list[Path]:
    """
    Every project file ``start`` imports, directly or through other project files, found from
    the source alone (``ast``; nothing is imported):

    - every ``import a.b``, ``from a.b import c`` and relative import anywhere in a file, inside
      functions, ``try`` blocks and ``if TYPE_CHECKING`` included;
    - ``a.b`` is looked up in the folders of ``search``, in order, as ``a/b.py`` or
      ``a/b/__init__.py``, with the ``__init__.py`` of each parent package; ``from a import c``
      also brings in ``a/c.py`` or ``a/c/__init__.py`` if ``c`` is a submodule;
    - relative imports are resolved against the importing file's folder;
    - names not found in ``search`` (the standard library, installed packages) are left out, and
      so are ZHK's own files (also through a symlink) and files in a ``site-packages`` or
      ``dist-packages`` folder below a search folder;
    - every file found is followed in turn, each once (import cycles end).

    Not seen: imports with computed names (``importlib.import_module(name)``, ``__import__``),
    compiled extension modules, and data files the code reads (list those in
    ``fingerprint_files``). Returns the files in the order found, without ``start``.
    """
    start = Path(os.path.abspath(start))
    seen, order, todo = {start}, [], [start]
    while todo:
        path = todo.pop(0)
        for level, module, names in _imports(path):
            for found in _files_of_import(path, level, module, names, search):
                found = Path(os.path.abspath(found))
                if found in seen:
                    continue
                base = next((b for b in search if relative_to(found, b) is not None), None)
                if base is None or is_installed(found, base):
                    continue
                seen.add(found)
                order.append(found)
                todo.append(found)
    return order


# ---------------------------------------------------------------------- the fingerprint

def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_fingerprint_entry(entry: str, base: Path, root: Path) -> list[Path]:
    """
    The files of one ``fingerprint_files`` entry, as absolute paths: relative to ``base`` (the
    builder's or pickle's folder), to ``root`` with a ``root:`` prefix, or absolute. Glob
    patterns are expanded (``**``: any depth) and sorted, folders left out.

    Raises:
        FileNotFoundError: if the entry names no file or its pattern matches none.
    """
    in_root = entry.startswith(ROOT_KEY)
    rel = entry[len(ROOT_KEY):] if in_root else entry
    pattern = Path(rel).expanduser()
    pattern = pattern if pattern.is_absolute() else (root if in_root else base) / pattern
    pattern = os.path.abspath(pattern)
    if glob.has_magic(pattern):
        found = sorted(Path(p) for p in glob.glob(pattern, recursive=True) if os.path.isfile(p))
        if not found:
            raise FileNotFoundError(f"fingerprint_files: {entry!r} matches no file "
                                    f"(pattern {pattern})")
        return found
    if not os.path.isfile(pattern):
        raise FileNotFoundError(f"fingerprint_files: {entry!r} not found (looked at {pattern})")
    return [Path(pattern)]


def fingerprint_entries(config: Mapping) -> dict[str, str]:
    """``{file key: sha256}`` of every file ``design_fingerprint`` covers (see there), sorted."""
    everything = plain(config)
    root = everything.get("_root")
    cfg = {k: v for k, v in everything.items() if not str(k).startswith("_")}
    if ("builder" in cfg) == ("pickle" in cfg):
        raise ValueError("the design config needs exactly one of 'builder' or 'pickle'")
    root_path = root_dir(root)
    files: list[Path] = []
    if "builder" in cfg:
        source = builder_source(cfg["builder"], root)
        base = source.parent
        if split_builder(cfg["builder"])[2]:  # a design folder: all its Python files
            files += sorted(p for p in base.glob("*.py") if p.is_file())
        else:  # a module in a package: the module's file
            files.append(source)
        files += imported_files(source, [base, root_path])
    else:
        pickle_file = resolve_path(cfg["pickle"], root)
        if not pickle_file.is_file():
            raise FileNotFoundError(f"design pickle not found: {pickle_file}")
        base = pickle_file.parent
        files.append(pickle_file)
    extra = cfg.get("fingerprint_files") or []
    if isinstance(extra, (str, Path)):
        extra = [extra]
    from_root: set[Path] = set()  # 'root:' entries are keyed by the root, not the builder folder
    for item in extra:
        files_of_item = expand_fingerprint_entry(str(item), base, root_path)
        if str(item).startswith(ROOT_KEY):
            from_root.update(files_of_item)
        files += files_of_item

    entries = {}
    for path in files:
        path = Path(os.path.abspath(path))
        key = None if path in from_root else relative_to(path, base)
        if key is None:
            in_root = relative_to(path, root_path)
            key = ROOT_KEY + in_root if in_root is not None else path.as_posix()
        entries[key] = file_sha256(path)
    return dict(sorted(entries.items()))


def design_fingerprint(config: Mapping) -> str:
    """
    SHA-256 over the files a design config depends on beyond the config itself, for a pipeline
    tool's cache key: the builder's folder (or module file), the project files it imports, a
    pickle, and ``fingerprint_files`` (see the module docstring). It reads and hashes files; it
    never builds or imports the design.

    Files are keyed by their path relative to the builder's (or pickle's) folder, and imported
    project files by ``root:<path relative to the root>`` (the ``_root`` key, else the current
    directory), so the fingerprint does not change when the project is moved. ``params`` and
    ``_`` keys are not included: the tool hashes the config itself.
    """
    h = hashlib.sha256()
    for name, digest in fingerprint_entries(config).items():
        h.update(f"{name}\0{digest}\n".encode())
    return h.hexdigest()
