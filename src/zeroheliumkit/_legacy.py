"""
Pre-0.6.2 names, kept working for one release with a FutureWarning.

- Old module paths (``zeroheliumkit.src``, ``zeroheliumkit.fem``, ``zeroheliumkit.helpers`` and
  their submodules) are aliases of the new modules. Old notebooks keep running, and ``.pickle``
  designs saved before 0.6.2, which reference classes by their old module path, still load.
- Renamed classes and keyword arguments are accepted under their old names.

FutureWarning (not DeprecationWarning) is used so the warnings show up in notebooks.

To drop the old names: delete this file, the ``install()`` call in ``zeroheliumkit/__init__.py``
and the uses of ``renamed_kwargs`` / ``renamed_attribute``.
"""

import functools
import importlib
import importlib.abc
import importlib.machinery
import sys
import types
import warnings

# old module -> new module. Old submodules not listed here map by prefix (src. -> design.).
MODULES = {
    "zeroheliumkit.src": "zeroheliumkit.design",
    "zeroheliumkit.helpers": "zeroheliumkit.physics",
    "zeroheliumkit.fem.gmsher": "zeroheliumkit.mesh.builder",
    "zeroheliumkit.fem.gmsh_session": "zeroheliumkit.mesh.session",
    "zeroheliumkit.fem.freefemer": "zeroheliumkit.freefem.freefemer",
    "zeroheliumkit.fem.fieldreader": "zeroheliumkit.freefem.fieldreader",
    "zeroheliumkit.fem.heliumsurface": "zeroheliumkit.freefem.heliumsurface",
    "zeroheliumkit.fem.palacer": "zeroheliumkit.palace.palacer",
}
# zeroheliumkit.fem itself combined these two packages
FEM_PACKAGES = ("zeroheliumkit.mesh", "zeroheliumkit.freefem")
LEGACY_PACKAGE_NAMES = ("src", "fem", "helpers")


def warn_renamed(old: str, new: str, stacklevel: int = 3):
    warnings.warn(f"'{old}' was renamed to '{new}'; the old name will be removed in the next release.",
                  FutureWarning, stacklevel=stacklevel)


def new_module_name(old: str) -> str | None:
    """The new module for a pre-0.6.2 module path, or None if ``old`` is not one."""
    if old in MODULES:
        return MODULES[old]
    for old_pkg in ("zeroheliumkit.src", "zeroheliumkit.helpers"):
        if old.startswith(old_pkg + "."):
            return MODULES[old_pkg] + old[len(old_pkg):]
    return None


def _make_fem_package() -> types.ModuleType:
    module = types.ModuleType("zeroheliumkit.fem", "Pre-0.6.2 alias of zeroheliumkit.mesh + zeroheliumkit.freefem")
    module.__path__ = []  # a package, so the old submodules can be imported below it
    module.__all__ = []
    for name in FEM_PACKAGES:
        package = importlib.import_module(name)
        for attr in package.__all__:
            setattr(module, attr, getattr(package, attr))
        module.__all__ += package.__all__
    module.__getattr__ = _fem_renamed_attribute
    return module


# names zeroheliumkit.fem exported that were renamed since -> (new package, new name)
FEM_RENAMED = {"PMCSetting": ("zeroheliumkit.mesh", "PMCSettings")}


def _fem_renamed_attribute(name):
    if name in FEM_RENAMED:
        package, new = FEM_RENAMED[name]
        warn_renamed(f"zeroheliumkit.fem.{name}", f"{package}.{new}")
        return getattr(importlib.import_module(package), new)
    raise AttributeError(f"module 'zeroheliumkit.fem' has no attribute {name!r}")


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, new: str | None):
        self.new = new

    def create_module(self, spec):
        # stacklevel 3 = the importing line: warnings skips the importlib bootstrap frames
        warn_renamed(spec.name, self.new or " + ".join(FEM_PACKAGES), stacklevel=3)
        if self.new is None:
            return _make_fem_package()
        return importlib.import_module(self.new)

    def exec_module(self, module):
        pass  # the module is already fully imported


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "zeroheliumkit.fem":
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader(None), is_package=True)
        new = new_module_name(fullname)
        if new is None:
            return None
        # is_package only for the old packages: for a module, importlib would add a __path__ to it
        is_package = fullname in ("zeroheliumkit.src", "zeroheliumkit.helpers")
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(new), is_package=is_package)


def install():
    """Makes the pre-0.6.2 module paths importable (idempotent)."""
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())


def renamed_kwargs(**old_to_new):
    """Decorator: accepts keyword arguments under their old names, with a FutureWarning."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in old_to_new.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"{func.__qualname__}() got both '{old}' and its new name '{new}'")
                    warn_renamed(f"{func.__qualname__}({old}=...)", f"{new}=...")
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def renamed_attribute(module_globals: dict, **old_to_new):
    """
    Returns a module ``__getattr__`` that serves old names of renamed module attributes.

    Usage in a module:  ``__getattr__ = renamed_attribute(globals(), OldName="NewName")``
    """
    module_name = module_globals["__name__"]

    def __getattr__(name):
        if name in old_to_new:
            warn_renamed(f"{module_name}.{name}", f"{module_name}.{old_to_new[name]}")
            return module_globals[old_to_new[name]]
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
    return __getattr__
