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

# old module -> new module, or a tuple of new modules for an old module that was split.
# Old submodules not listed here map by prefix (src. -> design.).
MODULES = {
    "zeroheliumkit.src": "zeroheliumkit.design",
    "zeroheliumkit.helpers": "zeroheliumkit.physics",
    "zeroheliumkit.fem": ("zeroheliumkit.mesh", "zeroheliumkit.freefem", "zeroheliumkit.analysis"),
    "zeroheliumkit.fem.gmsher": "zeroheliumkit.mesh.builder",
    "zeroheliumkit.fem.gmsh_session": "zeroheliumkit.mesh.session",
    "zeroheliumkit.fem.freefemer": ("zeroheliumkit.freefem.config", "zeroheliumkit.freefem.edp",
                                    "zeroheliumkit.freefem.runner", "zeroheliumkit.freefem.results"),
    "zeroheliumkit.fem.fieldreader": ("zeroheliumkit.freefem.results", "zeroheliumkit.analysis.fields"),
    "zeroheliumkit.fem.heliumsurface": ("zeroheliumkit.mesh.surface2d", "zeroheliumkit.freefem.heliumsurface"),
    "zeroheliumkit.fem.palacer": "zeroheliumkit.palace.palacer",
}
OLD_PACKAGES = ("zeroheliumkit.src", "zeroheliumkit.helpers", "zeroheliumkit.fem")
LEGACY_PACKAGE_NAMES = ("src", "fem", "helpers")


def warn_renamed(old: str, new: str, stacklevel: int = 3):
    warnings.warn(f"'{old}' was renamed to '{new}'; the old name will be removed in the next release.",
                  FutureWarning, stacklevel=stacklevel)


def new_module_name(old: str) -> str | tuple[str, ...] | None:
    """The new module(s) for a pre-0.6.2 module path, or None if ``old`` is not one."""
    if old in MODULES:
        return MODULES[old]
    for old_pkg in ("zeroheliumkit.src", "zeroheliumkit.helpers"):
        if old.startswith(old_pkg + "."):
            return MODULES[old_pkg] + old[len(old_pkg):]
    return None


def _merged_module(old: str, sources: tuple[str, ...]) -> types.ModuleType:
    """A stand-in for an old module whose contents now live in several new modules."""
    module = types.ModuleType(old, f"Pre-0.6.2 alias of {' + '.join(sources)}")
    if old in OLD_PACKAGES:
        module.__path__ = []  # a package, so the old submodules can be imported below it
    module.__all__ = []
    for name in sources:
        source = importlib.import_module(name)
        # packages: their public API; split modules: everything the old module defined
        names = source.__all__ if hasattr(source, "__path__") else \
            [n for n in vars(source) if not (n.startswith("__") and n.endswith("__"))]
        for attr in names:
            setattr(module, attr, getattr(source, attr))
        module.__all__ += [n for n in names if not n.startswith("_")]
    module.__getattr__ = lambda name: _old_renamed_attribute(old, name)
    return module


# names old modules exported that were renamed since -> (new module, new name)
RENAMED = {
    "zeroheliumkit.fem": {"PMCSetting": ("zeroheliumkit.mesh", "PMCSettings")},
}


def _old_renamed_attribute(old: str, name: str):
    if name in RENAMED.get(old, {}):
        module, new = RENAMED[old][name]
        warn_renamed(f"{old}.{name}", f"{module}.{new}", stacklevel=4)
        return getattr(importlib.import_module(module), new)
    raise AttributeError(f"module {old!r} has no attribute {name!r}")


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, new: str | tuple[str, ...]):
        self.new = new

    def create_module(self, spec):
        merged = isinstance(self.new, tuple)
        # stacklevel 3 = the importing line: warnings skips the importlib bootstrap frames
        warn_renamed(spec.name, " + ".join(self.new) if merged else self.new, stacklevel=3)
        if merged:
            return _merged_module(spec.name, self.new)
        return importlib.import_module(self.new)

    def exec_module(self, module):
        pass  # the module is already fully imported


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        new = new_module_name(fullname)
        if new is None:
            return None
        # is_package only for the old packages: for a module, importlib would add a __path__ to it
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(new), is_package=fullname in OLD_PACKAGES)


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
