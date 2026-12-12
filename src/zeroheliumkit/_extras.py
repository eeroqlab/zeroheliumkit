"""Install hints for the optional extras declared in pyproject.toml."""

# optional dependency -> the extra that installs it
EXTRAS = {
    "gmsh": "mesh",
    "alive_progress": "mesh",
    "yaml": "mesh",
    "polars": "freefem",
    "psutil": "freefem",
    "ipywidgets": "freefem",
    "IPython": "freefem",
}


def raise_missing_extra(error: ModuleNotFoundError, package: str):
    """
    Re-raises ``error`` with an install hint if the missing module belongs to an optional extra.

    Args:
        error (ModuleNotFoundError): The error raised while importing ``package``.
        package (str): The subpackage being imported, e.g. ``"zeroheliumkit.mesh"``.
    """
    if error.name not in EXTRAS:
        raise error
    raise ModuleNotFoundError(
        f"{package} needs the optional package '{error.name}'. "
        f"Install it with: pip install 'zeroheliumkit[{EXTRAS[error.name]}]' "
        f"(or 'zeroheliumkit[all]' for every simulation feature)",
        name=error.name,
    ) from error
