"""Install hints for the optional extras declared in pyproject.toml."""

# packages that only the optional extras install
OPTIONAL = {"gmsh", "alive_progress", "yaml", "polars", "psutil", "ipywidgets", "IPython"}


def raise_missing_extra(error: ModuleNotFoundError, package: str, extra: str):
    """
    Re-raises ``error`` with an install hint if the missing module belongs to an optional extra.

    Args:
        error (ModuleNotFoundError): The error raised while importing ``package``.
        package (str): The subpackage being imported, e.g. ``"zeroheliumkit.mesh"``.
        extra (str): The extra that installs what ``package`` needs, e.g. ``"mesh"``.
    """
    if error.name not in OPTIONAL:
        raise error
    raise ModuleNotFoundError(
        f"{package} needs the optional package '{error.name}'. "
        f"Install it with: pip install 'zeroheliumkit[{extra}]' "
        f"(or 'zeroheliumkit[all]' for every simulation feature)",
        name=error.name,
    ) from error
