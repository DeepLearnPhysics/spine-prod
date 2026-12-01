"""Locate installed resources and the shared, dependency-light job entry point."""

from pathlib import Path


def data_root():
    """Use checkout resources for editable installs, bundled resources for wheels."""
    package = Path(__file__).resolve().parent
    bundled = package / "data"
    return bundled if bundled.is_dir() else package.parents[1]


def cli_path():
    """Return an entry point usable by container Python without installation."""
    return Path(__file__).resolve().parent / "__main__.py"
