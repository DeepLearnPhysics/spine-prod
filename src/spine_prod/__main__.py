"""Support python -m spine_prod and direct invocation from shared storage."""

import importlib.util
import sys
from pathlib import Path

if __package__ in (None, "") and "spine_prod" not in sys.modules:
    # Load only this package. Adding the host's site-packages to sys.path could
    # shadow the container's torch/numpy with incompatible host installations.
    package_path = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "spine_prod",
        package_path / "__init__.py",
        submodule_search_locations=[str(package_path)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["spine_prod"] = package
    spec.loader.exec_module(package)

from spine_prod.cli import main

if __name__ == "__main__":
    sys.exit(main())
