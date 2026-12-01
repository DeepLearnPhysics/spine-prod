"""Utilities for preloading SPINE !download assets."""

import os
from pathlib import Path


def bootstrap_spine(project_root: Path):
    """Compatibility no-op retained for callers from older releases."""


def resolve_config_path(config: str, project_root: Path) -> Path:
    """Resolve a config path from cwd or the repository config directory."""
    path = Path(config).expanduser()
    if path.exists():
        return path.resolve()

    repo_config_path = project_root / "config" / config
    if repo_config_path.exists():
        return repo_config_path.resolve()

    raise FileNotFoundError(f"Config not found: {config}")


def preload_downloads(configs, project_root: Path, cache_dir=None):
    """Preload !download assets for one or more SPINE config files."""
    os.environ.setdefault("SPINE_PROD_BASEDIR", str(project_root))
    if cache_dir:
        os.environ["SPINE_CACHE_DIR"] = str(Path(cache_dir).expanduser())

    os.environ.setdefault(
        "SPINE_CACHE_DIR",
        str(
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "spine/weights"
        ),
    )
    config_paths = os.environ.get("SPINE_CONFIG_PATH", "").split(os.pathsep)
    config_root = str(project_root / "config")
    if config_root not in config_paths:
        os.environ["SPINE_CONFIG_PATH"] = os.pathsep.join(
            [config_root, *filter(None, config_paths)]
        )

    bootstrap_spine(project_root)

    try:
        from spine.config.download import get_cache_dir
        from spine.config.load import load_config_file
    except ImportError as exc:
        raise RuntimeError(
            "Could not import SPINE config tools. Run this utility inside the "
            "tagged SPINE container or install a matching SPINE release in the "
            "submit environment before preloading downloads."
        ) from exc

    if isinstance(configs, (str, Path)):
        configs = [configs]

    print(f"Download cache: {get_cache_dir()}")

    loaded_configs = []
    for config in configs:
        config_path = resolve_config_path(str(config), project_root)
        print(f"\nLoading config: {config_path}")
        load_config_file(str(config_path))
        loaded_configs.append(config_path)

    print("\nPreload complete.")
    return loaded_configs
