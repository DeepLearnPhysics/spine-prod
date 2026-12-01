#!/usr/bin/env python3
"""CLI wrapper for preloading SPINE !download assets."""

import argparse
import sys

from spine_prod.paths import data_root
from spine_prod.preload import preload_downloads


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Preload files referenced by SPINE !download tags. Useful when "
            "using spine-prod configs from an external production pipeline."
        )
    )
    parser.add_argument(
        "configs",
        nargs="+",
        help="SPINE config files to load, e.g. infer/2x2/full_chain_240819.yaml",
    )
    parser.add_argument(
        "--cache-dir",
        help=(
            "Override SPINE_CACHE_DIR. Defaults to SPINE's normal cache "
            "resolution, defaulting to $XDG_CACHE_HOME/spine/weights or ~/.cache/spine/weights."
        ),
    )
    return parser.parse_args()


def main():
    """Preload all downloads needed by the requested configs."""
    args = parse_args()
    try:
        preload_downloads(
            args.configs,
            data_root(),
            cache_dir=args.cache_dir,
        )
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
