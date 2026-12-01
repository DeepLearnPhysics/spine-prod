#!/usr/bin/env python3
"""Archive or explicitly restore cache data, never scheduler/controller state."""

import argparse

from spine_prod import require_python  # noqa: E402

require_python((3, 9))
from spine_prod.cache_archive import archive, restore  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["archive", "restore"])
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--stage")
    parser.add_argument("--publication-id")
    args = parser.parse_args()
    if args.action == "archive":
        if not args.stage:
            parser.error("archive requires --stage")
        print(archive(args.source, args.destination, args.stage, args.publication_id))
    else:
        restore(args.source, args.destination)
        print("Restored cache: " + args.destination)


if __name__ == "__main__":
    main()
