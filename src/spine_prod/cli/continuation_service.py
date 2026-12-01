#!/usr/bin/env python3
"""Run one bounded scan of a site-managed continuation registry."""
import argparse

from spine_prod import require_python  # noqa: E402

require_python()
from spine_prod.continuation.service import tick_registry  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry")
    parser.add_argument("--preflight-s3df", action="store_true")
    args = parser.parse_args()
    if args.preflight_s3df:
        from spine_prod.continuation.s3df import preflight_local

        preflight_local(args.registry)
    else:
        tick_registry(args.registry)


if __name__ == "__main__":
    main()
