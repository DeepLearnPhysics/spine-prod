#!/usr/bin/env python3
"""Advance or inspect a durable continuation pipeline from a submission host."""
import argparse

from spine_prod import require_python  # noqa: E402

require_python()
from spine_prod.continuation.controller import (  # noqa: E402
    advance,
    metrics,
    operate,
    status,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "advance",
            "status",
            "extend",
            "accept",
            "accept-best",
            "cancel",
            "adopt",
            "retry",
            "retry-cache",
            "metrics",
            "preflight",
        ],
    )
    parser.add_argument("manifest")
    parser.add_argument("--stage")
    parser.add_argument(
        "--site", choices=["nersc", "s3df", "anl"], help="Site for preflight"
    )
    parser.add_argument(
        "--value",
        help="New total budget (extend), cache walltime (retry-cache), or job ID (adopt)",
    )
    args = parser.parse_args()
    if args.action == "preflight":
        from spine_prod.continuation.state import preflight_storage

        preflight_storage(args.manifest, args.site)
        print("Continuation storage preflight passed on this host: " + args.manifest)
        return
    if args.action == "metrics":
        metrics(args.manifest)
        return
    if args.action == "advance":
        advance(args.manifest)
    elif args.action != "status":
        operate(args.manifest, args.action, args.stage, args.value)
    status(args.manifest)


if __name__ == "__main__":
    main()
