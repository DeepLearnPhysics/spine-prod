#!/usr/bin/env python3
"""Update future continuation requests without cancelling or resubmitting jobs."""

import argparse

from spine_prod.continuation.update import (  # noqa: E402
    enable_parallel,
    update_campaign,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--workspace", required=True)
    parser.add_argument(
        "--parallel-pipeline",
        help="Import dependencies from the original pipeline YAML",
    )
    parser.add_argument(
        "--stage-override", action="append", metavar="STAGE.FIELD=VALUE"
    )
    parser.add_argument("--min-time")
    parser.add_argument("--cache-dir")
    parser.add_argument("--checkpoint-margin")
    parser.add_argument("--cache-ntasks", type=int)
    parser.add_argument("--cache-time")
    parser.add_argument(
        "--apply", action="store_true", help="Save changes (default: dry run)"
    )
    args = parser.parse_args()
    if args.parallel_pipeline:
        if any(
            value is not None
            for value in (
                args.stage_override,
                args.min_time,
                args.cache_dir,
                args.checkpoint_margin,
                args.cache_ntasks,
                args.cache_time,
            )
        ):
            parser.error("Run dependency migration separately from allocation updates")
        enable_parallel(
            args.manifest, args.parallel_pipeline, args.workspace, args.apply
        )
        return
    update_campaign(
        args.manifest,
        args.workspace,
        args.min_time,
        args.cache_dir,
        args.apply,
        checkpoint_margin=args.checkpoint_margin,
        cache_ntasks=args.cache_ntasks,
        cache_time=args.cache_time,
        stage_overrides=args.stage_override,
    )


if __name__ == "__main__":
    main()
