"""Pull lightweight training artifacts without weights or caches."""

import argparse
import subprocess
from pathlib import Path

FILTERS = [
    "--exclude=weights/",
    "--exclude=checkpoints/",
    "--exclude=checkpoint/",
    "--exclude=cache/",
    "--exclude=caches/",
    "--exclude=.cache/",
    "--exclude=__pycache__/",
    "--exclude=.git/",
    "--exclude=*.ckpt*",
    "--exclude=*.pt",
    "--exclude=*.pth*",
    "--exclude=*.safetensors*",
    "--include=*/",
    "--include=latest",
    "--include=*.log",
    "--include=*.log.*",
    "--include=*.csv",
    "--include=*.tsv",
    "--include=*.err",
    "--include=*.out",
    "--include=*.json",
    "--include=*.jsonl",
    "--include=*.yaml",
    "--include=*.yml",
    "--include=*.txt",
    "--include=*.sbatch",
    "--include=*.pbs",
    "--include=*.png",
    "--include=*.pdf",
    "--include=*.svg",
    "--include=*.jpg",
    "--include=*.jpeg",
    "--include=events.out.tfevents.*",
    "--exclude=*",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", help="Local directory or SSH host:path (rsync required)"
    )
    parser.add_argument("destination", nargs="?", default="./runs/train/")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if ":" in args.destination:
        parser.error("DESTINATION must be a local directory")
    destination = Path(args.destination)
    if not args.dry_run:
        destination.mkdir(parents=True, exist_ok=True)
    elif not destination.parent.is_dir():
        parser.error("For a dry run, create the destination's parent directory first")
    command = [
        "rsync",
        "-rltv",
        "--safe-links",
        "--prune-empty-dirs",
        "--human-readable",
    ]
    if args.dry_run:
        command.append("--dry-run")
    return subprocess.run(
        [*command, *FILTERS, "--", args.source.rstrip("/") + "/", args.destination],
        check=False,
    ).returncode
