"""Request successful checkpointed completion of a running training job."""

import argparse

from spine_prod import Submitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("--scheduler", choices=["slurm", "pbs"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    Submitter().graceful_stop(
        args.job_id, scheduler=args.scheduler, dry_run=args.dry_run
    )
