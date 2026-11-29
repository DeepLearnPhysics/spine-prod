#!/usr/bin/env python3
"""Compare single-GPU loop overhead in isolated runs inside a SPINE container.

Uses the same weights, seed, input, batch and per-iteration stdout in every case.
No scheduler submission or campaign state is read or changed. Run on a GPU
worker, with output-root on the campaign filesystem and scratch-root on Scratch.
"""

import argparse
import csv
import json
import os
import pstats
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

CASES = (
    "baseline",
    "no-tensorboard",
    "scratch-logs",
    "no-control-polling",
    "baseline-repeat",
    "profile",
)


def steady_metrics(directory, warmup, iterations):
    """Compare identical step ranges, excluding startup and final checkpoint."""
    first, last = warmup, iterations - 1
    stamps = {}
    pattern = re.compile(r"Iter\. (\d+).*?@ (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
    with (directory / "stdout.log").open() as stream:
        for line in stream:
            match = pattern.search(line)
            if match and int(match[1]) in (first, last):
                stamps[int(match[1])] = datetime.fromisoformat(match[2])
    total, count = 0.0, 0
    with (directory / "train_log-0000000.csv").open() as stream:
        for row in csv.DictReader(stream):
            if first <= int(row["iter"]) < last:
                total += float(row["iteration_time"])
                count += 1
    if count != last - first or len(stamps) != 2:
        raise ValueError("Incomplete timing window; expected single-GPU per-step logs")
    wall = (stamps[last] - stamps[first]).total_seconds()
    return dict(
        steps=count,
        wall_seconds=wall,
        iteration_seconds=total,
        outside_iteration_seconds=wall - total,
        # Stdout timestamps are rounded to whole seconds.
        timestamp_resolution_seconds=1,
    )


def case_command(args, case, logs, state, executable):
    """Build a bounded fresh training run with isolated control and outputs."""
    command = [sys.executable]
    if case == "profile":
        command += ["-m", "cProfile", "-o", str(state / "profile.pstats")]
    command += [
        executable,
        "-c",
        str(args.config),
        "--source",
        str(args.source),
        "--weight-path",
        str(args.weight_path),
        "--no-resume",
        "--world-size",
        "1",
        "--iterations",
        str(args.iterations),
        "--minibatch-size",
        str(args.minibatch_size),
        "--num-workers",
        "8",
        "--log-dir",
        str(logs),
        "--weight-prefix",
        str(state / "weights" / "snapshot"),
        "--set",
        "base.seed=0",
        "--set",
        "base.log_step=1",
        "--set",
        "base.graceful_stop_file=null",
        "--set",
        "validation=null",
        "--set",
        "io.writer=null",
        "--set",
        "train.save_epoch=null",
        "--set",
        "train.save_step=null",
        "--no-tensorboard" if case == "no-tensorboard" else "--tensorboard",
    ]
    if case != "no-tensorboard":
        command += ["--tensorboard-dir", str(logs / "tensorboard")]
    env = dict(os.environ)
    for key in ("SPINE_CONTINUATION_TOKEN", "SPINE_PAUSE_FILE", "SPINE_OUTCOME_FILE"):
        env.pop(key, None)
    if case != "no-control-polling":
        command += ["--graceful-stop-file", str(state / "graceful_stop")]
        env.update(
            SPINE_CONTINUATION_TOKEN="diagnostic-" + uuid.uuid4().hex,
            SPINE_PAUSE_FILE=str(state / "pause"),
            SPINE_OUTCOME_FILE=str(state / "outcome.json"),
        )
    return command, env


def run_cases(args):
    """Run sequential cases on the same allocation; retain results on failure."""
    executable = shutil.which("spine")
    if executable is None:
        raise RuntimeError("Run this script inside the SPINE container")
    token = "loop-diagnostic-" + uuid.uuid4().hex
    output = args.output_root / token
    scratch = args.scratch_root / token
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    print(f"Results: {output}\nScratch: {scratch}", flush=True)
    results = []
    for case in CASES:
        state = scratch / case / "state"
        state.mkdir(parents=True)
        logs = (scratch if case == "scratch-logs" else output) / case
        logs.mkdir(parents=True, exist_ok=True)
        command, env = case_command(args, case, logs, state, executable)
        (logs / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        print(f"Running {case}", flush=True)
        start = time.monotonic()
        with (logs / "stdout.log").open("w") as out, (logs / "stderr.log").open(
            "w"
        ) as err:
            result = subprocess.run(command, env=env, stdout=out, stderr=err)
        item = dict(
            case=case,
            logs=str(logs),
            exit_code=result.returncode,
            total_seconds=time.monotonic() - start,
        )
        if result.returncode == 0:
            item.update(steady_metrics(logs, args.warmup, args.iterations))
        results.append(item)
        (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(item), flush=True)
        if result.returncode:
            raise RuntimeError(f"{case} failed; inspect {logs / 'stderr.log'}")
        if case == "profile":
            shutil.copyfile(state / "profile.pstats", logs / "profile.pstats")
            with (logs / "profile.txt").open("w") as stream:
                stats = pstats.Stats(str(state / "profile.pstats"), stream=stream)
                stats.sort_stats("cumulative").print_stats(80)
                stats.sort_stats("tottime").print_stats(80)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "source", "weight-path", "output-root", "scratch-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--minibatch-size", type=int, default=32)
    args = parser.parse_args()
    if not 0 <= args.warmup < args.iterations - 1 or args.minibatch_size < 1:
        parser.error("Require 0 <= warmup < iterations-1 and a positive minibatch size")
    for name in ("config", "source", "weight_path"):
        path = getattr(args, name).expanduser().resolve(strict=True)
        setattr(args, name, path)
    for name in ("output_root", "scratch_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output_root == args.scratch_root:
        parser.error("Use separate campaign-filesystem and Scratch output roots")
    run_cases(args)


if __name__ == "__main__":
    main()
