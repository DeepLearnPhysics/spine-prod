#!/usr/bin/env python3
"""Exercise a wheel installation on S3DF without touching existing campaigns.

Run with Python 3.10+; see tests/README.md for the phased workflow.
"""

import argparse
import json
import os
import subprocess
import venv
from pathlib import Path


def check_idle_registry(registry):
    """Allow retired completed campaigns; preserve active or uncertain state."""
    if not registry.exists():
        return
    data = json.loads(registry.read_text())
    enabled = [
        name for name, entry in data["pipelines"].items() if entry.get("enabled", True)
    ]
    if not enabled:
        return
    if data.get("schedule_state") != "stopped":
        raise ValueError("This account's continuation controller has not retired")
    for name in enabled:
        state = json.loads(Path(name).read_text())
        if state.get("state") != "completed":
            raise ValueError(f"Existing campaign is not completed: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "submit", "check", "resume", "continuation"]
    )
    parser.add_argument(
        "root", type=Path, help="Fresh shared /sdf directory for this test"
    )
    parser.add_argument("--account", default="neutrino:ml-dev")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    repo = Path(__file__).resolve().parents[2]
    if args.action == "prepare":
        for source in (args.train, args.validation):
            if source is None or not source.is_file():
                parser.error(
                    "prepare requires readable --train and --validation ROOT files"
                )
        root.mkdir(parents=True, exist_ok=False)
        (root / "work").mkdir()
        settings = {
            "account": args.account,
            "train": str(args.train.resolve()),
            "validation": str(args.validation.resolve()),
        }
        (root / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        venv.create(root / "venv", with_pip=True)
    settings = json.loads((root / "settings.json").read_text())
    python = str(root / "venv/bin/python")
    sprod = str(root / "venv/bin/sprod")
    env = os.environ.copy()
    # Prove that the installed distribution supplies its own code and resources.
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "SPINE_PROD_BASEDIR",
        "FORCE_SPINE_PROD_BASEDIR",
        "SPINE_PROD_CONFIGURED",
        "SPINE_CONFIG_PATH",
    ):
        env.pop(key, None)
    env["PATH"] = str(root / "venv/bin") + os.pathsep + env["PATH"]
    env["PYTHONNOUSERSITE"] = "1"

    def run(*command, name=None):
        print("+", " ".join(map(str, command)), flush=True)
        result = subprocess.run(
            command,
            cwd=root / "work",
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout, end="", flush=True)
        if name:
            (root / f"{name}.log").write_text(result.stdout)
        result.check_returncode()
        return result.stdout

    def train(directory, iterations, *extra):
        return run(
            sprod,
            "--config",
            "train/generic/uresnet/train_240718.yaml",
            "--stage",
            "train",
            "--run-dir",
            str(directory),
            "--profile",
            "s3df_ampere",
            "--account",
            settings["account"],
            "--source",
            settings["train"],
            "--val-source",
            settings["validation"],
            "--time",
            "00:15:00",
            "--world-size",
            "1",
            "--minibatch-size",
            "1",
            "--num-workers",
            "2",
            "--num-entries",
            "64",
            "--val-num-entries",
            "16",
            "--iterations",
            str(iterations),
            "--set",
            "base.epochs=null",
            "--set",
            "train.save_epoch=null",
            "--set",
            "train.save_step=10",
            "--set",
            "validation.early_stopping=null",
            *extra,
            name=args.action,
        )

    def check_jobs(directory):
        metadata = json.loads((directory / "latest/job_metadata.json").read_text())
        jobs = metadata["job_ids"]
        if not jobs:
            raise RuntimeError(f"No submitted jobs in {directory}")
        output = run(
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            ",".join(map(str, jobs)),
            "--format=JobIDRaw,State,ExitCode",
        )
        records = {
            row.split("|")[0]: row.split("|")[1:3]
            for row in output.splitlines()
            if "|" in row
        }
        for job in jobs:
            if records.get(str(job)) != ["COMPLETED", "0:0"]:
                raise RuntimeError(
                    f"Job {job} is not confirmed successful: {records.get(str(job))}"
                )

    if args.action == "prepare":
        run(python, "-m", "pip", "install", str(repo), name="install")
        run(
            python,
            str(repo / "tests/packaging/check_installed_package.py"),
            name="packaging",
        )
        run(sprod, "--version")
        run(sprod, "paths")
        train(root / "preview", 20, "--dry-run")
        # JSON is valid YAML; avoid depending on PyYAML in the invoking interpreter.
        stages = []
        for name, iterations in (("train", 2000), ("successor", 20)):
            stage = dict(
                name=name,
                stage="train",
                profile="s3df_ampere",
                config="train/generic/uresnet/train_240718.yaml",
                source=[settings["train"]],
                val_source=[settings["validation"]],
                run_dir="${workspace}/" + name,
                time="00:05:00",
                world_size=1,
                minibatch_size=1,
                num_workers=2,
                num_entries=64,
                val_num_entries=16,
                iterations=iterations,
            )
            stage["set"] = [
                "base.epochs=null",
                "train.save_epoch=null",
                "train.save_step=100",
                "validation.early_stopping=null",
            ]
            stage["continuation"] = dict(
                runtime_budget="00:30:00",
                preferred_time="00:05:00",
                checkpoint_margin="00:01:00",
                startup_allowance="00:01:00",
            )
            if name == "successor":
                stage["depends_on"] = ["train"]
                stage["set"][2] = "train.save_step=10"
            stages.append(stage)
        (root / "pipeline.yaml").write_text(
            json.dumps({"stages": stages}, indent=2) + "\n"
        )
        run(
            sprod,
            "--pipeline",
            str(root / "pipeline.yaml"),
            "--workspace",
            str(root / "continuation-preview"),
            "--account",
            settings["account"],
            "--dry-run",
            name="continuation-preview",
        )
        print("Preparation passed. No scheduler jobs or cron entries were created.")
    elif args.action == "submit":
        if (root / "ordinary").exists():
            parser.error("ordinary run already exists; use check or resume")
        train(root / "ordinary", 20)
    elif args.action == "resume":
        check_jobs(root / "ordinary")
        if (root / "ordinary/weights/snapshot-39.ckpt").exists():
            parser.error("The 40-step resume has already completed")
        train(root / "ordinary", 40, "--resume")
    elif args.action == "continuation":
        if (root / "continuation").exists():
            parser.error("Continuation test already exists; use check")
        registry = (
            Path.home()
            / ".spine-prod/automation/s3df"
            / settings["account"]
            / "registry.json"
        )
        try:
            check_idle_registry(registry)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(
                f"{exc}. The smoke must not replace an active or uncertain account "
                "controller; inspect existing registrations before proceeding."
            )
        run(
            sprod,
            "--pipeline",
            str(root / "pipeline.yaml"),
            "--workspace",
            str(root / "continuation"),
            "--account",
            settings["account"],
            name="continuation",
        )
        print("Registered automatic S3DF continuation. No manual advance is required.")
    else:
        manifest = root / "continuation/.spine-prod/continuation_pipeline.json"
        run(sprod, "logs", str(root / "ordinary"), str(root / "diagnostics/ordinary"))
        if manifest.exists():
            run(
                sprod,
                "logs",
                str(root / "continuation"),
                str(root / "diagnostics/continuation"),
            )
        check_jobs(root / "ordinary")
        weights = root / "ordinary/weights"
        assert (weights / "snapshot-19.ckpt").is_file(), "Initial checkpoint missing"
        print(
            "Resume to step 40:",
            (
                "PASS"
                if (weights / "snapshot-39.ckpt").is_file()
                else "NOT YET TESTED: run the resume action"
            ),
        )
        manifest = root / "continuation/.spine-prod/continuation_pipeline.json"
        if manifest.exists():
            run(sprod, "continue", "status", str(manifest), name="continuation-status")
            state = json.loads(manifest.read_text())
            if state["state"] != "completed":
                raise RuntimeError(
                    "Continuation is not completed; inspect status and logs above"
                )
            for stage in ("train", "successor"):
                check_jobs(root / "continuation" / stage)
            logical = json.loads(
                (root / "continuation/train/.spine-prod/continuation.json").read_text()
            )
            count = len(logical["attempts"])
            print(
                f"Continuation and successor completed; first stage used {count} allocations."
            )
            if count < 2:
                print(
                    "Cross-allocation recovery NOT EXERCISED: increase iterations in a fresh test."
                )
            else:
                print(
                    "Review pause reason and resumed iteration in diagnostics to confirm recovery."
                )
        print(
            "Review diagnostics CSV losses, validation, and stderr before signing off."
        )


if __name__ == "__main__":
    main()
