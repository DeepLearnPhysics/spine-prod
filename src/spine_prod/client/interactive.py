"""Synchronous execution of prepared pipeline jobs in the current allocation."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from ..paths import cli_path
from .base import BatchClient


def visible_gpus():
    """Count devices visible to this process without importing the GPU stack."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        count = 0
        for device in mask.split(","):
            if device.strip() in ("", "-1"):
                break
            count += 1
        return count
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return len(result.stdout.strip().splitlines())
        except (OSError, subprocess.SubprocessError):
            pass
    return 0


class InteractiveClient(BatchClient):
    """Run each prepared chunk to completion without creating scheduler IDs."""

    def __init__(self, context, runtime):
        super().__init__(context.basedir, context.jobs_dir)
        if runtime not in ("auto", "local", "container"):
            raise ValueError(f"Unknown interactive runtime: {runtime}")
        self.runtime = runtime
        self.resolver = context.runtime
        self.gpus = visible_gpus()
        self.workspace = None
        self.cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        limit = os.environ.get("SLURM_CPUS_PER_TASK", "")
        if limit.isdigit() and int(limit):
            self.cpus = min(self.cpus, int(limit))

    def adapt_stage(self, stage, profile, overrides):
        """Keep CPU stages on CPU and cap implicit GPU requests to one host."""
        if int(overrides.get("nodes", 1)) != 1:
            raise ValueError("Interactive pipelines require a single node")
        stage["nodes"] = 1
        stage.pop("exclude", None)
        bindings = stage.get("bind_paths")
        if isinstance(bindings, list):
            stage["bind_paths"] = self.resolver.merge_bind_paths(None, bindings)
        if stage.get("workers") is not None:
            stage["workers"] = min(stage["workers"], self.cpus)
        if stage.get("kind", "spine") != "spine":
            return
        key = "gpus" if profile.get("site", "s3df") == "s3df" else "gpus_per_node"
        requested = overrides.get("gpus", overrides.get("gpus_per_node"))
        size = stage.get("world_size")
        if requested is not None and size is not None and requested != size:
            raise ValueError("Interactive GPU count conflicts with --world-size")
        if size is None:
            size = (
                requested
                if requested is not None
                else min(self.gpus, int(profile.get(key, 0)))
            )
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or size > self.gpus
        ):
            raise ValueError(f"Requested {size} GPUs but {self.gpus} visible")
        if stage.get("num_workers") is not None and "num_workers" not in overrides:
            stage["num_workers"] = min(stage["num_workers"], self.cpus // max(1, size))
        stage.pop("gpus", None)
        stage.pop("gpus_per_node", None)
        stage[key] = stage["world_size"] = size
        print(
            f"{stage['name']}: interactive world_size={size} ({self.gpus} visible GPUs)"
        )

    def render_job(self, template_name, **job):
        """Run the same prepared commands and manifests locally or in a container."""
        quote = shlex.quote
        spine = job.get("spine_cmd") or "spine"
        local = spine != "spine" or shutil.which("spine")
        container = self.runtime == "container" or (
            self.runtime == "auto" and not local
        )
        commands = [
            "set -e",
            f"source {quote(str(self.basedir / 'configure.sh'))} >/dev/null",
            f"export NUMBA_NUM_THREADS={min(64, self.cpus)}",
        ]
        for key in ("larcv_path", "flashmatch_path"):
            if job.get(key):
                commands.append(f"source {quote(str(Path(job[key]) / 'configure.sh'))}")
        if job.get("expandable_segments"):
            commands.append(
                'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:+${PYTORCH_CUDA_ALLOC_CONF},}expandable_segments:True"'
            )
        commands.append(f"python3 {quote(str(cli_path()))} _check-version {spine}")
        if job.get("cache_repository"):
            publication = job["cache_publication_id_shell"]
            commands.extend(
                [
                    f"export SPINE_CACHE_PUBLICATION_ID={publication}",
                    f"{job['cache_begin_cmd']} begin {job['cache_repository_shell']} {job['cache_stage_shell']} --publication-id {publication}",
                ]
            )
        count = int((job.get("array_spec") or "1-1").split("%")[0].split("-")[1])
        commands.append(f"for ((task=1; task<={count}; task++)); do")
        if job.get("task_dir_pattern"):
            commands.append(
                "TASK_DIR="
                + quote(job["task_dir_pattern"].removesuffix("*"))
                + '"$task"'
            )
        if job.get("custom_command"):
            commands.append(job["custom_command"])
        else:
            args = [spine]
            if job["file_list_pattern"] and not job["named_source_args"]:
                args.extend(
                    [
                        "-S",
                        (
                            '"$TASK_DIR/inputs.txt"'
                            if job["task_dir_pattern"]
                            else quote(job["file_list_pattern"])
                        ),
                    ]
                )
            log = job["spine_log_dir"]
            output_args = (job["output_args"] or "").replace(
                "--output-dir $TASK_DIR/output", '--output-dir "$TASK_DIR/output"'
            )
            args.extend(
                [
                    output_args,
                    "-c",
                    quote(str(job["config"])),
                    "--log-dir",
                    '"$TASK_DIR"' if log == "$TASK_DIR" else quote(log),
                    job["spine_cli_overrides"] or "",
                ]
            )
            commands.append(" ".join(args))
        if job.get("task_output_dir"):
            # Tasks run serially, so publishing needs no scheduler-side lock.
            out = (
                '"$TASK_DIR/output"'
                if job["task_dir_pattern"]
                else quote(job["task_output_dir"])
            )
            manifest = (
                '"$TASK_DIR/outputs.txt"'
                if job["task_dir_pattern"]
                else quote(job["task_output_manifest"])
            )
            total = quote(job["output_manifest"])
            commands.extend(
                [
                    f"find {out} -maxdepth 1 -type f -print > {manifest}",
                    f"sort -u -o {total} {total} {manifest}",
                ]
            )
        commands.append("done")
        script = "\n".join(commands)
        if container:
            roots = [str(Path(job["log_dir"]).resolve())]
            if self.workspace:
                roots.append(str(Path(self.workspace).expanduser().resolve()))
            bindings = self.resolver.merge_bind_paths(job.get("bind_paths"), roots)
            script = self.resolver.build_interactive_container_command(
                script,
                job.get("cvmfs", False),
                bindings,
                gpus=(
                    0
                    if job.get("custom_command")
                    else int(job.get("gpus", job.get("gpus_per_node", 0)))
                ),
            )
        stdout = quote(
            job.get("stdout_path") or str(Path(job["log_dir"]) / "stdout.log")
        )
        stderr = quote(
            job.get("stderr_path") or str(Path(job["log_dir"]) / "stderr.log")
        )
        return f"#!/bin/bash\nexec > >(tee {stdout}) 2> >(tee {stderr} >&2)\n{script}\n"

    def submit(self, script_path, dry_run=False):
        if dry_run:
            print(f"[DRY RUN] Would run bash {script_path}")
            return
        result = subprocess.run(["bash", str(script_path)])
        if result.returncode:
            raise RuntimeError(
                f"Interactive job {script_path} failed with exit status {result.returncode}"
            )

    def cleanup(self, paths, dry_run):
        for value in paths:
            path = Path(value)
            print(f"{'[DRY RUN] ' if dry_run else ''}Cleanup: {path}")
            if dry_run:
                continue
            protected = {Path.home(), Path.cwd(), *Path.cwd().parents}
            if self.workspace:
                workspace = Path(self.workspace).expanduser().resolve()
                protected.update((workspace, *workspace.parents))
            if not path.is_symlink() and path.resolve() in protected:
                raise ValueError(f"Refusing unsafe cleanup path: {path}")
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
