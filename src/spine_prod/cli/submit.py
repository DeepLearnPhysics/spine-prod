#!/usr/bin/env python3
"""SPINE Production Batch Submission System.

A modern, flexible job submission orchestrator for SPINE reconstruction
on batch-based HPC systems.

Usage:
    sprod --config infer/icarus --source test.root
    sprod --config infer/icarus/latest --source-list file_list.txt
    sprod --config convert/icarus --source simulation.root
    sprod --config infer/icarus/latest --apply-mods data --source data/*.root --profile s3df_ampere
    sprod --pipeline pipelines/icarus/full_chain_co_261106.yaml --workspace /path/to/run
    sprod --config ... --source ... --central-dir
"""

import argparse
import sys
from pathlib import Path

from spine_prod import Submitter


def normalize_source_arguments(parser, direct, source_lists, validation=False):
    """Separate flat inputs from target-qualified composite inputs."""
    values = direct if direct else source_lists
    source_type = "source" if direct else "source_list"
    if not values:
        return None, source_type, None

    qualified = ["=" in value for value in values]
    option_prefix = "--val-source" if validation else "--source"
    option = option_prefix if direct else f"{option_prefix}-list"
    if any(qualified) and not all(qualified):
        parser.error(f"{option} cannot mix qualified and unqualified values")
    if not any(qualified):
        return values, source_type, None

    named_sources = {}
    for value in values:
        target, path = value.split("=", 1)
        if not target or not path:
            parser.error(f"Invalid {option} value '{value}'. Expected TARGET=PATH")
        source_cfg = named_sources.setdefault(target, {})
        if source_type == "source_list":
            if source_cfg:
                parser.error(f"Source target '{target}' has multiple {option} values")
            source_cfg[source_type] = path
        else:
            source_cfg.setdefault(source_type, []).append(path)

    return None, source_type, named_sources


def main():
    """Main entry point for the batch submission system."""
    parser = argparse.ArgumentParser(
        description="SPINE Production Batch Submission System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="""
Examples:
  # Detector shorthand resolves to the latest composite config
  %(prog)s --config infer/icarus --source test.root

  # Convert LArCV simulation into SPINE truth objects
  %(prog)s --config convert/icarus --source simulation.root

  # Basic submission with source list (recommended)
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source-list file_list.txt

  # Direct sources with glob pattern
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source data/*.root

  # Interactive mode (test locally without a batch scheduler)
  %(prog)s --interactive --config infer/icarus/full_chain_co_250625.yaml --source test.root
  %(prog)s -I --config infer/icarus/full_chain_co_250625.yaml --source-list files.txt --task-id 2

  # With custom profile
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source data/*.root --profile s3df_ampere

  # Apply modifiers at runtime
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source data/*.root --apply-mods data
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source data/*.root --apply-mods data lite

  # Override SPINE config values at runtime
  %(prog)s --config infer/generic/latest --source test.root --batch-size 1

  # List available modifiers for a config
  %(prog)s --list-mods infer/icarus/full_chain_co_250625.yaml

  # Split a file list across 20 tasks as evenly as possible
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source-list files.txt --ntasks 20

  # Multiple files per task, multiple concurrent tasks
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source-list files.txt --files-per-task 5 --ntasks 20

  # Start or resume a persistent training run
  %(prog)s --config train/generic/uresnet/train_240718.yaml --stage train --run-dir /path/to/experiments/uresnet/default
  %(prog)s --config train/generic/uresnet/train_240718.yaml --stage train --run-dir /path/to/experiments/uresnet/default --resume

  # Validate only checkpoints missing an associated validation log
  %(prog)s --config /path/to/uresnet_validation.yaml --stage validation --run-dir /path/to/experiments/uresnet/default

    # Pipeline mode
  %(prog)s --pipeline pipelines/icarus/full_chain_co_261106.yaml --workspace /path/to/run

  # Gracefully checkpoint and complete a running training job
  %(prog)s --graceful-stop 12345678

  # Dry run (does not submit jobs, but shows what would be done)
  %(prog)s --config infer/icarus/full_chain_co_250625.yaml --source test.root --dry-run
        """,
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--config", "-c", help="SPINE configuration file")
    mode_group.add_argument("--pipeline", "-P", help="Pipeline YAML file")
    mode_group.add_argument(
        "--list-mods",
        metavar="CONFIG",
        help="List available modifiers for a configuration",
    )
    mode_group.add_argument(
        "--graceful-stop",
        metavar="JOB_ID",
        help=(
            "Send SIGUSR1 to a training job so SPINE validates, checkpoints, "
            "and exits successfully"
        ),
    )

    # Input files, global patterns or file list (mutually exclusive)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--source",
        "-s",
        nargs="+",
        help="Input files as direct paths or glob patterns (e.g., data/*.root)",
    )
    source_group.add_argument(
        "--source-list",
        "-S",
        nargs="+",
        help=(
            "Text file containing input paths, or target-qualified lists for "
            "a composite dataset. With --pipeline, override variables.train_source_list"
        ),
    )

    # Validation inputs for checkpoint-bound validation during training
    val_source_group = parser.add_mutually_exclusive_group()
    val_source_group.add_argument(
        "--val-source",
        nargs="+",
        help="Validation input files or glob patterns",
    )
    val_source_group.add_argument(
        "--val-source-list",
        nargs="+",
        help="Validation input list, optionally TARGET=PATH; with --pipeline, override variables.validation_source_list",
    )

    # Configuration modifiers
    parser.add_argument(
        "--apply-mods",
        "-m",
        nargs="+",
        help='Apply modifier configs (e.g., "data lite" to compose with data and lite modifiers)',
    )
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        metavar="KEY=VALUE",
        help=(
            "Override a SPINE config parameter using dot notation. May be "
            "specified multiple times."
        ),
    )

    # Resource configuration
    parser.add_argument(
        "--site",
        choices=["s3df", "nersc", "alcf", "polaris", "anl"],
        help="Map pipeline allocation roles to this site",
    )
    parser.add_argument(
        "--profile",
        "-p",
        help="Resource profile (default: auto-detect)",
    )
    parser.add_argument(
        "--scheduler",
        choices=["slurm", "pbs"],
        help=(
            "Scheduler used by --graceful-stop; by default detect scancel or "
            "qsig on PATH"
        ),
    )
    parser.add_argument(
        "--ntasks",
        "-n",
        type=int,
        help=(
            "Target number of tasks when --files-per-task is omitted, or array "
            "concurrency cap when --files-per-task is set"
        ),
    )
    parser.add_argument(
        "--files-per-task",
        type=int,
        help=(
            "Files per task. If omitted, all explicit inputs run in one task "
            "unless --ntasks requests an even split"
        ),
    )
    parser.add_argument(
        "--joint-file-mode",
        choices=["broadcast", "paired", "balanced"],
        default="broadcast",
        help=(
            "Joint-dataset file sharding: broadcast all secondary files to "
            "each primary task (default), or pair ordered files up to the "
            "shorter source list; balanced surveys ROOT entries and assigns "
            "disjoint secondary ranges to primary file groups"
        ),
    )

    parser.add_argument(
        "--joint-validate-trees",
        action="store_true",
        help="Validate all tree entry counts when surveying balanced joint inputs",
    )

    # First-class SPINE runtime overrides
    parser.add_argument(
        "--world-size",
        type=int,
        help=(
            "Assert the SPINE process count; batch jobs infer it from the "
            "scheduler GPU allocation"
        ),
    )
    batch_size_group = parser.add_mutually_exclusive_group()
    batch_size_group.add_argument(
        "--batch-size",
        type=int,
        help="Global SPINE data-loader batch size",
    )
    batch_size_group.add_argument(
        "--minibatch-size",
        type=int,
        help="Per-process/GPU SPINE data-loader batch size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Number of SPINE data-loader worker processes",
    )
    parser.add_argument(
        "--num-entries",
        type=int,
        help="Maximum number of input dataset entries to process",
    )
    parser.add_argument(
        "--num-files",
        type=int,
        help="Maximum number of resolved input files to use",
    )
    parser.add_argument(
        "--entry-fraction-range",
        type=float,
        nargs=2,
        metavar=("START", "STOP"),
        help="Half-open fractional range of input entries to process",
    )
    parser.add_argument(
        "--entry-filter",
        help="File-aware eligibility manifest for the input dataset",
    )
    parser.add_argument(
        "--val-entry-fraction-range",
        type=float,
        nargs=2,
        metavar=("START", "STOP"),
        help="Half-open fractional range of validation entries to process",
    )
    parser.add_argument(
        "--val-entry-filter",
        help="File-aware eligibility manifest for the validation dataset",
    )
    parser.add_argument(
        "--val-num-entries",
        type=int,
        help="Maximum number of validation dataset entries to process",
    )
    parser.add_argument(
        "--val-num-files",
        type=int,
        help="Maximum number of resolved validation files to use",
    )
    duration_group = parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--epochs",
        type=float,
        help="Number of SPINE training epochs",
    )
    duration_group.add_argument(
        "--iterations",
        type=int,
        help="Number of SPINE driver iterations",
    )

    # Job configuration
    parser.add_argument("--job-name", "-j", help="Custom job name")
    parser.add_argument(
        "--stage",
        choices=["inference", "train", "validation"],
        help="Run lifecycle stage (default: inference)",
    )
    parser.add_argument(
        "--run-dir",
        help=(
            "Persistent run directory. Required for train and validation; "
            "optional for inference."
        ),
    )
    parser.add_argument(
        "--continuation-dir",
        help="Continuation state root (defaults to workspace; NERSC requires an explicit Scratch path). Training logs and checkpoints stay in the workspace.",
    )
    parser.add_argument(
        "--cache-dir", help="Working cache root (NERSC requires Scratch)."
    )
    parser.add_argument(
        "--cache-archive-dir", help="Optional durable, verified cache archive root."
    )
    parser.add_argument(
        "--audit-dir",
        help="Historical monitoring archive root (default: WORKSPACE/monitoring).",
    )
    parser.add_argument(
        "--workspace",
        help=(
            "Pipeline-wide output root exposed as ${workspace}. Required when "
            "the pipeline declares workspace: null."
        ),
    )
    parser.add_argument(
        "--from-stage",
        help=(
            "Restart a pipeline at this stage, treating earlier stages as "
            "completed and safely reusing existing stage directories."
        ),
    )
    parser.add_argument(
        "--to-stage",
        help="Stop a pipeline submission after this stage (inclusive).",
    )
    parser.add_argument(
        "--select-stage",
        nargs="+",
        help=(
            "Submit only these pipeline stages, in pipeline order. Dependencies "
            "are contracted through omitted stages."
        ),
    )
    parser.add_argument(
        "--skip-stage",
        nargs="+",
        help=(
            "Exclude these pipeline stages, reusing their existing artifacts. "
            "Can be combined with --from-stage and --to-stage."
        ),
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the numerically latest run checkpoint",
    )
    resume_group.add_argument(
        "--resume-from",
        help="Resume training from a specific checkpoint in the run weights directory",
    )
    parser.add_argument(
        "--validation-name",
        help="Name an additional validation suite; unnamed validation is canonical",
    )
    parser.add_argument(
        "--rerun-validation",
        action="store_true",
        help="Validate every checkpoint even when an associated log already exists",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable TensorBoard logging in the stage-specific run directory",
    )
    parser.add_argument(
        "--weight-path",
        help="Complete-model checkpoint override forwarded to SPINE",
    )
    parser.add_argument(
        "--stage-module-weight",
        action="append",
        nargs=2,
        metavar=("STAGE", "MODULE=PATH"),
        help=(
            "Initialize one module in a named pipeline stage from a checkpoint. "
            "May be specified multiple times."
        ),
    )
    parser.add_argument(
        "--warm-start",
        help=(
            "Initialize all declared training stages in a pipeline from one "
            "full-chain checkpoint; resumable stage checkpoints take precedence"
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        help=(
            "Output file path or directory override. By default, outputs are "
            "written under the job output directory with input-derived prefixes."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        help=(
            "Override the suffix used for input-derived HDF5 output names "
            "(default: final config stem)."
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help=(
            "Leave the writer destination config-defined. This suppresses all "
            "automatic SPINE output overrides for staged-cache extension."
        ),
    )
    parser.add_argument(
        "--no-writer",
        action="store_true",
        help=(
            "DEPRECATED and ignored with SPINE v0.15.3+. Output options are "
            "always passed; SPINE safely ignores them when the config has no "
            "io.writer block."
        ),
    )
    parser.add_argument("--account", "-A", help="Batch scheduler account")
    parser.add_argument("--dependency", "-d", help="Batch scheduler dependency string")

    # Directory configuration
    dir_group = parser.add_mutually_exclusive_group()
    dir_group.add_argument(
        "--central-dir",
        action="store_true",
        help="Write automatic run directories to the central spine-prod/runs directory "
        "instead of the current working directory (default).",
    )
    dir_group.add_argument(
        "--local-output",
        action="store_true",
        help="(DEPRECATED: This is now the default behavior and will be removed in a future version. "
        "Use --central-dir to write to spine-prod/runs instead.)",
    )

    # Software paths
    parser.add_argument("--larcv-path", "-l", help="Custom LArCV installation path")
    parser.add_argument(
        "--flashmatch-path",
        help="Custom flash-matching installation path (sources configure.sh)",
    )
    parser.add_argument(
        "--spine-path",
        "--spine",
        dest="spine_path",
        help=(
            "Override the SPINE executable with a checkout directory or explicit "
            "executable path. Directories resolve to bin/spine or bin/run.py."
        ),
    )
    parser.add_argument(
        "--flashmatch",
        "-F",
        action="store_true",
        help=(
            "Deprecated no-op. OpT0Finder is included in the tagged SPINE " "container."
        ),
    )
    parser.add_argument(
        "--cvmfs",
        action="store_true",
        help="Expose CVMFS inside the container. On S3DF this adds /cvmfs/ to "
        "Singularity binds; on NERSC this adds --module=cvmfs to Shifter.",
    )
    parser.add_argument(
        "--expandable-segments",
        action="store_true",
        help=(
            "Enable PyTorch CUDA expandable memory segments before SPINE starts "
            "(PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)."
        ),
    )
    # Profile overrides
    partition_group = parser.add_mutually_exclusive_group()
    partition_group.add_argument("--partition", help="Override partition")
    partition_group.add_argument("--qos", help="Override QOS")
    partition_group.add_argument("--queue", help="Override PBS queue")

    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--gpus", type=int, help="Override total GPU count")
    gpu_group.add_argument("--gpus-per-node", type=int, help="Override GPUs per node")

    cpu_group = parser.add_mutually_exclusive_group()
    cpu_group.add_argument("--cpus-per-task", type=int, help="Override CPUs per task")

    mem_group = parser.add_mutually_exclusive_group()
    mem_group.add_argument("--mem-per-cpu", help="Override memory per CPU")
    mem_group.add_argument("--mem-per-node", help="Override memory per node")

    parser.add_argument("--constraint", help="Override constraint")
    parser.add_argument(
        "--exclude",
        help="Exclude a comma-separated node list (Slurm only)",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        help="Nodes per training allocation; with --site, applies only to training stages",
    )
    parser.add_argument("--time", "-t", help="Override time limit")
    parser.add_argument(
        "--bind-paths",
        help=(
            "Override Singularity/Apptainer bind roots for batch templates that "
            "support them, as a comma-separated list."
        ),
    )

    # Execution
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be submitted without submitting",
    )
    parser.add_argument(
        "--interactive",
        "-I",
        action="store_true",
        help="Run directly on this host. Pipelines execute selected stages and tasks sequentially.",
    )
    parser.add_argument(
        "--interactive-runtime",
        choices=["auto", "local", "container"],
        help=(
            "Runtime for --interactive: local uses spine on PATH, container uses "
            "SPINE_CONTAINER_PATH/SPINE_CONTAINER_TAG, auto falls back to "
            "container if spine is missing (default: auto)."
        ),
    )

    parser.add_argument(
        "--task-id",
        type=int,
        help="Task ID to run in interactive mode (default: 1)",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload SPINE !download assets on the submit host before execution.",
    )

    parser.add_argument(
        "--stage-override",
        action="append",
        metavar="STAGE.FIELD=VALUE",
        help="Override one pipeline stage option (repeatable)",
    )
    args = parser.parse_args()

    if args.interactive and args.dry_run and not args.pipeline:
        parser.error("--interactive and --dry-run together require --pipeline")
    if args.scheduler is not None and args.graceful_stop is None:
        parser.error("--scheduler is only supported with --graceful-stop")

    if args.site is not None and not args.pipeline:
        parser.error("--site is only supported with --pipeline")

    if (
        any(
            value is not None
            for value in (args.cache_dir, args.cache_archive_dir, args.audit_dir)
        )
        and not args.pipeline
    ):
        parser.error(
            "--cache-dir, --cache-archive-dir and --audit-dir require --pipeline"
        )
    if args.continuation_dir is not None and not args.pipeline:
        parser.error("--continuation-dir is only supported with --pipeline")
    if args.workspace is not None and not args.pipeline:
        parser.error("--workspace is only supported with --pipeline")
    if args.from_stage is not None and not args.pipeline:
        parser.error("--from-stage is only supported with --pipeline")
    if args.to_stage is not None and not args.pipeline:
        parser.error("--to-stage is only supported with --pipeline")
    if args.select_stage is not None and not args.pipeline:
        parser.error("--select-stage is only supported with --pipeline")
    if args.skip_stage is not None and not args.pipeline:
        parser.error("--skip-stage is only supported with --pipeline")
    if args.skip_stage is not None and args.select_stage is not None:
        parser.error("--skip-stage cannot be combined with --select-stage")
    if args.select_stage is not None and (
        args.from_stage is not None or args.to_stage is not None
    ):
        parser.error("--select-stage cannot be combined with --from-stage/--to-stage")
    if args.weight_path is not None and args.pipeline:
        parser.error("--weight-path is stage-specific and cannot override a pipeline")
    if args.stage_override is not None and not args.pipeline:
        parser.error("--stage-override is only supported with --pipeline")
    if args.stage_module_weight is not None and not args.pipeline:
        parser.error("--stage-module-weight is only supported with --pipeline")
    if args.warm_start is not None and not args.pipeline:
        parser.error("--warm-start is only supported with --pipeline")

    # Handle deprecated --local-output flag
    if getattr(args, "local_output", False):
        print(
            "WARNING: --local-output is deprecated and now the default behavior. "
            "This flag will be removed in a future version. "
            "Use --central-dir to write to spine-prod/runs instead.",
            file=sys.stderr,
        )

    # Initialize submitter (central_dir True means write to spine-prod/runs)
    submitter = Submitter(central_dir=getattr(args, "central_dir", False))

    # Graceful completion is an operation on an existing scheduler job and
    # therefore requires no SPINE configuration or input-source processing.
    if args.graceful_stop:
        try:
            scheduler = submitter.graceful_stop(
                args.graceful_stop,
                scheduler=args.scheduler,
                dry_run=args.dry_run,
            )
        except (TypeError, ValueError, OSError, RuntimeError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1

        if not args.dry_run:
            print(
                f"Graceful completion requested for {scheduler} job "
                f"{args.graceful_stop}."
            )
        return 0

    # Handle --list-mods
    if args.list_mods:
        try:
            result = submitter.list_modifiers(args.list_mods)

            print(
                f"Available modifiers for {result['config_name']} "
                f"(version: {result['base_version'] or 'unversioned'}):"
            )
            if result["modifiers"]:
                for mod_name, mod_info in result["modifiers"].items():
                    versions_str = ", ".join(mod_info["available"])
                    print(
                        f"  {mod_name:12} -> {mod_info['selected']} (available: {versions_str})"
                    )

                mod_names = list(result["modifiers"].keys())
                print("\nUsage examples:")
                print(f"  --apply-mods {mod_names[0]}")
                print(f"  --apply-mods {mod_names[0]}:240719")
                print("  --apply-mods /path/to/custom_mod.yaml")
                if len(mod_names) > 1:
                    print(f"  --apply-mods {' '.join(mod_names[:2])}")
            else:
                config_path = Path(args.list_mods)
                print("  (none found)")
                print(
                    "\nNote: Modifiers should be in "
                    f"{config_path.parent.name}/modifier/ subdirectories or named "
                    f"{config_path.parent.name}_*_mod.yaml"
                )

        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

        return 0

    # Standalone interactive jobs have no persistent run lifecycle.
    lifecycle_options = any(
        [
            args.run_dir,
            args.resume,
            args.resume_from,
            args.validation_name,
            args.rerun_validation,
            args.tensorboard,
            args.stage is not None,
        ]
    )
    if args.interactive and lifecycle_options:
        parser.error("run lifecycle options are currently supported in batch mode only")
    if args.joint_validate_trees and args.joint_file_mode != "balanced":
        parser.error("--joint-validate-trees requires --joint-file-mode balanced")
    if args.interactive and args.joint_file_mode != "broadcast":
        parser.error("--joint-file-mode is currently supported in batch mode only")
    if (
        args.interactive
        and not args.pipeline
        and (
            args.val_source
            or args.val_source_list
            or args.val_entry_fraction_range
            or args.val_entry_filter
            or args.val_num_entries is not None
            or args.val_num_files is not None
        )
    ):
        parser.error(
            "validation source options are currently supported in batch mode only"
        )

    if args.pipeline:
        for flag, values in [
            ("--source-list", args.source_list),
            ("--val-source-list", args.val_source_list),
        ]:
            if values and (len(values) != 1 or "=" in values[0]):
                parser.error(
                    f"{flag} with --pipeline requires exactly one unqualified list path"
                )
        stage_specific_options = [
            ("--source", args.source),
            ("--val-source", args.val_source),
            ("--entry-fraction-range", args.entry_fraction_range),
            ("--val-entry-fraction-range", args.val_entry_fraction_range),
            ("--num-entries", args.num_entries is not None),
            ("--val-num-entries", args.val_num_entries is not None),
            ("--num-files", args.num_files is not None),
            ("--val-num-files", args.val_num_files is not None),
            ("--entry-filter", args.entry_filter),
            ("--val-entry-filter", args.val_entry_filter),
            ("--apply-mods", args.apply_mods),
            ("--set", args.set_overrides),
            ("--ntasks", args.ntasks is not None),
            ("--files-per-task", args.files_per_task is not None),
            ("--joint-file-mode", args.joint_file_mode != "broadcast"),
            ("--joint-validate-trees", args.joint_validate_trees),
            ("--job-name", args.job_name),
            ("--stage", args.stage is not None),
            ("--run-dir", args.run_dir),
            ("--resume/--resume-from", args.resume or args.resume_from),
            ("--validation-name", args.validation_name),
            ("--rerun-validation", args.rerun_validation),
            ("--tensorboard", args.tensorboard),
            ("--output", args.output),
            ("--output-suffix", args.output_suffix),
            ("--in-place", args.in_place),
            ("--no-writer", args.no_writer),
            ("--dependency", args.dependency),
            ("--task-id", args.task_id is not None),
            (
                "--interactive-runtime",
                args.interactive_runtime is not None and not args.interactive,
            ),
        ]
        invalid_options = [option for option, value in stage_specific_options if value]
        if invalid_options:
            parser.error(
                "pipeline stages must configure stage-specific options in YAML: "
                + ", ".join(invalid_options)
            )

    # Build profile overrides
    profile_overrides = {}
    for key in [
        "partition",
        "qos",
        "queue",
        "constraint",
        "exclude",
        "gpus_per_node",
        "gpus",
        "cpus_per_task",
        "mem_per_cpu",
        "mem_per_node",
        "nodes",
        "time",
        "account",
        "bind_paths",
    ]:
        value = getattr(args, key, None)
        if value is not None:
            profile_overrides[key] = value

    try:
        if args.pipeline:
            # Pipeline mode
            pipeline_overrides = {
                key: value
                for key, value in {
                    "profile": args.profile,
                    "larcv_path": args.larcv_path,
                    "flashmatch_path": args.flashmatch_path,
                    "spine_path": args.spine_path,
                    "world_size": args.world_size,
                    "batch_size": args.batch_size,
                    "minibatch_size": args.minibatch_size,
                    "num_workers": args.num_workers,
                    "epochs": args.epochs,
                    "iterations": args.iterations,
                }.items()
                if value is not None
            }
            if args.flashmatch:
                pipeline_overrides["flashmatch"] = True
            if args.cvmfs:
                pipeline_overrides["cvmfs"] = True
            if args.expandable_segments:
                pipeline_overrides["expandable_segments"] = True
            pipeline_overrides.update(profile_overrides)
            job_map = submitter.submit_pipeline(
                args.pipeline,
                interactive_runtime=(
                    (args.interactive_runtime or "auto") if args.interactive else None
                ),
                dry_run=args.dry_run,
                preload=args.preload,
                overrides=pipeline_overrides,
                workspace=args.workspace,
                continuation_dir=args.continuation_dir,
                cache_dir=args.cache_dir,
                cache_archive_dir=args.cache_archive_dir,
                audit_dir=args.audit_dir,
                from_stage=args.from_stage,
                to_stage=args.to_stage,
                select_stages=args.select_stage,
                skip_stages=args.skip_stage,
                site=args.site,
                stage_module_weights=args.stage_module_weight,
                stage_overrides=args.stage_override,
                warm_start=args.warm_start,
                source_list=args.source_list[0] if args.source_list else None,
                val_source_list=(
                    args.val_source_list[0] if args.val_source_list else None
                ),
            )
            print(
                "\n=== Pipeline dry-run complete ==="
                if args.dry_run
                else (
                    "\n=== Interactive pipeline complete ==="
                    if args.interactive
                    else "\n=== Pipeline submitted ==="
                )
            )
            for stage, job_ids in job_map.items():
                if job_ids:
                    print(f"{stage}: {', '.join(job_ids)}")

        elif args.interactive:
            # Interactive mode - run directly without SLURM
            files, source_type, named_sources = normalize_source_arguments(
                parser, args.source, args.source_list
            )
            if named_sources:
                parser.error(
                    "target-qualified composite sources are currently supported "
                    "in batch and pipeline modes only"
                )

            exit_code = submitter.run_interactive(
                config=args.config,
                files=files,
                source_type=source_type,
                output=args.output,
                output_suffix=args.output_suffix,
                in_place=args.in_place,
                no_writer=args.no_writer,
                files_per_task=args.files_per_task,
                task_id=args.task_id or 1,
                larcv_path=args.larcv_path,
                flashmatch_path=args.flashmatch_path,
                flashmatch=args.flashmatch,
                cvmfs=args.cvmfs,
                expandable_segments=args.expandable_segments,
                apply_mods=args.apply_mods,
                preload=args.preload,
                set_overrides=args.set_overrides,
                world_size=args.world_size,
                batch_size=args.batch_size,
                minibatch_size=args.minibatch_size,
                num_workers=args.num_workers,
                epochs=args.epochs,
                iterations=args.iterations,
                num_files=args.num_files,
                interactive_runtime=args.interactive_runtime or "auto",
                bind_paths=args.bind_paths,
                spine_path=args.spine_path,
                weight_path=args.weight_path,
                entry_fraction_range=args.entry_fraction_range,
                entry_filter=args.entry_filter,
                num_entries=args.num_entries,
            )
            return exit_code

        else:
            # Single job mode (batch submission)
            files, source_type, named_sources = normalize_source_arguments(
                parser, args.source, args.source_list
            )
            (
                validation_files,
                validation_source_type,
                validation_named_sources,
            ) = normalize_source_arguments(
                parser,
                args.val_source,
                args.val_source_list,
                validation=True,
            )

            job_ids = submitter.submit_job(
                config=args.config,
                files=files,
                source_type=source_type,
                validation_files=validation_files,
                validation_source_type=validation_source_type,
                named_sources=named_sources,
                validation_named_sources=validation_named_sources,
                weight_path=args.weight_path,
                profile=args.profile or "auto",
                job_name=args.job_name,
                output=args.output,
                output_suffix=args.output_suffix,
                in_place=args.in_place,
                no_writer=args.no_writer,
                ntasks=args.ntasks,
                files_per_task=args.files_per_task,
                joint_file_mode=args.joint_file_mode,
                joint_validate_trees=args.joint_validate_trees,
                dependency=args.dependency,
                larcv_path=args.larcv_path,
                flashmatch_path=args.flashmatch_path,
                flashmatch=args.flashmatch,
                cvmfs=args.cvmfs,
                expandable_segments=args.expandable_segments,
                apply_mods=args.apply_mods,
                dry_run=args.dry_run,
                preload=args.preload,
                set_overrides=args.set_overrides,
                world_size=args.world_size,
                batch_size=args.batch_size,
                minibatch_size=args.minibatch_size,
                num_workers=args.num_workers,
                epochs=args.epochs,
                iterations=args.iterations,
                num_files=args.num_files,
                val_num_files=args.val_num_files,
                entry_fraction_range=args.entry_fraction_range,
                val_entry_fraction_range=args.val_entry_fraction_range,
                entry_filter=args.entry_filter,
                val_entry_filter=args.val_entry_filter,
                num_entries=args.num_entries,
                val_num_entries=args.val_num_entries,
                spine_path=args.spine_path,
                stage=args.stage or "inference",
                run_dir=args.run_dir,
                resume=args.resume,
                resume_from=args.resume_from,
                validation_name=args.validation_name,
                rerun_validation=args.rerun_validation,
                tensorboard=args.tensorboard,
                **profile_overrides,
            )

            if job_ids and not args.dry_run:
                print(f"\n=== Submitted job IDs: {', '.join(job_ids)} ===")

    except (FileNotFoundError, TypeError, ValueError, OSError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
