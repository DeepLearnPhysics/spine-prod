"""Single-job planning, template rendering, and scheduler submission."""

import json
import math
import shlex
import sys
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..client import PBSClient, SlurmClient
from ..runs import RunManager
from ..sites import validate_allocation
from .base import SubmissionComponent
from .render import render_script
from .sharding import plan_shards, survey_sources
from .validation import validate_request


class BatchRunner(SubmissionComponent):
    """Plan and submit one inference, training, or validation job."""

    def classify_config_request(self, config: str) -> tuple[bool, str]:
        """Classify whether a config request should resolve to detector latest.

        Parameters
        ----------
        config : str
            User-provided config path or shorthand.

        Returns
        -------
        Tuple[bool, str]
            A tuple of ``(is_latest, config_name)`` where ``config_name`` is the
            normalized user-facing name for job naming.
        """
        config = self.config_mgr.normalize_config_request(config)
        config_path = Path(config)
        config_name = config_path.stem

        if config_name == "latest" or "latest" in config_path.parts:
            return True, "latest"

        config_str = config_path.as_posix().rstrip("/")
        for detector, detector_config in self.profiles.get("detectors", {}).items():
            configs_dir = detector_config.get("configs_dir")
            config_dirs = [configs_dir] if configs_dir else []
            config_dirs.append(f"convert/{detector}")

            for candidate_dir in config_dirs:
                rel_configs_dir = candidate_dir.rstrip("/")
                if config_str in (rel_configs_dir, f"config/{rel_configs_dir}"):
                    return True, "latest"

                if (
                    config_path.is_absolute()
                    and config_path.resolve()
                    == (self.basedir / "config" / rel_configs_dir).resolve()
                ):
                    return True, "latest"

        return False, config_name

    @staticmethod
    def warn_flashmatch_noop() -> None:
        """Warn that the legacy flashmatch flag no longer changes behavior."""
        print(
            "WARNING: --flashmatch is deprecated and is now a no-op. "
            "OpT0Finder is already included in the SPINE container.",
            file=sys.stderr,
        )

    def get_batch_client(self, profile_config: dict):
        """Get the batch client for a profile."""
        if self.is_interactive:
            return self.batch_client
        scheduler = profile_config.get("scheduler")
        site = profile_config.get("site", "s3df")

        if scheduler is None:
            scheduler = "pbs" if site in ("anl", "polaris") else "slurm"

        if scheduler == "slurm":
            return SlurmClient(self.basedir, self.jobs_dir)
        if scheduler == "pbs":
            return PBSClient(self.basedir, self.jobs_dir)

        raise ValueError(
            f"Unknown scheduler in profile: {scheduler}, must specify 'slurm' or 'pbs'"
        )

    def get_template_name(self, profile_config: dict) -> str:
        """Get the job template for a profile."""
        if profile_config.get("template"):
            return profile_config["template"]

        site = profile_config.get("site", "s3df")
        if site == "nersc":
            return "job_template_nersc.sbatch"
        if site == "s3df":
            return "job_template_s3df.sbatch"
        if site in ("anl", "polaris"):
            return "job_template_anl.pbs"

        raise ValueError(
            f"Unknown site in profile: {site}, must specify 's3df', 'nersc', or 'anl'"
        )

    @staticmethod
    def resolve_files_per_task(
        num_files: int,
        ntasks: int | None = None,
        files_per_task: int | None = None,
    ) -> int:
        """Resolve the effective files-per-task policy for a submission."""
        if ntasks is not None and ntasks < 1:
            raise ValueError("--ntasks must be >= 1")

        if files_per_task is not None:
            if files_per_task < 1:
                raise ValueError("--files-per-task must be >= 1")
            return files_per_task

        if ntasks is not None:
            return max(1, math.ceil(num_files / ntasks))

        return max(1, num_files)

    def submit_job(
        self,
        config: str,
        files: list[str] | None = None,
        source_type: str = "source",
        validation_files: list[str] | None = None,
        validation_source_type: str = "source",
        named_sources: Mapping[str, Mapping[str, Any]] | None = None,
        validation_named_sources: Mapping[str, Mapping[str, Any]] | None = None,
        module_weights: Mapping[str, str] | None = None,
        warm_start_path: str | None = None,
        warm_start_modules: Mapping[str, str] | None = None,
        weight_path: str | None = None,
        export_weights: str | None = None,
        profile: str = "auto",
        job_name: str | None = None,
        output: str | None = None,
        output_suffix: str | None = None,
        output_source_list: str | None = None,
        in_place: bool = False,
        cache_repository: str | None = None,
        cache_stage: str | None = None,
        no_writer: bool = False,
        ntasks: int | None = None,
        files_per_task: int | None = None,
        joint_file_mode: str = "broadcast",
        joint_validate_trees: bool = False,
        dependency: str | None = None,
        larcv_path: str | None = None,
        flashmatch_path: str | None = None,
        flashmatch: bool = False,
        cvmfs: bool = False,
        expandable_segments: bool = False,
        apply_mods: list[str] | None = None,
        dry_run: bool = False,
        preload: bool = False,
        set_overrides: list[str] | None = None,
        world_size: int | None = None,
        batch_size: int | None = None,
        minibatch_size: int | None = None,
        num_workers: int | None = None,
        epochs: float | None = None,
        iterations: int | None = None,
        num_files: int | None = None,
        val_num_files: int | None = None,
        num_entries: int | None = None,
        val_num_entries: int | None = None,
        entry_fraction_range: tuple[float, float] | None = None,
        val_entry_fraction_range: tuple[float, float] | None = None,
        entry_filter: str | None = None,
        val_entry_filter: str | None = None,
        spine_path: str | None = None,
        stage: str = "inference",
        run_dir: str | None = None,
        resume: bool = False,
        resume_from: str | None = None,
        validation_name: str | None = None,
        rerun_validation: bool = False,
        tensorboard: bool = False,
        allow_missing_inputs: bool = False,
        retry: bool = False,
        continuation: dict | None = None,
        continuation_dir: str | None = None,
        **profile_overrides,
    ) -> list[str]:
        """Submit batch job for SPINE processing.

        Parameters
        ----------
        config : str
            Path to SPINE configuration file
        files : List[str], optional
            List of input files (direct paths/globs or source list path). If not
            provided, SPINE uses the inputs already configured in ``config``.
        source_type : str, optional
            Either 'source' (direct paths/globs) or 'source_list' (text file),
            by default 'source'
        validation_files : List[str], optional
            Validation input files, globs, or one validation source-list path.
        validation_source_type : str, optional
            Either 'source' or 'source_list' for ``validation_files``.
        named_sources : mapping, optional
            Target-qualified source selectors for a composite dataset.
        validation_named_sources : mapping, optional
            Target-qualified validation selectors for a composite dataset.
        module_weights : mapping, optional
            Model module names mapped to checkpoint paths.
        warm_start_path : str, optional
            Full-chain checkpoint used to initialize declared stage modules.
        warm_start_modules : mapping, optional
            Destination modules mapped to their source checkpoint namespaces.
        weight_path : str, optional
            Complete-model checkpoint override forwarded to SPINE.
        export_weights : str, optional
            Compose configured module checkpoints into this model artifact.
        profile : str, optional
            Resource profile name or 'auto', by default 'auto'
        job_name : str, optional
            Custom job name, by default None
        output : str, optional
            Output file path, by default None
        output_suffix : str, optional
            Output HDF5 suffix when output names are derived from input files,
            by default None
        output_source_list : str, optional
            Write the deterministic source-routed output paths to this text
            file for dependent pipeline stages.
        in_place : bool, optional
            Leave the writer destination entirely config-defined. This suppresses
            all automatic ``--output*`` arguments so SPINE can extend staged
            caches through its transactional sidecar mechanism.
        cache_repository, cache_stage : str, optional
            Logical cache destination and stage. Together these enable fenced
            parallel publication across scheduler-array tasks.
        no_writer : bool, optional
            Deprecated and ignored. SPINE v0.15.3+ safely ignores output options
            when the configuration has no writer.
        ntasks : int, optional
            Target number of tasks when ``files_per_task`` is omitted, or the
            scheduler array concurrency cap when ``files_per_task`` is set.
        files_per_task : int, optional
            Files to process per task. If omitted, all explicit input files run
            in a single task unless ``ntasks`` requests an even split.
        joint_file_mode : str, default "broadcast"
            Joint-dataset file sharding policy. ``broadcast`` partitions primary
            files and gives every task all secondary files. ``paired`` truncates
            both ordered lists to the shorter length and partitions matching
            primary/secondary file indexes together. ``balanced`` surveys ROOT
            entry counts and assigns disjoint secondary slices to primary groups.
        joint_validate_trees : bool, default False
            Validate all LArCV tree entry counts during a balanced survey.
            Otherwise use one reference tree per file.
        dependency : str, optional
            Batch scheduler dependency string, by default None
        larcv_path : str, optional
            Custom LArCV installation path, by default None
        flashmatch_path : str, optional
            Custom flash-matching installation path, by default None
        flashmatch : bool, optional
            Deprecated compatibility option. OpT0Finder is provided by the SPINE
            container and no external setup is needed.
        cvmfs : bool, optional
            Expose CVMFS inside the container, by default False
        expandable_segments : bool, optional
            Enable PyTorch CUDA expandable memory segments before SPINE starts,
            by default False.
        apply_mods : List[str], optional
            List of modifiers to apply (e.g., ['data', 'lite']), by default None
        dry_run : bool, optional
            Show what would be submitted without submitting, by default False
        preload : bool, optional
            Preload !download assets before submitting, by default False
        set_overrides : List[str], optional
            SPINE config overrides in KEY=VALUE form, passed as ``--set``.
        world_size : int, optional
            Total SPINE process count across all allocated nodes; must match the GPU allocation.
        batch_size : int, optional
            Global SPINE data-loader batch size.
        minibatch_size : int, optional
            Per-process/GPU SPINE data-loader batch size.
        num_workers : int, optional
            Number of SPINE data-loader workers.
        epochs : float, optional
            Number of SPINE training epochs.
        iterations : int, optional
            Number of SPINE driver iterations.
        num_files : int, optional
            Maximum number of resolved main-dataset files to use.
        val_num_files : int, optional
            Maximum number of resolved validation-dataset files to use.
        num_entries : int, optional
            Maximum number of main-dataset entries to process.
        val_num_entries : int, optional
            Maximum number of validation-dataset entries to process.
        entry_fraction_range : tuple[float, float], optional
            Half-open fractional range of main-dataset entries to process.
        val_entry_fraction_range : tuple[float, float], optional
            Half-open fractional range of validation entries to process.
        entry_filter : str, optional
            File-aware eligibility manifest for the input dataset.
        val_entry_filter : str, optional
            File-aware eligibility manifest for the validation dataset.
        spine_path : str, optional
            Override the SPINE executable with a checkout directory or an
            explicit executable path.
        stage : str, optional
            Lifecycle stage: inference, train, or validation.
        run_dir : str, optional
            Explicit persistent run directory. Required for train and validation.
        resume : bool, optional
            Resume training from the numerically latest checkpoint.
        resume_from : str, optional
            Resume training from a specific checkpoint within the run.
        validation_name : str, optional
            Name for a non-primary validation suite.
        rerun_validation : bool, optional
            Include checkpoints that already have complete validation logs.
        tensorboard : bool, optional
            Enable stage-specific TensorBoard event logging.
        allow_missing_inputs : bool, optional
            Preserve direct paths and glob patterns expected from an upstream
            pipeline stage. This internal pipeline option does not relax
            source-list resolution.
        retry : bool, optional
            Reuse an existing pipeline stage directory while preserving prior
            submissions. Training resumes its latest checkpoint when present.
        continuation : dict, optional
            Allocation policy and total runtime budget for resumable training.
        continuation_dir : str, optional
            Durable controller directory, separate from training outputs.
        **profile_overrides
            Override profile settings

        Returns
        -------
        List[str]
            List of submitted job IDs
        """
        config = self.config_mgr.normalize_config_request(config)

        if flashmatch and not flashmatch_path:
            self.warn_flashmatch_noop()
        if no_writer:
            self.context.spine_cli.warn_no_writer_deprecated()

        validate_request(
            self.file_handler,
            files=files,
            validation_files=validation_files,
            named_sources=named_sources,
            validation_named_sources=validation_named_sources,
            warm_start_path=warm_start_path,
            warm_start_modules=warm_start_modules,
            weight_path=weight_path,
            export_weights=export_weights,
            output=output,
            output_suffix=output_suffix,
            output_source_list=output_source_list,
            in_place=in_place,
            cache_repository=cache_repository,
            cache_stage=cache_stage,
            ntasks=ntasks,
            files_per_task=files_per_task,
            joint_file_mode=joint_file_mode,
            joint_validate_trees=joint_validate_trees,
            num_files=num_files,
            val_num_files=val_num_files,
            num_entries=num_entries,
            val_num_entries=val_num_entries,
            entry_fraction_range=entry_fraction_range,
            val_entry_fraction_range=val_entry_fraction_range,
            val_entry_filter=val_entry_filter,
            stage=stage,
            run_dir=run_dir,
            resume=resume,
            resume_from=resume_from,
            validation_name=validation_name,
            rerun_validation=rerun_validation,
        )

        file_list = []
        if files:
            file_list = self.file_handler.parse_files(
                files,
                source_type,
                allow_missing=allow_missing_inputs,
            )
            if not file_list:
                raise ValueError("No input files found")
            file_list = self.file_handler.limit_files(file_list, num_files)
            print(f"Found {len(file_list)} file(s) to process")
        elif not named_sources:
            if ntasks is not None or files_per_task is not None:
                raise ValueError(
                    "Cannot use --ntasks/--files-per-task without "
                    "--source/--source-list"
                )
            if output is not None or output_suffix is not None:
                raise ValueError(
                    "Cannot use --output/--output-suffix without "
                    "--source/--source-list"
                )
            print("No input files provided; using inputs defined in the config")
        else:
            print(f"Using {len(named_sources)} named dataset source(s)")

        validation_file_list = []
        if validation_files:
            validation_file_list = self.file_handler.parse_files(
                validation_files,
                validation_source_type,
                allow_missing=allow_missing_inputs,
            )
            if not validation_file_list:
                raise ValueError("No validation input files found")
            validation_file_list = self.file_handler.limit_files(
                validation_file_list, val_num_files
            )
            print(f"Found {len(validation_file_list)} validation file(s)")

        joint_named_sources = bool(
            named_sources
            and "primary" in named_sources
            and "secondary" in named_sources
            and "cache" not in named_sources
        )
        if joint_file_mode in ("paired", "balanced") and not joint_named_sources:
            raise ValueError(
                "Paired joint files require named primary and secondary sources"
            )
        if joint_file_mode in ("paired", "balanced") and stage != "inference":
            raise ValueError("Paired joint files are valid only for inference jobs")
        balanced_joint_sources = joint_file_mode == "balanced"
        if balanced_joint_sources:
            if set(named_sources) != {"primary", "secondary"}:
                raise ValueError(
                    "Balanced joint sharding requires exactly primary and secondary"
                )
            if allow_missing_inputs:
                raise ValueError("Balanced joint sharding must survey existing inputs")
            if num_entries is not None or entry_fraction_range is not None:
                raise ValueError(
                    "Balanced joint sharding cannot combine entry selection overrides"
                )
            for override in set_overrides or []:
                key = override.split("=", 1)[0]
                if key.startswith(("io.loader.dataset", "io.loader.sampler")):
                    raise ValueError(
                        "Balanced joint sharding manages dataset and sampler overrides"
                    )
        broadcast_joint_sources = joint_named_sources and joint_file_mode == "broadcast"
        validation_joint_named_sources = bool(
            validation_named_sources
            and "primary" in validation_named_sources
            and "secondary" in validation_named_sources
            and "cache" not in validation_named_sources
        )

        effective_named_sources = named_sources
        named_source_file_count = None
        if named_sources and (num_files is not None or joint_file_mode == "paired"):
            resolved = self.file_handler.parse_named_sources(
                named_sources,
                allow_missing=allow_missing_inputs,
                aligned=not joint_named_sources,
            )
            if joint_file_mode == "paired":
                primary_count = len(resolved["primary"])
                secondary_count = len(resolved["secondary"])
                limited = self.file_handler.pair_joint_sources(resolved, num_files)
                pair_count = len(limited["primary"])
                print("Paired joint submission:")
                print(f"  Primary files:   {primary_count}")
                print(f"  Secondary files: {secondary_count}")
                print(f"  File pairs:      {pair_count}")
                if primary_count > pair_count:
                    print(f"  Ignored primary: {primary_count - pair_count}")
                if secondary_count > pair_count:
                    print(f"  Ignored secondary: {secondary_count - pair_count}")
            else:
                limited = self.file_handler.limit_named_sources(
                    resolved,
                    num_files,
                    primary_only=joint_named_sources,
                )
            effective_named_sources = {
                target: {"source": paths} for target, paths in limited.items()
            }
            named_source_file_count = len(
                limited["primary"]
                if joint_named_sources
                else next(
                    paths for target, paths in limited.items() if target != "cache"
                )
            )

        effective_validation_named_sources = validation_named_sources
        validation_named_source_file_count = None
        if validation_named_sources and val_num_files is not None:
            resolved = self.file_handler.parse_named_sources(
                validation_named_sources,
                allow_missing=allow_missing_inputs,
                aligned=not validation_joint_named_sources,
            )
            limited = self.file_handler.limit_named_sources(
                resolved,
                val_num_files,
                primary_only=validation_joint_named_sources,
            )
            effective_validation_named_sources = {
                target: {"source": paths} for target, paths in limited.items()
            }
            validation_named_source_file_count = len(
                limited["primary"]
                if validation_joint_named_sources
                else next(
                    paths for target, paths in limited.items() if target != "cache"
                )
            )

        # Detect detector first
        detector = self.config_mgr.detect_detector(config)
        config_family = self.config_mgr.detect_config_family(config)

        # Classify before resolving because latest may be a directory shorthand
        # or a virtual path that is materialized in the job workspace below.
        is_latest, config_name = self.classify_config_request(config)

        # Resolve ordinary files before persistent lifecycle bookkeeping reads
        # them. Latest shorthands are directories or virtual paths and are
        # materialized below instead.
        if not is_latest:
            config = str(self.config_mgr.resolve_config_path(config))

        if not job_name:
            job_name = f"spine_{detector}_{config_name}"

        if run_dir:
            job_dir = Path(run_dir).expanduser().resolve()
            if stage == "inference":
                if job_dir.exists() and any(job_dir.iterdir()) and not retry:
                    raise ValueError(f"Inference run directory is not empty: {job_dir}")
                job_dir.mkdir(parents=True, exist_ok=True)
        else:
            job_dir = self.batch_client.create_job_dir(job_name)

        config_workspace = job_dir
        if stage != "inference":
            config_workspace = job_dir / ".spine-prod" / "configs"
            config_workspace.mkdir(parents=True, exist_ok=True)

        # Handle "latest" config generation
        if is_latest:
            print(f"\nDetected 'latest' {config_family} config request for {detector}")
            config = self.config_mgr.create_latest_config(
                detector, config_workspace, family=config_family
            )
            config_name = Path(config).stem

        # Apply modifiers if specified
        original_config = config
        if apply_mods:
            # Pass detector if config was generated (to find modifiers in config dir)
            config = self.config_mgr.create_composite_config(
                config,
                apply_mods,
                config_workspace,
                detector=detector if is_latest else None,
                family=config_family if is_latest else None,
            )

        if preload:
            self.context.preload_downloads(config)

        named_source_overrides = self.context.spine_cli.format_named_sources(
            effective_named_sources
        )
        validation_named_source_overrides = self.context.spine_cli.format_named_sources(
            effective_validation_named_sources, validation=True
        )
        weight_path_override = self.context.spine_cli.format_weight_path(weight_path)
        export_weight_override = self.context.spine_cli.format_export_weights(
            export_weights
        )
        spine_cmd, extra_bind_root = self.context.runtime.resolve_spine_command(
            spine_path
        )
        cache_cmd = None
        cache_bind_root = None
        if cache_repository:
            cache_cmd, cache_bind_root = (
                self.context.runtime.resolve_spine_cache_command(spine_path)
            )
        _, larcv_bind_root = self.context.runtime.resolve_setup_path(
            larcv_path, "--larcv-path"
        )
        _, flashmatch_bind_root = self.context.runtime.resolve_setup_path(
            flashmatch_path, "--flashmatch-path"
        )

        # Detect detector and get profile
        profile_config = self.config_mgr.get_profile(profile, detector)
        site = profile_config.get("site", "s3df")
        from ..pipeline.storage import validate_cache_storage

        validate_cache_storage({"cache_repository": cache_repository}, site)
        scheduler = profile_config.get("scheduler")
        if scheduler is None:
            scheduler = "pbs" if site in ("anl", "polaris") else "slurm"
        if scheduler == "pbs" and profile_overrides.get("exclude"):
            raise ValueError("--exclude is only supported by Slurm profiles")
        if site == "s3df" and "gpus_per_node" in profile_overrides:
            raise ValueError("--gpus-per-node is not valid for S3DF profiles")
        if site != "s3df" and "gpus" in profile_overrides:
            raise ValueError(f"--gpus is not valid for {site.upper()} profiles")
        profile_config.update(profile_overrides)
        if int(profile_config.get("nodes", 1)) > 1 and (
            stage != "train"
            or export_weights
            or ntasks is not None
            or files_per_task is not None
        ):
            raise ValueError(
                "Multi-node allocations support ordinary training jobs only"
            )
        continuation_policy = None
        if continuation is not None:
            from ..continuation.policy import profile_policy
            from ..continuation.state import validate_storage

            if stage != "train" or ntasks is not None or files_per_task is not None:
                raise ValueError("Continuation supports ordinary training jobs only")
            validate_storage(continuation_dir, site)
            continuation_policy = profile_policy(
                self.profiles, profile_config, continuation
            )

        if not self.is_interactive:
            validate_allocation(self.profiles, profile_config)
        world_size = self.context.spine_cli.align_world_size(profile_config, world_size)
        spine_runtime_options = self.context.spine_cli.format_runtime_options(
            world_size,
            batch_size,
            minibatch_size,
            num_workers,
            epochs,
            iterations,
        )
        entry_fraction_options = self.context.spine_cli.format_entry_fraction_ranges(
            entry_fraction_range,
            val_entry_fraction_range,
        )
        num_entry_options = self.context.spine_cli.format_num_entries(
            num_entries,
            val_num_entries,
        )
        entry_filter_options = self.context.spine_cli.format_entry_filters(
            entry_filter,
            val_entry_filter,
        )
        extra_bind_roots = [
            root
            for root in [
                larcv_bind_root,
                flashmatch_bind_root,
                extra_bind_root,
                cache_bind_root,
                continuation_dir,
            ]
            if root
        ]
        if extra_bind_roots:
            bind_paths = profile_config.get("bind_paths")
            if not bind_paths:
                bind_paths = self.context.runtime.default_bind_paths_for_site(
                    profile_config.get("site", "s3df")
                )
            profile_config["bind_paths"] = self.context.runtime.merge_bind_paths(
                bind_paths, extra_bind_roots
            )

        # Get account
        account = profile_config.get("account")
        if not account and detector in self.profiles["detectors"]:
            profile_config["account"] = self.profiles["detectors"][detector].get(
                "account", self.profiles["defaults"]["account"]
            )

        lifecycle_args = []
        selected_checkpoints = []
        resume_checkpoint = None
        input_manifest = None
        validation_input_manifest = None
        if stage == "train":
            resume_checkpoint = RunManager.prepare_training_run(
                job_dir,
                config,
                resume=resume,
                resume_from=resume_from,
                retry=retry,
            )
            lifecycle_args.extend(
                ["--weight-prefix", shlex.quote(str(job_dir / "weights" / "snapshot"))]
            )
            if resume_checkpoint is not None:
                lifecycle_args.extend(
                    ["--weight-path", shlex.quote(str(resume_checkpoint))]
                )
                lifecycle_args.append("--resume")
            if tensorboard:
                lifecycle_args.extend(
                    [
                        "--tensorboard",
                        "--tensorboard-dir",
                        shlex.quote(str(job_dir / "tensorboard" / "train")),
                    ]
                )
        elif stage == "validation":
            spine_log_path, selected_checkpoints = RunManager.prepare_validation(
                job_dir,
                config,
                validation_name=validation_name,
                rerun=rerun_validation,
            )
            spine_log_dir = str(spine_log_path)
            if not selected_checkpoints:
                print("Validation is up to date; no scheduler job submitted")
                return []

        # Every scheduler submission gets the same immutable attempt layout,
        # including the first inference attempt. This keeps retries uniform.
        attempt_dir = RunManager.create_attempt_dir(job_dir)
        continuation_attempt = None
        control_dir = attempt_dir
        if continuation_policy is not None:
            import hashlib

            from ..continuation.policy import describe_policy, next_request
            from ..continuation.state import reserve

            if continuation_dir is not None:
                control_dir = (
                    Path(continuation_dir)
                    / ".spine-prod"
                    / "attempts"
                    / attempt_dir.name
                )
                control_dir.mkdir(parents=True, exist_ok=True)
            # Include every scientific CLI override and resolved input selection,
            # but keep allocation policy and per-attempt paths out of identity.
            identity_values = dict(
                config=RunManager.config_digest(config),
                world_size=world_size,
                runtime=spine_runtime_options,
                overrides=set_overrides,
                sources=effective_named_sources,
                files=file_list,
                validation_sources=effective_validation_named_sources,
                validation_files=validation_file_list,
                entry_options=entry_fraction_options,
                num_entry_options=num_entry_options,
                entry_filter_options=entry_filter_options,
                module_weights=module_weights,
                weight_path=weight_path,
                warm_start_path=warm_start_path,
                warm_start_modules=warm_start_modules,
            )
            identity = hashlib.sha256(
                json.dumps(identity_values, sort_keys=True).encode()
            ).hexdigest()
            if dry_run:
                request = next_request(continuation_policy, 0)
                continuation_attempt = {"token": "dry-run", "request": request}
            else:
                continuation_attempt = reserve(
                    job_dir,
                    identity,
                    continuation_policy,
                    scheduler,
                    control_dir,
                    site=site,
                    continuation_dir=continuation_dir,
                )
            profile_config["time"] = continuation_attempt["request"]["time"]
            validate_allocation(self.profiles, profile_config)
            print(
                "  Continuation: submission-host controller; downstream deferred until completed"
            )
            print("  " + describe_policy(continuation_policy))
            # Contract variables explicitly cross both Shifter and Apptainer.
            spine_cmd = (
                "env "
                + " ".join(
                    f"{key}={shlex.quote(str(value))}"
                    for key, value in {
                        "SPINE_CONTINUATION_TOKEN": continuation_attempt["token"],
                        "SPINE_PAUSE_FILE": control_dir / "pause",
                        "SPINE_OUTCOME_FILE": control_dir / "outcome.json",
                    }.items()
                )
                + " "
                + (spine_cmd or "spine")
            )
        graceful_stop_file = None
        if stage == "train":
            # Keep the request marker scoped to one immutable submission. A
            # retry therefore cannot inherit a completed attempt's request.
            graceful_stop_file = control_dir / "graceful_stop"
            lifecycle_args.extend(
                [
                    "--graceful-stop-file",
                    shlex.quote(str(graceful_stop_file)),
                ]
            )
        if stage == "inference":
            spine_log_dir = str(attempt_dir)
        elif stage == "validation":
            spine_log_dir = str(spine_log_path)
        else:
            spine_log_dir = str(job_dir)

        if stage == "train" and tensorboard:
            (job_dir / "tensorboard" / "train").mkdir(parents=True, exist_ok=True)
        elif stage == "validation":
            weight_list = attempt_dir / "weights.txt"
            with open(weight_list, "w", encoding="utf-8") as stream:
                for checkpoint in selected_checkpoints:
                    stream.write(f"{checkpoint}\n")
            lifecycle_args.extend(["--weight-list", shlex.quote(str(weight_list))])
            lifecycle_args.extend(["--set", "model.weight_path=null"])
            if rerun_validation:
                lifecycle_args.extend(["--set", "base.overwrite_log=true"])
            if tensorboard:
                tensorboard_dir = job_dir / "tensorboard" / "validation"
                if validation_name:
                    tensorboard_dir /= validation_name
                tensorboard_dir.mkdir(parents=True, exist_ok=True)
                lifecycle_args.extend(
                    [
                        "--tensorboard",
                        "--tensorboard-dir",
                        shlex.quote(str(tensorboard_dir)),
                    ]
                )

        if stage != "inference" and file_list:
            cache_input = (
                source_type == "source"
                and len(file_list) == 1
                and Path(file_list[0]).suffix == ".spine-cache"
            )
            if cache_input:
                lifecycle_args.extend(["--source", shlex.quote(file_list[0])])
            else:
                input_manifest = attempt_dir / "inputs.txt"
                with open(input_manifest, "w", encoding="utf-8") as stream:
                    for file_path in file_list:
                        stream.write(f"{file_path}\n")
                lifecycle_args.extend(
                    ["--source-list", shlex.quote(str(input_manifest))]
                )

        if validation_file_list:
            cache_validation_input = (
                validation_source_type == "source"
                and len(validation_file_list) == 1
                and Path(validation_file_list[0]).suffix == ".spine-cache"
            )
            if cache_validation_input:
                lifecycle_args.extend(
                    ["--val-source", shlex.quote(validation_file_list[0])]
                )
            else:
                validation_input_manifest = attempt_dir / "validation_inputs.txt"
                with open(validation_input_manifest, "w", encoding="utf-8") as stream:
                    for file_path in validation_file_list:
                        stream.write(f"{file_path}\n")
                lifecycle_args.extend(
                    [
                        "--val-source-list",
                        shlex.quote(str(validation_input_manifest)),
                    ]
                )

        effective_set_overrides = list(set_overrides or [])
        effective_module_weights = dict(module_weights or {})
        warm_start_applied = bool(warm_start_path and resume_checkpoint is None)
        if warm_start_applied:
            # Generated values precede explicit stage values, preserving the
            # low-level escape hatches' established precedence.
            warm_start_sets = [
                f"model.modules.{module}.model_name={source}"
                for module, source in warm_start_modules.items()
                if module not in effective_module_weights
            ]
            effective_set_overrides = warm_start_sets + effective_set_overrides
            warm_start_weights = {
                module: warm_start_path for module in warm_start_modules
            }
            warm_start_weights.update(effective_module_weights)
            effective_module_weights = warm_start_weights
            print(f"Warm-starting training modules from {warm_start_path}")
        elif warm_start_path:
            print(
                "Ignoring pipeline warm start because a resumable stage "
                f"checkpoint was found: {resume_checkpoint}"
            )

        spine_cli_overrides = self.context.spine_cli.format_set_overrides(
            effective_set_overrides
        )
        module_weight_overrides = self.context.spine_cli.format_module_weights(
            effective_module_weights
        )
        extra_args = " ".join(lifecycle_args)
        spine_cli_overrides = " ".join(
            part
            for part in [
                spine_runtime_options,
                num_entry_options,
                entry_fraction_options,
                entry_filter_options,
                spine_cli_overrides,
                named_source_overrides,
                validation_named_source_overrides,
                module_weight_overrides,
                weight_path_override,
                export_weight_override,
                extra_args,
            ]
            if part
        )

        output_dir = None
        if not in_place:
            output_dir, output_suffix = (
                self.context.spine_cli.default_writer_output_settings(
                    job_dir, config, output_suffix
                )
            )
        # Composite datasets have no flat file list, but their writer output
        # is still a first-class CLI override.
        if not in_place and (file_list or named_sources) and output:
            output_path = Path(output)
            if output_path.suffix:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                output_path.mkdir(parents=True, exist_ok=True)
        if output_source_list:
            assert output is not None and output_suffix is not None
            output_manifest_path = Path(output_source_list)
            output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
            cache_paths = self.file_handler.stage_cache_output_paths(
                file_list, output, output_suffix
            )
            with output_manifest_path.open("w", encoding="utf-8") as stream:
                for cache_path in cache_paths:
                    stream.write(f"{cache_path}\n")
        output_args = (
            self.context.spine_cli.format_output_args(output, output_dir, output_suffix)
            if not in_place and (file_list or named_sources) and output
            else ""
        )

        file_chunks = [[]]
        resolved_named_sources = None
        balanced_shards = None
        inference_source_count = len(file_list)
        concurrent_task_limit = None
        if stage == "inference" and file_list:
            max_array_size = self.profiles["defaults"]["max_array_size"]
            effective_files_per_task = self.resolve_files_per_task(
                len(file_list), ntasks=ntasks, files_per_task=files_per_task
            )
            file_chunks = self.file_handler.chunk_files(
                file_list, max_array_size, effective_files_per_task
            )
            if files_per_task is not None and ntasks is not None:
                concurrent_task_limit = ntasks
        elif stage == "inference" and effective_named_sources:
            resolved_named_sources = self.file_handler.parse_named_sources(
                effective_named_sources,
                allow_missing=allow_missing_inputs,
                aligned=not (broadcast_joint_sources or balanced_joint_sources),
            )
            resolved_named_sources = self.file_handler.limit_named_sources(
                resolved_named_sources,
                num_files,
                primary_only=broadcast_joint_sources or balanced_joint_sources,
            )
            partitioned_sources = {
                target: paths
                for target, paths in resolved_named_sources.items()
                if target != "cache"
            }
            source_count = (
                len(partitioned_sources["primary"])
                if joint_named_sources
                else len(next(iter(partitioned_sources.values())))
            )
            named_source_file_count = source_count
            inference_source_count = source_count
            max_array_size = self.profiles["defaults"]["max_array_size"]
            effective_files_per_task = self.resolve_files_per_task(
                source_count, ntasks=ntasks, files_per_task=files_per_task
            )
            file_chunks = self.file_handler.chunk_files(
                list(range(source_count)), max_array_size, effective_files_per_task
            )
            if balanced_joint_sources:
                # SPINE readers sort input paths before constructing entry offsets.
                partitioned_sources = {
                    target: sorted(paths)
                    for target, paths in partitioned_sources.items()
                }
                counts = survey_sources(
                    partitioned_sources,
                    job_dir / "entry_counts.json",
                    validate_trees=joint_validate_trees,
                )
                balanced_shards = plan_shards(
                    partitioned_sources, counts, effective_files_per_task
                )
                file_chunks = self.file_handler.chunk_files(
                    list(range(len(balanced_shards))), max_array_size, 1
                )
                totals = {target: sum(values) for target, values in counts.items()}
                usable = sum(shard["entries"] for shard in balanced_shards)
                print(f"Balanced joint submission: {usable} entry pairs")
                for target, total in totals.items():
                    print(f"  {target}: {total} entries, {total - usable} unused")
                (attempt_dir / "joint_shards.json").write_text(
                    json.dumps(
                        {"totals": totals, "counts": counts, "shards": balanced_shards},
                        indent=2,
                    )
                )
            if files_per_task is not None and ntasks is not None:
                concurrent_task_limit = ntasks

        task_count = sum(len(chunk) for chunk in file_chunks)
        has_array = stage == "inference" and task_count > 1
        publication_id = None
        if cache_repository:
            if inference_source_count < 1:
                raise ValueError("Parallel cache publication requires input sources")
            publication_id = uuid.uuid4().hex
            cache_overrides = " ".join(
                [
                    "--set io.writer.parallel=true",
                    f"--set io.writer.expected_sources={inference_source_count}",
                ]
            )
            spine_cli_overrides = " ".join(
                part for part in (spine_cli_overrides, cache_overrides) if part
            )
        RunManager.expose_attempt_logs(job_dir, has_array)
        print(f"Splitting into {len(file_chunks)} chunk(s)")

        output_manifest = None
        if stage == "inference" and not in_place and not output:
            output_manifest = attempt_dir / "outputs.txt"
            output_manifest.touch()

        job_ids = []
        chunk_dependency = dependency  # Track dependency for chunk chaining
        default_output_location = None
        for chunk_idx, chunk in enumerate(file_chunks):
            task_dir_pattern = None
            file_list_pattern = None
            named_source_args = None
            chunk_output_args = output_args
            chunk_spine_log_dir = spine_log_dir
            task_output_dir = None
            task_output_manifest = None

            array_spec = None
            if len(chunk) > 1:
                array_spec = f"1-{len(chunk)}"
                if concurrent_task_limit is not None and concurrent_task_limit < len(
                    chunk
                ):
                    array_spec += f"%{concurrent_task_limit}"

            if stage == "inference" and file_list:
                if has_array:
                    task_dir_pattern = str(attempt_dir / "tasks" / f"{chunk_idx:03d}_*")
                    file_list_pattern = f"{task_dir_pattern}/inputs.txt"
                    for task_idx, file_group in enumerate(chunk, start=1):
                        task_dir = (
                            attempt_dir / "tasks" / (f"{chunk_idx:03d}_{task_idx}")
                        )
                        task_dir.mkdir(parents=True, exist_ok=True)
                        task_file_list = task_dir / "inputs.txt"
                        with open(task_file_list, "w", encoding="utf-8") as stream:
                            for file_path in file_group:
                                stream.write(f"{file_path}\n")
                        if not output and not in_place:
                            (task_dir / "output").mkdir()
                    chunk_spine_log_dir = "$TASK_DIR"
                    if not output and not in_place:
                        chunk_output_args = " ".join(
                            [
                                "--output-dir $TASK_DIR/output",
                                f"--output-suffix {shlex.quote(output_suffix)}",
                            ]
                        )
                        default_output_location = str(attempt_dir / "tasks")
                        task_output_dir = "$TASK_DIR/output"
                        task_output_manifest = "$TASK_DIR/outputs.txt"
                else:
                    input_manifest = attempt_dir / "inputs.txt"
                    with open(input_manifest, "w", encoding="utf-8") as stream:
                        for file_path in chunk[0]:
                            stream.write(f"{file_path}\n")
                    file_list_pattern = str(input_manifest)
                    if not output and not in_place:
                        scalar_output = attempt_dir / "output"
                        scalar_output.mkdir()
                        chunk_output_args = " ".join(
                            [
                                f"--output-dir {shlex.quote(str(scalar_output))}",
                                f"--output-suffix {shlex.quote(output_suffix)}",
                            ]
                        )
                        default_output_location = str(scalar_output)
                        task_output_dir = str(scalar_output)
                        task_output_manifest = str(
                            attempt_dir / f"outputs_{chunk_idx:03d}.txt"
                        )
            elif stage == "inference" and resolved_named_sources:
                # Each task receives aligned manifests for every mixed-dataset
                # target. The first manifest also drives template diagnostics.
                target_names = list(partitioned_sources)
                task_dir_pattern = str(attempt_dir / "tasks" / f"{chunk_idx:03d}_*")
                file_list_pattern = f"{task_dir_pattern}/{target_names[0]}.txt"
                for task_idx, index_group in enumerate(chunk, start=1):
                    task_dir = attempt_dir / "tasks" / f"{chunk_idx:03d}_{task_idx}"
                    task_dir.mkdir(parents=True, exist_ok=True)
                    if not output and not in_place:
                        (task_dir / "output").mkdir()
                    shard = (
                        balanced_shards[index_group[0]]
                        if balanced_shards is not None
                        else None
                    )
                    if shard:
                        for target in ("primary", "secondary"):
                            (task_dir / f"{target}.skip").write_text(
                                str(shard[target]["n_skip"])
                            )
                        (task_dir / "entries.count").write_text(str(shard["entries"]))
                    for target, source_files in partitioned_sources.items():
                        manifest = task_dir / f"{target}.txt"
                        with manifest.open("w", encoding="utf-8") as stream:
                            selected_files = (
                                source_files
                                if balanced_joint_sources
                                or (broadcast_joint_sources and target == "secondary")
                                else [source_files[index] for index in index_group]
                            )
                            if shard:
                                selected_files = shard[target]["files"]
                            for source_file in selected_files:
                                stream.write(f"{source_file}\n")
                task_list_args = " ".join(
                    f"{target}=$TASK_DIR/{target}.txt" for target in target_names
                )
                named_source_args = f"--source-list {task_list_args}"
                if "cache" in resolved_named_sources:
                    cache_path = resolved_named_sources["cache"][0]
                    named_source_args = " ".join(
                        [
                            f"--source {shlex.quote(f'cache={cache_path}')}",
                            named_source_args,
                        ]
                    )
                # Replace the global full-list overrides with task-local lists.
                chunk_spine_overrides = spine_cli_overrides.replace(
                    named_source_overrides, named_source_args, 1
                )
                if balanced_joint_sources:
                    for target in ("primary", "secondary"):
                        prefix = f"io.loader.dataset.{target}"
                        chunk_spine_overrides += (
                            f' --set {prefix}.n_skip=$(cat "$TASK_DIR/{target}.skip")'
                            f' --set {prefix}.n_entry=$(cat "$TASK_DIR/entries.count")'
                        )
                    # Separate scalar overrides survive both container shell layers.
                    chunk_spine_overrides += (
                        " --set io.loader.sampler={}"
                        " --set io.loader.sampler.name=joint_sequential"
                        " --set io.loader.sampler.drop_last=false"
                    )
                    chunk_spine_overrides += (
                        " --set io.loader.drop_last=false --set io.loader.shuffle=false"
                    )
                chunk_spine_log_dir = "$TASK_DIR"
                if not output and not in_place:
                    chunk_output_args = " ".join(
                        [
                            "--output-dir $TASK_DIR/output",
                            f"--output-suffix {shlex.quote(output_suffix)}",
                        ]
                    )
                    default_output_location = str(attempt_dir / "tasks")
                    task_output_dir = "$TASK_DIR/output"
                    task_output_manifest = "$TASK_DIR/outputs.txt"
            else:
                chunk_spine_overrides = spine_cli_overrides

            if not (stage == "inference" and resolved_named_sources):
                chunk_spine_overrides = spine_cli_overrides

            batch_client = self.get_batch_client(profile_config)
            script_path = render_script(
                batch_client,
                self.get_template_name(profile_config),
                attempt_dir,
                chunk_idx,
                len(file_chunks),
                continuation_attempt=continuation_attempt,
                continuation_policy=continuation_policy,
                continuation_run_dir=str(job_dir),
                continuation_dir=continuation_dir,
                array_spec=array_spec,
                job_name=(
                    continuation_attempt["token"]
                    if continuation_attempt
                    else (
                        f"{job_name}_{chunk_idx}" if len(file_chunks) > 1 else job_name
                    )
                ),
                log_dir=str(attempt_dir),
                stdout_path=(
                    None
                    if array_spec
                    else str(
                        attempt_dir
                        / (f"stdout_{chunk_idx:03d}.log" if has_array else "stdout.log")
                    )
                ),
                stderr_path=(
                    None
                    if array_spec
                    else str(
                        attempt_dir
                        / (f"stderr_{chunk_idx:03d}.log" if has_array else "stderr.log")
                    )
                ),
                dependency=chunk_dependency,
                basedir=str(self.basedir),
                file_list_pattern=file_list_pattern,
                named_source_args=named_source_args,
                input_manifest=(str(input_manifest) if input_manifest else None),
                task_dir_pattern=task_dir_pattern,
                spine_log_dir=chunk_spine_log_dir,
                config=config,
                output=output,
                output_dir=(
                    f"{task_dir_pattern}/output"
                    if task_dir_pattern and not output and not in_place
                    else output_dir
                ),
                output_suffix=output_suffix,
                output_args=chunk_output_args,
                output_manifest=(str(output_manifest) if output_manifest else None),
                task_output_dir=task_output_dir,
                task_output_manifest=task_output_manifest,
                larcv_path=larcv_path,
                flashmatch_path=flashmatch_path,
                flashmatch=flashmatch,
                cvmfs=cvmfs,
                expandable_segments=expandable_segments,
                spine_cmd=spine_cmd or "spine",
                cache_begin_cmd=cache_cmd or "spine-cache",
                cache_repository=cache_repository,
                cache_stage=cache_stage,
                cache_publication_id=publication_id,
                cache_repository_shell=(
                    shlex.quote(cache_repository) if cache_repository else None
                ),
                cache_stage_shell=shlex.quote(cache_stage) if cache_stage else None,
                cache_publication_id_shell=(
                    shlex.quote(publication_id) if publication_id else None
                ),
                spine_cli_overrides=chunk_spine_overrides,
                graceful_stop_file=(
                    str(graceful_stop_file) if graceful_stop_file else None
                ),
                **profile_config,
            )

            # Submit
            print(f"\nSubmitting chunk {chunk_idx + 1}/{len(file_chunks)}:")
            print(f"  Script: {script_path}")
            if file_list:
                num_chunk_files = (
                    sum(len(group) for group in chunk)
                    if stage == "inference"
                    else len(file_list)
                )
                print(f"  Files: {num_chunk_files}")
            elif resolved_named_sources:
                print(f"  Files: {sum(len(group) for group in chunk)} aligned sets")
            else:
                print("  Files: config-defined input list")
            print(f"  Profile: {profile} ({profile_config['description']})")
            if chunk_dependency:
                print(f"  Dependency: {chunk_dependency}")

            job_id = batch_client.submit(script_path, dry_run)
            if continuation_attempt and not dry_run:
                from ..continuation.state import submitted

                submitted(
                    job_dir, continuation_attempt["token"], job_id, continuation_dir
                )
            if job_id:
                job_ids.append(job_id)
                print(f"  Job ID: {job_id}")

                # Chain dependencies: next chunk waits for this chunk to complete
                if len(file_chunks) > 1:
                    chunk_dependency = batch_client.dependency_afterok(job_id)

        # Save metadata
        from spine_prod.version import __version__

        metadata = {
            "spine_prod_version": __version__,
            "job_name": job_name,
            "stage": stage,
            "run_dir": str(job_dir),
            "continuation_dir": continuation_dir,
            "detector": detector,
            "config": config,
            "original_config": original_config if apply_mods else config,
            "applied_modifiers": apply_mods or [],
            "set_overrides": effective_set_overrides,
            "named_sources": named_sources or {},
            "validation_named_sources": validation_named_sources or {},
            "joint_file_mode": joint_file_mode,
            "joint_validate_trees": joint_validate_trees,
            "module_weights": effective_module_weights,
            "warm_start_path": warm_start_path,
            "warm_start_modules": warm_start_modules or {},
            "warm_start_applied": warm_start_applied,
            "weight_path": weight_path,
            "export_weights": export_weights,
            "world_size": world_size,
            "batch_size": batch_size,
            "minibatch_size": minibatch_size,
            "num_workers": num_workers,
            "epochs": epochs,
            "iterations": iterations,
            "num_file_limit": num_files,
            "val_num_file_limit": val_num_files,
            "num_entries": num_entries,
            "val_num_entries": val_num_entries,
            "entry_fraction_range": entry_fraction_range,
            "val_entry_fraction_range": val_entry_fraction_range,
            "entry_filter": entry_filter,
            "val_entry_filter": val_entry_filter,
            "source_type": source_type if files else None,
            "source_inputs": files or [],
            "source_manifest": str(input_manifest) if input_manifest else None,
            "validation_source_type": (
                validation_source_type if validation_files else None
            ),
            "validation_source_inputs": validation_files or [],
            "validation_source_manifest": (
                str(validation_input_manifest) if validation_input_manifest else None
            ),
            "larcv_path": larcv_path,
            "flashmatch_path": flashmatch_path,
            "spine_path": spine_path,
            "cvmfs": cvmfs,
            "expandable_segments": expandable_segments,
            "no_writer": no_writer,
            "in_place": in_place,
            "cache_repository": cache_repository,
            "cache_stage": cache_stage,
            "cache_publication_id": publication_id,
            "profile": profile,
            "profile_config": profile_config,
            "num_files": (
                inference_source_count
                if stage == "inference" and (file_list or resolved_named_sources)
                else len(file_list) if file_list else named_source_file_count
            ),
            "validation_num_files": (
                len(validation_file_list)
                if validation_file_list
                else validation_named_source_file_count
            ),
            "num_chunks": len(file_chunks),
            "files_per_task": files_per_task,
            "resolved_files_per_task": (
                self.resolve_files_per_task(
                    inference_source_count,
                    ntasks=ntasks,
                    files_per_task=files_per_task,
                )
                if stage == "inference" and (file_list or resolved_named_sources)
                else None
            ),
            "ntasks": ntasks,
            "job_ids": job_ids,
            "output": None if in_place else output or default_output_location,
            "output_dir": (
                None if in_place else output_dir if output else default_output_location
            ),
            "output_suffix": output_suffix,
            "output_source_list": output_source_list,
            "output_manifest": str(output_manifest) if output_manifest else None,
            "resume_checkpoint": (
                str(resume_checkpoint) if resume_checkpoint is not None else None
            ),
            "validation_name": validation_name,
            "selected_checkpoints": [str(path) for path in selected_checkpoints],
            "tensorboard": tensorboard,
            "graceful_stop_file": (
                str(graceful_stop_file) if graceful_stop_file else None
            ),
            "submitted": datetime.now().isoformat(),
            "command": " ".join(sys.argv),
        }
        self.batch_client.save_job_metadata(attempt_dir, metadata)
        if stage == "train":
            RunManager.record_training_jobs(job_dir, job_ids)

        print(f"\nRun directory: {job_dir}")
        print(f"Latest attempt: {job_dir}/latest")
        print(f"Submission metadata: {attempt_dir}/job_metadata.json")
        if output_manifest:
            print(f"Output manifest: {output_manifest}")

        return job_ids
