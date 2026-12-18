"""Tests for the submit.py command-line entry point."""

import sys
from unittest.mock import Mock, patch

import pytest

from spine_prod.cli import submit


def run_main(*args, submitter=None):
    """Run the CLI with a mocked Submitter instance."""
    submitter = submitter or Mock()
    with (
        patch.object(sys, "argv", ["submit.py", *args]),
        patch.object(submit, "Submitter", return_value=submitter) as submitter_class,
    ):
        result = submit.main()
    return result, submitter, submitter_class


@pytest.mark.parametrize(
    "values",
    [
        ["plain.root", "primary=named.root"],
        ["=missing-target.root"],
        ["primary="],
    ],
)
def test_normalize_source_arguments_rejects_malformed_qualified_values(values):
    parser = Mock()
    parser.error.side_effect = ValueError("invalid source")

    with pytest.raises(ValueError, match="invalid source"):
        submit.normalize_source_arguments(parser, values, None)


def test_normalize_source_arguments_rejects_duplicate_named_source_lists():
    parser = Mock()
    parser.error.side_effect = ValueError("duplicate source")

    with pytest.raises(ValueError, match="duplicate source"):
        submit.normalize_source_arguments(
            parser,
            None,
            ["primary=first.txt", "primary=second.txt"],
        )


def test_normalize_source_arguments_groups_direct_named_sources():
    parser = Mock()

    files, source_type, named = submit.normalize_source_arguments(
        parser,
        ["primary=first.root", "primary=second.root"],
        None,
    )

    assert files is None
    assert source_type == "source"
    assert named == {"primary": {"source": ["first.root", "second.root"]}}


def test_list_modifiers_prints_discovered_versions(capsys):
    submitter = Mock()
    submitter.list_modifiers.return_value = {
        "config_name": "full_chain_250101",
        "base_version": "250101",
        "modifiers": {
            "data": {"selected": "250101", "available": ["241201", "250101"]}
        },
    }

    result, _, submitter_class = run_main(
        "--list-mods", "infer/example/full_chain_250101.yaml", submitter=submitter
    )

    assert result == 0
    submitter_class.assert_called_once_with(central_dir=False)
    submitter.list_modifiers.assert_called_once_with(
        "infer/example/full_chain_250101.yaml"
    )
    assert "data" in capsys.readouterr().out


def test_list_modifiers_reports_lookup_errors(capsys):
    submitter = Mock()
    submitter.list_modifiers.side_effect = FileNotFoundError("missing config")

    result, _, _ = run_main("--list-mods", "missing.yaml", submitter=submitter)

    assert result == 1
    assert "ERROR: missing config" in capsys.readouterr().err


@pytest.mark.parametrize("dry_run", [False, True])
def test_graceful_stop_routes_existing_job_without_configuration(capsys, dry_run):
    """Graceful completion should be a standalone scheduler operation."""
    submitter = Mock()
    submitter.graceful_stop.return_value = "slurm"

    result, _, _ = run_main(
        "--graceful-stop",
        "12345",
        "--scheduler",
        "slurm",
        *(["--dry-run"] if dry_run else []),
        submitter=submitter,
    )

    assert result == 0
    submitter.graceful_stop.assert_called_once_with(
        "12345", scheduler="slurm", dry_run=dry_run
    )
    output = capsys.readouterr().out
    if dry_run:
        assert "Graceful completion requested" not in output
    else:
        assert "Graceful completion requested for slurm job 12345" in output


def test_graceful_stop_reports_control_failure(capsys):
    """Scheduler signaling failures should produce a concise CLI error."""
    submitter = Mock()
    submitter.graceful_stop.side_effect = RuntimeError("unknown job")

    result, _, _ = run_main("--graceful-stop", "12345", submitter=submitter)

    assert result == 1
    assert "ERROR: unknown job" in capsys.readouterr().err


def test_scheduler_option_requires_graceful_stop():
    """Scheduler selection is not a general submission override."""
    with pytest.raises(SystemExit):
        run_main("--config", "config.yaml", "--scheduler", "pbs")


def test_list_modifiers_prints_multiple_usage_example(capsys):
    submitter = Mock()
    submitter.list_modifiers.return_value = {
        "config_name": "full_chain.yaml",
        "base_version": None,
        "modifiers": {
            "data": {"selected": "250101", "available": ["250101"]},
            "lite": {"selected": "250102", "available": ["250102"]},
        },
    }

    result, _, _ = run_main("--list-mods", "full_chain.yaml", submitter=submitter)

    assert result == 0
    output = capsys.readouterr().out
    assert "version: unversioned" in output
    assert "--apply-mods data lite" in output


def test_list_modifiers_explains_empty_result(capsys):
    submitter = Mock()
    submitter.list_modifiers.return_value = {
        "config_name": "full_chain.yaml",
        "base_version": None,
        "modifiers": {},
    }

    result, _, _ = run_main(
        "--list-mods", "infer/example/full_chain.yaml", submitter=submitter
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "(none found)" in output
    assert "example/modifier/" in output


def test_interactive_mode_forwards_runtime_options():
    submitter = Mock()
    submitter.run_interactive.return_value = 7

    result, _, _ = run_main(
        "--config",
        "config.yaml",
        "--source-list",
        "files.txt",
        "--interactive",
        "--task-id",
        "3",
        "--interactive-runtime",
        "container",
        "--world-size",
        "4",
        "--minibatch-size",
        "2",
        "--num-workers",
        "8",
        "--epochs",
        "25",
        "--weight-path",
        "/weights/full.ckpt",
        "--entry-filter",
        "/filters/accepted.yaml",
        "--set",
        "model.detect_anomaly=true",
        submitter=submitter,
    )

    assert result == 7
    submitter.run_interactive.assert_called_once()
    kwargs = submitter.run_interactive.call_args.kwargs
    assert kwargs["files"] == ["files.txt"]
    assert kwargs["source_type"] == "source_list"
    assert kwargs["task_id"] == 3
    assert kwargs["interactive_runtime"] == "container"
    assert kwargs["world_size"] == 4
    assert kwargs["minibatch_size"] == 2
    assert kwargs["num_workers"] == 8
    assert kwargs["epochs"] == 25
    assert kwargs["weight_path"] == "/weights/full.ckpt"
    assert kwargs["entry_filter"] == "/filters/accepted.yaml"
    assert kwargs["set_overrides"] == ["model.detect_anomaly=true"]


def test_interactive_rejects_paired_joint_mode():
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--config",
            "config.yaml",
            "--interactive",
            "--joint-file-mode",
            "paired",
        )


def test_interactive_rejects_named_sources():
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--config",
            "config.yaml",
            "--interactive",
            "--source",
            "primary=input.root",
        )


def test_batch_mode_forwards_profile_overrides(capsys):
    submitter = Mock()
    submitter.submit_job.return_value = ["123", "124"]

    result, _, submitter_class = run_main(
        "--config",
        "config.yaml",
        "--source",
        "input.root",
        "--central-dir",
        "--partition",
        "gpu",
        "--gpus-per-node",
        "4",
        "--exclude",
        "gpu042,gpu043",
        "--bind-paths",
        "/data,/scratch",
        "--batch-size",
        "16",
        "--iterations",
        "100",
        "--weight-path",
        "/weights/full.ckpt",
        submitter=submitter,
    )

    assert result == 0
    submitter_class.assert_called_once_with(central_dir=True)
    kwargs = submitter.submit_job.call_args.kwargs
    assert kwargs["source_type"] == "source"
    assert kwargs["files"] == ["input.root"]
    assert kwargs["partition"] == "gpu"
    assert kwargs["gpus_per_node"] == 4
    assert kwargs["exclude"] == "gpu042,gpu043"
    assert kwargs["bind_paths"] == "/data,/scratch"
    assert kwargs["batch_size"] == 16
    assert kwargs["iterations"] == 100
    assert kwargs["weight_path"] == "/weights/full.ckpt"
    assert "Submitted job IDs: 123, 124" in capsys.readouterr().out


def test_batch_mode_forwards_run_lifecycle_options():
    submitter = Mock()
    submitter.submit_job.return_value = []

    result, _, _ = run_main(
        "--config",
        "val.yaml",
        "--stage",
        "validation",
        "--run-dir",
        "/runs/default",
        "--validation-name",
        "data",
        "--rerun-validation",
        "--tensorboard",
        submitter=submitter,
    )

    assert result == 0
    kwargs = submitter.submit_job.call_args.kwargs
    assert kwargs["stage"] == "validation"
    assert kwargs["run_dir"] == "/runs/default"
    assert kwargs["validation_name"] == "data"
    assert kwargs["rerun_validation"] is True
    assert kwargs["tensorboard"] is True


def test_batch_mode_forwards_training_and_validation_sources():
    """Training and validation sources are forwarded independently."""
    submitter = Mock()
    submitter.submit_job.return_value = []

    result, _, _ = run_main(
        "--config",
        "train.yaml",
        "--stage",
        "train",
        "--run-dir",
        "/runs/default",
        "--source-list",
        "train.txt",
        "--val-source-list",
        "validation.txt",
        "--entry-filter",
        "/filters/train.yaml",
        "--val-entry-filter",
        "/filters/validation.yaml",
        "--num-entries",
        "10000",
        "--val-num-entries",
        "1000",
        "--num-files",
        "2",
        "--val-num-files",
        "1",
        submitter=submitter,
    )

    assert result == 0
    kwargs = submitter.submit_job.call_args.kwargs
    assert kwargs["files"] == ["train.txt"]
    assert kwargs["source_type"] == "source_list"
    assert kwargs["validation_files"] == ["validation.txt"]
    assert kwargs["validation_source_type"] == "source_list"
    assert kwargs["entry_filter"] == "/filters/train.yaml"
    assert kwargs["val_entry_filter"] == "/filters/validation.yaml"
    assert kwargs["num_entries"] == 10000
    assert kwargs["val_num_entries"] == 1000
    assert kwargs["num_files"] == 2
    assert kwargs["val_num_files"] == 1


def test_batch_mode_forwards_target_qualified_sources():
    submitter = Mock()
    submitter.submit_job.return_value = []

    result, _, _ = run_main(
        "--config",
        "infer/nd-lar/full_chain_260409.yaml",
        "--apply-mods",
        "joint:240819",
        "--source-list",
        "primary=primary.txt",
        "secondary=secondary.txt",
        submitter=submitter,
    )

    assert result == 0
    kwargs = submitter.submit_job.call_args.kwargs
    assert kwargs["files"] is None
    assert kwargs["named_sources"] == {
        "primary": {"source_list": "primary.txt"},
        "secondary": {"source_list": "secondary.txt"},
    }


@pytest.mark.parametrize("mode,validate", [("paired", False), ("balanced", True)])
def test_batch_mode_forwards_joint_survey_options(mode, validate):
    submitter = Mock()
    submitter.submit_job.return_value = []

    result, _, _ = run_main(
        "--config",
        "infer/nd-lar/full_chain_260409.yaml",
        "--apply-mods",
        "joint:240819",
        "--source-list",
        "primary=primary.txt",
        "secondary=secondary.txt",
        "--joint-file-mode",
        mode,
        *(["--joint-validate-trees"] if validate else []),
        submitter=submitter,
    )

    assert result == 0
    assert submitter.submit_job.call_args.kwargs["joint_file_mode"] == mode

    assert submitter.submit_job.call_args.kwargs["joint_validate_trees"] is validate


def test_pipeline_mode_prints_stage_jobs(capsys):
    submitter = Mock()
    submitter.submit_pipeline.return_value = {"reco": ["42"], "post": ["43"]}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--workspace",
        "/runs/benchmark",
        "--preload",
        submitter=submitter,
    )

    assert result == 0
    submitter.submit_pipeline.assert_called_once_with(
        "pipeline.yaml",
        dry_run=False,
        preload=True,
        overrides={},
        workspace="/runs/benchmark",
        continuation_dir=None,
        cache_dir=None,
        cache_archive_dir=None,
        audit_dir=None,
        from_stage=None,
        to_stage=None,
        select_stages=None,
        skip_stages=None,
        site=None,
        stage_module_weights=None,
        stage_overrides=None,
        interactive_runtime=None,
        warm_start=None,
        source_list=None,
        val_source_list=None,
    )
    output = capsys.readouterr().out
    assert "reco: 42" in output
    assert "post: 43" in output


def test_submission_errors_return_failure(capsys):
    submitter = Mock()
    submitter.submit_job.side_effect = RuntimeError("scheduler unavailable")

    result, _, _ = run_main("--config", "config.yaml", submitter=submitter)

    assert result == 1
    assert "ERROR: scheduler unavailable" in capsys.readouterr().err


def test_local_output_warns_that_option_is_deprecated(capsys):
    submitter = Mock()
    submitter.submit_job.return_value = []

    result, _, _ = run_main(
        "--config", "config.yaml", "--local-output", submitter=submitter
    )

    assert result == 0
    assert "--local-output is deprecated" in capsys.readouterr().err


def test_pipeline_interactive_mode():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {"test": []}
    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--interactive",
        "--dry-run",
        "--interactive-runtime",
        "local",
        "--val-source-list",
        "val.txt",
        submitter=submitter,
    )
    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["interactive_runtime"] == "local"
    submitter.run_interactive.assert_not_called()


def test_pipeline_rejects_stage_specific_weight_path():
    """A global pipeline override cannot select one stage's checkpoint."""
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--pipeline",
            "pipeline.yaml",
            "--weight-path",
            "/weights/model.ckpt",
        )


def test_pipeline_forwards_stage_module_weights():
    """Stage-qualified module seeds should reach pipeline validation intact."""
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--stage-module-weight",
        "train_uresnet_ppn",
        "uresnet_ppn=/weights/ppn.ckpt",
        "--stage-module-weight",
        "train_graph_spice",
        "graph_spice=/weights/graph.ckpt",
        submitter=submitter,
    )

    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["stage_module_weights"] == [
        ["train_uresnet_ppn", "uresnet_ppn=/weights/ppn.ckpt"],
        ["train_graph_spice", "graph_spice=/weights/graph.ckpt"],
    ]


def test_stage_module_weight_requires_pipeline():
    """A stage name has no meaning for an ordinary single-job submission."""
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--config",
            "train.yaml",
            "--stage-module-weight",
            "train",
            "model=/weights/model.ckpt",
        )


def test_pipeline_forwards_warm_start():
    """A full-chain warm start should reach the pipeline runner intact."""
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--warm-start",
        "/weights/full-chain.ckpt",
        submitter=submitter,
    )

    assert result == 0
    assert (
        submitter.submit_pipeline.call_args.kwargs["warm_start"]
        == "/weights/full-chain.ckpt"
    )


def test_warm_start_requires_pipeline():
    """The convenient warm start is defined by pipeline stage mappings."""
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--config",
            "train.yaml",
            "--warm-start",
            "/weights/full-chain.ckpt",
        )


def test_pipeline_mode_forwards_global_overrides():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--spine",
        "/software/spine-dev",
        "--profile",
        "s3df_hopper",
        "--account",
        "neutrino",
        "--gpus",
        "4",
        "--time",
        "12:00:00",
        "--iterations",
        "10",
        "--flashmatch",
        "--cvmfs",
        "--expandable-segments",
        submitter=submitter,
    )

    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["overrides"] == {
        "spine_path": "/software/spine-dev",
        "profile": "s3df_hopper",
        "account": "neutrino",
        "gpus": 4,
        "time": "12:00:00",
        "iterations": 10,
        "flashmatch": True,
        "cvmfs": True,
        "expandable_segments": True,
    }
    assert submitter.submit_pipeline.call_args.kwargs["workspace"] is None


def test_pipeline_mode_forwards_restart_stage():
    """Pipeline restart selection should remain separate from job lifecycle."""
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--workspace",
        "/runs/benchmark",
        "--from-stage",
        "cache_train",
        submitter=submitter,
    )

    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["from_stage"] == "cache_train"
    assert submitter.submit_pipeline.call_args.kwargs["to_stage"] is None


def test_pipeline_mode_forwards_selected_stages():
    """One compact option should forward the requested sparse stage set."""
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}

    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--select-stage",
        "cache_train",
        "cache_validation",
        submitter=submitter,
    )

    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["select_stages"] == [
        "cache_train",
        "cache_validation",
    ]


def test_pipeline_mode_forwards_skipped_stages_with_boundaries():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}
    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--from-stage",
        "shower",
        "--to-stage",
        "export",
        "--skip-stage",
        "track",
        "report",
        submitter=submitter,
    )
    assert result == 0
    options = submitter.submit_pipeline.call_args.kwargs
    assert options["skip_stages"] == ["track", "report"]
    assert options["from_stage"] == "shower"
    assert options["to_stage"] == "export"


@pytest.mark.parametrize(
    "args",
    [
        ["--config", "config.yaml", "--skip-stage", "track"],
        [
            "--pipeline",
            "pipeline.yaml",
            "--select-stage",
            "shower",
            "--skip-stage",
            "track",
        ],
    ],
)
def test_skip_stage_rejects_incompatible_modes(args):
    with pytest.raises(SystemExit, match="2"):
        run_main(*args)


def test_workspace_is_rejected_outside_pipeline_mode():
    """A pipeline workspace must not silently behave like a job run directory."""
    with pytest.raises(SystemExit, match="2"):
        run_main("--config", "config.yaml", "--workspace", "/runs/benchmark")


def test_from_stage_is_rejected_outside_pipeline_mode():
    """A restart stage has no meaning for a single job submission."""
    with pytest.raises(SystemExit, match="2"):
        run_main("--config", "config.yaml", "--from-stage", "train")


def test_to_stage_is_rejected_outside_pipeline_mode():
    """A pipeline stop boundary has no meaning for a single job."""
    with pytest.raises(SystemExit, match="2"):
        run_main("--config", "config.yaml", "--to-stage", "train")


def test_select_stage_is_rejected_outside_pipeline_mode():
    """Sparse pipeline selection has no meaning for a single job."""
    with pytest.raises(SystemExit, match="2"):
        run_main("--config", "config.yaml", "--select-stage", "train")


def test_select_stage_rejects_range_boundaries():
    """Sparse and contiguous selection modes must remain unambiguous."""
    with pytest.raises(SystemExit, match="2"):
        run_main(
            "--pipeline",
            "pipeline.yaml",
            "--select-stage",
            "train",
            "--from-stage",
            "train",
        )


def test_cli_rejects_undeclared_long_option_abbreviations():
    with pytest.raises(SystemExit, match="2"):
        run_main("--pipeline", "pipeline.yaml", "--spin", "/software/spine-dev")


@pytest.mark.parametrize(
    "stage_args",
    [
        ("--source", "input.root"),
        ("--entry-filter", "accepted.yaml"),
        ("--apply-mods", "data"),
        ("--set", "base.seed=7"),
        ("--ntasks", "4"),
        ("--output", "/tmp/output.h5"),
        ("--task-id", "2"),
    ],
)
def test_pipeline_mode_rejects_stage_specific_cli_options(stage_args):
    with pytest.raises(SystemExit, match="2"):
        run_main("--pipeline", "pipeline.yaml", *stage_args)


@pytest.mark.parametrize(
    "args",
    [
        ("--config", "train.yaml", "--interactive", "--stage", "train"),
        ("--pipeline", "pipeline.yaml", "--run-dir", "/runs/default"),
    ],
)
def test_non_batch_modes_reject_run_lifecycle_options(args):
    with pytest.raises(SystemExit, match="2"):
        run_main(*args)


@pytest.mark.parametrize(
    "args",
    [
        ("--config", "train.yaml", "--interactive", "--val-source", "val.root"),
        ("--pipeline", "pipeline.yaml", "--val-source", "val.root"),
    ],
)
def test_non_batch_modes_reject_validation_sources(args):
    with pytest.raises(SystemExit, match="2"):
        run_main(*args)


def test_tree_validation_requires_balanced_mode(capsys):
    """Reject a survey-validation flag that otherwise would be ignored."""
    with pytest.raises(SystemExit) as error:
        run_main("--config", "infer/nd-lar/latest", "--joint-validate-trees")
    assert error.value.code == 2
    assert "requires --joint-file-mode balanced" in capsys.readouterr().err


def test_pipeline_mode_forwards_source_list_overrides():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}
    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--source-list",
        "train.list",
        "--val-source-list",
        "val.list",
        submitter=submitter,
    )
    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["source_list"] == "train.list"
    assert submitter.submit_pipeline.call_args.kwargs["val_source_list"] == "val.list"


@pytest.mark.parametrize("flag", ["--source-list", "--val-source-list"])
@pytest.mark.parametrize("values", [["a.list", "b.list"], ["primary=a.list"]])
def test_pipeline_source_list_overrides_require_one_unqualified_path(
    flag, values, capsys
):
    with pytest.raises(SystemExit, match="2"):
        run_main("--pipeline", "pipeline.yaml", flag, *values)
    assert "requires exactly one unqualified list path" in capsys.readouterr().err


@pytest.mark.parametrize("version", [(3, 6, 15), (3, 8, 20), (3, 9, 25)])
def test_old_python_reports_requirement_before_submission_imports(version):
    """Unsupported hosts must not fail with a misleading missing Submitter."""
    import subprocess
    from pathlib import Path

    package = Path(__file__).resolve().parents[2] / "src/spine_prod" / "__init__.py"
    probe = (
        "import runpy, sys; "
        f"sys.version_info = {version!r}; "
        f"runpy.run_path({str(package)!r})['require_python']()"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "spine-prod requires Python 3.10 or newer" in result.stderr
    assert "submission host" in result.stderr
    assert "SPINE_PROD_PYTHON" in result.stderr
    assert "cannot import name 'Submitter'" not in result.stderr


def test_site_requires_pipeline(capsys):
    with pytest.raises(SystemExit):
        run_main("--config", "config.yaml", "--site", "nersc")
    assert "--site is only supported with --pipeline" in capsys.readouterr().err


def test_pipeline_forwards_site():
    mock = Mock()
    mock.submit_pipeline.return_value = {}
    run_main("--pipeline", "pipeline.yaml", "--site", "nersc", submitter=mock)
    assert mock.submit_pipeline.call_args.kwargs["site"] == "nersc"


def test_pipeline_continuation_directory_forwarded():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}
    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--workspace",
        "/global/cfs/cdirs/project/run",
        "--continuation-dir",
        "/pscratch/sd/u/user/state",
        submitter=submitter,
    )
    assert result == 0
    assert (
        submitter.submit_pipeline.call_args.kwargs["continuation_dir"]
        == "/pscratch/sd/u/user/state"
    )
    assert (
        submitter.submit_pipeline.call_args.kwargs["workspace"]
        == "/global/cfs/cdirs/project/run"
    )


def test_continuation_directory_requires_pipeline(capsys):
    """A controller directory is meaningful only for a pipeline."""
    with pytest.raises(SystemExit):
        run_main("--config", "config.yaml", "--continuation-dir", "/scratch/state")
    assert (
        "--continuation-dir is only supported with --pipeline"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("flag", ["--cache-dir", "--cache-archive-dir", "--audit-dir"])
def test_storage_options_require_pipeline(flag):
    with pytest.raises(SystemExit):
        run_main("--config", "config.yaml", flag, "/storage")


def test_pipeline_storage_options_forwarded():
    submitter = Mock()
    submitter.submit_pipeline.return_value = {}
    result, _, _ = run_main(
        "--pipeline",
        "pipeline.yaml",
        "--cache-dir",
        "/scratch/cache",
        "--cache-archive-dir",
        "/durable/cache",
        "--audit-dir",
        "/durable/audit",
        submitter=submitter,
    )
    assert result == 0
    assert submitter.submit_pipeline.call_args.kwargs["cache_dir"] == "/scratch/cache"
    assert (
        submitter.submit_pipeline.call_args.kwargs["cache_archive_dir"]
        == "/durable/cache"
    )
    assert submitter.submit_pipeline.call_args.kwargs["audit_dir"] == "/durable/audit"


def test_stage_override_forwarding():
    _, runner, _ = run_main(
        "--pipeline", "example.yaml", "--stage-override", "train.minibatch_size=2"
    )
    assert runner.submit_pipeline.call_args.kwargs["stage_overrides"] == [
        "train.minibatch_size=2"
    ]


def test_stage_override_requires_pipeline():
    with pytest.raises(SystemExit):
        run_main(
            "--config", "example.yaml", "--stage-override", "train.minibatch_size=2"
        )


def test_standalone_interactive_rejects_dry_run():
    with pytest.raises(SystemExit, match="2"):
        run_main("--config", "config.yaml", "--interactive", "--dry-run")
