"""Exercise the installed CLI contract and lightweight worker dispatch."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spine_prod import cli, paths
from spine_prod.cli import logs, stop


@pytest.mark.parametrize("command", [*cli.COMMANDS, *cli.INTERNAL])
def test_dispatch_preserves_arguments_and_status(monkeypatch, command):
    target = Mock(return_value=7)
    module = SimpleNamespace(main=target)
    load = Mock(return_value=module)
    monkeypatch.setattr(cli.importlib, "import_module", load)
    arguments = ["sprod", command, "value", "--option"]
    monkeypatch.setattr(sys, "argv", arguments)
    target.side_effect = lambda: (
        7 if sys.argv == [f"sprod {command}", "value", "--option"] else 1
    )
    assert cli.main() == 7
    assert sys.argv is arguments
    assert load.call_args.args[0].startswith("spine_prod.")


def test_direct_submission(monkeypatch):
    target = Mock(return_value=0)
    monkeypatch.setattr(
        cli.importlib, "import_module", lambda _: SimpleNamespace(main=target)
    )
    monkeypatch.setattr(sys, "argv", ["sprod", "--config", "infer/generic"])
    assert cli.main() == 0
    target.assert_called_once_with()


@pytest.mark.parametrize(
    "args,code", [([], 2), (["unknown"], 2), (["--help"], 0), (["--version"], 0)]
)
def test_top_level_arguments(monkeypatch, args, code):
    monkeypatch.setattr(sys, "argv", ["sprod", *args])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == code


def test_package_entrypoint(monkeypatch):
    monkeypatch.setattr(cli, "main", lambda: 0)
    monkeypatch.delitem(sys.modules, "spine_prod")
    original_path = list(sys.path)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(paths.cli_path()), run_name="__main__")
    assert error.value.code == 0
    assert sys.path == original_path


def test_legacy_submit_entrypoint(monkeypatch, workspace_root):
    from spine_prod.cli import submit

    monkeypatch.setattr(submit, "main", lambda: 0)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(workspace_root / "submit.py"), run_name="__main__")
    assert error.value.code == 0


def test_resource_paths(monkeypatch, tmp_path, workspace_root, capsys):
    from spine_prod.cli import paths as command

    assert paths.data_root() == workspace_root
    package = tmp_path / "spine_prod"
    (package / "data").mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(package / "paths.py"))
    assert paths.data_root() == package / "data"
    monkeypatch.setattr(sys, "argv", ["sprod paths"])
    command.main()
    assert str(package / "data") in capsys.readouterr().out


@pytest.mark.parametrize("dry", [False, True])
def test_logs_selects_lightweight_artifacts(monkeypatch, tmp_path, dry):
    destination = tmp_path / "logs"
    run = Mock(return_value=SimpleNamespace(returncode=3))
    monkeypatch.setattr(logs.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["sprod logs", "host:/run", str(destination), *(["--dry-run"] if dry else [])],
    )
    assert logs.main() == 3
    args = run.call_args.args[0]
    assert args[-3:] == ["--", "host:/run/", str(destination)]
    assert "--safe-links" in args
    assert "--exclude=weights/" in args
    assert "--include=*.csv" in args
    assert "--delete" not in args
    assert ("--dry-run" in args) == dry
    assert destination.exists() != dry


@pytest.mark.parametrize("dest", ["remote:/path", "missing/parent/logs"])
def test_logs_rejects_bad_destination(monkeypatch, tmp_path, dest):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sprod logs", "host:/run", dest, "--dry-run"])
    with pytest.raises(SystemExit):
        logs.main()


def test_stop_forwards_scheduler(monkeypatch):
    submitter = Mock()
    monkeypatch.setattr(stop, "Submitter", lambda: submitter)
    monkeypatch.setattr(
        sys, "argv", ["sprod stop", "123", "--scheduler", "pbs", "--dry-run"]
    )
    stop.main()
    submitter.graceful_stop.assert_called_once_with(
        "123", scheduler="pbs", dry_run=True
    )


def test_module_entrypoint(monkeypatch):
    monkeypatch.setattr(cli, "main", lambda: 0)
    with pytest.raises(SystemExit) as error:
        runpy.run_module("spine_prod", run_name="__main__")
    assert error.value.code == 0


@pytest.mark.parametrize("prefix", ["", "pipelines/"])
def test_bundled_pipeline_resolution(mock_submitter, tmp_path, monkeypatch, prefix):
    from spine_prod.pipeline.definition import PipelineDefinition

    definition = Mock()
    definition.workspace = str(tmp_path)
    definition.stages = []
    definition.has_continuation = False
    load = Mock(side_effect=ValueError("resolved"))
    monkeypatch.setattr(PipelineDefinition, "load", load)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="resolved"):
        mock_submitter.submit_pipeline(prefix + "icarus/full_chain_co_261106.yaml")
    assert load.call_args.args[0] == str(
        mock_submitter.basedir / "pipelines/icarus/full_chain_co_261106.yaml"
    )


def test_missing_pipeline_keeps_requested_path(mock_submitter, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        mock_submitter.submit_pipeline("missing.yaml")
