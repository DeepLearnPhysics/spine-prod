"""Diagnostic comparisons preserve workloads and isolate campaign artifacts."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_training_loop.py"
spec = importlib.util.spec_from_file_location("loop_diagnostic", SCRIPT)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        config=tmp_path / "config.yaml",
        source=tmp_path / "cache",
        weight_path=tmp_path / "best.ckpt",
        output_root=tmp_path / "campaign",
        scratch_root=tmp_path / "scratch",
        iterations=5,
        warmup=1,
        minibatch_size=32,
    )


@pytest.mark.parametrize("case", diag.CASES)
def test_commands_isolate_state_and_change_only_requested_feature(
    args, monkeypatch, case
):
    monkeypatch.setenv("SPINE_CONTINUATION_TOKEN", "real-campaign")
    monkeypatch.setenv("SPINE_PAUSE_FILE", "/real/pause")
    monkeypatch.setenv("SPINE_OUTCOME_FILE", "/real/outcome")
    logs, state = args.output_root / case, args.scratch_root / case
    cmd, env = diag.case_command(args, case, logs, state, "/bin/spine")
    assert cmd[cmd.index("--weight-path") + 1] == str(args.weight_path)
    assert "--no-resume" in cmd and "validation=null" in cmd
    assert "io.writer=null" in cmd and "base.log_step=1" in cmd
    assert cmd[cmd.index("--minibatch-size") + 1] == "32"
    assert cmd[cmd.index("--weight-prefix") + 1].startswith(str(state))
    assert ("--no-tensorboard" in cmd) == (case == "no-tensorboard")
    assert ("cProfile" in cmd) == (case == "profile")
    if case == "no-control-polling":
        assert not any(
            k.startswith("SPINE_")
            for k in env
            if k
            in ("SPINE_CONTINUATION_TOKEN", "SPINE_PAUSE_FILE", "SPINE_OUTCOME_FILE")
        )
        assert "--graceful-stop-file" not in cmd
    else:
        assert env["SPINE_PAUSE_FILE"] == str(state / "pause")
        assert env["SPINE_CONTINUATION_TOKEN"].startswith("diagnostic-")


@pytest.mark.parametrize("fail", [False, True])
def test_real_subprocess_comparisons_and_profile_artifacts(
    args, monkeypatch, tmp_path, fail
):
    fake = tmp_path / "spine"
    fake.write_text(
        """import sys, csv
from pathlib import Path
args = sys.argv
out = Path(args[args.index('--log-dir') + 1])
if 'no-tensorboard' in str(out) and FAIL:
    sys.exit(1)
with (out / 'train_log-0000000.csv').open('w') as stream:
    writer = csv.writer(stream)
    writer.writerow(['iter', 'iteration_time'])
    for i in range(5):
        writer.writerow([i, 0.5])
        print(f'Iter. {i} (epoch 0.1) @ 2026-11-28 00:00:0{i}')
""".replace(
            "FAIL", repr(fail)
        )
    )
    monkeypatch.setattr(diag.shutil, "which", lambda _: str(fake))
    if fail:
        with pytest.raises(RuntimeError, match="no-tensorboard failed"):
            diag.run_cases(args)
    else:
        output = diag.run_cases(args)
        summary = json.loads((output / "summary.json").read_text())
        assert [r["case"] for r in summary] == list(diag.CASES)
        for item in summary:
            assert item["steps"] == 3
            assert item["wall_seconds"] == 3
            assert item["iteration_seconds"] == 1.5
            assert item["outside_iteration_seconds"] == 1.5
        assert summary[2]["logs"].startswith(str(args.scratch_root))
        assert (output / "profile/profile.pstats").is_file()
        assert "function calls" in (output / "profile/profile.txt").read_text()
        # A second invocation cannot overwrite the first one.
        assert diag.run_cases(args) != output
    output = next(args.output_root.iterdir())
    assert (output / "summary.json").is_file()
    assert not args.source.exists() and not args.weight_path.exists()


def test_missing_container_and_incomplete_window(args, monkeypatch, tmp_path):
    monkeypatch.setattr(diag.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="container"):
        diag.run_cases(args)
    (tmp_path / "stdout.log").write_text("unrelated output\n")
    (tmp_path / "train_log-0000000.csv").write_text("iter,iteration_time\n0,1\n")
    with pytest.raises(ValueError, match="Incomplete"):
        diag.steady_metrics(tmp_path, 1, 5)


@pytest.mark.parametrize("mode", ["ok", "warmup", "batch", "same_root"])
def test_cli_validation(args, monkeypatch, mode):
    args.config.touch()
    args.source.mkdir()
    args.weight_path.touch()
    argv = [str(SCRIPT)]
    for name in ("config", "source", "weight_path", "output_root", "scratch_root"):
        value = (
            args.output_root
            if mode == "same_root" and name == "scratch_root"
            else getattr(args, name)
        )
        argv += ["--" + name.replace("_", "-"), str(value)]
    if mode == "warmup":
        argv += ["--warmup", "999"]
    if mode == "batch":
        argv += ["--minibatch-size", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    calls = []
    monkeypatch.setattr(diag, "run_cases", lambda a: calls.append(a))
    if mode == "ok":
        diag.main()
        assert calls[0].iterations == 1000
    else:
        with pytest.raises(SystemExit) as error:
            diag.main()
        assert error.value.code == 2
        assert not calls


def test_command_resolves_with_spine_cli(args, monkeypatch):
    import spine.bin.cli as cli
    import spine.main

    root = SCRIPT.parents[1]
    args.config = (
        root
        / "config/train/dune-vd-10kt-1x8x6/grappa_track/train_from_fragment_cache_261117.yaml"
    )
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(root / "config"))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(key, raising=False)
    command, _ = diag.case_command(
        args, "baseline", args.output_root, args.scratch_root, "spine"
    )
    captured = []
    monkeypatch.setattr(spine.main, "run", captured.append)
    monkeypatch.setattr(sys, "argv", command[1:])
    cli.cli()
    cfg = captured[0]
    assert cfg["base"]["world_size"] == 1
    assert cfg["base"]["iterations"] == args.iterations
    assert "epochs" not in cfg["base"]
    assert cfg["train"]["resume"] is False
    assert cfg["train"]["save_step"] is None
    assert cfg["train"]["save_epoch"] is None
    assert cfg["validation"] is None
    assert cfg["io"].get("writer") is None
    assert cfg["io"]["loader"]["dataset"]["path"] == str(args.source)
