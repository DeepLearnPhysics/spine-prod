"""Run with a wheel-only environment, outside the checkout (CI packaging check)."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from spine_prod.paths import cli_path, data_root

root = data_root()
assert root.name == "data", f"Expected bundled resources, found {root}"
assert "site-packages" in str(root)
for name in ("config", "pipelines", "templates"):
    assert (root / name).is_dir(), name
assert (root / "configure.sh").is_file()
assert (root / "DEFAULT_SPINE_VERSION").is_file()


def run(*args):
    result = subprocess.run(args, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    for command in (
        "submit",
        "continue",
        "update",
        "cache",
        "logs",
        "stop",
        "preload",
        "paths",
    ):
        run(sys.executable, "-m", "spine_prod", command, "--help")
    run(sys.executable, "-S", str(cli_path()), "_runtime", "--help")
    source = Path(tmp) / "input.root"
    source.touch()
    for profile in ("s3df_ampere", "nersc_gpu", "anl_polaris_debug"):
        output = run(
            sys.executable,
            "-m",
            "spine_prod",
            "--config",
            "infer/generic/latest",
            "--source",
            str(source),
            "--profile",
            profile,
            "--dry-run",
        )
        assert "_check-version" in output
        assert str(cli_path()) in output
    listing = Path(tmp) / "files.txt"
    listing.write_text(str(source) + "\n")
    for index, pipeline in enumerate(
        (
            "icarus/full_chain_co_261106.yaml",
            "pipelines/icarus/full_chain_co_261106.yaml",
        )
    ):
        output = run(
            sys.executable,
            "-m",
            "spine_prod",
            "--pipeline",
            pipeline,
            "--workspace",
            str(Path(tmp) / f"pipeline-{index}"),
            "--source-list",
            str(listing),
            "--val-source-list",
            str(listing),
            "--to-stage",
            "scan_train_filter",
            "--dry-run",
        )
        assert "Pipeline dry-run complete" in output
print(
    "Installed-wheel CLI, packaged resources, site templates, and worker entry point passed."
)
