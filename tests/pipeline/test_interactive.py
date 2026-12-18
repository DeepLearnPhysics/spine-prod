"""Execute prepared pipeline commands against a lightweight SPINE test double."""

import json
import os

import pytest
import yaml

from spine_prod.submitter import Submitter


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SPINE_LOCAL_PATH", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    executable = tmp_path / "spine"
    executable.write_text(
        """#!/bin/bash
if [[ $1 == --version ]]; then echo 'SPINE 1.4.4'; exit 0; fi
echo "$@" >> calls
while (($#)); do
    case "$1" in
        -S) cat "$2" >> inputs ;;
        --weight-prefix) touch "$2-001.ckpt" ;;
        --output-dir) touch "$2/result.h5" ;;
    esac
    shift
done
if [[ -f fail ]]; then exit 7; fi
"""
    )
    executable.chmod(0o755)
    config = tmp_path / "test.yaml"
    config.write_text("{}")
    for name in ("a.root", "b.root"):
        (tmp_path / name).touch()
    stages = [
        dict(
            name="first",
            config=str(config),
            run_dir="${workspace}/first",
            source=["a.root", "b.root"],
            files_per_task=1,
            profile="s3df_ampere_full",
            cleanup=[str(tmp_path / "temporary")],
        ),
        dict(
            name="second",
            config=str(config),
            run_dir="${workspace}/second",
            depends_on=["first"],
        ),
    ]
    (tmp_path / "temporary").touch()

    def write():
        path = tmp_path / "pipeline.yaml"
        path.write_text(
            yaml.safe_dump(dict(workspace=str(tmp_path / "work"), stages=stages))
        )
        return str(path)

    return stages, write


def test_run_pipeline(workflow, tmp_path):
    _, write = workflow
    submitter = Submitter()
    original = submitter.batch_client
    assert submitter.submit_pipeline(write(), interactive_runtime="auto") == {
        "first": [],
        "second": [],
    }
    assert submitter.batch_client is original
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 3
    assert all("--world-size 2" in line for line in calls[:2])
    assert "--world-size 1" in calls[-1]
    assert len((tmp_path / "inputs").read_text().splitlines()) == 2
    attempt = tmp_path / "work/logs/first"
    assert len((attempt / "outputs.txt").read_text().splitlines()) == 2
    assert json.loads((attempt / "job_metadata.json").read_text())["job_ids"] == []
    assert not (tmp_path / "temporary").exists()


def test_failure_stops_pipeline(workflow, tmp_path):
    _, write = workflow
    (tmp_path / "fail").touch()
    submitter = Submitter()
    original = submitter.batch_client
    with pytest.raises(RuntimeError, match="exit status 7"):
        submitter.submit_pipeline(write(), interactive_runtime="local")
    assert submitter.batch_client is original
    assert len((tmp_path / "calls").read_text().splitlines()) == 1
    assert not (tmp_path / "work/second").exists()
    assert (tmp_path / "temporary").exists()


def test_dry_run(workflow, tmp_path):
    _, write = workflow
    Submitter().submit_pipeline(
        write(), interactive_runtime="local", dry_run=True, overrides={"world_size": 0}
    )
    assert not (tmp_path / "calls").exists()
    assert (tmp_path / "temporary").exists()
    assert "--world-size 0" in (tmp_path / "work/logs/first/submit.sh").read_text()


def test_resource_preflight(workflow, tmp_path):
    stages, write = workflow
    stages[1]["world_size"] = 3
    with pytest.raises(ValueError, match="2 visible"):
        Submitter().submit_pipeline(write(), interactive_runtime="local")
    assert not (tmp_path / "work").exists()


def test_training_then_validation_with_site(workflow, tmp_path):
    stages, write = workflow
    common = dict(
        config=stages[0]["config"],
        run_dir="${workspace}/train",
        profile="s3df_ampere_full",
    )
    stages[:] = [
        dict(**common, name="fit", stage="train", time="10-00:00:00", nodes=4),
        dict(**common, name="evaluate", stage="validation", depends_on=["fit"]),
    ]
    Submitter().submit_pipeline(write(), interactive_runtime="local", site="nersc")
    fit, evaluate = (tmp_path / "calls").read_text().splitlines()
    assert "--world-size 2" in fit
    assert "--weight-list" in evaluate
    assert (
        "snapshot-001.ckpt" in (tmp_path / "work/train/latest/weights.txt").read_text()
    )


def test_explicit_continuation_rejected(workflow, tmp_path):
    stages, write = workflow
    stages[1].update(stage="train", continuation={})
    with pytest.raises(ValueError, match="continuation"):
        Submitter().submit_pipeline(write(), interactive_runtime="local")
    assert not (tmp_path / "work").exists()


def test_filter_and_report(workflow, tmp_path, monkeypatch):
    stages, write = workflow
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    for tool in ("spine-filter", "spine-report"):
        (tmp_path / tool).symlink_to(tmp_path / "spine")
    config = stages[0]["config"]
    stages[:] = [
        dict(
            name="scan",
            kind="filter",
            operation="scan",
            config=config,
            workers=16,
            run_dir="${workspace}/scan",
            source="a.root",
            cache_dir="${workspace}/counts",
        ),
        dict(
            name="report",
            kind="report",
            config=config,
            depends_on=["scan"],
            run_dir="${workspace}/report",
            input_dir="${workspace}/counts",
            output_dir="${workspace}/plots",
        ),
    ]
    Submitter().submit_pipeline(write(), interactive_runtime="local")
    scan, report = (tmp_path / "calls").read_text().splitlines()
    assert scan.startswith("scan ") and "--workers 2" in scan
    assert "--input-dir" in report
    assert (tmp_path / "work/plots/result.h5").exists()


def test_forced_container(workflow, tmp_path, monkeypatch):
    _, write = workflow
    submitter = Submitter()

    def container(inner_cmd, cvmfs, bind_paths, *, gpus):
        assert gpus in (1, 2)
        assert str(tmp_path / "work") in bind_paths.split(",")
        return "echo container >> runtime\n" + inner_cmd

    monkeypatch.setattr(
        submitter.runtime, "build_interactive_container_command", container
    )
    submitter.submit_pipeline(write(), interactive_runtime="container")
    assert (tmp_path / "runtime").read_text().splitlines() == ["container", "container"]


def test_stage_cpu_override_and_selection(workflow, tmp_path):
    _, write = workflow
    Submitter().submit_pipeline(
        write(),
        interactive_runtime="auto",
        select_stages=["first"],
        stage_overrides=["first.world_size=0"],
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 2
    assert all("--world-size 0" in line for line in calls)
    assert (tmp_path / "temporary").exists()


def test_docker_binds_and_gpu_mask(workflow, tmp_path, monkeypatch):
    _, write = workflow
    monkeypatch.setenv("SPINE_CONTAINER_PATH", str(tmp_path / "absent.sif"))
    docker = tmp_path / "docker"
    docker.touch(mode=0o755)
    Submitter().submit_pipeline(write(), interactive_runtime="container", dry_run=True)
    script = (tmp_path / "work/logs/first/submit.sh").read_text()
    assert "--gpus" in script and "device=2,3" in script
    assert f"-v {tmp_path}/work:{tmp_path}/work" in script


def test_gpu_detection(monkeypatch, tmp_path):
    from spine_prod.client.interactive import visible_gpus

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,-1,2")
    assert visible_gpus() == 1
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert visible_gpus() == 0
    probe = tmp_path / "nvidia-smi"
    probe.write_text("#!/bin/sh\necho 0\necho 1\n")
    probe.chmod(0o755)
    assert visible_gpus() == 2
    probe.write_text("#!/bin/sh\nexit 1\n")
    assert visible_gpus() == 0


@pytest.mark.parametrize(
    "runtime,overrides,site,message",
    [
        ("other", {}, None, "Unknown interactive runtime"),
        ("auto", {"nodes": 2}, None, "single node"),
        ("auto", {"gpus": 1, "world_size": 2}, None, "conflicts"),
        ("auto", {"profile": "s3df_ampere"}, "nersc", "does not belong"),
    ],
)
def test_invalid_interactive_options(workflow, runtime, overrides, site, message):
    _, write = workflow
    with pytest.raises(ValueError, match=message):
        Submitter().submit_pipeline(
            write(), interactive_runtime=runtime, overrides=overrides, site=site
        )


def test_cache_setup_and_worker_limits(workflow, monkeypatch, tmp_path):
    stages, write = workflow
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    (tmp_path / "configure.sh").write_text("export TEST_SETUP=ready\n")
    cache = tmp_path / "spine-cache"
    cache.write_text(
        '#!/bin/bash\n[[ $TEST_SETUP == ready ]] || exit 1\necho "$@" > publication\n'
    )
    cache.chmod(0o755)
    stages[0].update(
        cache_repository=str(tmp_path / "test.spine-cache"),
        cache_stage="test",
        larcv_path=str(tmp_path),
        expandable_segments=True,
        bind_paths=[str(tmp_path)],
        num_workers=12,
    )
    Submitter().submit_pipeline(
        write(), interactive_runtime="local", overrides={"gpus": 1}
    )
    assert "test --publication-id" in (tmp_path / "publication").read_text()
    assert "--num-workers 2" in (tmp_path / "calls").read_text()


def test_cleanup_paths(tmp_path):
    from spine_prod.client.interactive import InteractiveClient

    client = InteractiveClient(Submitter(), "local")
    folder = tmp_path / "cache"
    folder.mkdir()
    client.cleanup([folder, folder], False)
    assert not folder.exists()
    with pytest.raises(ValueError, match="unsafe cleanup"):
        client.cleanup(["."], False)


def test_podman_devices(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("SPINE_CONTAINER_PATH", str(tmp_path / "missing"))
    (tmp_path / "podman").touch(mode=0o755)
    command = Submitter().runtime.build_interactive_container_command(
        "spine", False, gpus=2
    )
    assert "--device nvidia.com/gpu=0 --device nvidia.com/gpu=1" in command


def test_container_without_workspace(workflow, tmp_path, monkeypatch):
    stages, write = workflow
    monkeypatch.setenv("SPINE_CONTAINER_PATH", str(tmp_path / "absent.sif"))
    (tmp_path / "docker").touch(mode=0o755)
    stages[0]["run_dir"] = str(tmp_path / "standalone")
    path = write()
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump({"stages": stages[:1]}))
    Submitter().submit_pipeline(path, interactive_runtime="container", dry_run=True)
    assert "docker run" in (tmp_path / "standalone/latest/submit.sh").read_text()
