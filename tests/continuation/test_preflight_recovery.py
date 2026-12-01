"""Reject real artifacts while allowing the S3DF preflight lock."""

import pytest

from src.continuation.controller import retry_preflight
from src.continuation.state import atomic_json, preflight_storage, read
from src.runs import RunManager


def test_only_empty_preflight_lock_is_available(tmp_path):
    """The empty lock is harmless; other files, nonempty locks and links are not."""
    run = tmp_path / "run"
    assert RunManager.inference_directory_available(run)
    run.touch()
    assert not RunManager.inference_directory_available(run)
    run.unlink()
    preflight_storage(run, "s3df")
    assert RunManager.inference_directory_available(run)
    marker = run / ".spine-prod/continuation.json.lock"
    marker.write_text("unexpected content")
    assert not RunManager.inference_directory_available(run)
    marker.write_text("")
    artifact = run / "submit.sbatch"
    artifact.touch()
    assert not RunManager.inference_directory_available(run)
    artifact.unlink()
    marker.unlink()
    marker.symlink_to(tmp_path / "missing")
    assert not RunManager.inference_directory_available(run)
    link = tmp_path / "link"
    link.symlink_to(run)
    assert not RunManager.inference_directory_available(link)


def test_recover_preflight_without_touching_completed_stages(tmp_path):
    """Only proven pre-submission failures return to waiting, under the lock."""
    run = tmp_path / "prepare"
    preflight_storage(run, "s3df")
    manifest = tmp_path / "pipeline.json"
    atomic_json(
        manifest,
        {
            "state": "active",
            "generation": 1,
            "records": [
                {
                    "name": "prepare",
                    "kind": "spine",
                    "status": "submitting",
                    "token": "token",
                    "jobs": [],
                    "options": {"run_dir": str(run), "stage": "inference"},
                },
                {"name": "completed", "status": "completed", "jobs": ["123"]},
            ],
        },
    )
    assert retry_preflight(manifest) == ["prepare"]
    state = read(manifest)
    assert state["records"][0]["status"] == "waiting"
    assert state["records"][0]["retry_history"][0]["token"] == "token"
    assert state["records"][1]["jobs"] == ["123"]
    assert retry_preflight(manifest) == []
    assert read(manifest)["generation"] == 2
    state["state"] = "cancelled"
    atomic_json(manifest, state)
    with pytest.raises(ValueError, match="active"):
        retry_preflight(manifest)


@pytest.mark.parametrize("evidence", ["artifact", "jobs", "training", "missing_lock"])
def test_recovery_refuses_ambiguous_submission(tmp_path, evidence):
    """Never retry a potentially submitted job merely because its ID is missing."""
    run = tmp_path / "prepare"
    preflight_storage(run, "s3df")
    record = {
        "name": "prepare",
        "status": "submitting",
        "jobs": [],
        "options": {"run_dir": str(run)},
    }
    if evidence == "artifact":
        (run / "submit.sbatch").touch()
    elif evidence == "jobs":
        record["jobs"] = ["123"]
    elif evidence == "training":
        record["options"]["continuation"] = {}
    else:
        (run / ".spine-prod/continuation.json.lock").unlink()
    manifest = tmp_path / "pipeline.json"
    atomic_json(manifest, {"state": "active", "generation": 1, "records": [record]})
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="Cannot prove"):
        retry_preflight(manifest)
    assert manifest.read_bytes() == before
