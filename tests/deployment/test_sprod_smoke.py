"""Protect active campaigns without blocking completed smoke registrations."""

import json

import pytest

from tests.deployment.smoke_sprod_s3df import check_idle_registry


@pytest.mark.parametrize(
    "schedule,state,allowed",
    [
        ("stopped", "completed", True),
        ("active", "completed", False),
        ("stopped", "active", False),
        ("stopped", "failed", False),
    ],
)
def test_retained_registration(tmp_path, schedule, state, allowed):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"state": state}))
    registry = tmp_path / "registry.json"
    original = json.dumps(
        {"schedule_state": schedule, "pipelines": {str(manifest): {"enabled": True}}}
    )
    registry.write_text(original)
    if allowed:
        check_idle_registry(registry)
    else:
        with pytest.raises(ValueError):
            check_idle_registry(registry)
    assert registry.read_text() == original


def test_missing_manifest_is_not_completion(tmp_path):
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "schedule_state": "stopped",
                "pipelines": {str(tmp_path / "missing.json"): {"enabled": True}},
            }
        )
    )
    with pytest.raises(FileNotFoundError):
        check_idle_registry(registry)


def test_unregistered_and_disabled_are_allowed(tmp_path):
    registry = tmp_path / "registry.json"
    check_idle_registry(registry)
    registry.write_text(json.dumps({"pipelines": {"missing.json": {"enabled": False}}}))
    check_idle_registry(registry)
