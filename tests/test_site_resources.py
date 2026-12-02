"""Exercise the DUNE HD and VD pipelines across the supported sites."""

import pytest
import yaml

from spine_prod.pipeline import PipelineDefinition
from spine_prod.sites import map_stage, validate_allocation


@pytest.fixture(
    params=[
        "pipelines/dune-vd-10kt-1x8x6/full_chain_261117.yaml",
        "pipelines/dune-hd-10kt-1x2x6/full_chain_261022.yaml",
    ],
    ids=["vd", "hd"],
)
def pipeline_path(request):
    return request.param


@pytest.fixture
def catalog(workspace_root):
    return yaml.safe_load((workspace_root / "templates/profiles.yaml").read_text())


@pytest.mark.parametrize(
    "site,prefix", [("nersc", "nersc"), ("alcf", "anl_polaris"), ("s3df", "s3df")]
)
def test_dune_mapping(catalog, workspace_root, site, prefix, pipeline_path):
    definition = PipelineDefinition.load(
        str(workspace_root / pipeline_path),
        workspace_override="/tmp/vd",
    )
    stages = [
        map_stage(catalog, stage, site, {"account": "project", "time": "24:00:00"})
        for stage in definition.stages
    ]
    assert len(stages) == 21
    for stage in stages:
        assert stage["profile"].startswith(prefix)
        effective = dict(
            catalog["profiles"][stage["profile"]],
            **{k: v for k, v in stage.items() if k != "profile"},
        )
        validate_allocation(catalog, effective)
    assert stages[0]["cpus_per_task"] == 16
    assert stages[0]["workers"] == 16
    train = next(s for s in stages if s["name"] == "train_uresnet_deghost")
    assert catalog["profiles"][train["profile"]]["allocation_role"] == "full_gpu_node"
    if site == "nersc":
        assert stages[0]["mem_per_cpu"] == "4g"


@pytest.mark.parametrize("site", ["nersc", "s3df", "alcf"])
def test_dune_budgets_and_site_requests(catalog, workspace_root, site, pipeline_path):
    from spine_prod.continuation.policy import next_request, profile_policy

    definition = PipelineDefinition.load(
        str(workspace_root / pipeline_path),
        workspace_override="/tmp/vd",
    )
    training = [s for s in definition.stages if s.get("stage") == "train"]
    assert len(training) == 6
    budgets = [120, 72, 48, 24, 16, 8]
    for stage, hours in zip(training, budgets):
        mapped = map_stage(catalog, stage, site, {"account": "project"})
        effective = dict(catalog["profiles"][mapped["profile"]], time=mapped["time"])
        config = profile_policy(catalog, effective, mapped["continuation"])
        assert config["runtime_budget"] == hours * 3600
        assert config["maximum"] == min(hours, 48 if site == "nersc" else hours) * 3600
        request = next_request(config, 0)
        assert request["seconds"] == min(hours, 24 if site == "nersc" else hours) * 3600
        assert request["min_time"] == ("01:00:00" if site == "nersc" else None)
        if site == "nersc":
            assert config["checkpoint_margin"] == 120
            assert config["startup_allowance"] == 300
        assert "continuation" not in stage
        assert next_request(config, hours * 3600) is None
    scan = map_stage(catalog, definition.stages[0], site, {"account": "project"})
    assert scan["time"] == definition.stages[0]["time"]
    assert "continuation" not in scan


def test_explicit_overlong_request_is_rejected(catalog):
    from spine_prod.continuation.policy import profile_policy

    stage = {
        "profile": "s3df_ampere_full",
        "time": "120:00:00",
        "continuation": {"runtime_budget": "120:00:00"},
    }
    result = map_stage(
        catalog, stage, "nersc", {"account": "project", "time": "72:00:00"}
    )
    assert result["time"] == "72:00:00"
    with pytest.raises(ValueError, match="max_time"):
        profile_policy(
            catalog,
            dict(catalog["profiles"][result["profile"]], time=result["time"]),
            result["continuation"],
        )


def test_explicit_preferences_and_short_defaults(catalog):
    from spine_prod.continuation.policy import profile_policy

    stage = {
        "profile": "s3df_ampere",
        "time": "48:00:00",
        "continuation": {
            "runtime_budget": "120:00:00",
            "preferred_time": "06:00:00",
            "min_time": "01:00:00",
        },
    }
    result = map_stage(catalog, stage, "nersc", {"account": "project"})
    assert result["continuation"]["preferred_time"] == "06:00:00"
    assert result["continuation"]["min_time"] == "01:00:00"
    stage["time"] = "01:00:00"
    stage["continuation"] = {"runtime_budget": "02:00:00"}
    result = map_stage(catalog, stage, "nersc", {"account": "project"})
    assert result["continuation"]["preferred_time"] == "01:00:00"
    assert result["continuation"]["min_time"] == "01:00:00"
    profile_policy(
        catalog,
        dict(catalog["profiles"][result["profile"]], time=result["time"]),
        result["continuation"],
    )


def test_noncontinuation_time_is_not_clamped(catalog):
    stage = {"profile": "s3df_ampere", "time": "120:00:00"}
    mapped = map_stage(catalog, stage, "nersc", {"account": "project"})
    assert mapped["time"] == "120:00:00"
    with pytest.raises(ValueError, match="max_time"):
        validate_allocation(
            catalog, dict(catalog["profiles"][mapped["profile"]], time=mapped["time"])
        )


def test_dune_nersc_dry_run_preflights_all_training_stages(
    mock_submitter, tmp_path, monkeypatch, capsys, pipeline_path
):
    from unittest.mock import Mock

    from spine_prod.continuation import service

    monkeypatch.setattr(
        service,
        "service_paths",
        lambda account, site: (tmp_path, tmp_path / "registry"),
    )
    first_stage = Mock(return_value=[])
    monkeypatch.setattr(mock_submitter, "submit_filter", first_stage)
    register = Mock(side_effect=AssertionError("Dry-run must not install automation"))
    monkeypatch.setattr(service, "register", register)
    result = mock_submitter.submit_pipeline(
        str(mock_submitter.basedir / pipeline_path),
        workspace=str(tmp_path / "vd"),
        site="nersc",
        overrides={"account": "project"},
        cache_dir="/pscratch/sd/u/user/cache",
        continuation_dir="/pscratch/sd/u/user/vd-state",
        dry_run=True,
    )
    assert result == {}
    assert first_stage.call_count == 2  # Independent train/validation scans
    assert first_stage.call_args.kwargs["profile"] == "nersc_cpu"
    output = capsys.readouterr().out
    assert (
        "budget=120:00:00; allocation=01:00:00..48:00:00; preferred=24:00:00" in output
    )
    assert (
        "budget=08:00:00; allocation=01:00:00..08:00:00; preferred=08:00:00" in output
    )
    register.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
def test_training_budget_precedes_allocation_overrides(catalog, explicit):
    stage = {"stage": "train", "profile": "s3df_ampere_full", "time": "120:00:00"}
    if explicit:
        stage["continuation"] = {"runtime_budget": "144:00:00"}
    result = map_stage(
        catalog, stage, "nersc", {"account": "project", "time": "06:00:00"}
    )
    assert result["time"] == "06:00:00"
    assert result["continuation"]["runtime_budget"] == (
        "144:00:00" if explicit else "120:00:00"
    )
    assert stage.get("continuation", {}) == (
        {"runtime_budget": "144:00:00"} if explicit else {}
    )


def test_training_budget_uses_source_profile_default(catalog):
    stage = {"stage": "train", "profile": "s3df_ampere_full"}
    result = map_stage(catalog, stage, "nersc", {"account": "project"})
    assert (
        result["continuation"]["runtime_budget"]
        == catalog["profiles"][stage["profile"]]["time"]
    )


def test_site_cli_time_preserves_pipeline_budget(mock_submitter, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from spine_prod.continuation import controller

    start = Mock(return_value={})
    monkeypatch.setattr(controller, "start", start)
    mock_submitter.submit_pipeline(
        str(
            mock_submitter.basedir
            / "pipelines/dune-hd-10kt-1x2x6/full_chain_261022.yaml"
        ),
        workspace=str(tmp_path / "hd"),
        site="nersc",
        overrides={
            "account": "project",
            "time": "06:00:00",
            "profile": "nersc_gpu_full",
        },
        cache_dir="/pscratch/sd/u/user/cache",
        continuation_dir="/pscratch/sd/u/user/hd-state",
        dry_run=True,
    )
    stages = start.call_args.args[1]
    train = next(s for s in stages if s["name"] == "train_uresnet_deghost")
    assert train["time"] == "06:00:00"
    assert train["continuation"]["runtime_budget"] == "5-00:00:00"


@pytest.mark.parametrize("site", ["nersc", "s3df", "alcf"])
def test_cache_task_target_is_site_specific(
    catalog, workspace_root, pipeline_path, site
):
    definition = PipelineDefinition.load(
        str(workspace_root / pipeline_path), workspace_override="/tmp/run"
    )
    for stage in definition.stages:
        if stage.get("cache_repository"):
            mapped = map_stage(catalog, stage, site, {"account": "project"})
            assert mapped["ntasks"] == (100 if site == "nersc" else stage["ntasks"])
            cache_time = "00:30:00" if "dune-vd" in pipeline_path else "00:45:00"
            assert mapped["time"] == (cache_time if site == "nersc" else stage["time"])
            explicit = map_stage(
                catalog, stage, site, {"account": "project", "ntasks": 12}
            )
            assert explicit["ntasks"] == 12
            grouped = map_stage(
                catalog, dict(stage, files_per_task=2), site, {"account": "project"}
            )
            assert grouped["ntasks"] == stage["ntasks"]
            assert grouped["time"] == stage["time"]
            timed = map_stage(
                catalog, stage, site, {"account": "project", "time": "03:00:00"}
            )
            assert timed["time"] == "03:00:00"


@pytest.mark.parametrize(
    "num_files,expected_tasks", [(30, 30), (100, 100), (150, 75), (1000, 100)]
)
def test_cache_target_never_creates_empty_tasks(
    mock_submitter, num_files, expected_tasks
):
    files = [f"input-{index}.root" for index in range(num_files)]
    per_task = mock_submitter.batch.resolve_files_per_task(num_files, ntasks=100)
    arrays = mock_submitter.file_handler.chunk_files(files, 1000, per_task)
    tasks = [task for array in arrays for task in array]
    assert len(tasks) == expected_tasks
    assert all(tasks)
    assert [path for task in tasks for path in task] == files


@pytest.mark.parametrize("prefix", ["", "/repo/config/"])
@pytest.mark.parametrize(
    "detector,expected",
    [
        ("dune-vd-10kt-1x8x6", "00:30:00"),
        ("dune-hd-10kt-1x2x6", "00:45:00"),
        ("icarus", "01:00:00"),
    ],
)
def test_cache_detector_timing(catalog, prefix, detector, expected):
    stage = {
        "profile": "s3df_ampere",
        "cache_repository": "/cache",
        "config": f"{prefix}cache/{detector}/deghosting.yaml",
        "time": "08:00:00",
    }
    assert (
        map_stage(catalog, stage, "nersc", {"account": "project"})["time"] == expected
    )


def test_measured_dune_stage_requests(workspace_root, pipeline_path):
    stages = {
        s["name"]: s
        for s in PipelineDefinition.load(
            workspace_root / pipeline_path, workspace_override="/tmp/run"
        ).stages
    }
    for split in ("train", "validation"):
        assert stages[f"scan_{split}_filter"]["time"] == "00:30:00"
        assert stages[f"build_{split}_filter"]["time"] == "00:10:00"
    assert stages["train_grappa_inter"]["minibatch_size"] == 256
    assert stages["train_grappa_inter"]["time"] == "08:00:00"
    assert stages["evaluate_full_chain"]["time"] == (
        "02:00:00" if "dune-vd" in pipeline_path else "08:00:00"
    )
