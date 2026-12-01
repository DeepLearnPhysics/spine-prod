"""Focused tests for configuration and profile management."""

import builtins
import os
from pathlib import Path

import pytest
import yaml

from spine_prod.config import ConfigManager


@pytest.fixture
def manager(tmp_path):
    templates = tmp_path / "templates"
    templates.mkdir()
    profiles = {
        "defaults": {"default_profile": "default", "time": "01:00:00"},
        "profiles": {
            "default": {"partition": "cpu"},
            "gpu": {"partition": "gpu"},
        },
        "detectors": {
            "icarus": {"default_profile": "gpu"},
            "dune-hd-10kt-1x2x6": {
                "aliases": ["dune10kt-1x2x6"],
                "default_profile": "gpu",
            },
        },
    }
    (templates / "profiles.yaml").write_text(yaml.safe_dump(profiles))
    return ConfigManager(tmp_path)


def test_init_requires_profiles_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Profiles not found"):
        ConfigManager(tmp_path)


def test_get_profile_auto_selects_detector_and_merges_defaults(manager):
    profile = manager.get_profile("auto", "icarus")

    assert profile == {
        "default_profile": "default",
        "time": "01:00:00",
        "partition": "gpu",
    }


def test_get_profile_auto_uses_global_default(manager):
    assert manager.get_profile("auto")["partition"] == "cpu"


def test_get_profile_rejects_unknown_name(manager):
    with pytest.raises(ValueError, match="Unknown profile: missing"):
        manager.get_profile("missing")


def test_detect_detector_returns_unknown_for_unrecognized_path(manager):
    assert manager.detect_detector("infer/icarus/base.yaml") == "icarus"
    assert manager.detect_detector("infer/other/base.yaml") == "unknown_detector"
    assert (
        manager.detect_detector("/tmp/spine-prod-icarus/infer/other/base.yaml")
        == "unknown_detector"
    )
    assert manager.detect_detector("/tmp/other/infer/icarus/base.yaml") == "icarus"


def test_deprecated_detector_aliases_are_normalized_with_warning(manager):
    with pytest.warns(FutureWarning, match="dune10kt-1x2x6.*deprecated"):
        detector = manager.normalize_detector_name("dune10kt-1x2x6")
    assert detector == "dune-hd-10kt-1x2x6"

    with pytest.warns(FutureWarning, match="dune10kt-1x2x6.*deprecated"):
        config = manager.normalize_config_request(
            "infer/dune10kt-1x2x6/full_chain_260510.yaml"
        )
    assert config == "infer/dune-hd-10kt-1x2x6/full_chain_260510.yaml"


def test_canonical_detector_names_are_unchanged(manager):
    detector = "dune-hd-10kt-1x2x6"
    assert manager.normalize_detector_name(detector) == detector
    assert manager.normalize_config_request(f"infer/{detector}") == f"infer/{detector}"


def test_deprecated_detector_paths_resolve_to_canonical_tree(manager, tmp_path):
    canonical = (
        tmp_path / "config" / "convert" / "dune-hd-10kt-1x2x6" / "truth_260202.yaml"
    )
    canonical.parent.mkdir(parents=True)
    canonical.touch()

    with pytest.warns(FutureWarning, match="dune10kt-1x2x6.*deprecated"):
        resolved = manager.resolve_config_path(
            "convert/dune10kt-1x2x6/truth_260202.yaml"
        )
    assert resolved == canonical


def test_deprecated_detector_alias_selects_canonical_profile(manager):
    with pytest.warns(FutureWarning, match="dune10kt-1x2x6.*deprecated"):
        profile = manager.get_profile("auto", "dune10kt-1x2x6")
    assert profile["partition"] == "gpu"


def test_detect_config_family_supports_all_config_trees_and_historical_default(
    manager, tmp_path
):
    (tmp_path / "config" / "train").mkdir(parents=True)
    (tmp_path / "config" / "test").mkdir()
    assert manager.detect_config_family("convert/icarus/latest") == "convert"
    assert manager.detect_config_family("config/infer/icarus/latest") == "infer"
    assert manager.detect_config_family("train/generic/uresnet/train.yaml") == "train"
    assert manager.detect_config_family("config/test/generic/evaluate.yaml") == "test"
    assert manager.detect_config_family("custom.yaml") == "infer"


def test_modifier_search_path_handles_config_prefix_and_unscoped_fallback(
    manager, tmp_path
):
    """Modifier discovery normalizes repository paths but preserves unknown ones."""
    (tmp_path / "config" / "train").mkdir(parents=True)

    assert manager.modifier_search_path("config/train/generic/model.yaml") == str(
        tmp_path / "config" / "train" / "generic"
    )
    assert manager.modifier_search_path("model.yaml") == "model.yaml"


def test_resolve_config_path_supports_spine_and_repository_relative_paths(
    manager, tmp_path, monkeypatch
):
    config = tmp_path / "config" / "train" / "generic" / "uresnet" / "train_240718.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)

    assert manager.resolve_config_path(str(config)) == config
    assert (
        manager.resolve_config_path("train/generic/uresnet/train_240718.yaml") == config
    )
    assert (
        manager.resolve_config_path("config/train/generic/uresnet/train_240718.yaml")
        == config
    )


def test_resolve_config_path_uses_spine_config_path(manager, tmp_path, monkeypatch):
    external_root = tmp_path / "external"
    config = external_root / "custom" / "model.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(external_root))

    assert manager.resolve_config_path("custom/model.yaml") == config


def test_resolve_config_path_reports_attempted_locations(manager, tmp_path):
    with pytest.raises(
        FileNotFoundError, match="Config not found: missing.yaml"
    ) as err:
        manager.resolve_config_path("missing.yaml")

    assert str(tmp_path / "config" / "missing.yaml") in str(err.value)


def test_discover_modifiers_uses_versioned_directory_layout(manager, tmp_path):
    detector_dir = tmp_path / "config" / "infer" / "icarus"
    modifier_dir = detector_dir / "modifier" / "data"
    modifier_dir.mkdir(parents=True)
    common = modifier_dir / "mod_data_common.yaml"
    old = modifier_dir / "mod_data_240101.yaml"
    new = modifier_dir / "mod_data_250101.yaml"
    for path in (common, old, new):
        path.touch()

    assert manager.discover_modifiers(str(detector_dir)) == {"data": [old, new]}


def test_discover_modifiers_supports_legacy_file_names(manager, tmp_path):
    detector_dir = tmp_path / "legacy"
    detector_dir.mkdir()
    modifier = detector_dir / "legacy_data_mod.yaml"
    modifier.touch()

    assert manager.discover_modifiers(str(detector_dir)) == {"data": [modifier]}


def test_discover_modifiers_merges_legacy_yaml_and_cfg(manager, tmp_path):
    detector_dir = tmp_path / "legacy"
    detector_dir.mkdir()
    yaml_modifier = detector_dir / "legacy_data_mod.yaml"
    cfg_modifier = detector_dir / "legacy_data_mod.cfg"
    yaml_modifier.touch()
    cfg_modifier.touch()

    assert manager.discover_modifiers(str(detector_dir)) == {
        "data": [yaml_modifier, cfg_modifier]
    }


def test_discover_modifiers_accepts_config_file_and_ignores_empty_entries(
    manager, tmp_path
):
    detector_dir = tmp_path / "icarus"
    empty_modifier = detector_dir / "modifier" / "empty"
    empty_modifier.mkdir(parents=True)
    (detector_dir / "modifier" / "README.md").touch()
    config = detector_dir / "full_chain.yaml"
    config.touch()

    assert manager.discover_modifiers(str(config)) == {}


def test_resolve_modifier_version_covers_selection_rules(manager):
    versions = [Path("mod_data_240101.yaml"), Path("mod_data_250101.yaml")]

    assert manager.resolve_modifier_version("data", versions, None, None) == versions[1]
    assert (
        manager.resolve_modifier_version("data", versions, "240601", None)
        == versions[0]
    )
    assert (
        manager.resolve_modifier_version("data", versions, "230101", None)
        == versions[0]
    )
    assert (
        manager.resolve_modifier_version("data", versions, None, "240101")
        == versions[0]
    )


def test_resolve_modifier_version_reports_invalid_requests(manager):
    with pytest.raises(ValueError, match="No versions found"):
        manager.resolve_modifier_version("data", [], None, None)

    with pytest.raises(ValueError, match="version '999999' not found"):
        manager.resolve_modifier_version(
            "data", [Path("mod_data_250101.yaml")], None, "999999"
        )


def test_create_composite_config_resolves_named_and_custom_modifiers(manager, tmp_path):
    config_dir = tmp_path / "config" / "infer" / "icarus"
    modifier_dir = config_dir / "modifier" / "data"
    modifier_dir.mkdir(parents=True)
    base = config_dir / "full_chain_250101.yaml"
    named = modifier_dir / "mod_data_250101.yaml"
    custom = tmp_path / "mod_custom.yaml"
    for path in (base, named, custom):
        path.write_text("{}\n")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    result = Path(
        manager.create_composite_config(
            "infer/icarus/full_chain_250101.yaml",
            ["data:250101", str(custom)],
            job_dir,
        )
    )

    content = result.read_text()
    assert result.name == "full_chain_250101_data_custom_composite.yaml"
    metadata = yaml.safe_load(content)["__meta__"]
    assert metadata == {
        "kind": "bundle",
        "version": "250101",
        "date": "2025-01-01",
        "description": (
            "Auto-generated composite configuration based on " "full_chain_250101.yaml"
        ),
    }
    assert "infer/icarus/full_chain_250101.yaml" in content
    assert "infer/icarus/modifier/data/mod_data_250101.yaml" in content
    assert str(custom) in content


def test_create_composite_config_is_deterministic(manager, tmp_path):
    """Regenerating an unchanged wrapper must preserve its run identity."""
    config_dir = tmp_path / "config" / "train" / "icarus"
    modifier_dir = config_dir / "modifier" / "augment"
    modifier_dir.mkdir(parents=True)
    base = config_dir / "model_250101.yaml"
    modifier = modifier_dir / "mod_augment_250101.yaml"
    base.write_text("{}\n")
    modifier.write_text("{}\n")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    first = Path(
        manager.create_composite_config(
            "train/icarus/model_250101.yaml", ["augment:250101"], job_dir
        )
    ).read_bytes()
    second = Path(
        manager.create_composite_config(
            "train/icarus/model_250101.yaml", ["augment:250101"], job_dir
        )
    ).read_bytes()

    assert second == first
    assert b"# Generated:" not in second


@pytest.mark.parametrize(
    ("family", "base_path"),
    [
        ("convert", "truth_250101.yaml"),
        ("train", "uresnet/train_250101.yaml"),
        ("test", "full_chain/evaluate_250101.yaml"),
    ],
)
def test_create_composite_config_discovers_family_local_modifiers(
    manager, tmp_path, family, base_path
):
    family_root = tmp_path / "config" / family / "icarus"
    base = family_root / base_path
    modifier = family_root / "modifier" / "local" / "mod_local_250101.yaml"
    base.parent.mkdir(parents=True)
    modifier.parent.mkdir(parents=True)
    (tmp_path / "job").mkdir()
    base.write_text("{}\n")
    modifier.write_text("{}\n")

    result = Path(
        manager.create_composite_config(str(base), ["local"], tmp_path / "job")
    )

    assert f"{family}/icarus/modifier/local/mod_local_250101.yaml" in result.read_text()


def test_create_composite_config_uses_explicit_scope_for_generated_config(
    manager, tmp_path
):
    generated = tmp_path / "job" / "icarus_truth_latest_250101.yaml"
    modifier = (
        tmp_path
        / "config"
        / "convert"
        / "icarus"
        / "modifier"
        / "local"
        / "mod_local_250101.yaml"
    )
    generated.parent.mkdir()
    modifier.parent.mkdir(parents=True)
    generated.write_text("{}\n")
    modifier.write_text("{}\n")

    result = Path(
        manager.create_composite_config(
            str(generated),
            ["local"],
            generated.parent,
            detector="icarus",
            family="convert",
        )
    )

    assert "convert/icarus/modifier/local/mod_local_250101.yaml" in result.read_text()


def test_create_composite_config_accepts_cwd_relative_external_config(
    manager, tmp_path, monkeypatch
):
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    (external_dir / "base.yaml").touch()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    monkeypatch.chdir(external_dir)

    result = Path(manager.create_composite_config("base.yaml", [], job_dir))

    assert "../external/base.yaml" in result.read_text()


def test_create_composite_config_accepts_cwd_path_inside_config_tree(
    manager, tmp_path, monkeypatch
):
    base = tmp_path / "config" / "infer" / "icarus" / "base.yaml"
    base.parent.mkdir(parents=True)
    base.touch()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    monkeypatch.chdir(tmp_path)

    result = Path(
        manager.create_composite_config("config/infer/icarus/base.yaml", [], job_dir)
    )

    assert "infer/icarus/base.yaml" in result.read_text()


def test_create_composite_config_handles_cross_drive_relpath_failure(
    manager, tmp_path, monkeypatch
):
    external = tmp_path / "external.yaml"
    external.touch()
    custom = tmp_path / "custom.yaml"
    custom.touch()
    original_relpath = os.path.relpath

    def fail_custom_relpath(path, start=None):
        if Path(path) == custom:
            raise ValueError("different drive")
        return original_relpath(path, start)

    monkeypatch.setattr("spine_prod.config.os.path.relpath", fail_custom_relpath)

    result = Path(
        manager.create_composite_config(str(external), [str(custom)], tmp_path)
    )

    assert str(custom) in result.read_text()


def test_create_composite_config_handles_initial_relpath_failure(
    manager, tmp_path, monkeypatch
):
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    external = external_dir / "base.yaml"
    external.touch()
    original_relpath = os.path.relpath
    monkeypatch.chdir(external_dir)

    def fail_config_tree_relpath(path, start=None):
        if Path(start) == tmp_path / "config":
            raise ValueError("different drive")
        return original_relpath(path, start)

    monkeypatch.setattr("spine_prod.config.os.path.relpath", fail_config_tree_relpath)

    result = Path(manager.create_composite_config("base.yaml", [], tmp_path))

    assert "external/base.yaml" in result.read_text()


def test_create_composite_config_rewrites_latest_includes(manager, tmp_path):
    existing = tmp_path / "config" / "infer" / "icarus" / "base.yaml"
    existing.parent.mkdir(parents=True)
    existing.touch()
    latest = tmp_path / "latest.yaml"
    absolute_missing = tmp_path / "absolute_missing.yaml"
    latest.write_text(
        "include:\n"
        "  - infer/icarus/base.yaml\n"
        "  - relative_missing.yaml\n"
        f"  - {absolute_missing}\n"
        "base: {}\n"
    )

    manager.create_composite_config(str(latest), [], tmp_path)

    rewritten = latest.read_text()
    assert "  - infer/icarus/base.yaml" in rewritten
    assert "relative_missing.yaml" in rewritten
    assert "absolute_missing.yaml" in rewritten
    assert "base: {}" in rewritten


def test_create_composite_config_keeps_include_when_rewrite_relpath_fails(
    manager, tmp_path, monkeypatch
):
    latest = tmp_path / "latest.yaml"
    latest.write_text("include:\n  - missing.yaml\n")
    original_relpath = os.path.relpath

    def fail_missing_relpath(path, start=None):
        if Path(path).name == "missing.yaml":
            raise ValueError("different drive")
        return original_relpath(path, start)

    monkeypatch.setattr("spine_prod.config.os.path.relpath", fail_missing_relpath)

    manager.create_composite_config(str(latest), [], tmp_path)

    assert "  - missing.yaml" in latest.read_text()


def test_create_composite_config_warns_when_latest_cannot_be_read(
    manager, tmp_path, monkeypatch, capsys
):
    latest = tmp_path / "latest.yaml"
    latest.touch()
    original_open = builtins.open

    def fail_latest_read(path, mode="r", *args, **kwargs):
        if Path(path) == latest and mode == "r":
            raise OSError("read failed")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fail_latest_read)

    manager.create_composite_config(str(latest), [], tmp_path)

    assert "Could not rewrite includes" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("base", "modifiers", "message"),
    [
        ("missing.yaml", [], "Base config not found"),
        ("infer/icarus/full_chain_250101.yaml", ["missing"], "Unknown modifier"),
        (
            "infer/icarus/full_chain_250101.yaml",
            ["/missing/custom.yaml"],
            "Custom modifier file not found",
        ),
    ],
)
def test_create_composite_config_reports_invalid_inputs(
    manager, tmp_path, base, modifiers, message
):
    config = tmp_path / "config" / "infer" / "icarus" / "full_chain_250101.yaml"
    config.parent.mkdir(parents=True)
    config.touch()

    with pytest.raises((FileNotFoundError, ValueError), match=message):
        manager.create_composite_config(base, modifiers, tmp_path)


def test_create_latest_config_selects_latest_components(manager, tmp_path):
    detector_dir = tmp_path / "config" / "infer" / "icarus"
    base_dir = detector_dir / "base"
    io_dir = detector_dir / "io"
    base_dir.mkdir(parents=True)
    io_dir.mkdir()
    (base_dir / "base_common.yaml").touch()
    (base_dir / "base_240101.yaml").touch()
    latest_base = base_dir / "base_250101.yaml"
    latest_base.touch()
    (io_dir / "io_custom.yaml").touch()

    result = Path(manager.create_latest_config("icarus", tmp_path))

    assert result.name == "icarus_latest_250101_composite.yaml"
    content = result.read_text()
    assert yaml.safe_load(content)["__meta__"] == {
        "kind": "bundle",
        "version": "250101",
        "date": "2025-01-01",
        "description": "Auto-generated latest icarus configuration",
    }
    assert "infer/icarus/base/base_250101.yaml" in content
    assert "infer/icarus/io/io_custom.yaml" in content
    assert "base_240101.yaml" not in content


def test_create_latest_config_reports_missing_or_empty_detector(manager, tmp_path):
    with pytest.raises(ValueError, match="Detector config directory not found"):
        manager.create_latest_config("missing", tmp_path)

    (tmp_path / "config" / "infer" / "empty").mkdir(parents=True)
    with pytest.raises(ValueError, match="No versioned components found"):
        manager.create_latest_config("empty", tmp_path)

    empty_component = tmp_path / "config" / "infer" / "empty_component" / "base"
    empty_component.mkdir(parents=True)
    with pytest.raises(ValueError, match="No versioned components found"):
        manager.create_latest_config("empty_component", tmp_path)


def test_create_latest_config_snapshots_complete_conversion_bundle(manager, tmp_path):
    conversion_dir = tmp_path / "config" / "convert" / "icarus"
    conversion_dir.mkdir(parents=True)
    (conversion_dir / "truth_custom.yaml").write_text("custom\n")
    (conversion_dir / "truth_240101.yaml").write_text("old\n")
    (conversion_dir / "truth_250101.yaml").write_text("new\n")
    (conversion_dir / "truth_variant_260101.yaml").write_text("variant\n")

    result = Path(manager.create_latest_config("icarus", tmp_path, family="convert"))

    assert result.name == "icarus_truth_latest_250101.yaml"
    assert result.read_text() == "new\n"


def test_create_latest_config_rejects_invalid_or_empty_conversion_family(
    manager, tmp_path
):
    with pytest.raises(ValueError, match="not supported for 'train'"):
        manager.create_latest_config("icarus", tmp_path, family="train")

    conversion_dir = tmp_path / "config" / "convert" / "icarus"
    conversion_dir.mkdir(parents=True)
    (conversion_dir / "truth_custom.yaml").touch()
    with pytest.raises(ValueError, match="No versioned truth conversion bundles"):
        manager.create_latest_config("icarus", tmp_path, family="convert")


def test_create_latest_config_supports_only_unversioned_component(manager, tmp_path):
    base_dir = tmp_path / "config" / "infer" / "custom" / "base"
    base_dir.mkdir(parents=True)
    (base_dir / "base_custom.yaml").touch()

    result = Path(manager.create_latest_config("custom", tmp_path))

    assert result.name == "custom_latest_composite.yaml"
    content = result.read_text()
    assert "Latest version:" not in content
    assert yaml.safe_load(content)["__meta__"] == {
        "kind": "bundle",
        "description": "Auto-generated latest custom configuration",
    }


def test_create_latest_config_uses_absolute_path_when_relpath_fails(
    manager, tmp_path, monkeypatch
):
    base = tmp_path / "config" / "infer" / "cross_drive" / "base" / "base_250101.yaml"
    base.parent.mkdir(parents=True)
    base.touch()
    monkeypatch.setattr(
        "spine_prod.config.os.path.relpath",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("different drive")),
    )

    result = Path(manager.create_latest_config("cross_drive", tmp_path))

    assert f"  - {base}" in result.read_text()


def test_list_modifiers_resolves_detector_path_and_versions(manager, tmp_path):
    modifier_dir = tmp_path / "config" / "infer" / "icarus" / "modifier" / "data"
    modifier_dir.mkdir(parents=True)
    modifier = modifier_dir / "mod_data_240101.yaml"
    modifier.touch()

    result = manager.list_modifiers("infer/icarus/full_chain_250101.yaml")

    assert result["base_version"] == "250101"
    assert result["modifiers"]["data"]["selected"] == "240101"
    assert result["modifiers"]["data"]["available"] == ["240101"]


def test_list_modifiers_uses_config_family(manager, tmp_path):
    modifier_dir = tmp_path / "config" / "convert" / "icarus" / "modifier" / "lite"
    modifier_dir.mkdir(parents=True)
    modifier = modifier_dir / "mod_lite_240101.yaml"
    modifier.touch()

    result = manager.list_modifiers("convert/icarus/truth_250101.yaml")

    assert result["modifiers"]["lite"]["selected"] == "240101"


def test_list_modifiers_accepts_path_outside_infer_tree(manager, tmp_path):
    detector_dir = tmp_path / "legacy"
    detector_dir.mkdir()
    modifier = detector_dir / "legacy_data_mod.yaml"
    modifier.touch()

    result = manager.list_modifiers(str(detector_dir / "full_chain.yaml"))

    assert result["base_version"] is None
    assert result["modifiers"]["data"]["paths"] == [modifier]


@pytest.mark.parametrize(
    "config_request,expected",
    [("convert/icarus/latest", "convert"), ("custom.yaml", "infer")],
)
def test_config_family_without_config_directory(manager, config_request, expected):
    """Recognized families and the inference fallback work before config setup."""
    assert not (manager.basedir / "config").exists()
    assert manager.detect_config_family(config_request) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_latest_prefers_canonical_io_at_equal_revision(
    manager, tmp_path, monkeypatch, reverse
):
    io_dir = tmp_path / "config" / "infer" / "icarus" / "io"
    io_dir.mkdir(parents=True)
    canonical = io_dir / "io_240812.yaml"
    variant = io_dir / "io_co_240812.yaml"
    canonical.touch()
    variant.touch()
    original = Path.glob

    def ordered_glob(path, pattern):
        if path == io_dir:
            return iter([variant, canonical] if reverse else [canonical, variant])
        return original(path, pattern)

    monkeypatch.setattr(Path, "glob", ordered_glob)
    result = Path(manager.create_latest_config("icarus", tmp_path)).read_text()
    assert "infer/icarus/io/io_240812.yaml" in result
    assert "io_co_240812.yaml" not in result
