"""ProtoDUNE-HD inherits SP defaults while owning geometry and conversion inputs."""

from pathlib import Path

import pytest
import yaml

from spine_prod.pipeline import PipelineDefinition

spine_config = pytest.importorskip("spine.config")
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"


def normalize(value):
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items() if k != "__meta__"}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, str):
        return value.replace("protodune-hd", "protodune-sp").replace(
            "protodunehdv6", "protodunev7"
        )
    return value


def test_hd_configs_preserve_sp_defaults(monkeypatch):
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(CONFIG))
    pipeline = yaml.safe_load(
        (ROOT / "pipelines/protodune-hd/full_chain_261130.yaml").read_text()
    )
    paths = {stage["config"] for stage in pipeline["stages"]}
    for hd in sorted(CONFIG / path for path in paths):
        sp = Path(str(hd).replace("protodune-hd", "protodune-sp"))
        actual = spine_config.load_config_file(str(hd), download=False)
        expected = spine_config.load_config_file(str(sp), download=False)
        assert normalize(actual) == normalize(expected), hd
        if "geo" in actual:
            assert actual["geo"] == {
                "detector": "protodune-hd",
                "tag": "protodunehdv6",
            }


def test_hd_pipeline_preserves_sp_resources_and_dependencies(tmp_path):
    hd_path = ROOT / "pipelines/protodune-hd/full_chain_261130.yaml"
    hd = yaml.safe_load(hd_path.read_text())
    sp = yaml.safe_load(
        (ROOT / "pipelines/protodune-sp/full_chain_260906.yaml").read_text()
    )
    for key in ("train_source_list", "validation_source_list"):
        assert hd["variables"][key].startswith("/path/to/protodune-hd/")
        hd["variables"][key] = sp["variables"][key]
    actual = normalize(hd)
    for stage in actual["stages"]:
        for key in ("export_weights", "weight_path", "checkpoint"):
            if key in stage:
                stage[key] = stage[key].replace("261130", "260906")
    assert actual == sp
    pipeline = PipelineDefinition.load(
        str(hd_path),
        workspace_override=str(tmp_path / "run"),
        source_list=str(tmp_path / "train.txt"),
        val_source_list=str(tmp_path / "test.txt"),
    )
    assert pipeline.stages


def test_hd_conversion_uses_hd_schema_and_geometry(monkeypatch):
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(CONFIG))
    path = CONFIG / "convert/protodune-hd/truth_260911.yaml"
    assert "protodune-sp" not in path.read_text()
    cfg = spine_config.load_config_file(str(path), download=False)
    assert cfg["geo"] == {"detector": "protodune-hd", "tag": "protodunehdv6"}
    assert cfg["build"]["mode"] == "truth"
    assert cfg["base"]["world_size"] == 0
    assert "truth_fragments" in cfg["io"]["writer"]["keys"]
