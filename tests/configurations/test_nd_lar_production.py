"""Production ND-LAr weights use the exact model evaluated by their pipeline."""

from pathlib import Path

import pytest

from spine_prod.config import ConfigManager
from tests.configurations.config_migration import fingerprint

spine_config = pytest.importorskip("spine.config")
ROOT = Path(__file__).resolve().parents[2]


def test_production_matches_training_recipe_and_latest(monkeypatch, tmp_path):
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(ROOT / "config"))

    def load(path):
        return spine_config.load_config_file(
            str(ROOT / "config" / path), download=False
        )

    cfg = load("infer/nd-lar/full_chain_261125.yaml")
    evaluated = load("test/nd-lar/full_chain/evaluate_260924.yaml")
    assert cfg["model"]["modules"] == evaluated["model"]["modules"]
    assert cfg["geo"] == evaluated["geo"]
    # Evaluation adds PPN outputs and adapted-truth matching for its analyzers.
    assert [s for s in cfg["post"]["stages"] if s["name"] != "match"] == [
        s for s in evaluated["post"]["stages"] if s["name"] not in ("match", "ppn")
    ]
    assert cfg["io"]["writer"]["provider"] == "hdf5"
    assert "ana" not in cfg
    assert "clust_label" not in cfg["model"]["network_input"]
    latest = ConfigManager(ROOT).create_latest_config("nd-lar", tmp_path)
    latest_cfg = spine_config.load_config_file(latest, download=False)
    assert fingerprint(latest_cfg, ROOT / "config") == fingerprint(cfg, ROOT / "config")
