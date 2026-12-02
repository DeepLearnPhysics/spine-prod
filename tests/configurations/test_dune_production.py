"""Published DUNE bundles preserve the model and calibration evaluated in training."""

from pathlib import Path

import pytest

from spine_prod.config import ConfigManager
from tests.configurations.config_migration import fingerprint

spine_config = pytest.importorskip("spine.config")
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "detector,revision,digest",
    [
        (
            "dune-hd-10kt-1x2x6",
            "261022",
            "c791420ec0cc9623b2e9c03a063d96fdc5b2d778b6f61ca691ce5d7cb8ab41d2",
        ),
        (
            "dune-vd-10kt-1x8x6",
            "261117",
            "57a91525892ec327fb80c61b4fe192ad5945dd2cb16af7a6655a5a182ab5fd53",
        ),
    ],
)
def test_production_matches_evaluated_model(
    monkeypatch, tmp_path, detector, revision, digest
):
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(ROOT / "config"))

    def load(path):
        return spine_config.load_config_file(
            str(ROOT / "config" / path), download=False
        )

    cfg = load(f"infer/{detector}/full_chain_261130.yaml")
    evaluated = load(f"test/{detector}/full_chain/evaluate_{revision}.yaml")
    assert cfg["model"]["modules"] == evaluated["model"]["modules"]
    assert cfg["geo"] == evaluated["geo"]
    # Evaluation adds PPN outputs and adjusts object matching for its analyzers.
    assert [s for s in cfg["post"]["stages"] if s["name"] != "match"] == [
        s for s in evaluated["post"]["stages"] if s["name"] not in ("match", "ppn")
    ]
    assert cfg["io"]["writer"]["provider"] == "hdf5"
    assert "ana" not in cfg
    assert "clust_label" not in cfg["model"]["network_input"]
    assert not any(s["name"] == "calibration" for s in cfg["post"]["stages"])
    model_text = (ROOT / f"config/infer/{detector}/model/model_261130.yaml").read_text()
    dataset = "v3" if "dune-hd" in detector else "v0"
    assert f'training_set: "MPV/MPR {dataset}"' in model_text
    assert "CC-like and NC-like" in model_text and "50/50" in model_text
    assert f"hash: {digest}" in model_text
    assert f"/{detector}/{detector}_snapshot_261130.ckpt" in model_text
    latest = ConfigManager(ROOT).create_latest_config(detector, tmp_path)
    latest_cfg = spine_config.load_config_file(latest, download=False)
    assert fingerprint(latest_cfg, ROOT / "config") == fingerprint(cfg, ROOT / "config")
