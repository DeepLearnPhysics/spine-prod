"""Regression checks for the bounded native PIMM training pipeline."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from src.pipeline import PipelineDefinition

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def smoke(monkeypatch):
    """Load the generator with the production configuration search path."""
    pytest.importorskip("spine")
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(REPO / "config"))
    spec = importlib.util.spec_from_file_location(
        "pimm_smoke", REPO / "scripts/pimm_smoke.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_has_disjoint_splits_and_one_epoch(smoke, tmp_path):
    """Keep endpoint frames, model shapes and train/cache handoffs consistent."""
    path = smoke.generate(REPO, tmp_path, train_events=2, validation_events=3)
    pipeline = yaml.safe_load(path.read_text())
    stages = pipeline["stages"]
    configs = {s["name"]: yaml.safe_load(Path(s["config"]).read_text()) for s in stages}
    train = configs["prepare_train"]["io"]["loader"]["dataset"]
    validation = configs["prepare_validation"]["io"]["loader"]["dataset"]
    assert train["entry_list"] == [0, 1]
    assert validation["entry_list"] == [2, 3, 4]
    assert train["data_root"] == smoke.DATA_ROOT
    assert train["input_mode"] == "hits" and train["on_sensor_only"]
    for key in ("particles", "coord_label", "ppn_label"):
        assert train["schema"][key]["correct_endpoint_times"]
    for key, parser in train["schema"].items():
        if key != "event_info":
            assert parser["voxel_size_mm"] == 4.32

    training = [s for s in stages if s.get("stage") == "train"]
    assert len(training) == 5
    for stage in training:
        cfg = configs[stage["name"]]
        assert cfg["base"]["epochs"] == stage["epochs"] == 1
        assert "iterations" not in cfg["base"]
        assert "early_stopping" not in cfg["validation"]
        assert cfg["train"]["save_epoch"] == 1
        assert cfg["io"]["loader"]["batch_size"] == 1
        assert stage["depends_on"]

    # Training and cache producers must instantiate identical networks.
    train_modules = configs["train_uresnet_ppn"]["model"]["modules"]
    cache_modules = configs["cache_${split.name}_segmentation"]["model"]["modules"]
    for key in ("uresnet", "ppn"):
        assert train_modules[key] == cache_modules["uresnet_ppn"][key]
    graph = configs["train_graph_spice"]["io"]["loader"]["dataset"]
    assert graph["provider"] == "mixed"
    assert graph["primary"]["provider"] == "hdf5"
    assert "schema" not in graph["primary"]
    assert graph["primary"]["keys"] == ["data"]
    assert configs["train_uresnet_ppn"]["io"]["loader"]["dataset"]["keys"] == [
        "data",
        "seg_label",
        "ppn_label",
        "clust_label",
    ]
    assert graph["primary"]["skip_keys"] == [
        "source_file_index",
        "source_file_entry_index",
    ]
    network = configs["train_graph_spice"]["model"]["modules"]["graph_spice"]
    assert (
        network["kernel"]["num_features"] == network["embedder"]["uresnet"]["filters"]
    )
    assert stages[-1]["name"] == "export_full_chain_weights"
    assert len(stages[-1]["module_weight"]) == 5
    resolved = PipelineDefinition.load(str(path)).stages
    assert len(resolved) == 14
    names = {stage["name"] for stage in resolved}
    for stage in resolved:
        assert set(stage.get("depends_on", [])) <= names
        assert "${" not in str(stage)
    with pytest.raises(FileExistsError):
        smoke.generate(REPO, tmp_path)


def test_invalid_split_size(smoke, tmp_path):
    """Reject an empty split before creating a workspace."""
    with pytest.raises(ValueError, match="at least one"):
        smoke.generate(REPO, tmp_path, train_events=0)


def test_staged_cache_uses_compact_rows(smoke, tmp_path):
    """A nonzero campaign entry must join the cache at its compact file row."""
    import numpy as np
    from spine.data import TensorData
    from spine.io.dataset import HDF5Dataset, MixedDataset
    from spine.io.write import CacheWriter, HDF5Writer

    path = tmp_path / "validation.h5"
    data = TensorData(coords=np.zeros((1, 3)), features=np.ones((1, 1)))
    identity = TensorData(features=np.array([[8]]), feature_fields={"entry": (0,)})
    writer = HDF5Writer(
        file_name=str(path), keys=["data", "event_info"], format_version=2
    )
    writer(
        {
            "index": [0],
            "file_index": [0],
            "file_entry_index": [8],
            "data": [data],
            "event_info": [identity],
        },
        {},
    )
    writer.finalize()
    writer.close()

    config = {"provider": "larcv", "schema": {"data": {}}}
    smoke.prepared_dataset(config)
    config["file_keys"] = str(path)
    primary = HDF5Dataset(**{k: v for k, v in config.items() if k != "provider"})
    event = primary[0]
    assert event["file_entry_index"] == 0
    assert "source_file_entry_index" not in event
    assert "event_info" not in event

    # The cache writer re-establishes the prepared file's physical row domain.
    cache_path = tmp_path / "segmentation.spine-cache"
    cache = CacheWriter(path=str(cache_path), stage="segmentation", keys=["prediction"])
    cache({**event, "prediction": data}, {})
    cache.finalize()
    cache.close()
    joined = MixedDataset(
        primary=config,
        cache={"path": str(cache_path), "stage": "segmentation"},
        dtype="float32",
    )
    assert joined.cache[0]["source_file_entry_index"] == 0
    assert joined[0]["file_entry_index"] == 0
    assert "prediction" in joined[0]
    assert "event_info" not in joined[0]
