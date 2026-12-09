"""Production PIMM split isolation, model consistency and scheduler contracts."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from src.pipeline import PipelineDefinition

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def production(monkeypatch):
    """Load the generator against the repository's resolved model configs."""
    pytest.importorskip("spine")
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(REPO / "config"))
    spec = importlib.util.spec_from_file_location(
        "pimm_training", REPO / "scripts/pimm_training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_task_splits(production):
    """Keep events from a source task in one split regardless of discovery order."""
    tasks = [f"j{i:06d}-{i+4:06d}" for i in range(0, 500, 5)]
    splits = production.split_tasks(tasks)
    assert [len(splits[k]) for k in ("train", "validation", "test")] == [90, 5, 5]
    assert splits == production.split_tasks(tasks[::-1] + tasks[:1])
    assert set.union(*(set(v) for v in splits.values())) == set(tasks)
    assert not set(splits["train"]) & set(splits["validation"])
    assert not set(splits["train"]) & set(splits["test"])
    assert not set(splits["validation"]) & set(splits["test"])
    with pytest.raises(ValueError, match="three complete"):
        production.split_tasks(tasks[:2])


def test_production_handoffs(production, tmp_path):
    """Resolve every stage and verify shapes, augmentation and held-out routing."""
    tasks = [f"j{i:06d}-{i+4:06d}" for i in range(0, 15, 5)]
    path = production.generate(REPO, tmp_path, "/campaign", tasks)
    stages = PipelineDefinition.load(str(path)).stages
    by_name = {stage["name"]: stage for stage in stages}
    configs = {
        name: yaml.safe_load(Path(stage["config"]).read_text())
        for name, stage in by_name.items()
    }
    assert len(stages) == 29
    for stage in stages:
        assert "${" not in str(stage)
        assert set(stage.get("depends_on", [])) <= by_name.keys()
    for name in by_name:
        if name.startswith("prepare_"):
            cfg = configs[name]
            ds = cfg["io"]["loader"]["dataset"]
            assert ds["entry_list"] is None
            assert ds["input_mode"] == "hits" and ds["on_sensor_only"]
            assert ds["schema"]["ppn_label"]["correct_endpoint_times"]
            assert not cfg["io"]["writer"]["overwrite"]
        if name.startswith("train_"):
            stage, cfg = by_name[name], configs[name]
            assert stage["time"] == "2-00:00:00"
            assert stage["continuation"]["runtime_budget"] == "48:00:00"
            assert cfg["validation"]["early_stopping"]["patience"] == 5
            assert cfg["base"]["epochs"] >= 50
            assert "val_entry_fraction_range" not in stage
            assert cfg["io"]["loader"]["minibatch_size"] == 1

    expected_products = {
        "train_uresnet_ppn": ["data", "seg_label", "ppn_label", "clust_label"],
        "cache_train_segmentation": ["data", "seg_label", "clust_label"],
        "train_graph_spice": ["data"],
        "cache_train_fragment_graphs": ["data", "coord_label"],
        "cache_train_particle_graphs": ["data", "coord_label"],
    }
    for name, keys in expected_products.items():
        ds = configs[name]["io"]["loader"]["dataset"]
        assert ds.get("primary", ds)["keys"] == keys
    evaluation = configs["evaluate_full_chain"]["io"]["loader"]["dataset"]
    assert {"particles", "graph_label", "event_info", "meta"} <= set(evaluation["keys"])
    assert "run_info" not in evaluation["keys"]

    uresnet = configs["train_uresnet_ppn"]["model"]["modules"]
    segment = configs["cache_train_segmentation"]["model"]["modules"]["uresnet_ppn"]
    assert uresnet["uresnet"]["filters"] == segment["uresnet"]["filters"] == 32
    assert uresnet["uresnet"]["depth"] == segment["uresnet"]["depth"] == 5
    assert uresnet["ppn"] == segment["ppn"]
    for name in ("train_uresnet_ppn", "train_graph_spice"):
        ds = configs[name]["io"]["loader"]["dataset"]
        assert len(ds["augment"]["stages"]) == 3
        assert all(
            stage["p"] == 0.5 and not stage["use_geo_center"]
            for stage in ds["augment"]["stages"]
        )
    graph = configs["train_graph_spice"]["model"]["modules"]["graph_spice"]
    cached_graph = configs["cache_train_fragment_graphs"]["model"]["modules"][
        "graph_spice"
    ]
    assert graph["kernel"] == cached_graph["kernel"]
    assert graph["embedder"]["uresnet"]["filters"] == 32
    assert graph["embedder"]["uresnet"]["lattice"]["period"] == "auto"
    assert (
        "augment"
        not in configs["cache_train_fragment_graphs"]["io"]["loader"]["dataset"]
    )

    for branch in ("shower", "track", "inter"):
        stage = by_name[f"train_grappa_{branch}"]
        assert stage["entry_filter"].endswith(f"filter/{branch}/train/accepted.yaml")
        assert stage["val_entry_filter"].endswith(
            f"filter/{branch}/validation/accepted.yaml"
        )
        assert len(stage["depends_on"]) == 2
    evaluation = by_name["evaluate_full_chain"]
    assert evaluation["source_list"] == str(tmp_path / "test_files.txt")
    assert "entry_fraction_range" not in evaluation
    assert "calo_ke" not in str(configs["evaluate_full_chain"]["post"])
    assert "truth_nu_id" not in str(configs["report_full_chain"])
    with pytest.raises(FileExistsError):
        production.generate(REPO, tmp_path, "/campaign", tasks)


def test_campaign_discovery_cli(production, tmp_path, monkeypatch, capsys):
    """Use upstream discovery rather than matching internal directory names."""
    import sys
    from types import ModuleType

    upstream = ModuleType("pimm_data.jaxtpc")
    upstream.campaign_tasks = lambda root, readout: [
        "j000000-000004",
        "j000005-000009",
        "j000010-000014",
    ]
    monkeypatch.setitem(sys.modules, "pimm_data.jaxtpc", upstream)
    monkeypatch.setattr(
        sys,
        "argv",
        ["pimm_training.py", "--workspace", str(tmp_path), "--data-root", "/campaign"],
    )
    production.main()
    assert str(tmp_path / "pipeline.yaml") in capsys.readouterr().out
    assert (
        yaml.safe_load((tmp_path / "splits.yaml").read_text())["data_root"]
        == "/campaign"
    )


def test_reflections_preserve_particle_row_identity(production, tmp_path):
    """Missing/outside endpoints must not renumber particle-table references."""
    import numpy as np
    from spine.data import Meta, TensorData
    from spine.io.dataset import HDF5Dataset
    from spine.io.write import HDF5Writer

    meta = Meta(
        lower=np.zeros(3),
        upper=np.ones(3) * 4,
        size=np.ones(3),
        count=np.ones(3, dtype=int) * 4,
    )
    coords = np.array(
        [[0.0, 1.0, 2.0, 1.0, 2.0, 3.0], [np.nan] * 6, [-2.0, 1.0, 2.0, 7.0, 2.0, 3.0]]
    )
    labels = TensorData(
        coords=coords,
        features=np.arange(3).reshape(-1, 1),
        meta=meta,
        coordinate_groups={"start": (0, 1, 2), "end": (3, 4, 5)},
        feature_fields={"particle": (0,)},
    )
    image = TensorData(
        coords=np.array([[0, 1, 2], [3, 2, 1]]), features=np.ones((2, 1)), meta=meta
    )
    path = tmp_path / "data.h5"
    writer = HDF5Writer(
        file_name=str(path), keys=["data", "coord_label"], format_version=2
    )
    writer({"index": [0], "data": [image], "coord_label": [labels]}, {})
    writer.finalize()
    writer.close()
    cfg = {"io": {"loader": {"dataset": {}}}, "model": {"modules": {"uresnet": {}}}}
    production.augment_cnn(cfg, "uresnet_ppn")
    augment = cfg["io"]["loader"]["dataset"]["augment"]
    for stage in augment["stages"]:
        stage["p"] = 1.0
    event = HDF5Dataset(file_keys=str(path), augment=augment)[0]
    assert len(event["coord_label"]) == 3
    np.testing.assert_array_equal(event["coord_label"].features, labels.features)
    for group in ("start", "end"):
        np.testing.assert_allclose(
            event["coord_label"].coordinates(group),
            4 - labels.coordinates(group),
            equal_nan=True,
        )
    np.testing.assert_array_equal(event["data"].coords, 3 - image.coords)
