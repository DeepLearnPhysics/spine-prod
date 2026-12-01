#!/usr/bin/env python3
"""Generate a bounded PIMM training pipeline using the generic staged recipe."""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml
from spine.config import load_config_file

DATA_ROOT = "/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data"
RECIPE = "pipelines/generic/full_chain_260828.yaml"
PRODUCTS = {
    "data": "tensor",
    "seg_label": "segmentation",
    "clust_label": "cluster_label",
    "ppn_label": "particle_points",
    "coord_label": "particle_coords",
    "particles": "particle",
    "meta": "meta",
    "graph_label": "particle_graph",
    "event_info": "event_info",
}


def small_networks(value):
    """Reduce neural widths consistently in training and cache configurations.

    Parameters
    ----------
    value : object
        Resolved configuration subtree, modified in place.
    """
    if isinstance(value, dict):
        if "spatial_size" in value:
            value["spatial_size"] = 2048
        if "filters" in value and "depth" in value:
            value.update(filters=4, depth=2, reps=1)
        if "width" in value:
            value["width"] = 8
        for child in value.values():
            small_networks(child)
        # The bilinear Graph-SPICE kernel consumes the raw backbone width.
        if value.get("use_raw_features") and "kernel" in value:
            value["kernel"]["num_features"] = value["embedder"]["uresnet"]["filters"]
    elif isinstance(value, list):
        for child in value:
            small_networks(child)


def prepared_dataset(dataset):
    """Replace a raw LArCV dataset with typed SPINE HDF5 products.

    Parameters
    ----------
    dataset : dict
        Resolved dataset configuration, modified in place.
    """
    if dataset["provider"] == "mixed":
        prepared_dataset(dataset["primary"])
    elif dataset["provider"] == "larcv":
        dataset.clear()
        # Cache joins now address compact staged-file rows. Original campaign
        # identities remain in event_info and in the staged file itself.
        dataset.update(
            provider="hdf5",
            file_keys=None,
            skip_keys=["source_file_index", "source_file_entry_index"],
        )


def preparation(data_root, tasks, entries, destination):
    """Build a native PIMM-to-SPINE product staging configuration.

    Parameters
    ----------
    data_root : str
        Campaign data directory.
    tasks : str
        Upstream task selection.
    entries : list[int]
        Explicit event selection within the task.
    destination : str
        Output SPINE V2 HDF5 path.

    Returns
    -------
    dict
        Conversion config preserving typed products and source identities.
    """
    schema = {}
    for key, provider in PRODUCTS.items():
        schema[key] = {"provider": provider}
        if key != "event_info":
            schema[key]["voxel_size_mm"] = 4.32
        if key in ("particles", "coord_label", "ppn_label"):
            schema[key]["correct_endpoint_times"] = True
    return {
        "base": {"world_size": 0, "iterations": -1, "seed": 0, "unwrap": True},
        "io": {
            "loader": {
                "batch_size": 1,
                "num_workers": 0,
                "shuffle": False,
                "collate_fn": "all",
                "dataset": {
                    "provider": "pimm",
                    "data_root": data_root,
                    "tasks": tasks,
                    "input_mode": "hits",
                    "on_sensor_only": True,
                    "entry_list": entries,
                    "schema": schema,
                },
            },
            "writer": {
                "provider": "hdf5",
                "file_name": destination,
                "format_version": 2,
                "overwrite": False,
                "keys": list(PRODUCTS),
            },
        },
    }


def generate(
    repo,
    workspace,
    data_root=DATA_ROOT,
    tasks="j000000-000004",
    train_events=8,
    validation_events=4,
):
    """Write concrete configs and a scheduler-ready one-epoch pipeline.

    Parameters
    ----------
    repo : pathlib.Path
        spine-prod checkout containing the generic staged recipe.
    workspace : pathlib.Path
        Fresh output directory visible to SLAC worker nodes.
    data_root : str, optional
        Campaign directory; defaults to the SLAC f3 production.
    tasks : str, optional
        PIMM task token; defaults to the first five-job series.
    train_events : int, optional
        Number of initial events used for training, default 8.
    validation_events : int, optional
        Number of following, disjoint validation events, default 4.

    Returns
    -------
    pathlib.Path
        Generated pipeline file, ready for submit.py.
    """
    if min(train_events, validation_events) < 1:
        raise ValueError("Both splits must contain at least one event.")
    config_dir = workspace / "configs"
    config_dir.mkdir(parents=True, exist_ok=False)
    (workspace / "prepared").mkdir()
    pipeline = yaml.safe_load((repo / RECIPE).read_text())
    pipeline["workspace"] = str(workspace)
    pipeline["variables"] = {
        f"{split}_source": str(workspace / "prepared" / f"{split}.h5")
        for split in ("train", "validation")
    }
    pipeline["defaults"] = {
        "profile": "s3df_ampere",
        "time": "01:00:00",
        "cpus_per_task": 8,
        "mem_per_cpu": "8g",
    }
    stages = []
    for split, entries in (
        ("train", list(range(train_events))),
        ("validation", list(range(train_events, train_events + validation_events))),
    ):
        path = config_dir / f"prepare_{split}.yaml"
        cfg = preparation(
            data_root, tasks, entries, pipeline["variables"][f"{split}_source"]
        )
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stages.append(
            {
                "name": f"prepare_{split}",
                "config": str(path),
                "profile": "s3df_milano",
                "in_place": True,
                "run_dir": f"${{workspace}}/prepare/{split}",
            }
        )

    for original in pipeline["stages"]:
        # A one-epoch smoke checks the export, not converged physics performance.
        if original["name"] in ("evaluate_full_chain", "report_full_chain"):
            continue
        stage = deepcopy(original)
        cfg = load_config_file(str(repo / "config" / stage["config"]), download=False)
        small_networks(cfg)
        loader = cfg.get("io", {}).get("loader")
        if loader is not None:
            loader.pop("minibatch_size", None)
            loader.update(batch_size=1, num_workers=0)
            prepared_dataset(loader["dataset"])
        if stage.get("stage") == "train":
            cfg["base"]["epochs"] = 1.0
            cfg["base"].pop("iterations", None)
            cfg["validation"].pop("early_stopping", None)
            cfg["validation"]["fraction"] = 1.0
            cfg["train"]["save_epoch"] = 1.0
            stage.update(epochs=1.0, tensorboard=False)
            stage.pop("val_entry_fraction_range", None)
        stage.pop("profile", None)
        # Cold, one-epoch predictions can yield many fragments. Use the full
        # single-GPU profile's host-memory allowance for graph materialization.
        if "fragment_graphs" in stage["name"] or "particle_graphs" in stage["name"]:
            stage["cpus_per_task"] = 28
        if stage["name"] == "export_full_chain_weights":
            stage["profile"] = "s3df_milano"
        if "ntasks" in stage:
            stage["ntasks"] = 1
        if stage["name"] == "train_uresnet_ppn":
            stage["depends_on"] = ["prepare_train", "prepare_validation"]
        path = config_dir / Path(stage["config"]).name
        # Different models often share filenames; use the full logical stage name.
        path = path.with_name(stage["name"].replace("${split.name}", "split") + ".yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stage["config"] = str(path)
        stages.append(stage)
    pipeline["stages"] = stages
    output = workspace / "pipeline.yaml"
    output.write_text(yaml.safe_dump(pipeline, sort_keys=False))
    return output


def main():
    """Generate the bounded pipeline from command-line selections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--tasks", default="j000000-000004")
    parser.add_argument("--train-events", type=int, default=8)
    parser.add_argument("--validation-events", type=int, default=4)
    args = parser.parse_args()
    print(
        generate(
            Path(__file__).resolve().parents[1],
            args.workspace.resolve(),
            args.data_root,
            args.tasks,
            args.train_events,
            args.validation_events,
        )
    )


if __name__ == "__main__":
    main()
