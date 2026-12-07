#!/usr/bin/env python3
"""Generate a full-size, task-disjoint PIMM production training campaign."""

import argparse
import random
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from spine.config import load_config_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pimm_common import preparation, prepared_dataset  # noqa: E402

DATA_ROOT = "/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data"
RECIPE = "pipelines/generic/full_chain_260828.yaml"
EPOCHS = {
    "uresnet_ppn": 100,
    "graph_spice": 75,
    "grappa_shower": 50,
    "grappa_track": 50,
    "grappa_inter": 75,
}


def split_tasks(tasks, seed=0):
    """Partition whole source tasks into reproducible 90/5/5 percent splits.

    Parameters
    ----------
    tasks : sequence[str]
        Complete upstream task tokens. At least three are required.
    seed : int, default 0
        Seed for the task permutation, independent of training randomness.

    Returns
    -------
    dict[str, list[str]]
        Disjoint training, validation and held-out test task lists.
    """
    ordered = sorted(set(tasks))
    if len(ordered) < 3:
        raise ValueError("Production training requires at least three complete tasks.")
    random.Random(seed).shuffle(ordered)
    held_out = max(1, round(len(ordered) * 0.05))
    return {
        "train": sorted(ordered[2 * held_out :]),
        "validation": sorted(ordered[:held_out]),
        "test": sorted(ordered[held_out : 2 * held_out]),
    }


def augment_cnn(cfg, component):
    """Apply the 2x2 reflection and lattice policy in the PIMM metadata frame.

    Parameters
    ----------
    cfg : dict
        Resolved training configuration, modified in place.
    component : str
        Either uresnet_ppn or graph_spice.
    """
    # Reflect about the event image center without clipping auxiliary particle
    # rows. Missing/out-of-image endpoints must retain their table indexes.
    cfg["io"]["loader"]["dataset"]["augment"] = {
        "stages": [
            {
                "name": f"flip_{axis}",
                "provider": "flip",
                "axis": index,
                "use_geo_center": False,
                "keep_meta": False,
                "p": 0.5,
            }
            for index, axis in enumerate("xyz")
        ]
    }
    modules = cfg["model"]["modules"]
    backbone = (
        modules["uresnet"]
        if component == "uresnet_ppn"
        else modules["graph_spice"]["embedder"]["uresnet"]
    )
    backbone["lattice"] = {"period": "auto"}


def set_image_extent(value):
    """Use a 1024-cell coordinate normalization throughout the PIMM chain.

    Parameters
    ----------
    value : object
        Resolved model subtree, modified recursively in place. The roughly
        four-metre image spans about 930 cells at the selected 4.32 mm pitch.
    """
    if isinstance(value, dict):
        if "spatial_size" in value:
            value["spatial_size"] = 1024
        for child in value.values():
            set_image_extent(child)
    elif isinstance(value, list):
        for child in value:
            set_image_extent(child)


def graph_filter(config_dir, branch):
    """Write an offset-only graph size filter using the ND-LAr limits.

    Parameters
    ----------
    config_dir : pathlib.Path
        Directory for concrete campaign configurations.
    branch : str
        GrapPA branch: shower, track or inter.

    Returns
    -------
    pathlib.Path
        Filter config excluding graphs beyond the per-event edge budget.
    """
    interaction = branch == "inter"
    product = (
        "particle_graph_edge_index"
        if interaction
        else f"fragment_graph_{branch}_edge_index"
    )
    path = config_dir / f"filter_{branch}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "input": {"provider": "cache"},
                "measurements": {
                    "edges": {
                        "kind": "product_size",
                        "product": product,
                        "stage": (
                            "particle_aggregation" if interaction else "fragmentation"
                        ),
                    }
                },
                "filters": {
                    "edges": {"max_count": 1000001 if interaction else 1600001}
                },
            },
            sort_keys=False,
        )
    )
    return path


def generate(repo, workspace, data_root, tasks, seed=0):
    """Write sharded preparation, training, cache, evaluation and report jobs.

    Parameters
    ----------
    repo : pathlib.Path
        spine-prod checkout containing the generic production recipe.
    workspace : pathlib.Path
        Fresh shared campaign directory.
    data_root : str
        Native PIMM campaign root, read directly on the worker nodes.
    tasks : sequence[str]
        Complete task tokens discovered through pimm-data.
    seed : int, default 0
        Deterministic split seed, recorded with the task manifest.

    Returns
    -------
    pathlib.Path
        Concrete pipeline ready for submission with the S3DF site policy.
    """
    splits = split_tasks(tasks, seed)
    config_dir = workspace / "configs"
    config_dir.mkdir(parents=True, exist_ok=False)
    prepared = workspace / "prepared"
    prepared.mkdir()
    (workspace / "splits.yaml").write_text(
        yaml.safe_dump(
            {"seed": seed, "data_root": data_root, "tasks": splits}, sort_keys=False
        )
    )
    pipeline = yaml.safe_load((repo / RECIPE).read_text())
    pipeline["workspace"] = str(workspace)
    pipeline["variables"] = {}
    preparation_stages = []
    dependencies = {}
    for split, selected in splits.items():
        dependencies[split] = []
        outputs = []
        for task in selected:
            name = f"prepare_{task}"
            output = prepared / f"{task}.h5"
            outputs.append(str(output))
            dependencies[split].append(name)
            config = config_dir / f"{name}.yaml"
            config.write_text(
                yaml.safe_dump(
                    preparation(data_root, task, None, str(output)), sort_keys=False
                )
            )
            preparation_stages.append(
                {
                    "name": name,
                    "config": str(config),
                    "profile": "s3df_milano",
                    "time": "12:00:00",
                    "cpus_per_task": 2,
                    "mem_per_cpu": "16g",
                    "in_place": True,
                    "run_dir": f"${{workspace}}/prepare/{task}",
                }
            )
        source_list = workspace / f"{split}_files.txt"
        source_list.write_text("\n".join(outputs) + "\n")
        pipeline["variables"][f"{split}_source_list"] = str(source_list)

    pipeline["collections"]["splits"] = [
        {
            "name": split,
            "source_list": f"${{{split}_source_list}}",
            "cache_dir": f"${{workspace}}/cache/{split}",
            "cache_repository": f"${{workspace}}/cache/{split}.spine-cache",
        }
        for split in ("train", "validation")
    ]
    pipeline["defaults"] = {"profile": "s3df_ampere", "time": "12:00:00"}

    def route_sources(value):
        """Route raw inputs to immutable prepared-file manifests."""
        if isinstance(value, dict):
            for key, child in list(value.items()):
                if isinstance(child, str) and child in (
                    "${train_source}",
                    "${validation_source}",
                    "${split.source}",
                ):
                    value.pop(key)
                    value[key.replace("source", "source_list")] = child.replace(
                        "source}", "source_list}"
                    )
                else:
                    route_sources(child)
        elif isinstance(value, list):
            for child in value:
                route_sources(child)

    stages = list(preparation_stages)
    for original in pipeline["stages"]:
        stage = deepcopy(original)
        route_sources(stage)
        cfg = load_config_file(str(repo / "config" / stage["config"]), download=False)
        set_image_extent(cfg.get("model", {}))
        loader = cfg.get("io", {}).get("loader")
        if loader is not None:
            prepared_dataset(loader["dataset"])
            loader.pop("batch_size", None)
            loader.update(minibatch_size=1, num_workers=4)
        stage.pop("val_entry_fraction_range", None)
        if stage.get("stage") == "train":
            component = stage["name"].removeprefix("train_")
            cfg["base"]["epochs"] = EPOCHS[component]
            cfg["base"].pop("iterations", None)
            stage.update(
                profile="s3df_ampere_full",
                time="2-00:00:00",
                minibatch_size=1,
                tensorboard=True,
            )
            # --site enables checkpoint continuation within this total budget.
            stage["continuation"] = {
                "runtime_budget": "48:00:00",
                "preferred_time": "12:00:00",
            }
            if component in ("uresnet_ppn", "graph_spice"):
                augment_cnn(cfg, component)
            if component == "uresnet_ppn":
                cfg["model"]["modules"]["ppn_loss"]["max_matching_pairs"] = 256000000
                stage["depends_on"] = dependencies["train"] + dependencies["validation"]
            if component.startswith("grappa_"):
                branch = component.removeprefix("grappa_")
                filter_path = graph_filter(config_dir, branch)
                producer = "particle_graphs" if branch == "inter" else "fragment_graphs"
                for split in ("train", "validation"):
                    prefix = f"${{workspace}}/filter/{branch}/{split}"
                    common = {
                        "kind": "filter",
                        "config": str(filter_path),
                        "source": f"${{workspace}}/cache/{split}.spine-cache",
                        "cache_dir": f"${{workspace}}/filter/{branch}/counts",
                        "profile": "s3df_milano",
                    }
                    stages.append(
                        {
                            **common,
                            "name": f"scan_{split}_{branch}_edges",
                            "operation": "scan",
                            "workers": 1,
                            "depends_on": [f"cache_{split}_{producer}"],
                            "run_dir": f"{prefix}/scan",
                        }
                    )
                    stages.append(
                        {
                            **common,
                            "name": f"build_{split}_{branch}_edges",
                            "operation": "build",
                            "depends_on": [f"scan_{split}_{branch}_edges"],
                            "output": f"{prefix}/accepted.yaml",
                            "output_source_list": f"{prefix}/accepted_sources.txt",
                            "run_dir": f"{prefix}/build",
                        }
                    )
                stage["depends_on"] = [
                    f"build_{split}_{branch}_edges" for split in ("train", "validation")
                ]
                stage["entry_filter"] = (
                    f"${{workspace}}/filter/{branch}/train/accepted.yaml"
                )
                stage["val_entry_filter"] = (
                    f"${{workspace}}/filter/{branch}/validation/accepted.yaml"
                )
        if stage["name"] == "evaluate_full_chain":
            stage["source_list"] = "${test_source_list}"
            stage.pop("entry_fraction_range", None)
            stage["depends_on"] += dependencies["test"]
            # Input values are detector charge, not calibrated deposited MeV.
            cfg["post"]["stages"] = [
                p
                for p in cfg["post"]["stages"]
                if p["name"] not in ("calo_ke", "topology_threshold")
            ]
        if stage["name"] == "report_full_chain":
            stage["dataset"] = "${test_source_list}"
            stage.pop("dataset_selection", None)
            # PIMM's generic campaign does not supply neutrino identifiers.
            for task in cfg["metrics"]["nodes"]["tasks"].values():
                cuts = task.get("quality_cuts", {}).get("all", [])
                cuts[:] = [cut for cut in cuts if cut.get("column") != "truth_nu_id"]
        path = config_dir / (stage["name"].replace("${split.name}", "split") + ".yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stage["config"] = str(path)
        stages.append(stage)
    pipeline["stages"] = stages
    path = workspace / "pipeline.yaml"
    path.write_text(yaml.safe_dump(pipeline, sort_keys=False))
    return path


def main():
    """Discover complete campaign tasks using pimm-data and write the pipeline."""
    from pimm_data.jaxtpc import campaign_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tasks = campaign_tasks(args.data_root, "pixel")
    print(
        generate(
            Path(__file__).resolve().parents[1],
            args.workspace.resolve(),
            args.data_root,
            tasks,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
