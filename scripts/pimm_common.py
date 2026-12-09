"""Shared native PIMM staging and typed HDF5 input configuration."""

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
        # Preserve the stage's product requirements, not every product staged
        # for the later evaluation pass. PIMM stores its identity as event_info.
        keys = ["event_info" if key == "run_info" else key for key in dataset["schema"]]
        unknown = set(keys).difference(PRODUCTS)
        if unknown:
            raise ValueError(f"Unsupported prepared PIMM products: {sorted(unknown)}")
        dataset.clear()
        # Cache joins now address compact staged-file rows. Original campaign
        # identities remain in event_info and in the staged file itself.
        dataset.update(
            provider="hdf5",
            file_keys=None,
            keys=keys,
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
    entries : list[int] or None
        Explicit event selection, or None to stage the entire task.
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
