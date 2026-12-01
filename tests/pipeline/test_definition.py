"""Focused tests for pipeline loading and variable expansion."""

import pytest
import yaml

from spine_prod.pipeline import PipelineDefinition, PipelineRunner


def write_pipeline(tmp_path, document):
    """Write one pipeline document and return its path."""
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_pipeline_expands_workspace_and_variables_recursively(tmp_path):
    """Local variables should expand throughout nested stage structures."""
    path = write_pipeline(
        tmp_path,
        {
            "workspace": "/workflow",
            "variables": {
                "train_source": "/data/train.root",
                "cache_root": "${workspace}/cache",
                "checkpoint": "${workspace}/train/model/weights/best.ckpt",
            },
            "defaults": {"spine_path": "${workspace}/software/spine"},
            "stages": [
                {
                    "name": "cache",
                    "config": "cache.yaml",
                    "source": "${train_source}",
                    "run_dir": "${cache_root}/train",
                    "output": "${cache_root}/train",
                    "module_weight": {"model": "${checkpoint}"},
                    "bind_paths": ["${workspace}", "/data"],
                }
            ],
        },
    )

    stage = PipelineDefinition.load(str(path)).stages[0]
    assert stage["source"] == "/data/train.root"
    assert stage["run_dir"] == "/workflow/cache/train"
    assert stage["output"] == "/workflow/cache/train"
    assert stage["module_weight"] == {
        "model": "/workflow/train/model/weights/best.ckpt"
    }
    assert stage["bind_paths"] == ["/workflow", "/data"]
    assert stage["spine_path"] == "/workflow/software/spine"


def test_null_workspace_requires_launch_override(tmp_path):
    """Portable pipelines should fail before expansion without a workspace."""
    path = write_pipeline(
        tmp_path,
        {
            "workspace": None,
            "stages": [
                {
                    "name": "train",
                    "config": "train.yaml",
                    "run_dir": "${workspace}/train",
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="workspace is null.*--workspace"):
        PipelineDefinition.load(str(path))


def test_workspace_override_resolves_portable_pipeline(tmp_path):
    """A launch workspace should resolve variables in stages and collections."""
    path = write_pipeline(
        tmp_path,
        {
            "workspace": None,
            "collections": {
                "splits": [{"name": "train", "output": "${workspace}/cache/train"}]
            },
            "stages": [
                {
                    "name": "cache_${split.name}",
                    "for_each": {"collection": "splits", "as": "split"},
                    "config": "cache.yaml",
                    "output": "${split.output}",
                }
            ],
        },
    )

    definition = PipelineDefinition.load(
        str(path), workspace_override="/runs/benchmark"
    )

    assert definition.workspace == "/runs/benchmark"
    assert definition.stages[0]["output"] == "/runs/benchmark/cache/train"


def test_collection_exact_substitution_preserves_scalar_type(tmp_path):
    """Typed collection fields remain typed in their expanded stages."""
    path = write_pipeline(
        tmp_path,
        {
            "collections": {"splits": [{"name": "train", "tasks": 4}]},
            "stages": [
                {
                    "name": "cache_${split.name}",
                    "for_each": {"collection": "splits", "as": "split"},
                    "config": "cache.yaml",
                    "ntasks": "${split.tasks}",
                }
            ],
        },
    )

    definition = PipelineDefinition.load(str(path))

    assert definition.stages[0]["ntasks"] == 4


@pytest.mark.parametrize("mode,validate", [("paired", False), ("balanced", True)])
def test_pipeline_forwards_joint_survey_options(tmp_path, mode, validate):
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "joint",
                    "config": "infer/nd-lar/latest",
                    "sources": {
                        "primary": {"source_list": "primary.txt"},
                        "secondary": {"source_list": "secondary.txt"},
                    },
                    "joint_file_mode": mode,
                    "joint_validate_trees": validate,
                }
            ]
        },
    )

    stage = PipelineDefinition.load(str(path)).stages[0]
    options = PipelineRunner._submission_options(stage, dependency=None)
    assert options["joint_file_mode"] == mode

    assert options["joint_validate_trees"] is validate


def test_pipeline_rejects_paired_mode_without_joint_sources(tmp_path):
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "joint",
                    "config": "infer/nd-lar/latest",
                    "source_list": "primary.txt",
                    "joint_file_mode": "paired",
                }
            ]
        },
    )

    with pytest.raises(ValueError, match="primary and secondary sources"):
        PipelineDefinition.load(str(path))


def test_workspace_override_replaces_yaml_default(tmp_path):
    """The launch value should take precedence over a concrete YAML workspace."""
    path = write_pipeline(
        tmp_path,
        {
            "workspace": "/yaml/default",
            "stages": [
                {
                    "name": "job",
                    "config": "job.yaml",
                    "run_dir": "${workspace}/job",
                }
            ],
        },
    )

    definition = PipelineDefinition.load(str(path), workspace_override="/cli/override")

    assert definition.workspace == "/cli/override"
    assert definition.stages[0]["run_dir"] == "/cli/override/job"


def test_pipeline_may_omit_unused_workspace(tmp_path):
    """Legacy pipelines need no workspace when they do not reference one."""
    path = write_pipeline(
        tmp_path,
        {"stages": [{"name": "job", "config": "job.yaml"}]},
    )

    definition = PipelineDefinition.load(str(path))

    assert definition.workspace is None
    assert definition.stages[0]["name"] == "job"


def test_stage_module_weights_override_yaml_by_stage(tmp_path):
    """Launch-time seeds should merge into only their named SPINE stage."""
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "train",
                    "config": "train.yaml",
                    "stage": "train",
                    "run_dir": "/run",
                    "module_weight": {
                        "backbone": "/weights/yaml.ckpt",
                        "head": "/weights/head.ckpt",
                    },
                },
                {"name": "cache", "config": "cache.yaml"},
            ]
        },
    )
    overrides = PipelineDefinition.parse_stage_module_weights(
        [
            ["train", "backbone=/weights/cli.ckpt"],
            ["train", "extra=/weights/extra=best.ckpt"],
        ]
    )

    definition = PipelineDefinition.load(str(path), stage_module_weights=overrides)

    assert definition.stages[0]["module_weight"] == {
        "backbone": "/weights/cli.ckpt",
        "head": "/weights/head.ckpt",
        "extra": "/weights/extra=best.ckpt",
    }
    assert "module_weight" not in definition.stages[1]


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        (["train=model.ckpt"], ValueError, "requires STAGE and MODULE=PATH"),
        (
            [["bad stage", "model=/weights/model.ckpt"]],
            ValueError,
            "valid pipeline stage",
        ),
        ([["train", "model"]], ValueError, "must use MODULE=PATH"),
        ([["train", "bad.module=/weights/model.ckpt"]], ValueError, "valid identifier"),
        ([["train", "model="]], ValueError, "PATH must not be empty"),
        (
            [
                ["train", "model=/weights/first.ckpt"],
                ["train", "model=/weights/second.ckpt"],
            ],
            ValueError,
            "Duplicate",
        ),
    ],
)
def test_stage_module_weight_parser_rejects_malformed_values(values, error, message):
    """Malformed stage-qualified seeds should fail before pipeline loading."""
    with pytest.raises(error, match=message):
        PipelineDefinition.parse_stage_module_weights(values)


def test_empty_stage_module_weight_input_is_a_noop():
    """An omitted repeatable CLI option should produce no overrides."""
    assert PipelineDefinition.parse_stage_module_weights(None) == {}


def test_pipeline_validates_training_warm_start_mapping(tmp_path):
    """Warm starts map standalone destinations to full-chain namespaces."""
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "train",
                    "config": "train.yaml",
                    "stage": "train",
                    "run_dir": "/run",
                    "warm_start": {
                        "uresnet": "uresnet_ppn.uresnet",
                        "ppn": "uresnet_ppn.ppn",
                    },
                }
            ]
        },
    )

    stage = PipelineDefinition.load(str(path)).stages[0]
    assert stage["warm_start"] == {
        "uresnet": "uresnet_ppn.uresnet",
        "ppn": "uresnet_ppn.ppn",
    }


@pytest.mark.parametrize(
    ("warm_start", "stage", "message"),
    [
        ({}, "train", "must not be empty"),
        ({"bad.module": "source"}, "train", "destination module"),
        ({"model": "bad-source"}, "train", "dot-separated"),
        ({"model": "source"}, "inference", "requires stage=train"),
    ],
)
def test_pipeline_rejects_invalid_warm_start(tmp_path, warm_start, stage, message):
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "job",
                    "config": "job.yaml",
                    "stage": stage,
                    "run_dir": "/run",
                    "warm_start": warm_start,
                }
            ]
        },
    )

    with pytest.raises(ValueError, match=message):
        PipelineDefinition.load(str(path))


@pytest.mark.parametrize(
    ("stages", "overrides", "error", "message"),
    [
        (
            [{"name": "train", "config": "train.yaml"}],
            {"missing": {"model": "/weights/model.ckpt"}},
            ValueError,
            "Unknown pipeline stage",
        ),
        (
            [{"name": "report", "config": "report.yaml", "kind": "report"}],
            {"report": {"model": "/weights/model.ckpt"}},
            ValueError,
            "cannot receive module weights",
        ),
        (
            [{"name": "train", "config": "train.yaml"}],
            {"train": ["not-a-mapping"]},
            TypeError,
            "must be a mapping",
        ),
    ],
)
def test_stage_module_weight_targets_are_validated(stages, overrides, error, message):
    """Every override target must be valid before any stage is mutated."""
    with pytest.raises(error, match=message):
        PipelineDefinition._apply_stage_module_weights(stages, overrides)


def test_pipeline_expands_collection_stage_templates(tmp_path):
    """Each collection item should become an ordinary validated stage."""
    path = write_pipeline(
        tmp_path,
        {
            "workspace": "/workflow",
            "variables": {
                "train_source": "/data/train.root",
                "validation_source": "/data/test.root",
            },
            "collections": {
                "splits": [
                    {
                        "name": "train",
                        "source": "${train_source}",
                        "cache_dir": "${workspace}/cache/train",
                    },
                    {
                        "name": "validation",
                        "source": "${validation_source}",
                        "cache_dir": "${workspace}/cache/validation",
                    },
                ]
            },
            "stages": [
                {
                    "name": "prepare",
                    "config": "prepare.yaml",
                },
                {
                    "name": "cache_${split.name}",
                    "for_each": {"collection": "splits", "as": "split"},
                    "depends_on": ["prepare"],
                    "config": "cache.yaml",
                    "source": "${split.source}",
                    "run_dir": "${split.cache_dir}/stage",
                    "output": "${split.cache_dir}",
                },
                {
                    "name": "consume",
                    "config": "consume.yaml",
                    "depends_on": ["cache_train", "cache_validation"],
                },
            ],
        },
    )

    stages = PipelineDefinition.load(str(path)).stages
    assert [stage["name"] for stage in stages] == [
        "prepare",
        "cache_train",
        "cache_validation",
        "consume",
    ]
    assert stages[1]["source"] == "/data/train.root"
    assert stages[1]["run_dir"] == "/workflow/cache/train/stage"
    assert stages[2]["source"] == "/data/test.root"
    assert stages[2]["output"] == "/workflow/cache/validation"


@pytest.mark.parametrize(
    ("document", "error", "message"),
    [
        (
            {"workspace": 1, "stages": [{"name": "job", "config": "x.yaml"}]},
            TypeError,
            "workspace must be a string",
        ),
        (
            {"workspace": "", "stages": [{"name": "job", "config": "x.yaml"}]},
            ValueError,
            "workspace must not be empty",
        ),
        (
            {"variables": [], "stages": [{"name": "job", "config": "x.yaml"}]},
            TypeError,
            "variables must be a mapping",
        ),
        (
            {"collections": [], "stages": [{"name": "job", "config": "x.yaml"}]},
            TypeError,
            "collections must be a mapping",
        ),
        (
            {
                "collections": {"splits": []},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            ValueError,
            "splits.*non-empty list",
        ),
        (
            {
                "collections": {"splits": [{"name": ["train"]}]},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            TypeError,
            "value 'name' must be a scalar",
        ),
        (
            {
                "variables": {"workspace": "/bad"},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            ValueError,
            "workspace.*reserved",
        ),
        (
            {
                "variables": {"bad-name": "value"},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            ValueError,
            "valid identifiers",
        ),
        (
            {
                "variables": {"count": 2},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            TypeError,
            "count.*must be a string",
        ),
        (
            {
                "variables": {"first": "${second}", "second": "${first}"},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            ValueError,
            "Cyclic pipeline variable",
        ),
        (
            {
                "stages": [
                    {
                        "name": "job",
                        "config": "x.yaml",
                        "source": "${missing}",
                    }
                ]
            },
            ValueError,
            "Undefined pipeline variable 'missing'",
        ),
        (
            {
                "stages": [
                    {
                        "name": "job_${split.name}",
                        "config": "x.yaml",
                        "for_each": {"collection": "missing", "as": "split"},
                    }
                ]
            },
            ValueError,
            "unknown collection: missing",
        ),
        (
            {
                "collections": {"splits": [{"name": "train"}]},
                "stages": [
                    {
                        "name": "job_${split.missing}",
                        "config": "x.yaml",
                        "for_each": {"collection": "splits", "as": "split"},
                    }
                ],
            },
            ValueError,
            "Undefined pipeline variable 'split.missing'",
        ),
    ],
)
def test_pipeline_rejects_invalid_variable_declarations(
    tmp_path, document, error, message
):
    """Malformed or unresolved substitutions must fail before submission."""
    path = write_pipeline(tmp_path, document)

    with pytest.raises(error, match=message):
        PipelineDefinition.load(str(path))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"source": "input.root"}, "cannot be combined with data sources"),
        ({"output": "output.h5"}, "cannot be combined with writer output"),
        ({"stage": "train", "run_dir": "/tmp/train"}, "requires stage=inference"),
    ],
)
def test_pipeline_rejects_export_runtime_conflicts(tmp_path, extra, message):
    """Weight composition must remain a terminal model-only stage."""
    path = write_pipeline(
        tmp_path,
        {
            "stages": [
                {
                    "name": "export",
                    "config": "model.yaml",
                    "export_weights": "/weights/full-chain.ckpt",
                    **extra,
                }
            ]
        },
    )

    with pytest.raises(ValueError, match=message):
        PipelineDefinition.load(str(path))


def test_pipeline_rejects_stage_names_that_are_not_safe_paths(tmp_path):
    """Stage names also serve as workspace log-link names."""
    path = write_pipeline(
        tmp_path,
        {"stages": [{"name": "../escape", "config": "model.yaml"}]},
    )

    with pytest.raises(ValueError, match="name may contain only"):
        PipelineDefinition.load(str(path))


@pytest.mark.parametrize(
    ("document", "workspace_override", "error", "message"),
    [
        ([], None, TypeError, "must contain a mapping"),
        ({"stages": []}, None, ValueError, "non-empty stages list"),
        (
            {"stages": [{"name": "job", "config": "x.yaml"}]},
            1,
            TypeError,
            "override must be a string",
        ),
        (
            {"stages": [{"name": "job", "config": "x.yaml"}]},
            "",
            ValueError,
            "override must not be empty",
        ),
        (
            {
                "variables": {"first": "${missing}"},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            None,
            ValueError,
            "Undefined pipeline variable: missing",
        ),
        (
            {
                "collections": {"bad-name": [{"name": "train"}]},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            None,
            ValueError,
            "collection names must be valid identifiers",
        ),
        (
            {
                "collections": {"splits": [{}]},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            None,
            ValueError,
            "item 1 must not be empty",
        ),
        (
            {
                "collections": {"splits": [{"bad-name": "train"}]},
                "stages": [{"name": "job", "config": "x.yaml"}],
            },
            None,
            ValueError,
            "keys must be valid identifiers",
        ),
        ({"stages": ["bad"]}, None, TypeError, "stage 1 must be a mapping"),
        (
            {
                "collections": {"splits": [{"name": "train"}]},
                "stages": [
                    {
                        "name": "job",
                        "config": "x.yaml",
                        "for_each": {
                            "collection": "splits",
                            "as": "split",
                            "unknown": True,
                        },
                    }
                ],
            },
            None,
            ValueError,
            "contains unknown field",
        ),
        (
            {
                "collections": {"splits": [{"name": "train"}]},
                "stages": [
                    {
                        "name": "job",
                        "config": "x.yaml",
                        "for_each": {"collection": 1, "as": "split"},
                    }
                ],
            },
            None,
            TypeError,
            "collection must be a non-empty string",
        ),
        (
            {
                "collections": {"splits": [{"name": "train"}]},
                "stages": [
                    {
                        "name": "job",
                        "config": "x.yaml",
                        "for_each": {"collection": "splits", "as": "bad-name"},
                    }
                ],
            },
            None,
            ValueError,
            "as must be a valid identifier",
        ),
        (
            {
                "variables": {"split": "reserved"},
                "collections": {"splits": [{"name": "train"}]},
                "stages": [
                    {
                        "name": "job",
                        "config": "x.yaml",
                        "for_each": {"collection": "splits", "as": "split"},
                    }
                ],
            },
            None,
            ValueError,
            "conflicts with a pipeline variable",
        ),
    ],
)
def test_pipeline_rejects_additional_malformed_documents(
    tmp_path, document, workspace_override, error, message
):
    """All malformed document shapes should fail before scheduler contact."""
    path = write_pipeline(tmp_path, document)

    with pytest.raises(error, match=message):
        PipelineDefinition.load(str(path), workspace_override=workspace_override)


def test_pipeline_expands_tuples_and_rejects_conflicting_aliases():
    """Tuple recursion and legacy alias ambiguity have deterministic behavior."""
    assert PipelineDefinition._expand_variables(
        ("${value}",), {"value": "expanded"}, "test"
    ) == ("expanded",)

    with pytest.raises(TypeError, match="cannot be embedded"):
        PipelineDefinition._expand_variables("prefix-${count}", {"count": 2}, "test")

    with pytest.raises(ValueError, match="both larcv_path and larcv_basedir"):
        PipelineDefinition._normalize_aliases(
            {"larcv_path": "/new", "larcv_basedir": "/legacy"}, "test"
        )


@pytest.mark.parametrize(
    ("stage", "error", "message"),
    [
        (None, TypeError, "must be a mapping"),
        ({"name": "job"}, ValueError, "must define name and config"),
        ({"name": 1, "config": "x.yaml"}, TypeError, "name must be a string"),
        (
            {"name": "job", "config": "x.yaml", "depends_on": "first"},
            TypeError,
            "depends_on must be a list",
        ),
        (
            {"name": "job", "config": "x.yaml", "export_weights": ""},
            ValueError,
            "export_weights must not be empty",
        ),
        (
            {"name": "job", "config": "x.yaml", "weight_path": ""},
            ValueError,
            "weight_path must be a non-empty string",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "module_weight": {"bad.module": "/weights/model.ckpt"},
            },
            ValueError,
            "module_weight keys must be valid identifiers",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "module_weight": {"model": ""},
            },
            ValueError,
            "module_weight path.*must be a non-empty string",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "stage": "train",
                "run_dir": "/run",
                "warm_start": {"model": ""},
            },
            ValueError,
            "must be a non-empty namespace",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "val_num_entries": 10,
                "val_entry_fraction_range": [0.0, 0.5],
            },
            ValueError,
            "cannot combine val_num_entries",
        ),
        (
            {"name": "job", "config": "x.yaml", "in_place": "yes"},
            TypeError,
            "in_place must be a boolean",
        ),
        (
            {"name": "job", "config": "x.yaml", "joint_validate_trees": "yes"},
            TypeError,
            "joint_validate_trees must be a boolean",
        ),
        (
            {"name": "job", "config": "x.yaml", "joint_validate_trees": True},
            ValueError,
            "joint_validate_trees requires balanced",
        ),
        (
            {"name": "job", "config": "x.yaml", "joint_file_mode": "other"},
            ValueError,
            "joint_file_mode must be",
        ),
        (
            {"name": "job", "config": "x.yaml", "kind": "other"},
            ValueError,
            "invalid kind",
        ),
        (
            {"name": "job", "config": "x.yaml", "stage": "other"},
            ValueError,
            "invalid lifecycle stage",
        ),
        (
            {"name": "job", "config": "x.yaml", "stage": "train"},
            ValueError,
            "requires run_dir",
        ),
        (
            {"name": "job", "config": "x.yaml", "resume": True},
            ValueError,
            "can resume only",
        ),
        (
            {"name": "job", "config": "x.yaml", "validation_name": "test"},
            ValueError,
            "validation lifecycle options require",
        ),
        (
            {"name": "job", "config": "x.yaml", "val_source": "val.root"},
            ValueError,
            "validation inputs require stage=train",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "val_entry_fraction_range": [0.0, 0.5],
            },
            ValueError,
            "validation entry range requires stage=train",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "val_entry_filter": "/filters/validation.yaml",
            },
            ValueError,
            "validation entry filter requires stage=train",
        ),
        (
            {"name": "job", "config": "x.yaml", "val_num_entries": 10},
            ValueError,
            "validation entry count requires stage=train",
        ),
        (
            {"name": "job", "config": "x.yaml", "num_files": 1},
            ValueError,
            "num_files requires explicit inputs",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "stage": "train",
                "run_dir": "/run",
                "val_num_files": 1,
            },
            ValueError,
            "val_num_files requires validation inputs",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "stage": "train",
                "run_dir": "/run",
                "joint_file_mode": "paired",
                "sources": {
                    "primary": {"source": "primary.root"},
                    "secondary": {"source": "secondary.root"},
                },
            },
            ValueError,
            "paired joint files require stage=inference",
        ),
        (
            {
                "name": "job",
                "config": "x.yaml",
                "stage": "validation",
                "run_dir": "/run",
                "ntasks": 2,
            },
            ValueError,
            "task splitting requires stage=inference",
        ),
        (
            {
                "name": "report",
                "config": "report.yaml",
                "kind": "report",
            },
            ValueError,
            "requires: run_dir, input_dir, output_dir",
        ),
        (
            {
                "name": "report",
                "config": "report.yaml",
                "kind": "report",
                "run_dir": "/run",
                "input_dir": "/input",
                "output_dir": "/output",
                "source": "input.root",
            },
            ValueError,
            "cannot use SPINE field",
        ),
    ],
)
def test_pipeline_rejects_additional_invalid_stage_contracts(stage, error, message):
    """Stage validation covers every lifecycle and structured-field contract."""
    with pytest.raises(error, match=message):
        PipelineDefinition._resolve_stage(stage, 1, {}, {}, set())


def test_pipeline_rejects_duplicate_stage_names():
    """A stage name may appear only once in a pipeline."""
    with pytest.raises(ValueError, match="Duplicate pipeline stage name"):
        PipelineDefinition._resolve_stage(
            {"name": "duplicate", "config": "x.yaml"},
            2,
            {},
            {},
            {"duplicate"},
        )


def test_pipeline_log_index_rejects_existing_regular_path(tmp_path):
    """The shallow log index must not overwrite user-owned entries."""
    workspace = tmp_path / "workspace"
    log_path = workspace / "logs" / "stage"
    log_path.parent.mkdir(parents=True)
    log_path.touch()

    with pytest.raises(ValueError, match="log index path is not a symlink"):
        PipelineRunner._prepare_log_index(str(workspace), [{"name": "stage"}])


def test_filter_stage_contract_and_submission_options():
    """Filter stages map onto the standalone scanner without SPINE fields."""
    scan = {
        "name": "scan",
        "kind": "filter",
        "operation": "scan",
        "config": "filter.yaml",
        "source_list": "files.txt",
        "cache_dir": "/filter/counts",
        "run_dir": "/filter/scan",
        "workers": 16,
        "force": True,
    }
    resolved = PipelineDefinition._resolve_stage(scan, 1, {}, {}, set())
    options = PipelineRunner._submission_options(
        resolved, dependency="afterok:10", retry=True
    )

    assert options["operation"] == "scan"
    assert options["source_list"] == "files.txt"
    assert options["sources"] is None
    assert options["workers"] == 16
    assert options["force"] is True
    assert options["dependency"] == "afterok:10"
    assert options["retry"] is True


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"operation": "other"}, "operation must be scan or build"),
        ({"source_list": None}, "exactly one of"),
        ({"source": "input.root"}, "only one of"),
        ({"cache_dir": None}, "requires: cache_dir"),
        ({"workers": 0}, "workers must be a positive integer"),
        ({"force": "yes"}, "force must be a boolean"),
        ({"output": "/tmp/filter.yaml"}, "cannot define build outputs"),
        (
            {"operation": "build", "workers": 2},
            "requires: output, output_source_list",
        ),
        (
            {
                "operation": "build",
                "output": "/tmp/filter.yaml",
                "output_source_list": "/tmp/files.txt",
                "workers": 2,
            },
            "cannot define workers or force",
        ),
        ({"entry_filter": "/tmp/filter.yaml"}, "cannot use SPINE/report field"),
    ],
)
def test_filter_stage_rejects_invalid_contracts(change, message):
    """Operation-specific filter fields fail during whole-pipeline validation."""
    stage = {
        "name": "filter",
        "kind": "filter",
        "operation": "scan",
        "config": "filter.yaml",
        "source_list": "files.txt",
        "cache_dir": "/tmp/counts",
        "run_dir": "/tmp/scan",
    }
    stage.update(change)
    if change.get("source_list") is None and "source_list" in change:
        stage.pop("source_list")

    with pytest.raises((TypeError, ValueError), match=message):
        PipelineDefinition._resolve_stage(stage, 1, {}, {}, set())


@pytest.mark.parametrize(
    ("from_stage", "to_stage", "message"),
    [
        ("", None, "from_stage must be a non-empty string"),
        (None, "", "to_stage must be a non-empty string"),
        (None, "missing", "Unknown pipeline stop stage"),
    ],
)
def test_pipeline_stage_selection_rejects_invalid_boundaries(
    from_stage, to_stage, message
):
    """Restart boundaries must be non-empty names present in the pipeline."""
    with pytest.raises(ValueError, match=message):
        PipelineRunner._select_stages(
            [{"name": "stage"}], from_stage=from_stage, to_stage=to_stage
        )


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ([], "must not be empty"),
        ([""], "must contain non-empty strings"),
        (["stage", "stage"], "must not contain duplicates"),
        (["missing"], "Unknown selected pipeline stage"),
    ],
)
def test_sparse_pipeline_stage_selection_rejects_invalid_names(selection, message):
    """Sparse selection must be explicit, unique, and resolvable."""
    with pytest.raises(ValueError, match=message):
        PipelineRunner._select_stages(
            [{"name": "stage"}],
            from_stage=None,
            to_stage=None,
            select_stages=selection,
        )


def test_sparse_pipeline_stage_selection_rejects_boundaries():
    """The internal selection API also rejects ambiguous selection modes."""
    with pytest.raises(ValueError, match="cannot be combined"):
        PipelineRunner._select_stages(
            [{"name": "stage"}],
            from_stage="stage",
            to_stage=None,
            select_stages=["stage"],
        )


@pytest.mark.parametrize(
    "skipped, message",
    [
        ([], "must not be empty"),
        ([""], "non-empty strings"),
        (["track", "track"], "duplicates"),
        (["missing"], "Unknown skipped"),
        (["track", "shower"], "no stages selected"),
    ],
)
def test_skip_stage_rejects_invalid_selection(skipped, message):
    with pytest.raises(ValueError, match=message):
        PipelineRunner._select_stages(
            [{"name": "shower"}, {"name": "track"}],
            None,
            None,
            skip_stages=skipped,
        )


def test_skip_stage_rejects_sparse_selection():
    with pytest.raises(ValueError, match="cannot be combined"):
        PipelineRunner._select_stages(
            [{"name": "shower"}, {"name": "track"}],
            None,
            None,
            select_stages=["shower"],
            skip_stages=["track"],
        )


@pytest.mark.parametrize("start, stop", [(None, None), ("shower", "cache")])
def test_skip_stage_preserves_dependencies_and_range(start, stop):
    stages = [
        {"name": "input", "depends_on": []},
        {"name": "shower", "depends_on": ["input"]},
        {"name": "track", "depends_on": ["input"]},
        {"name": "bridge", "depends_on": ["shower", "track"]},
        {"name": "cache", "depends_on": ["bridge", "track"]},
        {"name": "report", "depends_on": ["cache"]},
    ]
    selected, omitted, deferred = PipelineRunner._select_stages(
        stages, start, stop, skip_stages=["track", "bridge"]
    )
    assert [stage["name"] for stage in selected] == (
        ["shower", "cache"] if start else ["input", "shower", "cache", "report"]
    )
    cache = next(stage for stage in selected if stage["name"] == "cache")
    assert cache["depends_on"] == (["shower"] if start else ["shower", "input"])
    assert omitted == (["input", "track", "bridge"] if start else ["track", "bridge"])
    assert deferred == (["report"] if stop else [])
    assert stages[4]["depends_on"] == ["bridge", "track"]


def test_sparse_selection_deduplicates_shared_ancestors():
    """A selected diamond root yields one dependency despite two omitted paths."""
    stages = [
        {"name": "root", "depends_on": []},
        {"name": "left", "depends_on": ["root"]},
        {"name": "right", "depends_on": ["root"]},
        {"name": "sink", "depends_on": ["left", "right"]},
    ]
    selected, omitted, trailing = PipelineRunner._select_stages(
        stages, from_stage=None, to_stage=None, select_stages=["root", "sink"]
    )
    assert [stage["name"] for stage in selected] == ["root", "sink"]
    assert selected[1]["depends_on"] == ["root"]
    assert omitted == ["left", "right"]
    assert trailing == []
    assert stages[-1]["depends_on"] == ["left", "right"]


@pytest.mark.parametrize(
    "flag, variable",
    [
        ("source_list", "train_source_list"),
        ("val_source_list", "validation_source_list"),
    ],
)
@pytest.mark.parametrize("value", ["", " ", 7])
def test_pipeline_rejects_empty_or_non_string_source_list_override(
    tmp_path, flag, variable, value
):
    path = write_pipeline(tmp_path, {"variables": {variable: "old.list"}, "stages": []})
    with pytest.raises(ValueError, match="requires a non-empty list path"):
        PipelineDefinition.load(path, **{flag: value})


@pytest.mark.parametrize(
    "flag, variable",
    [
        ("source_list", "train_source_list"),
        ("val_source_list", "validation_source_list"),
    ],
)
def test_pipeline_source_list_override_requires_declared_variable(
    tmp_path, flag, variable
):
    path = write_pipeline(tmp_path, {"stages": []})
    with pytest.raises(ValueError, match=f"must declare variables.{variable}"):
        PipelineDefinition.load(path, **{flag: "new.list"})


def test_pipeline_source_lists_override_before_alias_and_collection_expansion(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = write_pipeline(
        tmp_path,
        {
            "variables": {
                "train_source_list": "old-train.list",
                "validation_source_list": "old-val.list",
                "train_alias": "${train_source_list}",
            },
            "collections": {
                "splits": [
                    {"name": "train", "source": "${train_alias}"},
                    {"name": "validation", "source": "${validation_source_list}"},
                ]
            },
            "stages": [
                {
                    "name": "job_${split.name}",
                    "for_each": {"collection": "splits", "as": "split"},
                    "config": "test.yaml",
                    "source_list": "${split.source}",
                }
            ],
        },
    )
    definition = PipelineDefinition.load(
        path, source_list="train.list", val_source_list="val.list"
    )
    assert [stage["source_list"] for stage in definition.stages] == [
        str(tmp_path / "train.list"),
        str(tmp_path / "val.list"),
    ]
