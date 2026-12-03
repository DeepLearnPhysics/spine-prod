"""Stage overrides are typed, scoped, and cannot silently select the wrong stage."""

import pytest
import yaml

from spine_prod.pipeline.definition import PipelineDefinition
from spine_prod.pipeline.overrides import parse_stage_overrides, validate_targets


@pytest.mark.parametrize(
    "assignment",
    [
        "train",
        "train.x",
        ".batch_size=2",
        "train.batch_size=",
        "train.config=x",
        "train.batch_size=no",
        "train.batch_size=0",
        "train.num_workers=-1",
        "train.epochs=0",
        "train.epochs=nan",
        "train.epochs=inf",
        "train.cvmfs=yes",
    ],
)
def test_invalid_assignment(assignment):
    with pytest.raises(ValueError):
        parse_stage_overrides([assignment])


def test_types_and_literal_time():
    assert parse_stage_overrides(
        [
            "train.v2.minibatch_size=2",
            "train.v2.num_workers=0",
            "train.v2.epochs=2.5",
            "cache.time=01:00:00",
            "cache.cvmfs=false",
        ]
    ) == {
        "train.v2": {"minibatch_size": 2, "num_workers": 0, "epochs": 2.5},
        "cache": {"time": "01:00:00", "cvmfs": False},
    }
    assert parse_stage_overrides(None) == {}


@pytest.mark.parametrize("other", ["batch_size", "minibatch_size"])
def test_conflicting_assignments(other):
    with pytest.raises(ValueError, match="conflicting"):
        parse_stage_overrides(["train.batch_size=4", f"train.{other}=2"])


def test_unknown_target():
    with pytest.raises(ValueError, match="Unknown stage.*typo"):
        validate_targets({"typo": {}}, ["train"])


def test_precedence_and_scope(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "defaults": {"batch_size": 16},
                "stages": [
                    {"name": "train", "config": "x.yaml", "minibatch_size": 4},
                    {"name": "other", "config": "x.yaml"},
                ],
            }
        )
    )
    definition = PipelineDefinition.load(
        path,
        overrides={"batch_size": 32},
        stage_overrides=parse_stage_overrides(["train.minibatch_size=2"]),
    )
    assert definition.stages[0]["minibatch_size"] == 2
    assert "batch_size" not in definition.stages[0]
    assert definition.stages[1]["batch_size"] == 32
    with pytest.raises(ValueError, match="Unknown stage"):
        PipelineDefinition.load(path, stage_overrides={"typo": {"batch_size": 2}})


def test_expanded_stage_target(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "collections": {"splits": [{"name": "train"}, {"name": "validation"}]},
                "stages": [
                    {
                        "name": "cache_${split.name}",
                        "config": "cache.yaml",
                        "for_each": {"collection": "splits", "as": "split"},
                    }
                ],
            }
        )
    )
    definition = PipelineDefinition.load(
        path, stage_overrides=parse_stage_overrides(["cache_train.ntasks=100"])
    )
    assert definition.stages[0]["ntasks"] == 100
    assert "ntasks" not in definition.stages[1]
