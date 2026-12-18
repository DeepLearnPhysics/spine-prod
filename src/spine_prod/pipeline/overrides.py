"""Parse explicit stage-scoped launch options without changing pipeline structure."""

from .fields import EXCLUSIVE_GROUPS, GLOBAL_FIELDS, STAGE_NAME_PATTERN

FIELDS = (GLOBAL_FIELDS - {"larcv_basedir", "bind_paths"}) | {
    "ntasks",
    "files_per_task",
    "tensorboard",
}
INTEGERS = {
    "world_size",
    "batch_size",
    "minibatch_size",
    "num_workers",
    "iterations",
    "gpus",
    "gpus_per_node",
    "cpus_per_task",
    "nodes",
    "ntasks",
    "files_per_task",
}
BOOLEANS = {"flashmatch", "cvmfs", "expandable_segments", "tensorboard"}
# Scientific changes to an existing continuation run require a separate migration.
WAITING_FIELDS = {"batch_size", "minibatch_size", "num_workers", "epochs", "iterations"}


def parse_stage_overrides(values):
    """Parse repeated STAGE.FIELD=VALUE assignments; reject ambiguous input.

    Field names use pipeline YAML spelling. Strings (including scheduler times)
    stay literal; integers, epochs and booleans have explicit types.
    """
    result = {}
    for assignment in values or ():
        target, sep, raw = assignment.partition("=")
        stage, dot, field = target.rpartition(".")
        if not sep or not dot or not STAGE_NAME_PATTERN.fullmatch(stage) or not raw:
            raise ValueError("--stage-override requires STAGE.FIELD=VALUE")
        if field not in FIELDS:
            raise ValueError(f"Unsupported stage override field: {field}")
        options = result.setdefault(stage, {})
        if field in options or any(
            field in group and group.intersection(options) for group in EXCLUSIVE_GROUPS
        ):
            raise ValueError(f"Duplicate or conflicting stage override: {target}")
        value = raw
        if field in INTEGERS:
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(f"{target} requires an integer") from exc
            if value < (0 if field in ("num_workers", "world_size") else 1):
                raise ValueError(f"Invalid value for {target}: {raw}")
        elif field == "epochs":
            value = float(raw)
            if not 0 < value < float("inf"):
                raise ValueError(f"Invalid value for {target}: {raw}")
        elif field in BOOLEANS:
            if raw.lower() not in ("true", "false"):
                raise ValueError(f"{target} requires true or false")
            value = raw.lower() == "true"
        options[field] = value
    return result


def validate_targets(overrides, names):
    """Fail before submission when any named stage does not exist."""
    unknown = set(overrides) - set(names)
    if unknown:
        raise ValueError(
            "Unknown stage override target(s): " + ", ".join(sorted(unknown))
        )
