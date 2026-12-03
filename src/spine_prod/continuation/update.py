"""Update scheduling and unstarted cache locations without restarting a campaign."""

import copy
import time
import uuid
from pathlib import Path

from ..pipeline.definition import PipelineDefinition
from ..pipeline.fields import PROFILE_FIELDS
from ..pipeline.overrides import WAITING_FIELDS, parse_stage_overrides, validate_targets
from ..pipeline.storage import validate_cache_storage, working_stages
from ..sites import validate_allocation
from .policy import profile_policy, seconds
from .state import atomic_json, locked, read


def update_campaign(
    path,
    workspace,
    minimum=None,
    cache_dir=None,
    apply=False,
    context=None,
    checkpoint_margin=None,
    cache_ntasks=None,
    cache_time=None,
    stage_overrides=None,
):
    """Change future submission options under the controller lock.

    Existing allocations, checkpoint identities, accounting, and completed stages
    are untouched. Cache relocation is supported only before any cache producer
    starts and only when the old repositories contain no data. The original
    definition digest remains the identity of the launch document; operational
    changes are recorded separately and are not undone by a repeated start.
    """
    from ..submitter import Submitter

    scoped = parse_stage_overrides(stage_overrides)
    path = Path(path).expanduser().resolve()
    workspace = Path(workspace).expanduser().resolve()
    if (
        minimum is None
        and cache_dir is None
        and checkpoint_margin is None
        and cache_ntasks is None
        and cache_time is None
        and not scoped
    ):
        raise ValueError(
            "Provide --min-time, --checkpoint-margin, --cache-dir, --cache-ntasks, --cache-time, and/or --stage-override"
        )
    if minimum is not None:
        seconds(minimum)
    if checkpoint_margin is not None:
        seconds(checkpoint_margin)
    if cache_time is not None:
        seconds(cache_time)
    if cache_ntasks is not None and (type(cache_ntasks) is not int or cache_ntasks < 1):
        raise ValueError("--cache-ntasks must be a positive integer")
    with locked(path):
        original = read(path)
        if original["state"] != "active":
            raise ValueError("Only active campaigns can be updated")
        state = copy.deepcopy(original)
        context = context or Submitter(basedir=Path(state["basedir"]))
        records = state["records"]
        validate_targets(scoped, [r["name"] for r in records])
        for record in records:
            values = scoped.get(record["name"])
            if values:
                if set(values) - WAITING_FIELDS:
                    raise ValueError(
                        "Campaign stage overrides support only batch_size, minibatch_size, num_workers, epochs and iterations"
                    )
                if record["status"] != "waiting" or record.get("jobs"):
                    raise ValueError(
                        "Stage overrides require an unstarted waiting stage; existing training has a fixed run identity: "
                        + record["name"]
                    )
                if record["options"].get("continuation") is None:
                    raise ValueError(
                        "Campaign stage overrides require a continuation training stage"
                    )
                for field, value in values.items():
                    print(
                        f"{record['name']}.{field}: {record['options'].get(field)!r} -> {value!r}"
                    )
                record["options"] = PipelineDefinition._merge_layers(
                    record["options"], values
                )
        # Verify the workspace against actual stage paths, not a guessed root.
        for record in records:
            run_dir = record["options"].get("run_dir")
            if run_dir and workspace not in Path(run_dir).resolve().parents:
                raise ValueError(
                    "Stage run directory is outside --workspace: " + run_dir
                )
        waiting = [record for record in records if record["status"] == "waiting"]
        if cache_dir is not None:
            producers = [r for r in records if r["options"].get("cache_repository")]
            if not producers:
                raise ValueError("No declared cache producers in this campaign")
            for record in producers:
                source = Path(record["options"]["cache_repository"]).expanduser()
                if record["status"] != "waiting":
                    raise ValueError(
                        "Cache relocation requires all producers to be waiting"
                    )
                if source.exists() and (not source.is_dir() or any(source.iterdir())):
                    raise ValueError(
                        "Existing cache data requires a separate migration: "
                        + str(source)
                    )
            mapped = working_stages(
                [r["options"] for r in waiting], workspace, cache_dir
            )
            for record, options in zip(waiting, mapped):
                if options.get("cache_repository"):
                    target = Path(options["cache_repository"])
                    if target.exists() and (
                        not target.is_dir() or any(target.iterdir())
                    ):
                        raise ValueError(
                            "Destination cache repository is not empty: " + str(target)
                        )
                record["options"] = options
        if cache_ntasks is not None or cache_time is not None:
            producers = [r for r in records if r["options"].get("cache_repository")]
            if not producers:
                raise ValueError("No declared cache producers in this campaign")
            for record in producers:
                if record["status"] != "waiting":
                    continue
                if (
                    cache_ntasks is not None
                    and record["options"].get("files_per_task") is not None
                ):
                    raise ValueError(
                        "Remove the explicit files_per_task policy before changing cache task count"
                    )
                if cache_ntasks is not None:
                    record["options"]["ntasks"] = cache_ntasks
                if cache_time is not None:
                    record["options"]["time"] = cache_time
        changed = []
        for before, record in zip(original["records"], records):
            options = record["options"]
            if (
                minimum is not None
                and record["status"] != "completed"
                and options.get("continuation") is not None
            ):
                options["continuation"]["min_time"] = minimum
            if (
                checkpoint_margin is not None
                and record["status"] != "completed"
                and options.get("continuation") is not None
            ):
                options["continuation"]["checkpoint_margin"] = checkpoint_margin
            profile = context.config_mgr.get_profile(options.get("profile", "auto"))
            profile.update(
                {key: options[key] for key in PROFILE_FIELDS if key in options}
            )
            if options.get("continuation") is not None:
                profile_policy(context.profiles, profile, options["continuation"])
            if (
                cache_time is not None
                and options.get("cache_repository")
                and record["status"] == "waiting"
            ):
                validate_allocation(context.profiles, profile)
            # Completed filter caches remain in their original location.
            if cache_dir is not None and record["status"] == "waiting":
                validate_cache_storage(options, profile.get("site"))
            if options != before["options"]:
                changed.append(record["name"])
        print("Stages with changed future submission options: " + ", ".join(changed))
        if not changed:
            return None
        if not apply:
            print("Dry run: no state or scheduler jobs changed. Use --apply to save.")
            return None
        backup = path.with_name(
            path.stem + ".before-update-" + uuid.uuid4().hex + ".json"
        )
        atomic_json(backup, original)
        if read(backup) != original:
            raise ValueError(
                "Controller backup verification failed; update not applied"
            )
        state.setdefault("configuration_updates", []).append(
            dict(
                timestamp=time.time(),
                backup=str(backup),
                stages=changed,
                stage_overrides=scoped,
                min_time=minimum,
                checkpoint_margin=checkpoint_margin,
                cache_ntasks=cache_ntasks,
                cache_time=cache_time,
                cache_dir=(
                    str(Path(cache_dir).expanduser().resolve()) if cache_dir else None
                ),
            )
        )
        state["generation"] = state.get("generation", 0) + 1
        atomic_json(path, state)
        print("Updated future submissions. Backup: " + str(backup))
        print("Existing scheduler jobs and allocation request history are unchanged.")
        return backup


def enable_parallel(path, pipeline_path, workspace, apply=False):
    """Import only dependencies from the original pipeline, with a verified backup.

    Existing options, allocations, checkpoints and definition identity are kept.
    Require the full, identically ordered stage list to avoid interpreting a
    partial or unrelated launch document as this campaign's dependency graph.
    """
    from ..pipeline import PipelineDefinition
    from .controller import dependencies

    definition = PipelineDefinition.load(pipeline_path, workspace_override=workspace)
    path = Path(path).expanduser().resolve()
    with locked(path):
        original = read(path)
        if original["state"] != "active":
            raise ValueError("Only active campaigns can be updated")
        state = copy.deepcopy(original)
        records = state["records"]
        names = {r["name"] for r in records}
        stages = {s["name"]: s for s in definition.stages}
        expected = []
        for name in stages:
            expected.append(name)
            if name + "__archive" in names:
                expected.append(name + "__archive")
        if expected != [r["name"] for r in records]:
            raise ValueError("Pipeline stages/order do not match the campaign")
        for record in records:
            name = record["name"]
            if name not in stages:
                if record["kind"] != "archive":
                    raise ValueError("Unexpected archive record: " + name)
                record["depends_on"] = [name.removesuffix("__archive")]
                continue
            stage = stages[name]
            if record["kind"] != stage.get("kind", "spine") or (
                Path(record["options"]["run_dir"]).resolve()
                != Path(stage["run_dir"]).resolve()
            ):
                raise ValueError("Pipeline stage identity mismatch: " + name)
            record["depends_on"] = [
                dep + "__archive" if dep + "__archive" in names else dep
                for dep in stage.get("depends_on", [])
            ]
        graph = dependencies(records)
        for name, deps in graph.items():
            print(name + " <- " + (", ".join(deps) or "(root)"))
        if records == original["records"]:
            print("Dependencies already installed; no changes.")
            return None
        if not apply:
            print("Dry run: use --apply to enable parallel scheduling.")
            return None
        backup = path.with_name(
            path.stem + ".before-parallel-" + uuid.uuid4().hex + ".json"
        )
        atomic_json(backup, original)
        if read(backup) != original:
            raise ValueError("Backup verification failed")
        state.setdefault("configuration_updates", []).append(
            {
                "timestamp": time.time(),
                "backup": str(backup),
                "dependency_source": str(Path(pipeline_path).resolve()),
            }
        )
        state["generation"] = state.get("generation", 0) + 1
        atomic_json(path, state)
        print("Parallel scheduling enabled. Backup: " + str(backup))
        return backup
