# Command reference

The installed `sprod` command groups submission and operational utilities.
Commands run on a submission/controller host; scheduled jobs use the SPINE
container. `python -m spine_prod` is equivalent to `sprod`.

| Command | Purpose | Guide |
| --- | --- | --- |
| `sprod submit` or `sprod --config ...` | Inference, training, filtering, reporting, pipelines | [Submission](submission.md), [pipelines](pipelines.md) |
| `sprod continue ACTION MANIFEST` | Status, advancement, recovery, completion, cancellation | [Continuation](training-continuation.md) |
| `sprod update MANIFEST --workspace DIR` | Preview/apply future allocation changes | [Updating campaigns](training-continuation.md#update-an-existing-campaign) |
| `sprod stop JOB_ID` | Request checkpointed successful completion of running training | [Continuation](training-continuation.md) |
| `sprod cache archive/restore` | Copy published caches between working and durable storage | [Cache storage](training-continuation.md#working-caches-and-optional-durable-copies) |
| `sprod preload CONFIG` | Download configuration assets on a network-enabled host | [Submission](submission.md) |
| `sprod logs SOURCE [DESTINATION]` | Collect lightweight diagnostics with rsync | [Testing](testing.md) |
| `sprod paths` | Locate bundled configurations, templates, and setup script | [Installation](installation.md) |

Use `sprod COMMAND --help` for the complete options for the installed version.
`sprod submit --help` includes all submission flags. Pipeline manifests and
allocation histories are durable state; use the commands rather than manually
editing their JSON files.

`continue` actions include `status`, `metrics`, `advance`, `retry`, `retry-cache`,
`extend`, `accept`, `accept-best`, `adopt`, `cancel`, and `preflight`. Recovery
requirements depend on whether a valid checkpoint or completed cache publication
exists. Read the recovery guide before using an action to change campaign state.

`update` defaults to a preview and needs `--apply` to persist changes. It does not
modify already submitted scheduler jobs. `stop` is successful completion, not
an allocation pause: downstream stages may proceed once completion is reconciled.

Internal commands prefixed with `_` are job/controller implementation details,
not public workflow entry points. The root `submit.py` remains a convenience
submission wrapper for source checkouts; operational tools live under `sprod`.
