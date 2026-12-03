# Pipeline submission and restart


Pipelines allow you to chain multiple processing stages with automatic dependency management.

## Pipeline Definition

Create a YAML file in `pipelines/`:

```yaml
workspace: null

variables:
  raw_source: /path/to/raw/*.root

defaults:
  profile: s3df_ampere
  time: "08:00:00"

stages:
  - name: reconstruction
    config: infer/icarus/latest
    source: ${raw_source}
    run_dir: ${workspace}/reconstruction
    output: ${workspace}/reconstruction/output
    ntasks: 100
    # Replace with a concrete YAML config if you need specific modifiers

  - name: analysis
    depends_on: [reconstruction]  # Wait for reconstruction to complete
    config: path/to/downstream_stage.yaml
    source: ${workspace}/reconstruction/output/*.h5
    run_dir: ${workspace}/analysis
    profile: s3df_milano
    ntasks: 20
```

Switch an existing pipeline between sites with `--site s3df`, `--site nersc`,
or `--site alcf` (Polaris). The correspondence in `templates/profiles.yaml`
maps CPU, single-GPU, and full-GPU-node profiles while preserving stage times,
scan parallelism, model settings, and dependencies. Launch resource overrides
apply last. Profiles requiring more GPU memory than the destination provides
are rejected; allocation correspondence does not imply identical performance.

```bash
sprod --pipeline pipelines/dune-vd-10kt-1x8x6/full_chain_261117.yaml \
  --site nersc --account YOUR_PROJECT --workspace /path/to/vd-run \
  --continuation-dir "$SCRATCH/vd-state" \
  --cache-dir "$SCRATCH/vd-cache" \
  --source-list /path/to/train_file_list.txt \
  --val-source-list /path/to/test_file_list.txt --dry-run
```

Preflight checks every selected stage before submitting any jobs, including in
`--dry-run`. With `--site`, training stages automatically use continuation:
the original YAML `time` (or source profile time) becomes the total runtime budget.
An explicit `continuation.runtime_budget` takes precedence. Allocation ceilings
are bounded by the destination queue's hard limit; the total budget is preserved.
CLI `--time` overrides only the allocation ceiling, not the inherited budget.
Site-level `continuation_defaults` supply chunk preferences, bounded by each stage's allocation ceiling. Explicit CLI `--time`
and stage continuation preferences are validated rather than silently shortened.
NERSC cache stages default to up to 100 tasks with one-hour requests, unless
explicit file grouping or a launch walltime override is supplied. Other
non-continuation stages retain their requested time and fail if it exceeds limits.

The HD 261022 and VD 261117 pipelines use this default for all six training stages.
Without `--site`, ordinary submission semantics remain unchanged unless continuation
is explicitly configured. On NERSC, `--continuation-dir` in the command above must point to Scratch. Its 120-hour and
72-hour budgets become at most 48-hour allocations, requesting 1–24-hour grants
by default. Shorter training stages retain their smaller ceilings. This is an
initial scheduling policy, not a measured optimum. Budget exhaustion blocks
consumers unless explicitly accepted. S3DF automatically registers its controller
on `sdfcron001`; Polaris still requires externally hosted periodic advancement. See [training continuation](training-continuation.md).

The central `sites` table records queue/QOS allocation limits and their sources.
Known limits also apply to ordinary batch, filter, and report submissions.
S3DF limits are currently unknown (`null`), not unlimited; populate them from
local scheduler policy. These static checks do not replace live scheduler policy,
account eligibility, or queue availability. Polaris capacity currently allows
168 hours but limits each user to two queued/running jobs and one running job;
site selection does not throttle submissions. Portable training supports multiple
nodes with `--nodes`; other stages retain their own allocations. See
[multi-node training](multi-node-training.md).
Accounts, data lists, software paths, and workspaces must be valid at the target
site; no files are transferred. NERSC requires an explicit account; Polaris
uses its configured project unless overridden. CPU stages on Polaris use its
GPU-equipped nodes.

`workspace` defines the pipeline's shared output root and is available as the
reserved `${workspace}` variable. Declaring `workspace: null` keeps a checked-in
pipeline independent of its launch location and requires an explicit
`--workspace` at submission. A concrete YAML value remains a valid default and
can also be overridden from the CLI. Pipelines that do not use a shared
workspace may omit the field entirely.

Additional string values under `variables` can reference the workspace or one
another. Expansion applies recursively to stage fields, including structured
sources and module weights. Undefined variables, dependency cycles, missing
required workspaces, and invalid declarations fail before any job is submitted;
environment variables are not expanded implicitly.

Repeated stage variants can be declared as a flat string collection and
expanded before validation:

```yaml
collections:
  splits:
    - name: train
      source: /data/train.root
    - name: validation
      source: /data/test.root

stages:
  - name: cache_${split.name}
    for_each:
      collection: splits
      as: split
    config: cache/example.yaml
    source: ${split.source}
```

This produces the concrete `cache_train` and `cache_validation` stages. It is
load-time shorthand only: dependencies still name concrete stages explicitly,
and each expanded stage remains an independent scheduler job.

## Submit Pipeline

```bash
sprod \
  --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/production
```

Pipeline-wide CLI overrides take precedence over individual stage values, which
in turn take precedence over `defaults`. This is useful for launch-specific
software and scheduler settings:

```bash
sprod \
  --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/production \
  --spine-path /path/to/spine \
  --profile s3df_hopper \
  --account my_account
```

Software paths, profiles, scheduler resources, and first-class SPINE runtime
options can be overridden pipeline-wide. Inputs, outputs, run directories,
dependencies, model weights, and lifecycle options remain stage-specific and
must be configured in YAML. Unsupported pipeline CLI options and unknown YAML
fields fail before any jobs are submitted. `--spine` is an explicit alias for
`--spine-path`.

## Restart a Pipeline

After canceling or confirming termination of a failed pipeline submission,
restart it at the first failed stage while retaining its workspace:

```bash
sprod \
  --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/production \
  --from-stage cache_train_fragment_graphs
```

Stages earlier in pipeline order are treated as completed. Dependencies among
the selected stages are rebuilt with the new scheduler IDs, while dependencies
on skipped stages are considered satisfied by their existing artifacts.
Use `--to-stage NAME` to stop at an inclusive boundary when only a bounded
range should be regenerated.

Use `--skip-stage NAME [NAME ...]` to reuse completed stages within that range:

```bash
sprod \
  --pipeline pipelines/sbnd/full_chain_261029.yaml \
  --workspace /path/to/production \
  --from-stage train_grappa_shower \
  --skip-stage train_grappa_track
```

Skipped stages reuse their existing artifacts; they are not submitted again.
Dependencies are contracted through omitted stages, so particle caching still
waits for shower training in this example. `--skip-stage` can also be used alone
or with `--to-stage`, but cannot be combined with `--select-stage`. Unknown stage
names and selections that exclude every stage are rejected. Skipping does not
verify that the existing artifacts are complete or compatible.

For a sparse repair, select multiple stages in one option:

```bash
sprod \
  --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/production \
  --select-stage cache_train_segmentation cache_validation_segmentation \
                 cache_train_particle_graphs cache_validation_particle_graphs
```

Selected stages run in pipeline order, regardless of their CLI order. Direct
dependencies are contracted through omitted stages, so selected downstream
stages still wait for the nearest selected ancestors. `--select-stage` cannot
be combined with `--from-stage` or `--to-stage`.

On Slurm, dependent stages are submitted with
`--kill-on-invalid-dep=yes`, so a stage is canceled automatically when an
upstream `afterok` dependency can no longer succeed. PBS Professional provides
the corresponding deletion behavior as part of its native dependency
semantics and requires no additional directive.

Every submission, including the first, receives a new `attempts/TIMESTAMP`
directory, preserving earlier scripts, logs, and metadata. Each stage root has
a `latest` link to its current attempt. A retried
training stage resumes its latest valid checkpoint automatically. If its
previous scheduler job never started, the unchanged empty training run is
reused. A run containing training logs but no checkpoint is rejected because
there is no unambiguous state from which to resume. Do not use `--from-stage`
while jobs from the previous submission are still active.

Pipeline stages accept the CLI-equivalent `source`, `source_list`,
`val_source`, and `val_source_list` fields. Composite datasets use structured
`sources` and `validation_sources`, while `module_weight` forwards named model
checkpoints through SPINE's native CLI. A model-only `export_weights` stage
composes those checkpoints into one inference artifact without initializing
data I/O. An inference stage with `in_place: true` passes no `--output`,
`--output-dir`, or `--output-suffix` override, leaving writer routing entirely
to SPINE. This is the intended mode for extending a sharded cache repository;
it cannot be combined with explicit
writer output fields. See
`pipelines/generic/full_chain_240805.yaml` for a complete staged-training
workflow with centralized paths. Its materialization jobs publish successive
immutable stages to one logical cache repository per data split,
then compose the independently trained modules into one full-chain checkpoint.
The ND-LAr and ProtoDUNE-SP pipelines apply the same production pattern with
their detector-specific model and data contracts.
The generic full-chain pipelines finally evaluate that assembled checkpoint
with SPINE's metric analyzers and submit a CPU-only `kind: report` reduction.
The report stage waits for all metric inference jobs, records dataset,
selection, and checkpoint provenance, and writes plots plus `summary.json` under
`metrics/full_chain/report/artifacts`.

See the [pipeline catalog](pipeline-catalog.md) for detector recipes, data assumptions, and defaults.

### Override one stage at launch

Use repeated `--stage-override STAGE.FIELD=VALUE` options to tune a packaged
pipeline without copying its YAML:

```bash
sprod submit --pipeline nd-lar/full_chain_260924.yaml \
  --workspace "$WORKSPACE" --site nersc \
  --stage-override train_uresnet_ppn.minibatch_size=2
```

Add your usual account, input lists, warm-start and Scratch directory options.
This changes only UResNet/PPN to two events per GPU. Other stages retain their
batch sizes. Stage overrides take precedence over global CLI overrides and YAML;
setting `minibatch_size` replaces an inherited `batch_size` (and vice versa).
Names refer to expanded pipeline stages, and must belong to the selected stages.
Unknown names, unsupported fields and conflicting assignments are errors.

Supported fields are pipeline-wide software, runtime and scheduler options
(except `bind_paths` and the legacy `larcv_basedir` alias), plus `ntasks`,
`files_per_task` and `tensorboard`. Use YAML field spelling (`minibatch_size`,
not `minibatch-size`). Integers and epochs are numeric, booleans use `true` or
`false`, and strings such as `time=01:00:00` remain literal. Structural changes,
inputs, model configuration paths and arbitrary nested SPINE settings still
belong in YAML. With `--site`, scheduler overrides use the destination site's
vocabulary and follow the same time/budget rules as global CLI options.

For a saved continuation campaign, relaunching does not update its saved options.
Use `sprod update` as described in the continuation guide instead.
