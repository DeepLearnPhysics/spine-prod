# Submitting and monitoring jobs

Install `spine-prod` first; see the [quick start](https://github.com/DeepLearnPhysics/spine-prod/blob/main/README.md).
Use `sprod submit --help` for the complete option reference.

## Submission examples

```bash
# Detector shorthand resolves to the latest composite config
sprod --config infer/icarus --source /path/to/data.root

# Run on a single file
sprod --config infer/icarus/latest --source /path/to/data.root

# Run data-only processing on multiple files (glob)
sprod --config infer/icarus/latest --apply-mods data --source /path/to/data/*.root

# Convert LArCV simulation into SPINE truth objects for spinal-tap
sprod --config convert/icarus --source /path/to/simulation.root

# Run from a file list (recommended)
sprod --config infer/2x2/latest --source-list file_list.txt
```

## Input and runtime options

```bash
# Use a specific resource profile
sprod --config infer/icarus/latest --source data/*.root --profile s3df_turing

# Process all matched files in a single job (default behavior)
sprod --config infer/icarus/latest --source data/*.root

# Process multiple files per task explicitly
sprod --config infer/icarus/latest --source data/*.root --files-per-task 5

# Resolve the source, keep its first two files, then split those files into tasks
sprod --config infer/icarus/latest --source-list files.txt --num-files 2 --files-per-task 1

# Overlay independent ND-LAr primary and secondary samples during inference
sprod --config infer/nd-lar/latest --apply-mods joint \
  --source-list primary=primary.txt secondary=secondary.txt

# Survey entries and give each group of up to two primary files a disjoint
# range of secondary events; run at most four tasks concurrently
sprod --config infer/nd-lar/latest --apply-mods joint \
  --joint-file-mode balanced \
  --source-list primary=primary.txt secondary=secondary.txt \
  --files-per-task 2 --ntasks 4

# Split the file list across 50 tasks as evenly as possible
sprod --config infer/icarus/latest --source data/*.root --ntasks 50

# Start a persistent training run using the loader defined in the config
sprod --config train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /path/to/experiments/uresnet/default \
  --source-list train.txt --val-source-list validation.txt \
  --num-files 2 --val-num-files 1

# Run a multi-stage pipeline
sprod --pipeline pipelines/icarus_production_example.yaml

# Ask a running training job to checkpoint and finish successfully
sprod --graceful-stop 12345678

# Dry run (see what would be submitted)
sprod --config infer/icarus/latest --source test.root --dry-run

# Interactive mode (test locally without batch submission)
sprod --interactive --config infer/icarus/latest --source test.root
sprod -I --config infer/icarus/latest --source-list files.txt --task-id 2
```

Balanced joint sharding currently supports local LArCV ROOT files and requires
`uproot` or PyROOT on the submission host. Install the optional dependencies with
`python3 -m pip install ".[joint]"` (from a checkout); PyROOT is not needed when
uproot is installed. The survey runs where `sprod` runs, so worker environments
need no additional survey dependency. It surveys
one reference `*_tree` per file (the first in sorted tree-name order), without
loading the other products' tree metadata. Add `--joint-validate-trees` to check
that all trees have equal counts, or set `joint_validate_trees: true` in a balanced
pipeline stage. A full-validation request rescans cache entries that were counted
using only a reference tree; validated counts can serve either mode.
It pairs entries in sorted file-path order, processes the smaller source's total,
and never reuses secondary entries. If secondary runs out, the last primary group
is shortened and later groups are omitted. `--files-per-task` limits primary files;
secondary files are selected as needed and may be shared through disjoint slices.
`--num-files` limits the primary list before surveying. Without `--files-per-task`,
`--ntasks` splits primary files as usual.

Dry runs also survey inputs and write `joint_shards.json` in the attempt directory,
including counts, ranges and unused totals. `entry_counts.json` in the run directory
caches metadata for retries, invalidated by file size or modification time. Inputs
must remain unchanged between survey and execution. Use an unfiltered joint dataset:
custom dataset entry filters/selections are not supported by this mode. Balanced
mode owns source ranges and uses sequential pairing with incomplete batches retained.

Joint modifiers enable per-input output splitting with
`base.split_output: true` and `io.writer.split_source: primary`. Each overlay is
written once, to its primary input's output file, while both sources' provenance
is preserved. For example, ten primary files in one task produce ten outputs if
all ten have processed entries. Sharing secondary files across tasks does not
change output routing. If secondary entries run out, the last processed primary
file may have a partial output and subsequent files produce no output. Use
`--set base.split_output=false` to combine a task's events into one output instead.

The default runtime is SPINE 1.5.7, which supports training continuation.
The baseline minimum for other workflows remains SPINE 1.4.4, which includes primary-only
joint output routing, training-compatible shower-primary reporting, overall
semantic recall, and initial validation/checkpoint selection before training.
Explicit runtime overrides must provide SPINE 1.4.4 or newer.

Full-chain evaluation now writes `shower_primary_eval_nodes.csv` records using
the same closest-fragment and purity policy as the model's shower objective.
Reports use these for `shower_fragment_primary` and retain the former matched
group-primary comparison as `shower_fragment_group_primary`. Existing runs need
evaluation followed by reporting again to populate the new metric; retraining
is unnecessary. Old raw CSVs alone cannot supply the new shower-node records.

SPINE 1.4.4 automatically adds overall semantic recall alongside conditional
recall when reducing confusion CSVs. Ghost-aware evaluation bundles retain the
ghost rows needed to include deghosting losses in the overall denominator.
Existing CSVs with those rows can be reduced again for overall recall, but the
updated strict report also requires the new shower-node CSVs.

New training runs with validation configured evaluate and checkpoint the starting
model before the first optimizer step. Resumed runs retain their validation
history. Set `validation.initial: false` in the training configuration to opt out.

## Resource Profiles

Resource profiles define batch resource requirements for different use cases. Profiles are defined in `templates/profiles.yaml`.

These are requested defaults from `templates/profiles.yaml`, not a live hardware
inventory or a promise about queue waiting times. Pipeline stages and CLI options
can override them. Scheduler policy and project eligibility still apply.

| Profile | Site | Partition / QOS / queue | GPUs per node | CPUs per launcher | Host memory request | Time |
| --- | --- | --- | ---: | ---: | --- | --- |
| `s3df_hopper` | s3df | hopper | 1 | 56 | 6g/CPU | 2:00:00 |
| `s3df_hopper_full` | s3df | hopper | 4 | 224 | 6g/CPU | 2:00:00 |
| `s3df_ampere` | s3df | ampere | 1 | 28 | 8g/CPU | 2:00:00 |
| `s3df_ampere_full` | s3df | ampere | 4 | 112 | 8g/CPU | 2:00:00 |
| `s3df_turing` | s3df | — | 1 | 4 | 4g/CPU | 2:00:00 |
| `s3df_milano` | s3df | milano | 0 | 1 | 4g/CPU | 2:00:00 |
| `s3df_roma` | s3df | roma | 0 | 1 | 4g/CPU | 2:00:00 |
| `nersc_gpu` | nersc | shared | 1 | 16 | 54g | 2:00:00 |
| `nersc_gpu_80gb` | nersc | shared | 1 | 16 | 54g | 2:00:00 |
| `nersc_cpu` | nersc | shared | 0 | 1 | 4g | 2:00:00 |
| `nersc_gpu_full` | nersc | regular | 4 | 128 | full node | 2:00:00 |
| `nersc_gpu_full_80gb` | nersc | regular | 4 | 128 | full node | 2:00:00 |
| `anl_polaris_capacity` | anl | capacity | 1 | 16 | site default | 2:00:00 |
| `anl_polaris_capacity_full` | anl | capacity | 4 | 64 | site default | 2:00:00 |
| `anl_polaris_debug` | anl | debug | 1 | 16 | site default | 1:00:00 |
| `anl_polaris_debug_full` | anl | debug | 4 | 64 | site default | 1:00:00 |
| `anl_polaris_cpu` | anl | capacity | 0 | 1 | site default | 2:00:00 |

Full-node profiles support multi-node training. Polaris profiles request
whole nodes even when SPINE uses fewer than four GPUs. NERSC shared-GPU
profiles are promoted to their full-node equivalents for multi-node training.

### Profile Selection

Profiles are auto-detected based on detector and config, or can be specified explicitly:

For batch jobs, spine-prod derives SPINE's world size from the effective GPU
allocation after applying profile overrides. For example, `--gpus 4` both
requests four GPUs and launches four SPINE processes. `--world-size` is an
optional assertion and is rejected when it disagrees with the allocation.

```bash
# Auto-detect (default)
sprod --config infer/icarus/latest --source data.root

# Explicit profile
sprod --config infer/icarus/latest --source data.root --profile s3df_turing

# ANL/Polaris using SPINE_CONTAINER_PATH from configure.sh
sprod --config infer/icarus/latest --source data.root --profile anl_polaris_debug

# Override specific resources
sprod --config infer/icarus/latest --source data.root --time 2:00:00 --cpus-per-task 8

# Exclude known-bad nodes from a Slurm submission
sprod --config infer/icarus/latest --source data.root --exclude sdfampere014

# Override SPINE configuration values at runtime
sprod --config infer/generic/latest --source data.root --batch-size 1

# Preload model weights on the submit host before submitting
sprod --config infer/2x2/full_chain_240819.yaml --source data.root --profile anl_polaris_debug --preload

# Optional: preload only, useful for external production pipelines
sprod preload infer/2x2/full_chain_240819.yaml
```

## Run Management

### Job Artifacts

Inference creates a timestamped run directory automatically. Every submission
uses the same attempt layout. The common single-task case is deliberately
flat:

```
runs/20260810_143022_spine_icarus_latest/
├── latest -> attempts/TIMESTAMP
├── stdout.log -> latest/stdout.log
├── stderr.log -> latest/stderr.log
└── attempts/
    └── TIMESTAMP/
        ├── inputs.txt
        ├── job_metadata.json
        ├── submit.sbatch
        ├── stdout.log
        ├── stderr.log
        ├── inference_log-*.csv
        ├── outputs.txt
        └── output/
```

`output/` is created only when spine-prod supplies the default writer output;
it is omitted when `--output` selects an external destination or `--in-place`
leaves the writer destination config-defined. There are no empty scheduler,
task, or log directories. For a managed default output, `outputs.txt` is
initialized at submission and populated with absolute paths after each
successful task. It is also available through `latest/outputs.txt` and its
location is recorded as `output_manifest` in `job_metadata.json`.

Only a real scheduler array creates task directories. Scheduler chunking is
represented by numbered submit scripts instead of another directory layer:

```
attempts/TIMESTAMP/
├── job_metadata.json
├── outputs.txt
├── submit_000.sbatch
├── submit_001.sbatch
├── JOB_*.out                   # Scheduler array logs
├── JOB_*.err
└── tasks/
    ├── 000_1/
    │   ├── inputs.txt
    │   ├── inference_log-*.csv
    │   ├── outputs.txt
    │   └── output/
    └── 000_2/
        └── ...
```

Use an explicit `--output` only when a deliberately shared or externally
managed output location is required. An optional `--run-dir` can select a
specific new inference directory; it must be empty. Existing run trees are not
migrated or modified; the new layout applies to new attempts.

Pipeline workspaces also expose `logs/<stage>`, a symlink to each stage's
latest attempt. Thus the current scheduler log for a scalar stage is available
as `WORKSPACE/logs/STAGE/stdout.log` or `stderr.log` without traversing the
stage's durable artifact hierarchy.

### Monitoring Jobs

```bash
# View job status on SLURM
squeue -u $USER

# View job details on SLURM
scontrol show job <job_id>

# View job status on PBS
qstat -u $USER

# View job details on PBS
qstat -fx <job_id>

# View the latest scalar-job log
tail -f runs/<run_dir>/stdout.log

# View one pipeline stage's latest log
tail -f <workspace>/logs/<stage>/stdout.log

# Cancel job on SLURM
scancel <job_id>

# Cancel job on PBS
qdel <job_id>
```

### Job Metadata

Each job saves complete metadata for reproducibility:

```json
{
  "job_name": "spine_icarus_latest",
  "detector": "icarus",
  "config": "infer/icarus/latest",
  "profile": "s3df_ampere",
  "num_files": 100,
  "job_ids": ["12345", "12346"],
  "submitted": "2026-01-01T14:30:22",
  "command": "sprod --config ..."
}
```

### Automatic Cleanup of Intermediate Files

Pipelines can automatically clean up intermediate outputs once downstream stages complete. Add a `cleanup` field to any stage that produces temporary files:

```yaml
stages:
  - name: reconstruction
    config: infer/icarus/latest
    files: /path/to/input/*.root
    output: output_reco
    # Clean up output_reco/ after all dependent stages finish
    cleanup:
      - output_reco
      - temp_files
  
  - name: analysis
    depends_on: [reconstruction]
    config: path/to/downstream_stage.yaml
    files: output_reco/*.h5
    output: output_analysis
```

The cleanup job:
- Only runs if downstream stages complete successfully (`afterok` dependency)
- Runs as a minimal resource job (1 CPU, 1GB RAM, 10min timeout)
- Safely checks for path existence before removal
- Logs all cleanup actions for auditing

This is especially useful for large-scale production to save disk space by removing intermediate reconstruction outputs after final analysis completes.

## Advanced Features

### Custom Software Paths

```bash
# Use custom LArCV installation
sprod --config infer/icarus/latest --source data.root --larcv-path /path/to/larcv

# Use custom flash-matching setup
sprod --config infer/icarus/latest --source data.root --flashmatch-path /path/to/flashmatch

# Expose CVMFS inside the container
sprod --config infer/icarus/latest --source data.root --cvmfs
```

`--expandable-segments` exports
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before starting SPINE. It is
an explicit opt-in for batch, interactive, and pipeline submissions. Maintained
pipelines leave this option disabled by default.

There is no need to pass `--flashmatch`. The flag is accepted only for backward
compatibility and is ignored. Use `--flashmatch-path` to source a custom
flash-matching setup instead.

For sites without CVMFS, point detector configs at local copies of their data
release directories before sourcing `configure.sh`:

```bash
export ICARUS_DATA_DIR=/path/to/icarus_data
export SBND_DATA_DIR=/path/to/sbnd_data
source configure.sh
```

### Job Dependencies

```bash
# Submit with dependency on another job
sprod --config path/to/downstream_stage.yaml --source output/*.h5 --dependency afterok:12345
```

### Array Job Optimization

```bash
# Process 5 files per job (reduces overhead)
sprod --config infer/icarus/latest --source data/*.root --files-per-task 5

# Limit concurrent tasks to 50, processing one file per task
sprod --config infer/icarus/latest --source data/*.root --files-per-task 1 --ntasks 50
```

## Troubleshooting

### Command or dependencies unavailable

Activate the Python environment where spine-prod is installed. In a checkout,
run `python3 -m pip install -e .`, then `python3 -m spine_prod --help` to verify
that interpreter. `configure.sh` only sets environment variables; it does not
install the command or activate Python. For external SPINE commands, use
`source "$(sprod paths)/configure.sh"` to set the configuration search path.

### Job Failures

1. Check the latest batch log at `runs/<run_dir>/stdout.log` and
   `runs/<run_dir>/stderr.log` (or inspect `latest/` for an array)
2. Review run metadata in `runs/<run_dir>/latest/job_metadata.json`
3. Test configuration on a single file with `--dry-run`
4. Verify input files exist and are accessible

### Out of memory

Distinguish host RAM exhaustion from CUDA device-memory exhaustion. Requesting
`--mem-per-cpu` or `--mem-per-node` changes host RAM only. For GPU OOM, reduce
`--minibatch-size`, constrain event sizes, or select a profile with enough GPU
memory. Increasing GPU count does not automatically reduce a per-GPU minibatch.

### Job Time Limit

**Solution:** Request more time:
```bash
sprod --config infer/icarus/latest --source data.root --time 4:00:00
```

## Best Practices

### 1. Test Before Production

Always test configurations on a small sample:

```bash
# Test with dry run
sprod --config infer/icarus/latest --source test.root --dry-run

# Test with single file
sprod --config infer/icarus/latest --source test.root
```

### 2. Use Appropriate Profiles

- Use `s3df_ampere` for high-performance GPU processing (default)
- Use `s3df_turing` for inference that fits its configured 11 GB GPU memory
- Use `s3df_milano` or `s3df_roma` for CPU-only analysis

### 3. Optimize File Batching

```bash
# For many small files, batch them
sprod --config infer/icarus/latest --source small_files/*.root --files-per-task 10

# For large files, process individually
sprod --config infer/icarus/latest --source large_files/*.root --files-per-task 1
```

### 4. Monitor Resource Usage

Check actual resource usage to optimize future jobs. On SLURM systems:

```bash
seff <job_id>
```

### 5. Track Your Work

Job metadata is automatically saved. Keep important job directories:

```bash
# Inference runs are in timestamped directories
ls -lt runs/
```
