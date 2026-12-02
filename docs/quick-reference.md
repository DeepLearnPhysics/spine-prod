# SPINE Production Quick Reference

Install from a checkout with `python3 -m pip install -e .` using Python 3.10–3.13.
See [runtime setup](runtime.md) for containers and site environments.
The default SPINE release is recorded in [DEFAULT_SPINE_VERSION](https://github.com/DeepLearnPhysics/spine-prod/blob/main/DEFAULT_SPINE_VERSION).
Use the default for production; the executable guard checks a baseline of 1.4.4,
and continuation additionally requires capability 2.

## Submit and inspect

```bash
sprod --config infer/icarus/full_chain_co_260501.yaml \
  --source-list files.txt --cvmfs --dry-run
sprod --config infer/sbnd/latest --source data.root
sprod --config infer/2x2/full_chain_240819.yaml --source data.root
sprod --config infer/nd-lar/full_chain_250806.yaml --source data.root
sprod --list-mods infer/icarus/full_chain_co_260501.yaml
sprod --config infer/icarus/latest --source data.root --apply-mods data lite --cvmfs
```

A dry run writes metadata and scripts; it does not contact the scheduler.
Use a fresh workspace for the actual pipeline submission. Use dated configurations
for reproducibility; inference `latest` composes current component revisions.
ICARUS data jobs also need the private trigger file described in the
[detector guide](detectors/icarus.md#data-calibration-and-private-inputs).

## Split files and select resources

```bash
# Evenly distribute files among up to 50 tasks (fewer if there are fewer files)
sprod --config infer/generic/latest --source-list files.txt --ntasks 50

# Five files per task, at most four array tasks running concurrently
sprod --config infer/generic/latest --source-list files.txt --files-per-task 5 --ntasks 4

sprod --config infer/generic/latest --source data.root --profile s3df_ampere
sprod --config infer/generic/latest --source data.root --profile nersc_gpu --account PROJECT
sprod --config infer/generic/latest --source data.root --profile anl_polaris_debug --account PROJECT::SUBALLOCATION
```

`--mem-per-cpu` changes host RAM, not GPU memory. For CUDA out-of-memory failures,
reduce `--minibatch-size` or choose a profile with sufficient GPU memory.
Profile values and allocation limits are defined in [templates/profiles.yaml](https://github.com/DeepLearnPhysics/spine-prod/blob/main/templates/profiles.yaml).

## Train and control a campaign

```bash
sprod --config train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /shared/train/uresnet \
  --source-list train.txt --val-source-list validation.txt

sprod --config train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /shared/train/uresnet --resume

sprod --pipeline dune-vd-10kt-1x8x6/full_chain_261117.yaml \
  --workspace /shared/run --site nersc --account PROJECT \
  --continuation-dir "$SCRATCH/run-state" \
  --source-list train.txt --val-source-list validation.txt

sprod continue status "$MANIFEST"
sprod continue retry "$MANIFEST" --stage train_grappa_shower
sprod continue advance "$MANIFEST"
sprod update "$MANIFEST" --workspace /shared/run --min-time 01:00:00
sprod stop JOB_ID --scheduler slurm
```

`sprod update` previews changes unless `--apply` is supplied. It changes future
requests, not jobs already submitted. `sprod stop` requests successful training
completion; an allocation pause instead resumes the same stage. See
[continuation and recovery](training-continuation.md).

## Logs and artifacts

```bash
squeue -u "$USER"                         # Slurm
qstat -u "$USER"                          # PBS
tail -f RUN_DIR/latest/stdout.log          # Scalar job
ls RUN_DIR/latest/*.out                   # Array scheduler logs
sprod logs user@cluster:/shared/run/ ./diagnostics/
sprod preload infer/2x2/full_chain_240819.yaml
sprod paths
```

Scalar runs expose `stdout.log` and `stderr.log` links at their root. Attempts live
under `RUN_DIR/attempts/TIMESTAMP/`; current metadata is
`RUN_DIR/latest/job_metadata.json`. Training checkpoints live in `RUN_DIR/weights/`.
Pipeline workspaces also expose `logs/STAGE` links to the latest attempts.

For all submission options use `sprod submit --help`; other commands accept
`--help` too. See the [full guides](https://github.com/DeepLearnPhysics/spine-prod/blob/main/README.md#guides) for details.
