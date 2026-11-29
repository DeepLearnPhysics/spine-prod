# Diagnose time outside the training iteration

`scripts/diagnose_training_loop.py` runs six isolated, single-GPU experiments
inside an existing SPINE container. It does not submit jobs or alter a campaign.
Use a completed GRAPPA-track checkpoint and its existing fragmentation cache.
The input weights are loaded afresh, without optimizer or sampler resume, for
**every** case. The cache is read-only and new weights go to unique diagnostic
directories on Scratch.

The cases run sequentially on the same allocation:

1. Baseline: per-step stdout, CSV and TensorBoard on the campaign filesystem;
   continuation and graceful-stop markers on Scratch.
2. TensorBoard disabled; everything else as in the baseline.
3. All logs on Scratch; TensorBoard and control polling retained.
4. Control polling disabled; logging restored to the campaign filesystem.
5. Baseline repeated to expose changes in node/filesystem conditions.
6. Baseline under Python `cProfile`, with both cumulative and self-time reports.

All cases keep per-iteration logging, seed 0, eight loader workers, and the same
input, weights and batch size. The default batch is deliberately **32**, matching
the VD track run with the observed overhead, rather than the newly enlarged
pipeline batch. Change it only for a separate diagnostic invocation.

Validation and periodic checkpoints are disabled. The synthetic continuation
cases still write a final diagnostic checkpoint; the comparison window excludes
it. No cron controller is installed. The script must run as one task on one GPU;
it is not a multi-node profiling launcher.

## NERSC example

First pull `feature/dune-vd-staged-training`. Save the following as
`diagnose_loop.sbatch` and submit with `sbatch diagnose_loop.sbatch`. Adjust the
checkout and campaign paths if needed. This requests the same single-GPU shared
allocation as the original track run, with a fixed one-hour diagnostic limit.

```bash
#!/bin/bash
#SBATCH --account=m5252
#SBATCH --qos=shared
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=54G
#SBATCH --time=01:00:00
#SBATCH --job-name=spine-loop-diagnostic
#SBATCH --output=spine-loop-diagnostic-%j.log
set -eo pipefail

REPO=/global/cfs/cdirs/m5252/dune/spine/train/dune/vd/mpvmpr_v0/spine-prod
CAMPAIGN=/global/cfs/cdirs/m5252/dune/spine/train/dune/vd/mpvmpr_v0/runs/baseline
source "$REPO/configure.sh"
set -u
export PYTHONNOUSERSITE=1
# Match the original run for this first comparison.
export NUMBA_NUM_THREADS=64

srun -n 1 -c 16 shifter --module=gpu \
  --image=docker:ghcr.io/deeplearnphysics/spine:1.5.6 \
  python3 "$REPO/scripts/diagnose_training_loop.py" \
  --config "$REPO/config/train/dune-vd-10kt-1x8x6/grappa_track/train_from_fragment_cache_261117.yaml" \
  --source "$SCRATCH/my-run-cache-vd/train.spine-cache" \
  --weight-path "$CAMPAIGN/train/grappa_track/weights/snapshot-best.ckpt" \
  --output-root "$CAMPAIGN/diagnostics" \
  --scratch-root "$SCRATCH/spine-loop-diagnostics"
```

The driver runs inside the image, so the login node's Python is irrelevant.
`SPINE_CONFIG_PATH`, set by `configure.sh`, must remain available inside the
container. To compare an older container, change only the image tag and submit a
separate job; do not compare different batch sizes or datasets simultaneously.

## Results and interpretation

The script prints its unique output and Scratch directories. Return:

- The whole `loop-diagnostic-*` output directory, including `summary.json`,
  each case's command/stdout/stderr/CSV, and `profile/profile.txt` plus
  `profile/profile.pstats`.
- The corresponding Scratch `scratch-logs/` directory.
- The top-level batch log, including any failure.

For each successful case, `summary.json` compares the timestamp at iteration 100
with the timestamp at iteration 999 against the sum of CSV iteration times
100 through 998. Thus startup, the first 100 warmup steps, and final checkpoint
work are excluded. Timestamp precision is one second; these are interval
measurements, not precise per-step timers. Total subprocess time is also saved.

The ordinary variants estimate recoverable wall time. The profiled variant
identifies call stacks (including blocking main-thread calls), but profiling
adds overhead: **do not treat its throughput as a baseline**. DataLoader worker
internals and GPU kernels are not separately profiled; waits in the main process
are included. Inspect `Driver.run`, logging/TensorBoard, filesystem `stat`, and
queue/lock waits in the cumulative and self-time reports. Do not add nested
cumulative times together.

A faster no-TensorBoard run implicates TensorBoard work or backpressure; faster
Scratch logging implicates log destination; faster no-control-polling implicates
the per-step control path. These are hypotheses to confirm with a repeat, not
proof from one noisy allocation. Compare the repeated baseline first. Disabling
control polling is confined to this bounded experiment and is not a production
recommendation. If the profiled stack points elsewhere, follow that evidence
rather than changing logging frequency.
