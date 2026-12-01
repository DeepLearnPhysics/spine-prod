# Training and validation


Inference submissions are disposable, independently named productions, but a
training is a persistent experiment that may span several scheduler jobs. Use
an explicit `--run-dir` for training and validation so that checkpoints, CSV
logs, TensorBoard events, and submission records remain associated.

### Start a Training Run

The training configuration owns the model, data loader, optimizer, total epoch
count, checkpoint interval, and optional on-the-fly validation. SPINE
uses a top-level `train` block and an optional sibling `validation` block;
spine-prod owns artifact locations. Inputs may remain in the configuration or
be supplied at submission time with `--source`/`--source-list` for training and
`--val-source`/`--val-source-list` for integrated validation.

For a new production, running validation in the training process is the
recommended strategy. It evaluates the live model at checkpoint boundaries,
keeps training and validation metrics in one log stream, and can drive early
stopping, best-checkpoint promotion, and checkpoint-bound learning-rate
schedulers. A minimal configuration shape is:

```yaml
base:
  epochs: 250

train:
  save_step: 10000
  optimizer:
    name: Adam
    lr: 0.001

validation:
  file_keys: /path/to/validation/*.root
  fraction: 1.0
  early_stopping:
    monitor: loss
    mode: min
    patience: 5
  best_checkpoint:
    monitor: loss
    mode: min
```

```bash
sprod \
  --config train/generic/uresnet/train_240718.yaml \
  --stage train \
  --run-dir /path/to/experiments/uresnet/default \
  --profile nersc_gpu_exclusive \
  --tensorboard \
  --source-list /path/to/train_file_list.txt \
  --val-source-list /path/to/validation_file_list.txt
```

A new training run refuses to use a nonempty directory. Its artifact layout is:

```text
experiments/uresnet/default/
├── run_metadata.json
├── train_log-0000000.csv
├── weights/
│   ├── snapshot-9999.ckpt
│   ├── snapshot-9999.ckpt.sha256
│   ├── snapshot-best.ckpt
│   └── snapshot-best.ckpt.sha256
├── tensorboard/
│   ├── train/
│   └── validation/
├── latest -> attempts/TIMESTAMP
├── stdout.log -> latest/stdout.log
├── stderr.log -> latest/stderr.log
└── attempts/
    └── TIMESTAMP/
        ├── inputs.txt
        ├── validation_inputs.txt
        ├── job_metadata.json
        ├── submit.sbatch
        ├── stdout.log
        └── stderr.log
```

`tensorboard/` is created only when TensorBoard is requested. The timestamped
attempt preserves an exact submission record, while the stable links make the
current scheduler logs available directly from the run root.

Use sibling run directories such as `default`, `augment`, and `ablate` for
comparable variants of one experiment.

### Resume Training

If training is interrupted, resume the same run explicitly:

```bash
sprod \
  --config train/generic/uresnet/train_240718.yaml \
  --stage train \
  --run-dir /path/to/experiments/uresnet/default \
  --profile nersc_gpu_exclusive \
  --resume
```

spine-prod's `--resume` selects the checkpoint with the largest numeric suffix,
passes that exact path together with SPINE's strict `--resume` flag, reuses
`weights/snapshot` as the checkpoint prefix, and writes a new
`train_log-<start>.csv` segment beside the old log. SPINE restores all
available optimizer, scheduler, epoch, RNG, and loader continuation state;
missing state required by strict resume is an error. SPINE's `TrainDrawer`
concatenates the log segments. To roll back intentionally, use
`--resume-from RUN_DIR/weights/snapshot-N.ckpt`. An existing run cannot be
reused without one of these resume options.

New SPINE checkpoints include an adjacent SHA-256 sidecar. spine-prod verifies
that sidecar before resuming or scheduling validation and rejects a mismatch.
Older checkpoints without sidecars remain valid and are used without integrity
verification.

The configured epoch count remains the total target, not a number of additional
epochs. To extend a run without changing the stored configuration file, pass a
runtime override such as `--epochs 400` when resuming.

### Gracefully Complete Training

SPINE versions with graceful-training control can accept the current training
progress without canceling the downstream workflow. The following command asks
SPINE to finish its active minibatch, run configured validation, write a
complete checkpoint, update the best checkpoint when appropriate, and exit
successfully:

```bash
sprod --graceful-stop 12345678
```

spine-prod detects Slurm through ``scancel`` or PBS through ``qsig``. If both
scheduler clients are available on the submit host, select one explicitly:

```bash
sprod --graceful-stop 12345678 --scheduler slurm
sprod --graceful-stop 12345678.server --scheduler pbs
```

On Slurm, spine-prod signals only the batch shell with ``SIGUSR1``; on PBS it
uses ``qsig``. For training submissions, the shell translates that signal into
a marker file scoped to the immutable submission attempt. SPINE rank zero polls
the marker at minibatch boundaries and shares the request with other ranks.
Signals therefore never cross the Singularity, Shifter, or Apptainer boundary
or reach auxiliary processes. Once SPINE returns status zero, normal
``afterok`` dependencies may proceed.

This is an intentional successful completion, unlike ``scancel JOB_ID`` or a
``SIGTERM`` caused by timeout or machine failure. Do not use it with a SPINE
version that lacks the graceful ``SIGUSR1`` training handler; such a process
will terminate unsuccessfully instead of checkpointing. Use ``--dry-run`` to
inspect the scheduler command without signaling the job.

### Run Validation Independently

Attach standalone validation to the training run:

```bash
sprod \
  --config /path/to/uresnet_validation.yaml \
  --stage validation \
  --run-dir /path/to/experiments/uresnet/default \
  --profile nersc_gpu \
  --tensorboard
```

spine-prod scans `weights/snapshot-*.ckpt`, identifies complete associated
`inference_log-*.csv` files, writes only the missing checkpoint paths to the
submission's `weights.txt`, and passes that list to SPINE. Repeating the command
therefore validates only new checkpoints; if none are missing it exits without
submitting a scheduler job. Empty or malformed validation logs do not count as
complete. `--rerun-validation` deliberately selects every checkpoint again.

The unnamed validation is the run's primary validation series and writes its
CSV files beside the training logs, which is the layout expected by
`TrainDrawer`. Additional suites use an isolated name:

```bash
sprod \
  --config /path/to/uresnet_data_validation.yaml \
  --stage validation \
  --validation-name data \
  --run-dir /path/to/experiments/uresnet/default
```

Named CSV logs live under `validation/<name>/`, and their TensorBoard events
live under `tensorboard/validation/<name>/`. Validation identity includes the
configuration digest; changing a suite's configuration requires a new name or
an explicit `--rerun-validation`.

With integrated validation, the primary validation configured alongside `train` needs
only the training command. Standalone validation remains useful for legacy
runs, alternate datasets, and checkpoints produced without integrated
validation or after changing the validation policy.

### Compare Training Runs

The primary CSV layout can be passed directly to SPINE's `TrainDrawer`:

```python
from spine.vis.drawer.train import TrainDrawer

drawer = TrainDrawer("/path/to/experiments/uresnet")
drawer.draw(
    model=["default", "augment", "ablate"],
    metric="loss",
    smoothing=100,
)
```

TensorBoard discovers the corresponding train and validation event streams
recursively:

```bash
tensorboard --logdir /path/to/experiments/uresnet
```

For allocation continuation, see [training across allocations](training-continuation.md).
