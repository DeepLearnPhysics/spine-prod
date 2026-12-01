# Cluster smoke tests

These helpers validate deployments; they are not production runtime entry points.

## Short UResNet smoke test

From the repository root, run the helper on each site's submission node:

```bash
bash tests/deployment/smoke_multinode.sh SITE ACCOUNT TRAIN_ROOT VALIDATION_ROOT RUN_DIR
```

For example, on S3DF:

```bash
bash tests/deployment/smoke_multinode.sh s3df neutrino:ml-dev \
  /sdf/data/neutrino/generic/mpvmpr_2020_01_v04/train.root \
  /sdf/data/neutrino/generic/mpvmpr_2020_01_v04/test.root \
  /sdf/data/neutrino/YOUR_SHARED_RUN_DIRECTORY/multinode-smoke
```

For NERSC use `nersc m5252`; for Polaris use `polaris neutrinoGPU::SpineDev`, followed by
site-local copies of those generic files and a fresh shared run directory.
The inputs must contain `sparse3d_pcluster` and `sparse3d_pcluster_semantics`.
Each file needs at least 16 entries; training is limited to the first 64 and
validation to the first 16. The helper sources its own checkout's `configure.sh`.
The submission host needs Python 3.10–3.13 with spine-prod installed, even
though training runs inside a container. Sourcing `configure.sh` does not
activate Python. Activate your submission environment before invoking the helper,
or select its interpreter explicitly:

```bash
export SPINE_PROD_PYTHON=/path/to/python-environment/bin/python
"$SPINE_PROD_PYTHON" --version
"$SPINE_PROD_PYTHON" -m pip install -e .
```

Without this override the helper uses `python3` from `PATH`. The override
selects only the submission interpreter; training uses the container's Python.

To test a custom SPINE branch without rebuilding the image, export
`SPINE_LOCAL_PATH=/shared/path/to/spine` before running the helper. The checkout
must contain `bin/run.py` (or `bin/spine`) and be readable on both compute
nodes. The helper runs this code inside the configured container, which supplies
the native dependencies. Use a fresh run directory for each comparison.

The helper defaults `NCCL_DEBUG` to `INFO` for transport diagnostics. Set
`NCCL_DEBUG=WARN` to compare SPINE progress output without NCCL debug traffic.

Before a Polaris submission, export `SPINE_CONTAINER_PATH` pointing to the
SPINE 1.5 SIF image on shared Polaris storage. PBS forwards this setting and the
NCCL diagnostic setting; the job requests `singularity_fakeroot=true` for Apptainer.
NERSC uses the configured Shifter image; S3DF uses its configured SIF image.
All input/run/repository paths must be accessible inside the site's container.

The test requests two nodes, four GPUs per node, and 30 minutes. NERSC and
Polaris use debug queues; S3DF uses the Ampere full-node profile. It trains the
existing generic UResNet for 20 steps with one event per GPU, two data-loader
workers per GPU, and validation/checkpointing every 10 steps. Early stopping is
disabled. This is an ordinary training job, not a continuation pipeline, so no
cron registration or continuation state directory is involved.

You may append `--dry-run` to inspect the submission. Use a separate fresh
`RUN_DIR` for the real submission because a dry-run writes run metadata too.

After scheduler completion, check `RUN_DIR/latest/stdout.log`, `stderr.log`,
training/validation CSV logs, and `RUN_DIR/weights/`. Success means scheduler
exit status zero, eight participating ranks across two hosts (NCCL INFO logs),
20 training steps with finite losses, validation, and saved checkpoints at steps
10 and 20 (zero-based iteration indices 9 and 19). This tests real training and
checkpoint writes; automatic cross-allocation resume is a separate follow-up test.

## Installed CLI smoke on S3DF

`smoke_sprod_s3df.py` tests the packaging change with a **regular installation**,
not an editable install. It creates its own venv on shared storage, invokes
`sprod` outside the checkout, and never edits or cancels existing campaigns.
Run the helper with Python 3.12 on an S3DF submission node. Use a new test root;
the generic input files need at least 64 training and 16 validation entries.

```bash
REPO=/sdf/data/neutrino/generic/spine/train/multinode/spine-prod
TEST=/sdf/data/neutrino/generic/spine/train/multinode/runs/sprod-cli-smoke
HELPER="$REPO/tests/deployment/smoke_sprod_s3df.py"

# Install once; check every command's help, packaged configs, site templates,
# stdlib worker entry point, and ordinary/continuation dry runs. No submissions.
python3.12 "$HELPER" prepare "$TEST" \
  --account neutrino:ml-dev \
  --train /sdf/data/neutrino/generic/mpvmpr_2020_01_v04/train.root \
  --validation /sdf/data/neutrino/generic/mpvmpr_2020_01_v04/test.root

# One GPU, at most 15 minutes, 20 training steps with validation/checkpoints.
python3.12 "$HELPER" submit "$TEST"

# After Slurm completion: check exit status, checkpoint and collect diagnostics.
python3.12 "$HELPER" check "$TEST"

# Resume the same run to 40 total steps; refuses unless the previous job succeeded.
python3.12 "$HELPER" resume "$TEST"
# After that job completes:
python3.12 "$HELPER" check "$TEST"

# Separately test automatic cron orchestration and a dependent successor stage.
# Requires established noninteractive SSH trust/access to sdfcron001.
python3.12 "$HELPER" continuation "$TEST"
# After the pipeline completes:
python3.12 "$HELPER" check "$TEST"
```

The continuation test requests one GPU in five-minute chunks, with a one-minute
checkpoint margin and a 30-minute total budget **per stage**. It trains for
2,000 steps, then runs a separate 20-step training stage. The short chunk is a
test setting, not a production recommendation. It installs the normal managed
cron entry, which retires once no registered campaign needs monitoring. The helper refuses to replace the account controller when its registry already
has enabled campaigns that are unfinished or whose controller has not retired.
Completed campaigns retained in a stopped registry are allowed and left intact.
Run this phase after existing campaigns finish and their controller retires, or use
another authorized account selected during preparation.

The helper reports incomplete or failed jobs rather than waiting on the login
node. Do not rerun submission actions to poll. To inspect while it runs:

```bash
"$TEST/venv/bin/sprod" continue status \
  "$TEST/continuation/.spine-prod/continuation_pipeline.json"
ssh -o BatchMode=yes sdfcron001 crontab -l
```

Check the continuation status for at least two allocations on the first stage,
with an allocation pause followed by recovery at a nonzero iteration. If the
first stage finishes within one allocation, this tests orchestration but **not**
cross-allocation recovery. For a follow-up in a fresh root, increase `iterations`
in the generated `pipeline.yaml` before submitting the continuation test. If
startup or training exhausts the test budget, retain the diagnostics and inspect
the cause instead of treating that as a packaging failure automatically.

Send back the top-level `*.log` files and `diagnostics/`. Review finite losses,
validation, continued iteration numbers, and absence of tracebacks. The script
checks scheduler success and expected ordinary checkpoints; it does not certify
scientific correctness. Inputs are read only; checkpoint/output writes stay under
the test root. Keep its venv intact until all jobs and controllers finish.

This complements the two-node smoke above. It does not exercise ROOT conversion,
real cache publication, every detector, NERSC scheduling, or PBS execution.
