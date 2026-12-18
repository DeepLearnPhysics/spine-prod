# Runtime and environments

For one-time installation and reusable site environments, see the
[installation guide](installation.md).

**Python support:** spine-prod supports Python **3.10–3.13**, for submission and campaign control. The compute-side supervisor also supports
Python 3.9 with only the standard library. Select a supported
interpreter on the submission host before installing `spine-prod` and
running `sprod`; `configure.sh` does not activate a Python environment.

On S3DF, the host-side continuation supervisor explicitly uses the worker's
`/usr/bin/python3` in isolated mode. It must not select the submission venv from
`PATH`: that interpreter may depend on login-node libraries absent on workers.
The controller still uses the submission environment; SPINE uses container Python.

Available site options reported in November 2026:

| Site | Supported interpreter options |
| --- | --- |
| S3DF | Python 3.12 (also has 3.9, below our minimum) |
| NERSC | Python 3.11 |
| Polaris / Aurora | Python 3.11 or 3.13 |

The default login-node Python may still be 3.6. Verify the selected interpreter
with `python3 --version` after activating your environment. Continuation
controllers also need access to that environment. For the multi-node smoke
helper, you can explicitly select it with
`SPINE_PROD_PYTHON=/path/to/environment/bin/python`.

**SPINE Version Control:** Production jobs now run entirely from a tagged SPINE
container image. The repository default release is recorded in
`DEFAULT_SPINE_VERSION`; `configure.sh` exports `SPINE_CONTAINER_VERSION` from
that value and derives the registry tag and default S3DF Singularity image path.
This container packages SPINE, OpT0Finder, and runtime dependencies, and jobs
invoke the container-provided `spine` executable directly.
Maintained configurations require SPINE v1.4.4 or later; continuation also
requires the runtime capability described in the continuation guide. Launchers
check the selected executable after environment setup, inside the container
when applicable. Use the default release for production, including its training and logging fixes.
See the [configuration guide](configuration.md) for composition rules.

**Alternative Container Location:** You can override the local `.sif` path or
container release before sourcing `configure.sh`:
```bash
export SPINE_CONTAINER_PATH=/path/to/spine.sif
export SPINE_CONTAINER_VERSION=x.y.z
source configure.sh
```

**Updating the runtime:** Upgrade spine-prod to pick up its packaged default.
Use the environment overrides above to select a different image. Contributors
change `DEFAULT_SPINE_VERSION` when updating the maintained default; users of an
installed wheel should not edit files inside site-packages.

## Interactive Mode

Interactive mode (`--interactive` or `-I`) runs SPINE processing directly in your current shell without submitting to the batch scheduler. This is particularly useful for:

- **Testing configurations** before batch submission
- **Debugging issues** with immediate feedback
- **Small-scale runs** on login nodes (use sparingly!)
- **Config validation** with real execution

Interactive mode performs all the same config composition, file chunking, and environment setup as batch mode, but executes locally:

```bash
# Test a config on one file
sprod -I --config infer/icarus/latest --source /path/to/test.root

# Force container-backed interactive execution
sprod -I --interactive-runtime container --config infer/generic/latest --source test.root --world-size 0

# Test with modifiers applied
sprod -I --config infer/icarus/latest --source test.root --apply-mods data lite

# Test a specific task from a split file list
sprod -I --config infer/icarus/latest --source-list files.txt --files-per-task 5 --task-id 2
```

### Interactive pipelines

Use `-I` with `--pipeline` inside an existing allocation or on a workstation.
For example, to run only the first filter scan on ICARUS training data, use

```bash
sprod submit -I --pipeline pipelines/icarus/full_chain_co_261106.yaml \
    --workspace /path/to/run --source-list /path/to/train.txt \
    --select-stage scan_train_filter
```

The runner executes selected stages in dependency order and runs every task
in a chunk sequentially. A failure stops the pipeline before downstream stages
or cleanup. Successful runs perform declared cleanup at the end for producers
with selected consumers. Stage selection, source lists, checkpoint handling,
cache publication and reports use the same preparation as batch submissions.
Use `--dry-run` with a separate preview workspace to write scripts and attempt
metadata without executing workloads or cleanup. Preparation still needs input
lists and any checkpoints required for validation.

Interactive execution uses one host. It caps profile GPU counts at the devices
visible through `CUDA_VISIBLE_DEVICES` or `nvidia-smi`, defaulting to CPU when
none are detected. Use `--world-size 0` for CPU or set an explicit count to
require that many visible GPUs. Check the printed world size before training.
The runner leaves batch size and learning rate unchanged. It caps YAML filter
and data loader worker counts using CPU affinity and `SLURM_CPUS_PER_TASK`.
Queue, walltime and memory settings do not reserve resources.

`--site` still maps profiles and storage requirements. It does not enable
automatic continuation for interactive training. Pipelines with explicit
continuation settings require batch execution. Use `--interactive-runtime`
to select a local installation or container. Container users should include
external data directories in `--bind-paths`.

By default, interactive mode uses the `spine` executable already on `PATH`. If
`spine` is unavailable, it falls back to the configured container: first
`SPINE_CONTAINER_PATH` with Singularity/Apptainer if the `.sif` exists, then
`SPINE_CONTAINER_TAG` with Docker/Podman. Use `--interactive-runtime local` to require
the local executable, or `--interactive-runtime container` to force container
execution. Docker/Podman fallback requests `linux/amd64` by default; override
`SPINE_CONTAINER_PLATFORM` if a different platform is needed. For local debugging or
batch jobs that should use an unreleased checkout, pass `--spine-path /path/to/spine`
to run `/path/to/spine/bin/run.py` (or `/path/to/spine/bin/spine` if present)
instead of the `spine` executable on `PATH`. The checkout root is added to
container bind paths automatically where supported.

Batch jobs and forced interactive container runs resolve SPINE executables inside
the container, without selecting installations from the submission host's `PATH`.
This also applies to report, filter, and cache jobs. Explicit `--spine-path` or
`SPINE_LOCAL_PATH` overrides still select a custom installation. Regenerate
existing batch scripts to apply this behavior. Container jobs also set
`PYTHONNOUSERSITE=1` to ignore Python user-site packages in mounted home
directories. Dependencies must be available in the image or through explicit
source/PYTHONPATH overrides; local interactive execution is unchanged.

```bash
sprod --spine-path /path/to/spine -I --interactive-runtime local --config infer/generic/latest --source test.root --world-size 0
```

## EAF Interactive Container Setup

On EAF, Apptainer may be provided from CVMFS rather than as `apptainer` on
`PATH`. Interactive container mode can be pointed at that executable directly,
and can also pass through the extra environment flags needed there:

```bash
export SPINE_CONTAINER_RUNTIME_BIN=/cvmfs/eaf.opensciencegrid.org/apptainer/bin/apptainer
export SPINE_CONTAINER_RUNTIME_ARGS="--env LD_PRELOAD= --env LC_ALL=C.UTF-8"
```

## Environment Variables

Defaults exported by `configure.sh`:

- `SPINE_PROD_BASEDIR` - Resource root: the checkout or installed package data directory
- `SPINE_PROD_CONFIGURED` - Marker that the shell environment was configured
- `SPINE_CONFIG_PATH` - Configuration search path
- `SPINE_CACHE_DIR` - Downloaded weights; defaults to `$XDG_CACHE_HOME/spine/weights` or `~/.cache/spine/weights`
- `ICARUS_TRIGGER_FILE`, `ICARUS_UNBLINDING_FILE` - Private inputs with S3DF defaults; see the [ICARUS guide](detectors/icarus.md#data-calibration-and-private-inputs)
- `ICARUS_DATA_DIR` - ICARUS data release path; defaults to the standard ICARUS CVMFS location
- `SBND_DATA_DIR` - SBND data release path; defaults to `/cvmfs/sbnd.opensciencegrid.org/products/sbnd/sbnd_data/`
- `SPINE_CONTAINER_VERSION` - Tagged SPINE container version
- `SPINE_CONTAINER_PATH` - Singularity/Apptainer image path
- `SPINE_CONTAINER_TAG` - Registry image tag for Shifter-style runtimes, including `docker:`
- `SPINE_CONTAINER_VERSION_AUTO` - Tracks whether the version follows the repository default
- `SPINE_CONTAINER_PATH_AUTO` - Tracks whether `SPINE_CONTAINER_PATH` was auto-derived
- `SPINE_CONTAINER_TAG_AUTO` - Tracks whether the registry tag was auto-derived

Optional user overrides (not set by `configure.sh`):

- `SPINE_LOCAL_PATH` - Custom SPINE checkout or executable
- `ICARUS_TRAINING_CALIB_DIR` - Required custom calibration database directory for MPV/MPR v05 training
- `SPINE_CONTAINER_RUNTIME_BIN` - Optional full path or command name for the Singularity/Apptainer executable used by interactive SIF execution
- `SPINE_CONTAINER_RUNTIME_ARGS` - Optional extra Singularity/Apptainer arguments for interactive SIF execution
- `SPINE_CONTAINER_PLATFORM` - Docker/Podman platform for interactive fallback
