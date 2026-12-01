# SPINE Production System

[![CI](https://github.com/DeepLearnPhysics/spine-prod/actions/workflows/ci.yml/badge.svg)](https://github.com/DeepLearnPhysics/spine-prod/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/DeepLearnPhysics/spine-prod/branch/main/graph/badge.svg)](https://codecov.io/gh/DeepLearnPhysics/spine-prod)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/downloads/)

A production system for running [SPINE](https://github.com/DeepLearnPhysics/SPINE) (Scalable Particle Imaging with Neural Embeddings) reconstruction on HPC clusters with SLURM- and PBS-based batch systems.

## Install

Use Python **3.10–3.13** on the submission host. Select that interpreter before
installation; sourcing `configure.sh` does not activate a Python environment.

```bash
git clone https://github.com/DeepLearnPhysics/spine-prod.git
cd spine-prod
python3 -m pip install -e .
sprod --help
```

Use `python3 -m pip install .` for a regular installation. Wheels include the
maintained configurations, pipelines, scheduler templates, and runtime defaults.
Editable installs use the files in the checkout. `python3 -m spine_prod` is
an alternative to the `sprod` executable.

Submission uses the configured SPINE container; installing the full SPINE GPU
stack on the login node is unnecessary. Preloading assets and development tests
need SPINE's configuration API on the host. The default runtime version lives in
[`DEFAULT_SPINE_VERSION`](DEFAULT_SPINE_VERSION); see [runtime setup](docs/runtime.md)
for image overrides, local SPINE checkouts, and site-specific environments.

## Start a job

```bash
# Inspect an inference submission without contacting the scheduler
sprod --config infer/icarus/full_chain_co_260501.yaml \
  --source-list files.txt --cvmfs --dry-run

# Submit after inspecting the generated job
sprod --config infer/icarus/full_chain_co_260501.yaml \
  --source-list files.txt --cvmfs

# Select a bundled pipeline; override its dataset lists for this campaign
sprod --pipeline dune-vd-10kt-1x8x6/full_chain_261117.yaml \
  --workspace /shared/path/to/run \
  --source-list train.txt --val-source-list validation.txt
```

A dry run writes local run metadata and scripts. Use a fresh workspace when
starting the actual campaign. Pipeline dataset, calibration, and resource
assumptions are documented in the [pipeline catalog](pipelines/README.md).
Add `--site nersc` to map resources and enable bounded training allocations;
NERSC also requires `--continuation-dir` on Scratch. See the
[continuation guide](docs/training-continuation.md) before starting a campaign.

## Commands

| Command | Purpose |
| --- | --- |
| `sprod --config ...` / `sprod submit ...` | Submit jobs or pipelines |
| `sprod continue ACTION MANIFEST` | Inspect, advance, retry, or finish a campaign |
| `sprod update MANIFEST ...` | Change future campaign allocations |
| `sprod stop JOB_ID` | Gracefully finish a running training job |
| `sprod cache archive/restore ...` | Archive or restore cached data |
| `sprod preload CONFIG ...` | Fetch configuration download assets |
| `sprod logs SOURCE [DESTINATION]` | Pull lightweight diagnostics with rsync |
| `sprod paths` | Locate installed configuration and template resources |

Each command accepts `--help`; use `sprod submit --help` for submission options.
The root `submit.py` remains a thin submission entry point after installation.
Former operational entry points under `scripts/` are removed. Keep active
campaigns on their original checkout until completion: generated jobs and cron
entries retain the old paths. See [migration of active campaigns](docs/training-continuation.md#migrating-to-the-packaged-cli).

## Configuration and storage

Use dated configurations for reproducible production. Inference `latest`
composes the newest eligible component fragments; it is not a fixed release.
Conversion `latest` selects the newest complete canonical conversion bundle.
Training uses explicit dated recipes.

`sprod` resolves packaged resources automatically. For external SPINE commands,
expose the configuration search path with:

```bash
source "$(sprod paths)/configure.sh"
```

Downloaded weights use `SPINE_CACHE_DIR` when set, otherwise
`$XDG_CACHE_HOME/spine/weights` (default `~/.cache/spine/weights`). This download
cache is separate from pipeline event caches selected with `--cache-dir`.
Keep installed code, inputs, run directories, and controller state on storage
accessible to the relevant compute and controller hosts.

## Guides

- [Quick reference](QUICKREF.md)
- [Installation and environment lifecycle](docs/installation.md)
- [Runtime and environments](docs/runtime.md)
- [Submitting and monitoring jobs](docs/submission.md)
- [Configuration composition and modifiers](docs/configuration.md)
- [Training and validation](docs/training.md)
- [Pipeline submission and restart](docs/pipelines.md)
- [Training across allocations](docs/training-continuation.md)
- [Multi-node training](docs/multi-node-training.md)
- [Detector pipeline catalog](pipelines/README.md)
- [Inference configurations](config/infer/README.md), [model definitions](config/model/README.md), and [training recipes](config/train/README.md)
- [Development](docs/development.md) and [cluster smoke tests](tests/README.md)

Report problems through [GitHub issues](https://github.com/DeepLearnPhysics/spine-prod/issues).
See [SPINE](https://github.com/DeepLearnPhysics/spine) for reconstruction documentation
and [spine-db](https://github.com/DeepLearnPhysics/spine-db) for production metadata tooling.
