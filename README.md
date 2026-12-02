# SPINE Production System

[![CI](https://github.com/DeepLearnPhysics/spine-prod/actions/workflows/ci.yml/badge.svg)](https://github.com/DeepLearnPhysics/spine-prod/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/DeepLearnPhysics/spine-prod/branch/main/graph/badge.svg)](https://codecov.io/gh/DeepLearnPhysics/spine-prod)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/downloads/)

A production system for running [SPINE](https://github.com/DeepLearnPhysics/SPINE) (Scalable Particle Imaging with Neural Embeddings) reconstruction on HPC clusters with SLURM- and PBS-based batch systems.

## Install

Use Python **3.10–3.13** on the submission host. Select that interpreter before
installation; sourcing `configure.sh` does not activate a Python environment.

For a published release:

```bash
python3 -m venv /shared/path/to/spine-prod-env
source /shared/path/to/spine-prod-env/bin/activate
python -m pip install spine-prod
sprod --help
```

After setup, each new submission shell only needs activation and your `sprod`
command (load the same site Python module first, if required):

```bash
source /shared/path/to/spine-prod-env/bin/activate
sprod --help
```

Reuse this environment; there is no need to reinstall or source `configure.sh`
for ordinary submissions.

**Release setup is being prepared:** until the first PyPI upload, install the
reviewed checkout with `python -m pip install /path/to/spine-prod`. Developers
can use `python -m pip install -e .` for an editable checkout. Regular installs
bundle configurations, pipelines, templates, and runtime defaults.
`python -m spine_prod` is equivalent to `sprod`.

See the [documentation home](https://spine-prod.readthedocs.io/latest/) and
[site installation guide](https://spine-prod.readthedocs.io/latest/installation.html).
Maintainer publishing and hosting setup is described in the
[release guide](https://spine-prod.readthedocs.io/latest/releasing.html).

Submission uses the configured SPINE container; installing the full SPINE GPU
stack on the login node is unnecessary. Preloading assets and development tests
need SPINE's configuration API on the host. The default runtime version lives in
[`DEFAULT_SPINE_VERSION`](https://github.com/DeepLearnPhysics/spine-prod/blob/main/DEFAULT_SPINE_VERSION); see [runtime setup](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/runtime.md)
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
assumptions are documented in the [pipeline catalog](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/pipeline-catalog.md).
Add `--site nersc` to map resources and enable bounded training allocations;
NERSC also requires `--continuation-dir` on Scratch. See the
[continuation guide](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/training-continuation.md) before starting a campaign.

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
entries retain the old paths. See [migration of active campaigns](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/training-continuation.md#migrating-to-the-packaged-cli).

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

- [Quick reference](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/quick-reference.md)
- [Installation and environment lifecycle](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/installation.md)
- [Runtime and environments](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/runtime.md)
- [Submitting and monitoring jobs](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/submission.md)
- [Configuration composition and modifiers](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/configuration.md)
- [Training and validation](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/training.md)
- [Pipeline submission and restart](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/pipelines.md)
- [Training across allocations](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/training-continuation.md)
- [Multi-node training](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/multi-node-training.md)
- [Detector pipeline catalog](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/pipeline-catalog.md)
- [Inference configurations](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/inference.md), [model definitions](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/models.md), and [training recipes](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/training-recipes.md)
- [Development](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/development.md) and [cluster smoke tests](https://github.com/DeepLearnPhysics/spine-prod/blob/main/docs/testing.md)

Report problems through [GitHub issues](https://github.com/DeepLearnPhysics/spine-prod/issues).
See [SPINE](https://github.com/DeepLearnPhysics/spine) for reconstruction documentation
and [spine-db](https://github.com/DeepLearnPhysics/spine-db) for production metadata tooling.

Licensed under the [MIT license](https://github.com/DeepLearnPhysics/spine-prod/blob/main/LICENSE).
