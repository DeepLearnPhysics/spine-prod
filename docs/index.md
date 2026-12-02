# spine-prod

Submit SPINE reconstruction and training jobs, manage staged pipelines, and
continue training across HPC allocations with the `sprod` command.
The submission environment stays small; reconstruction runs in the SPINE image.

Start with [installation](installation.md), then the [quick reference](quick-reference.md).
For a training campaign, read [pipeline operations](pipelines.md) and
[continuation](training-continuation.md). Detector assumptions, datasets,
calibration, and resource defaults are collected in the catalog and detector pages.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quick-reference
runtime
submission
```

```{toctree}
:maxdepth: 2
:caption: Workflows

configuration
training
pipelines
training-continuation
multi-node-training
commands
```

```{toctree}
:maxdepth: 2
:caption: Configurations and detectors

_generated/catalog
pipeline-catalog
inference
models
training-recipes
conversion
detectors/index
```

```{toctree}
:maxdepth: 2
:caption: Development and releases

development
architecture
testing
releasing
```
