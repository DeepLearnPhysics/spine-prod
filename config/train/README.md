# SPINE Training Configurations

This directory contains training configurations for SPINE models used across various LArTPC (Liquid Argon Time Projection Chamber) detectors.

## Purpose

The configurations in this directory are used to:
- Train SPINE models (UResNet, PPN, gSPICE, GrapPAs) on detector-specific datasets
- Document training hyperparameters and model architectures
- Maintain reproducible training recipes for each production model
- Track model evolution and improvements across training iterations

## Available Configurations

Maintained detector recipes cover `generic`, `2x2`, `nd-lar`, `sbnd`, `icarus`,
`protodune-sp`, `protodune-hd`, `protodune-vd`, `dune-hd-10kt-1x2x6`, and
`dune-vd-10kt-1x8x6`. See the [pipeline catalog](../../pipelines/README.md) for
revision-specific defaults and datasets. ProtoDUNE-HD uses the ProtoDUNE-SP
recipe defaults and requires user-supplied dataset lists.

The HD `261022` and VD `261117` recipes produced the released `261130` inference
models. Those runs used HD MPV/MPR v3 and VD MPV/MPR v0 respectively, each with a
50/50 balance of CC-like and NC-like MPV events. Pipeline dates identify reusable
recipes; deployed checkpoint dates identify trained model releases.

ND-LAr additionally retains standalone `250806` overlay-training recipes.
Those recipes are intentionally not presented as an aligned stage-cache
pipeline: stochastic event overlay changes event identity at collation time and
therefore cannot publish one cache entry per source event. The `240819` ND-LAr
inference revision is a 2x2-checkpoint debug deployment and likewise is not
represented as an ND-LAr training production.

## Configuration Structure

Training configurations typically include:

- **Training datasets**: File lists and data locations
- **Model architecture**: Network structure and parameters
- **Loss functions**: Class weights and loss configurations
- **Training parameters**: Learning rates, batch sizes, epochs
- **Augmentation**: Data augmentation strategies
- **Validation**: Validation datasets and metrics

SPINE uses a top-level `train` block and an optional sibling
`validation` block. Integrated validation at checkpoint boundaries is
recommended for new training productions because it records the validation
metrics with the training process and supports early stopping and stable best
checkpoints.

## Versioning and Reproducibility

Each model directory contains a SPINE-schema training fragment such as
`base_v1.yaml` and immutable dated runnable bundles such as
`train_240718.yaml`. The runnable bundle pins the detector model revision under `config/model/`; component revisions may have different dates; production submissions must use the dated
path rather than a mutable `latest` alias. Each recipe should document the
setup used to produce its corresponding weights and link those weights to the
appropriate configuration under `config/infer/`.

Sister training bundles are added only when the component model actually
changes between inference revisions. Generic UResNet, shower GrapPA, and track
GrapPA each have one bundle because their models did not change between the
`240718` and `240805` full-chain releases. UResNet-PPN, Graph-SPICE, and
interaction GrapPA have one for each revision. Each GrapPA stage also has a
`260828` benchmark that tracks SPINE's current standalone example rather than
a historical generic full-chain release.

## Usage

Training configurations are submitted as persistent named runs:

```bash
# Basic training
sprod -c train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /path/to/experiments/uresnet/default \
  --source-list /path/to/train_file_list.txt \
  --val-source-list /path/to/validation_file_list.txt

# --gpus controls both scheduler allocation and SPINE world size. An explicit
# --world-size is accepted only when it matches the allocated GPU count.

# Multi-GPU training
sprod -c train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /path/to/experiments/uresnet/default \
  --gpus 4 \
  --source-list /path/to/train_file_list.txt \
  --val-source-list /path/to/validation_file_list.txt

# Strictly resume complete training state from the latest checkpoint
sprod -c train/generic/uresnet/train_240718.yaml \
  --stage train --run-dir /path/to/experiments/uresnet/default --resume
```

spine-prod selects the latest numeric checkpoint, verifies its SPINE
checksum sidecar when present, and forwards SPINE's explicit `--resume` flag.
Legacy checkpoints without checksum sidecars remain supported. Use
`--resume-from RUN_DIR/weights/snapshot-N.ckpt` for an intentional rollback.

For an alternate dataset or a legacy training without integrated validation,
run standalone incremental validation against the same run directory:

```bash
sprod -c /path/to/validation.yaml \
  --stage validation --run-dir /path/to/experiments/uresnet/default
```

## Model Weights

Trained model weights are stored separately and referenced in the corresponding `infer/<detector>/model/` configurations. Training configurations document:
- Training dataset versions (e.g., MPV/MPR v02, v03, v04)
- Training infrastructure (e.g., Polaris, SDF)
- Training duration and convergence metrics
- Links to weight storage locations

Refer to the checked-in configuration files for detector-specific training details and dataset information.

SBND recipes under `sbnd/` cover every maintained model revision. The complete
filter/train/cache/export/evaluate/report workflows and the dataset mapping from
the SBND inference README are documented in
[`pipelines/README.md`](../../pipelines/README.md#sbnd-staged-pipelines).

ICARUS training bundles cover all 12 deployed average/collection-charge models
and the additional `co_261106` candidate. Training, cache production, and evaluation use cryoE-only MC inputs. Cached
training preserves the same unsplit event domain and raw-to-cached graph indices.
Candidate-only interaction supervision adds orientation and overlap-aware target
selection; historical objectives remain pinned. Optional detector reflection and
lattice modifiers are disabled by default. See the [pipeline catalog](../../pipelines/README.md) for the
staged workflow, datasets, calibration requirements, and starting resource limits.
