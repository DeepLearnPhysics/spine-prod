# SPINE Production Inference Configurations

This directory contains production inference configurations for processing real data and simulation from various LArTPC (Liquid Argon Time Projection Chamber) detectors using SPINE.

## Purpose

The configurations in this directory are used to:
- Process detector data with trained SPINE models for physics analysis
- Apply full reconstruction chains (UResNet, PPN, gSPICE, GrapPAs) to LArTPC events
- Generate standardized outputs for physics analyses across multiple experiments
- Provide reproducible, version-controlled production settings

## Supported Detectors

Each subdirectory contains detector-specific configurations:

- **`2x2/`**: 2x2 demonstrator detector configurations
- **`dune-hd-10kt-1x2x6/`**: DUNE-HD 10 kt module 1x2x6 configurations
- **`dune-vd-10kt-1x8x6/`**: DUNE-VD 10 kt production model trained on MPV/MPR v0
- **`generic/`**: Generic detector configurations for testing and development
- **`icarus/`**: ICARUS detector configurations
- **`nd-lar/`**: DUNE Near Detector Liquid Argon (ND-LAr) configurations
- **`protodune-sp/`**: ProtoDUNE single-phase configurations
- **`protodune-vd/`**: ProtoDUNE vertical-drift configurations
- **`sbnd/`**: Short-Baseline Near Detector (SBND) configurations

## Configuration Structure

Detector configurations use these component directories where applicable:

- **`base/`**: Detector geometry and base builder configurations
- **`io/`**: Input/output schemas and dataset definitions
- **`model/`**: Deployed weights and references to canonical definitions under `config/model/`
- **`modifier/`**: Configuration modifiers (e.g., data-only mode)
- **`post/`**: Post-processing including flash matching and analysis tools
- **`legacy/`**: Archived configurations for backward compatibility

Top-level configuration files (e.g., `full_chain_YYMMDD.yaml`) compose these modules into complete reconstruction chains. Detector-independent utility configurations, such as `common/litify.yaml`, live under `common/`. LArCV-to-SPINE truth conversion bundles live separately under `config/convert/`.

## Metadata Contract

SPINE configuration metadata uses the top-level `__meta__` block:

- Reusable `*_common.yaml` files declare `kind: fragment`.
- Versioned files under `modifier/` declare `kind: mod` and include modifier identity and version metadata.
- Standalone detector-independent configurations such as `common/litify.yaml` declare `kind: bundle`.

This distinction allows SPINE to identify reusable fragments, validate modifier composition, and avoid treating partial configurations as standalone bundles.

## Versioning and Reproducibility

Configurations are versioned by date (YYMMDD format) to ensure reproducibility:
- Each version corresponds to specific model weights and processing parameters
- Legacy configurations are preserved in `legacy/` directories
- Version history and changes are documented in detector-specific README files

## Usage

Configurations are used with the SPINE inference framework:

```bash
# Basic usage
sprod -c infer/<detector>/<config_file>.yaml -s <input_file>

# With modifiers (data-only mode, lite output, etc.)
sprod -c infer/<detector>/<config_file>.yaml -s <input_file> --apply-mods data lite

# Overlay independent MC sources with any detector configuration
sprod -c infer/<detector>/latest --apply-mods joint \
  --source-list primary=primary.txt secondary=secondary.txt

# Pair source-list files by position, stopping at the shorter list
sprod -c infer/<detector>/latest --apply-mods joint \
  --source-list primary=primary.txt secondary=secondary.txt \
  --joint-file-mode paired --files-per-task 1
```

The MC-only `joint` modifier is available for every supported detector. The
primary source controls traversal and scheduler splitting; each task receives
the complete secondary source. Products without safe overlay semantics, such
as run metadata, triggers, optical flashes, and CRT hits, are omitted where
present.

By default, each scheduler task receives the complete secondary file list. With
`--joint-file-mode paired`, primary and secondary files are paired in source-list
order, both lists are truncated to the shorter length (and to `--num-files` when
provided), and corresponding indexes are partitioned together. Use
`--files-per-task 1` to isolate each file pair in its own task.

Joint modifiers disable SPINE's per-input `split_output` mode because an overlaid
event carries both primary and secondary file provenance. Scheduler tasks instead
write one output file into their spine-prod-managed output directory.

Refer to individual detector README files for detector-specific details, training datasets, and version-specific changes.
