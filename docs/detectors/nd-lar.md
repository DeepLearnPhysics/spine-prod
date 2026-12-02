# Summary of ND-LAr full chain configurations and their characteristics

The configurations below have been trained on ND-LAr MPV/MPR datasets. This summary is divided by training/validation dataset.

## Configuration Structure

All ND-LAr configs now use a **hierarchical YAML include system** with composable components:

### Main Configurations
- **`full_chain_240819.yaml`**: Frankenstein version using 2x2 weights (benchmarking only)
- **`full_chain_250505.yaml`**: May 2025 with MPV/MPR v00 weights
- **`full_chain_250515.yaml`**: May 2025 with updated fiducial and edge lengths
- **`full_chain_250806.yaml`**: August 2025 trained on overlays
- **`full_chain_260310.yaml`**: March 2026 with MPV/MPR v01 weights
- **`full_chain_260409.yaml`**: April 2026 with longer-trained MPV/MPR v01 weights
- **`full_chain_261125.yaml`**: November 2026 production weights trained on MPV/MPR v02

### Component Structure
Each main config includes modular YAML files:

**Base Components:**
- **`base/base_240819.yaml`**: Geometry and base settings
- **`base/base_common.yaml`**: Common base configuration

**IO Components:**
- **`io/io_240819.yaml`**: IO configuration
- **`io/io_common.yaml`**: Common IO settings
- **`io/dataset_common.yaml`**: Reusable LArCV dataset schema

**Model Components:**
- **`model/model_240819.yaml`**: 2x2 weights (debug/benchmark only)
- **`model/model_250505.yaml`**: May 5 2025 ND-LAr weights (v0)
- **`model/model_250515.yaml`**: May 15 2025 ND-LAr weights (v0)
- **`model/model_250806.yaml`**: August 6 2025 ND-LAr weights (v0, overlay training)
- **`model/model_260310.yaml`**: March 10 2026 ND-LAr weights (v1)
- **`model/model_260409.yaml`**: April 9 2026 ND-LAr weights (v1, longer training)
- **`model/model_261125.yaml`**: November 25 2026 ND-LAr weights (v02, recipe 260924)
- **`../../model/nd-lar/`**: Canonical dated model compositions shared with
  training, caching, and evaluation

**Post-processing Components:**
- **`post/post_240819.yaml`**: Post-processing configuration
- **`post/post_common.yaml`**: Common post-processing settings

### Modifiers
Located in `modifier/` subdirectories:
- **`data/mod_data_240819.yaml`**: Data-only mode (no truth labels)
- **`ovl/mod_ovl_240819.yaml`**: Overlay mode (4x spills)
- **`joint/mod_joint_240819.yaml`**: Overlay independent primary/secondary datasets
- **`lite/mod_lite_240819.yaml`**: Lite mode (reduced output)
- **`single/mod_single_240819.yaml`**: Switch to single-module mode

The `joint` modifier leaves both source paths unset. Supply them as independent
target-qualified inputs; the primary source controls traversal and scheduler
splitting, while every task sees the complete secondary source:

```bash
sprod --config infer/nd-lar/latest --apply-mods joint \
  --source-list primary=primary.txt secondary=secondary.txt \
  --files-per-task 1
```

### Legacy Configs
Old legacy top-level configs moved to `legacy/` directory for backward compatibility


## Configurations for MPV/MPR v02

### November 25th 2026

Use `infer/nd-lar/full_chain_261125.yaml` for the production model trained with
`pipelines/nd-lar/full_chain_260924.yaml`. The release date follows the checkpoint,
while the training recipe retains its original revision.

MPV/MPR v02 comes from production **`SPINE_train_ND_2610`**, the first
production to include an implementation of far-field effects. Some tuning
details still need to be addressed, so this model inherits those simulation
limitations. A future production configuration is planned with weights trained
on MPV/MPR v3, which addresses those tuning issues; that model is not yet
included here.

Training used these dataset-list overrides:

- Training: `/sdf/data/neutrino/ndlar/sim/mpvmpr_v02/train_file_list.txt`
- Validation: `/sdf/data/neutrino/ndlar/sim/mpvmpr_v02/test_file_list.txt`

The model uses the canonical 260924 composition, including overlap-aware
interaction supervision, with the pipeline's existing geometry, IO, calibration,
and post-processing. The public `nd-lar_snapshot_261125.ckpt` download is pinned
by SHA-256. These dataset paths document training provenance; inference does not
require access to them.

```bash
sprod --config infer/nd-lar/full_chain_261125.yaml \
  --source-list files.txt --dry-run
```

For MPV/MPR inputs, add `--apply-mods mpvmpr` to interpret generator truth
without neutrino objects. For detector data, use `--apply-mods data` instead.
As with the earlier ND-LAr production chains, flash matching is not configured.


## Configurations for MPV/MPR v01

These configurations have been trained on the second MPV/MPR simulation produced in the ND-LAr geometry.

Fixes issues:
- Near-field induction added
- KE coverage for electrons and protons now adequate for LBNF
- Pile-up not increased but high KE range gives adequate occupancy

Known issues with the simulation:
  - No far-field induction modeling

### April 9th 2026

```shell
full_chain_260409.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Trained on overlay data (4x spills)
  - Modular YAML structure with base/io/model/post components
  - Modifiers available in `modifier/` for overlay and lite modes

Known issues:
  - No flash matching

Changes from March 10th:
  - Transfer trained much longer (now appropriate)

### March 10th 2026

```shell
full_chain_260310.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Trained on overlay data (4x spills)
  - Modular YAML structure with base/io/model/post components
  - Modifiers available in `modifier/` for overlay and lite modes

Known issues:
  - No flash matching
  - Transfer trained for little time (~1 week)


## Configurations for MPV/MPR v00

These configurations have been trained on the first MPV/MPR simulation produced in the ND-LAr geometry.

Known issues with the simulation:
  - Idealized simulation (almost no induction)
  - Wrong KE range produced for protons (and possibly electrons)
  - Unrealistically low pile-up (interaction multiplicity)

### August 6th 2025

```shell
full_chain_250806.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Trained on overlay data (4x spills)
  - Modular YAML structure with base/io/model/post components
  - Modifiers available in `modifier/` for overlay and lite modes

Known issues:
  - No flash matching

Changes from May 15th:
  - Trained on overlay samples (multiple interactions per readout window)

### May 15th 2025

```shell
full_chain_250515.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Improved configuration with updated fiducial and edge lengths
  - Modular YAML structure with base/io/model/post components
  - Modifiers available in `modifier/` for overlay and lite modes

Known issues:
  - No flash matching

Changes from May 5th:
  - Changed fiducial definition (10 cm from module boundaries now)
  - Relaxed maximum edge lengths in the GrapPAs

### May 5th 2025

```shell
full_chain_250505.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - First ND-LAr trained weights (MPV/MPR v00)
  - Modular YAML structure with base/io/model/post components
  - Modifiers available in `modifier/` for overlay and lite modes

Known issues:
  - No flash matching


## Frankenstein configurations

These configurations have been trained using 2x2 weights and are not expected to work properly. These configurations are to be exclusively used to benchmark SPINE's resource usage at ND-LAr but are not to be used to benchmark reconstruction performance or produce physics results.

### August 19th 2024

```shell
full_chain_240819.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Uses 2x2 weights for initial testing/benchmarking
  - Modular YAML structure with base/io/model/post components

Known issue(s):
  - This set of weights is not appropriate for ND-LAr but will run (as a test)
  - No flash matching
