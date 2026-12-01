# DUNE-HD 10 kt module 1x2x6 inference configurations

**NOTE: These configurations use a modular YAML include system. See the "Configuration Structure" section below for details.**

The configurations below are for DUNE-HD 10 kt module 1x2x6 datasets. This summary is divided by training/validation dataset and configuration version.

## Configuration Structure

All DUNE-HD 10 kt module 1x2x6 configurations use a **hierarchical YAML include system** with composable components:

### Main Configurations
- **`full_chain_261130.yaml`**: November 2026 release (261022 training recipe), trained on HD MPV/MPR v3, with corrected upstream calibration and public full-chain weights.
- **`full_chain_260626.yaml`**: June 2026, previous DUNE-HD 10 kt module 1x2x6 full-chain configuration
- **`full_chain_260510.yaml`**: May 2026, previous DUNE-HD 10 kt module 1x2x6 full-chain configuration
- **`full_chain_260202.yaml`**: February 2026, older DUNE-HD 10 kt module 1x2x6 full-chain configuration

### Component Structure
Each main config includes modular YAML files:

**Base Components:**
- **`base/base_260202.yaml`**: Geometry and base settings (Feb 2026)
- **`base/base_common.yaml`**: Common base configuration

**IO Components:**
- **`io/io_260202.yaml`**: IO configuration (Feb 2026)
- **`io/io_common.yaml`**: Common IO settings

**Model Components:**
- **`model/model_260510.yaml`**: May 2026 weights and model settings
- **`model/model_260202.yaml`**: Feb 2026 weights and model settings
- **`model/model_common.yaml`**: Common model architecture

**Post-processing Components:**
- **`post/post_260626.yaml`**: Post-processing configuration (June 2026)
- **`post/post_260202.yaml`**: Post-processing configuration (Feb 2026)
- **`post/post_common.yaml`**: Common post-processing settings

### Modifiers
Located in `modifier/` subdirectories:
- **`data/mod_data_260202.yaml`**: Data-only mode (no truth labels)
- **`lite/mod_lite_260202.yaml`**: Lite mode (reduced output)

### Legacy Configs
No legacy configs are present in this directory. Add legacy YAML configs to a `legacy/` subdirectory if needed for backward compatibility.

## Configurations for MPV/MPR v01

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/dune/sim/mpvmpr_v1/train_file_list.txt`
- Test set: `/sdf/data/neutrino/dune/sim/mpvmpr_v1/test_file_list.txt`

This training set has a set of better-tuned ghost labels.

## June 26th 2026

```shell
full_chain_260626.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Modular YAML structure with base/io/model/post components
  - Uses the May 2026 model weights with updated June 2026 post-processing

Changes:
  - Removed Michel maximum KE cut
  - Patch incorrect calibration gain value in post-processing

## May 10th 2026

```shell
full_chain_260510.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Modular YAML structure with base/io/model/post components

Changes:
  - Fixed the drift velocity issue
  - Trained much longer


## Configurations for MPV/MPR v00

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/dune/sim/mpvmpr_v0/train_file_list.txt`
- Test set: `/sdf/data/neutrino/dune/sim/mpvmpr_v0/test_file_list.txt`

Known issue(s):
  - Poorly tuned ghost labeling

## February 2nd 2026

```shell
full_chain_260202.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Modular YAML structure with base/io/model/post components

Known issue(s):
  - Undertrained (deghosting + transfer) in order to converge for the workshop
  - Mistake in the drift velocity, which is set x10 too large (undercorrecting for lifetime)

*For more details on each component, see the corresponding YAML files in the subdirectories.*

## Production release 261130

Use `infer/dune-hd-10kt-1x2x6/full_chain_261130.yaml` for the November 30, 2026 model.
It downloads the public checkpoint with SHA-256 verification and uses the model,
geometry and upstream calibration from training recipe `261022`.

Training dataset: **DUNE-HD MPV/MPR v3**.
The MPV component balances **CC-like and NC-like events 50/50**. This describes
the MPV topology mix, not the ratio of MPV to MPR events.

The release date identifies the trained weights; the training recipe retains its
original date so it can be reused for later datasets and releases.
