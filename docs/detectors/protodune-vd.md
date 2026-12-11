# Summary of ProtoDUNE-VD full chain configurations and their characteristics

The configurations below are for ProtoDUNE-VD datasets. This summary is divided by training/validation dataset and configuration version.

## Configuration Structure

All ProtoDUNE-VD configs use a **hierarchical YAML include system** with composable components:

### Main Configurations
- **`full_chain_261209.yaml`**: December 2026, latest ProtoDUNE-VD full chain config
- **`full_chain_260128.yaml`**: January 2026, previous ProtoDUNE-VD full chain config
- **`full_chain_260118.yaml`**: January 2026, main ProtoDUNE-VD full chain config

### Component Structure
Each main config includes modular YAML files:

**Base Components:**
- **`base/base_260118.yaml`**: Geometry and base settings (Jan 2026)
- **`base/base_common.yaml`**: Common base configuration

**IO Components:**
- **`io/io_260118.yaml`**: IO configuration (Jan 2026)
- **`io/io_common.yaml`**: Common IO settings

**Model Components:**
- **`model/model_260118.yaml`**: Jan 2026 weights and model settings
- **`model/model_260128.yaml`**: Jan 2026 (v2) weights and model settings
- **`model/model_261209.yaml`**: Dec 2026 weights on the `261014` model, six-class PID
- **`model/model_common.yaml`**: Historical common model fragment
- **`config/model/protodune-vd/`**: Dated components shared with training and cache producers

**Post-processing Components:**
- **`post/post_261209.yaml`**: Post-processing for upstream-calibrated charge (Dec 2026)
- **`post/post_260128.yaml`**: Post-processing configuration (Jan 2026)
- **`post/post_260118.yaml`**: Post-processing configuration (Jan 2026)
- **`post/post_common.yaml`**: Common post-processing settings

### Modifiers
Located in `modifier/` subdirectories:
- **`data/mod_data_260118.yaml`**: Data-only mode (no truth labels)
- **`lite/mod_lite_260118.yaml`**: Lite mode (reduced output)

### Legacy Configs
No archived legacy configurations are present in this directory.

## Configurations for MPV/MPR v1

### December 9th 2026

```shell
full_chain_261209.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction), `261014` model
  - Charge calibrated in the chain before segmentation (gain 200 e-/ADC, the
    inverse of the VD MC calorimetry constant); post-processing applies no
    additional gain (released form of `post/candidate/post_261014.yaml`)
  - Six-class interaction PID head (photon, electron, muon, pion, proton, kaon)
  - Weights: `protodune-vd_snapshot_261209.ckpt`, all six components newly
    trained on the ProtoDUNE-VD MPV/MPR v1 sample with the `261014` model

Validation on ProtoDUNE-VD data (runs 39324 and 39350):
  - MIP muon dE/dx MPV in 4 cm segments: 1.95 MeV/cm, consistent with the
    Landau-Vavilov expectation (1.84-1.99 MeV/cm) to about 3%
  - Michel spectrum edge at the 52.8 MeV endpoint

Known issue(s):
  - Recombination uses a single MIP factor for all voxels, so high dE/dx
    (e.g. Bragg peaks) is under-corrected
  - Showers can be fragmented into several photon candidates on data

## Configurations for MPV/MPR v00

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/pdune/sim/vd/mpvmpr_v0/train_file_list.txt`
- Test set: `/sdf/data/neutrino/pdune/sim/vd/mpvmpr_v0/test_file_list.txt`

Known issue(s):
  - Poorly tuned ghost labeling
  - No charged kaon in the sample

### January 28th 2026

```shell
full_chain_260128.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Modular YAML structure with base/io/model/post components

Known issue(s):
  - No charged kaon in the training sample

### January 18th 2026

```shell
full_chain_260118.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Modular YAML structure with base/io/model/post components

Known issue(s):
  - PID + primary classification not trained correctly. The MPV filter
    was trained without passing neutrino_mpv to identify MPV interactions
    (in this case single beam-like particles)
  - No charged kaon in the training sample

*For more details on each component, see the corresponding YAML files in the subdirectories.*

## Staged training

Both released configurations have matching pipelines under `pipelines/protodune-vd/`.
They train learned deghosting and the five downstream components, export one
checkpoint, and evaluate it with the corresponding released post-processing.
The deployed inference models and checkpoints retain their original behavior.
See [the pipeline catalog](../pipeline-catalog.md) for resource settings and launch usage.

The `post/candidate/post_261014.yaml` block uses charge calibrated upstream and
applies no additional gain. The `261014` training evaluator uses this block;
it remains outside automatic `latest` selection until the model is released.
