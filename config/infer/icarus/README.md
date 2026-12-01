# Summary of ICARUS full chain configurations and their characteristics

The configurations below have been trained on ICARUS MPV/MPR datasets. This summary is divided by training/validation dataset.

## Data calibration and private inputs

The `data` and `transp` modifiers use the public `v10_06_03` calibration
databases under `$ICARUS_DATA_DIR` (configured to CVMFS by `configure.sh`).
Submit container jobs with `--cvmfs` to expose these files. These modifiers
preserve their existing gain and recombination settings.

The trigger CSV and unblinded-event list are private and are not distributed
with this repository or on CVMFS. `configure.sh` supplies these S3DF defaults:

```bash
ICARUS_TRIGGER_FILE=/sdf/data/neutrino/icarus/trigger/trigger_04032026.csv
ICARUS_UNBLINDING_FILE=/sdf/data/neutrino/icarus/db/blinding/unblinded_event_list_run2_all.txt
```

Override either path before sourcing `configure.sh` or submitting a job:

```bash
export ICARUS_TRIGGER_FILE=/path/to/your/trigger.csv
export ICARUS_UNBLINDING_FILE=/path/to/your/unblinded_event_list.txt
```

The `data` modifier uses the trigger file; `unblind` uses the event list.
Select files appropriate to the sample and run period. Explicit overrides
are preserved when `configure.sh` is sourced again. Each file must be readable
on the compute node and mounted inside the container. With Singularity or
Apptainer, add its directory to `--bind-paths` if it is outside the standard
site mounts. No private files are downloaded automatically.

## Directory Structure

The ICARUS configurations now follow a modular structure where each full chain configuration is built from reusable components:

- **`base/`**: Common base configurations including detector geometry and builder settings
- **`io/`**: Input/output configurations defining data schema and dataset parameters
- **`model/`**: Model architecture and weights paths for different training iterations
- **`modifier/`**: Configuration modifiers that transform base configs (e.g., data-only mode)
- **`post/`**: Post-processing configurations including flash matching and analysis modules
- **`legacy/`**: Archived configurations for backward compatibility

Each top-level configuration file (e.g., `full_chain_co_250625.yaml`) includes the appropriate modular components to build the complete chain. This structure makes it easier to:
- Mix and match components from different versions
- Update individual parts without duplicating settings
- Maintain consistency across similar configurations

### Configuration Composition

Features that previously required separate config files (e.g., `*_data_*`, `*_lite_*`, `*_numi_*`) are now handled through:

1. **Modifiers** in the `modifier/` directory selected according to the base configuration’s compatibility metadata
2. **CLI composition** with `--apply-mods` when running inference
3. **Include statements** that compose functionality from different modules

For example:
- Data-only mode (no truth labels): Apply `modifier/data/mod_data_*.yaml` or use `--apply-mods data`
- Lite output: Use `--apply-mods lite`
- NuMI beam window: Use `--apply-mods numi`
- Single cryostat: Use `--apply-mods single`
- Calibration variations: Use the `4ms`, `8ms`, or `transp` modifiers

Legacy `.yaml` files have been moved to the `legacy/` directory.

## Configurations for MPV/MPR v05

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v5/train_file_list.txt`
- Test set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v5/test_file_list.txt`

This dataset is composed in equal fractions of events generated with the simulation central value
and events generated with the omni-detector simulation pipeline (varies lifetime, gain, noise, etc.)

### May 1st 2026

```shell
full_chain_co_260501.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

Changes:
  - Same configuration as 260410, transfer trained with the appropriate calibration constants
  - Adjusted shower energy fudge factor recomputed for this configuration

### April 10th 2026

```shell
full_chain_co_260410.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

Changes:
  - Same configuration as 260306, fixed the calibration constants

### March 6th 2026

```shell
full_chain_co_260306.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

Changes:
  - Same configuration as 260212, new training sample


## Configurations for MPV/MPR v04

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v4/train_file_list.txt`
- Test set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v4/test_file_list.txt`

This dataset is a superset of v03, with the addition of samples with different
electron lifetimes (4 ms and 8 ms) to match what was recorded during ICARUS run 2.

### March 25th 2026

```shell
full_chain_co_260325.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

Changes:
  - Also transfer trained the shower/track GrapPAs with the feature engineering fix

### February 12th 2026

```shell
full_chain_co_260212.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

Changes:
  - Transfer trained the full chain with the corrected GrapPA direction + dE/dx feature engineering

### June 25th 2025 

```shell
full_chain_co_250625.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

**Note:** Legacy `.yaml` files with all naming variations are in `legacy/`. Features like data-only mode, lite output, NuMI beam windows, single cryostat processing, calibration variations, low batch size, and unblind mode are now handled through modular composition and CLI options.

Changes:
  - Weights trained on a mixture of lifetimes (3, 4 and 8 ms)
  - Multiple shower quality cuts added (for nue analysis)
    - Cut on Michel KE of 100 MeV (anything above that is not a Michel)
    - Shower start merge (merge start with track stubs, if present)
    - Shower start point correction (based on vertex distance)
    - Exclude EM activity from containment checks
    - 50 MeV visibility threshold on electron showers (for topology)
    - Compute start dE/dx
    - Compute start straightness
    - Compute particle spread
    - Compute EM shower conversion distance
  - Use true energy depositions (SED) for the containment check
  - Use the vertex to update the track orientations (fix track flipping)


## Configurations for MPV/MPR v03

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v3/train_file_list.txt`
- Test set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v3/test_file_list.txt`

### March 3rd 2025 

```shell
full_chain_co_250303.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available
  - Calibration variations supported (4ms/8ms lifetimes, YZ transparency)

**Note:** Legacy `.yaml` files with all naming variations are in `legacy/`. Features like data-only mode, lite output, NuMI beam windows, single cryostat processing, calibration variations, and unblind mode are now handled through modular composition and CLI options.

Known issue(s):
  - Moved all calibrations upstream of the full chain (for the better!)
  - No other known issue

### January 15th 2025 

```shell
full_chain_250115.yaml
full_chain_co_250115.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available

**Note:** Legacy `.yaml` files with all naming variations are in `legacy/`. Features like data-only mode, lite output, NuMI beam windows, single cryostat processing, and unblind mode are now handled through modular composition and CLI options.

Known issue(s):
  - Resolves the issue with the first induction plane gain
  - Uses correct calibration constant (courtesy of Lane Kashur)
  - No other known issue


## Configurations for MPV/MPR v02

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v2/train_file_list.txt`
- Test set: `/sdf/data/neutrino/icarus/sim/mpvmpr_v2/test_file_list.txt`

### August 12th 2024

```shell
full_chain_240812.yaml
full_chain_co_240812.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - Collection charge configurations available

**Note:** Legacy `.yaml` files with all naming variations are in `legacy/`. Features like data-only mode, NuMI beam windows, and single cryostat processing are now handled through modular composition and CLI options.

Known issue(s):
  - Resolves the issue with the PPN target in the previous set of weights
  - Removed PPN-based end point predictions
  - The signal gain on the first induction plane is wrong (`_fitFR` fcl file)
  - No other known issue

### July 19th 2024

```shell
full_chain_240719.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with all naming variations are in `legacy/`. Features like data-only mode, NuMI beam windows, and single cryostat processing are now handled through modular composition and CLI options.

Known issue(s):
  - The shower start point prediction of electron showers is problematic due to the way PPN labeling is trained

## Shared models and staged retraining

Inference wrappers now obtain their architecture and objectives from
`config/model/icarus/`. All 12 released inference configurations retain their
resolved behavior, including historical input-product choices, calibration,
checkpoint hashes, and post-processing. The August 2024 collection-only input
selection lives in `io/io_co_240812.yaml`.

Matching staged pipelines are available under `pipelines/icarus/`. The additional
`full_chain_co_261106.yaml` training candidate starts from the May 2026 model and
MPV/MPR v5 dataset, with current interaction-target policies and orientation
supervision. It does not replace the released `full_chain_co_260501.yaml` selected
by `latest`. See [the pipeline catalog](../../../pipelines/README.md) for datasets, cryostat/index handling,
resource starting points, optional augmentation, and the calibration environment.
