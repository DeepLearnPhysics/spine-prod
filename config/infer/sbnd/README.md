# Summary of SBND full chain configurations and their characteristics

The configurations below have been trained on SBND MPV/MPR datasets. This summary is divided by training/validation dataset.

## Directory Structure

The SBND configurations now follow a modular structure where each full chain configuration is built from reusable components:

- **`base/`**: Common base configurations including detector geometry and builder settings
- **`io/`**: Input/output configurations defining data schema and dataset parameters
- **`model/`**: Model architecture and weights paths for different training iterations
- **`modifier/`**: Configuration modifiers that transform base configs (e.g., data-only mode)
- **`post/`**: Post-processing configurations including flash matching and analysis modules
- **`legacy/`**: Archived configurations for backward compatibility

Each top-level configuration file (e.g., `full_chain_co_250901.yaml`) includes the appropriate modular components to build the complete chain. This structure makes it easier to:
- Mix and match components from different versions
- Update individual parts without duplicating settings
- Maintain consistency across similar configurations

### Configuration Composition

Features that previously required separate config files (e.g., `*_data_*`) are now handled through:

1. **Modifiers** in the `modifier/` directory selected according to the base configuration’s compatibility metadata
2. **CLI composition** with `--apply-mods` when running inference
3. **Include statements** that compose functionality from different modules

For example:
- Data-only mode (no truth labels): Apply `modifier/data/mod_data_*.yaml` or use `--apply-mods data`
- Data matched to the 250901 simulation gain: Use `--apply-mods data_sim_gain:260910`
- Lite output: Use `--apply-mods lite`
- Transparency-map detector variation: Use `--apply-mods transp`

The May 2026 models apply calibration before semantic segmentation. Their
`data` modifier therefore configures the in-model lifetime and YZ corrections
from `SBND_DATA_DIR`; earlier data modifiers configure the post-processing
calibration stage instead. Modifier compatibility metadata prevents either
calibration style from being applied across this boundary.

The `data_sim_gain:260910` modifier is a deliberate alternative to the
standard 250901 data modifier. It scales data charge by `46.478 / 49.819`
before semantic segmentation, then uses the simulation gain for calorimetry.
It is restricted to the 250901 model and post-processing pair and therefore
does not become the default data modifier for newer configurations.

Legacy `.yaml` files have been moved to the `legacy/` directory.

### Pre-deghosting charge scale

`predeghost_scale:261005` inserts a separate calibration immediately before
deghosting. Its default factor is **1.03** (+3%). Set a different factor through a
named-stage override, for example **1.1**:

```shell
sprod --config infer/sbnd/full_chain_co_260521.yaml --source data.root \
  --apply-mods predeghost_scale:261005 \
  --set 'model.modules.chain.stages~={update: {name: predeghost_scale, changes: {config: {calibration: {stages: [{name: gain, gain: 1.1}]}}}}}'
```

This scales the first input feature (charge), leaving chi-squared and the
per-plane hit information unchanged. Deghosting uses the scaled input, then
charge rescaling reconstructs charge from the preserved hits and clears the
temporary calibration. Existing pre-segmentation calibration and post-processing
remain configured as before. The scale can change which points survive
deghosting and therefore affect subsequent reconstruction indirectly.

The modifier supports both data and simulation and can be combined with `data`,
`data_sim_gain`, or the existing detector variations. It does not move or replace
their pre-segmentation calibration.

Use the default SPINE release recorded in `DEFAULT_SPINE_VERSION`, which supports both named-list edits and
calibration around deghosting charge rescaling.

## Configurations for SBND's Generation II MPVMPR

Training samples MPVMPR using `sbndcode v10_14_02` which can be found [here](https://github.com/SBNSoftware/sbndcode/tree/v10_14_02) . The training samples are generated using the following fcls:
```
run_mpvmpr_sbnd.fcl
standard_g4_sbnd.fcl
standard_detsim_sbnd.fcl
standard_reco1_sbnd.fcl
```

These weights have been trained using the following files at Polaris:
- Training set: `/lus/eagle/projects/neutrinoGPU/jmueller/spine_train/datasets/v10_14_02/generic/train/files.txt` (450k)
- Test set: `/lus/eagle/projects/neutrinoGPU/jmueller/spine_train/datasets/v10_14_02/generic/test/files.txt` (50k)

## October 19th 2026

```shell
full_chain_co_261019.yaml
```

The following modifications were made w.r.t. the May 21 2026 configuration
- Replace likelihood (OpT0Finder) flash matching with the 3D barycenter
  matcher, configured as sbndcode's TPCPMTBarycenterMatching
  (`sbnd_tpcpmt3dbarycentermatching_config.fcl`): per-TPC matching, best flash
  per interaction, brightest match across TPCs, position errors (9, 21, 25) cm,
  PCA angle error 27 deg, 100 cm candidate distance, [-5, 5] us flash window and
  light/charge ratio in [0.25, 3]. The score is 1/chi2 (larger is better).
- Same model weights and in-model calibration as the May 21 2026 configuration
- Apply the residual gain correction in post-processing. The model was trained
  on simulation calibrated with the data gain (1/0.02103 = 47.551 e-/ADC)
  instead of the simulation gain (1/0.02019 = 49.529 e-/ADC). Simulation
  therefore keeps the data gain in the model, and the data modifier uses
  47.551 x 47.551 / 49.529 = 45.652 e-/ADC. An `apply_calibrations` stage then
  applies a gain of 0.02103/0.02019 = 1.0416 to reconstructed depositions in
  both, before flash matching and calorimetry

Data: `--apply-mods data` selects `mod_data_261019.yaml`. It applies the same
database calibration as `mod_data_260501.yaml` (gain, per-run lifetime, YZ map
from `SBND_DATA_DIR`) and sets the flash-matching X error to 11 cm, as in
sbndcode's data configuration. `mod_data_260501.yaml` remains the data modifier
for `full_chain_co_260521.yaml`.

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

## May 21st 2026

```shell
full_chain_co_260521.yaml
```

The following modifications were made w.r.t. the May 1 2026 configuration
- Update the collection-only model weights
- Set the GrapPA interaction dE/dx radius to 5 pixels to match the other GrapPA modules

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

## May 1st 2026

```shell
full_chain_co_260501.yaml
```

The following modifications were made w.r.t. the March 16 2026 configuration
- Move to the new training sample
- Move the calibration step before the semantic segmentation stage

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions


## Configurations for MPVMPR v02

Training samples MPVMPR using `sbndcode v10_04_01` which can be found [here](https://github.com/SBNSoftware/sbndcode/tree/v10_04_01) . The training samples are generated using the following fcls:
```
run_mpvmpr_sbnd.fcl
g4_sce_lite.fcl
detsim_sce_lite.fcl
reco1_mpvmpr.fcl
```

These weights have been trained using the following files at Polaris:
- Training set: `/lus/eagle/projects/neutrinoGPU/bearc/simulation/mpvmpr_v02/train/files.txt` (255k)
- Test set: `/lus/eagle/projects/neutrinoGPU/bearc/simulation/mpvmpr_v02/test/larcv/files.txt` (68k)

...using the configs in the [sbnd_spine_train](https://github.com/bear-is-asleep/sbnd_spine_train/tree/master) repo.

## March 16th 2026

```shell
full_chain_co_260316.yaml
```

The following modifications were made w.r.t. the earlier March 2026 configuration
- Transfer all GrapPA stages this time (not just the final GrapPA-Inter stage)

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

## March 4th 2026

```shell
full_chain_co_260304.yaml
```

The following modifications were made w.r.t. the September 2025 configuration
- Transfer trained the full chain with the corrected GrapPA direction + dE/dx feature engineering

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

## February 18th 2026

```shell
full_chain_co_260218.yaml
```

The following modifications were made w.r.t. the September 2025 configuration
- Removed X-Arapuca flash information parsing

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

## September 1st 2025

```shell
full_chain_co_250901.yaml
```

The following modifications were made w.r.t. the August configurations
- Changed interaction clustering mode to anchor to tracks
- Fix issues with the back-tracking (do not move cathode crossers)
- Change time containment and containment modules to exclude showers
- Update MCS resolution modeling using a Rayleigh mixture
- Minor update to the calibration constants

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

## August 18th 2025

```shell
full_chain_co_250818.yaml
```

The following modifications were made w.r.t. the March configurations
- Add a logical containment post-processor
- Do not move cathode crosser depositions to fix the truth matching
- Restrict FM interaction candidates to those not clearly out-of-time

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

## March 28th 2025

```shell
full_chain_co_250328.yaml
```

The following modifications were made to the `sbndcode` configuration:
- Ghost labeling parameters - [Supera PR #54](https://github.com/DeepLearnPhysics/Supera/pull/54)
- Doublets are used - [sbndcode PR #661](https://github.com/SBNSoftware/sbndcode/pull/661)
- Updated clock - [sbndcode PR #645](https://github.com/SBNSoftware/sbndcode/pull/645)
- `larwirecell` patch - [larwirecell PR #55](https://github.com/LArSoft/larwirecell/pull/55)

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

## Configurations for MPV/MPR v01

These weights have been trained/validated using the following files:
- Training set: `/sdf/data/neutrino/sbnd/simulation/mpvmpr_v01/train.list`
- Test set: `/sdf/data/neutrino/sbnd/simulation/mpvmpr_v01/test.list`

### July 20th 2024

```shell
full_chain_240720.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

Known issue(s):
  - The shower start point prediction of electron showers is problematic due to the way PPN labeling is trained
  - Flashes but no flash matching

### August 14th 2024

```shell
full_chain_240814.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

Known issue(s):
  - Resolves the issue with the PPN target in the previous set of weights
  - Removed PPN-based end point predictions
  - No other known issue

### September 18th 2024

```shell
full_chain_240918.yaml
```

Description:
  - UResNet + PPN + gSPICE + GrapPAs (track + shower + interaction)
  - Class-weighted loss on PID predictions
  - This is the first configuration which **includes flash matching**

**Note:** Legacy `.yaml` files with `*_data_*` naming are in `legacy/`. Data-only mode is now handled through modular composition and CLI options.

Known issue(s):
  - Includes flash matching

## Staged retraining and evaluation

Each maintained model revision has one staged workflow under `pipelines/sbnd/`, using
the train/test lists documented above. See the
[pipeline guide](../../../pipelines/README.md#sbnd-staged-pipelines) for the
revision mapping, resources, held-out split and reporting policy.

The `261029` retraining candidate uses the Gen-II dataset listed above. Its
corrected simulation gain and overlap-aware objectives are documented in the
pipeline guide; it does not replace the deployed October checkpoint.
