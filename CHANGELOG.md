# Changelog

All notable changes to the SPINE Production System will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.2.0] - 2026-12-19

### Added

- Run pipelines on the current host with `sprod submit --interactive --pipeline`
  (#62). Selected stages and tasks run sequentially in a local installation
  or container. The runner adapts GPU and worker counts to available resources.
  Use `--dry-run` to preview scripts. Automatic continuation requires batch mode.

Full Changelog: [v1.1.3...v1.2.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v1.1.3...v1.2.0)

## [1.1.3] - 2026-12-18

### Changed
- Use ProtoDUNE-VD geometry v6 for inference, truth conversion, caching and model export (#60).
  The active detector geometry is unchanged. The default SPINE runtime is now
  1.6.0, the first release that includes v6.

Full Changelog: [v1.1.2...v1.1.3](https://github.com/DeepLearnPhysics/spine-prod/compare/v1.1.2...v1.1.3)

## [1.1.2] - 2026-12-16

### Added
- ProtoDUNE-VD 261209 production inference configuration with checksummed
  weights for the `261014` model (charge calibrated upstream, no post-hoc gain);
  it is now the latest ProtoDUNE-VD configuration.

### Changed
- The ProtoDUNE-VD `261014` model, training, cache and evaluation configurations
  use a six-class interaction PID head (adding kaons). Released `260118` and
  `260128` chains keep their five-class head.

### Fixed
- Include kaons in endpoint dE/dx post-processing for the six-class ProtoDUNE-VD
  model, and distinguish its MPV/MPR v1 dataset from historical v0 releases.

Full Changelog: [v1.1.1...v1.1.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v1.1.1...v1.1.2)

## [1.1.1] - 2026-12-09

### Fixed
- Enable bounded PPN matching in ND-LAr UResNet-PPN training with a cap of
  256 million pairs per matching block, limiting dense-event temporary buffers
  without filtering events or changing the minibatch size.

### Changed
- Update the default SPINE runtime to 1.5.8, which supports bounded PPN matching.

Full Changelog: [v1.1.0...v1.1.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v1.1.0...v1.1.1)

## [1.1.0] - 2026-12-03

### Added
- Stage-scoped launch overrides and previewable updates to unstarted continuation
  training stages, without editing packaged pipeline YAML.
- ND-LAr 261125 production inference configuration with checksummed MPV/MPR v02
  weights trained using the 260924 staged pipeline.

### Fixed
- Corrected the Python support badge and declared supported Python versions in
  PyPI package metadata.

Full Changelog: [v1.0.0...v1.1.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v1.0.0...v1.1.0)

## [1.0.0] - 2026-12-02

### Added
- PyPI wheel and source distributions with Trusted Publishing, an MIT license,
  and Read the Docs guides with an automatically generated detector/configuration
  catalog.
- Added ICARUS canonical models and staged training/cache/evaluation/reporting
  pipelines for all 12 deployed chains, plus the co_261106 candidate with
  overlap-aware interaction targets and explicit orientation supervision.
  Preserve released inference, both cryostat inputs, and run-dependent
  calibration; provide optional reflection/lattice augmentation modifiers.
- Added a ProtoDUNE-HD training candidate with ProtoDUNE-SP 260906 training
  and resource defaults, HD geometry, and caller-supplied dataset lists.
  HD truth conversion now uses the dedicated HD base and IO configs.
- Native multi-node training on S3DF, NERSC, and Polaris, with fixed-topology
  checkpoint continuation and automatic S3DF cron hosting.
- Python 3.10–3.13 submission support, with a standard-library Python 3.9+
  worker supervisor. Default SPINE runtime updated to 1.5.7.
- Published HD and VD 261130 production inference bundles with checksummed
  public full-chain weights and the calibration used by their evaluated models.
- Added a DUNE-VD 1x8x6 training candidate derived from DUNE-HD 261022,
  with VD geometry, shared cache/export calibration, grouped evaluation,
  and VD MPV/MPR v0 input lists.
- Pipeline launches now accept `--source-list` and `--val-source-list` to
  override declared train/validation source-list variables across all stages.
- Added SBND canonical models and staged training/cache/evaluation/reporting
  pipelines for eight maintained model revisions, with separate evaluators for
  all 12 inference chains and documented revision-specific datasets.
- Added the SBND 261029 training candidate with corrected upstream simulation
  gain, overlap-aware interaction targets, aligned cached supervision and
  current validation/reporting policies. Image augmentation modifiers are
  available separately and disabled in the candidate pipeline.
- Added staged DUNE-HD full-chain training, caching, evaluation and reporting
  pipelines for revisions 260202, 260510, 260626 and 261022, including the
  corrected-calibration training candidate used by the smoke test.
- Added `sprod logs` to download training logs, metrics, plots
  and metadata while excluding weights, caches and bulk data.
- Added the SBND Gen-II production chain `full_chain_co_261019.yaml`, with
  post-processing that replaces likelihood flash matching by the barycenter
  matcher configured as in sbndcode's TPCPMTBarycenterMatching. It also applies
  the residual simulation/data gain ratio (0.02103/0.02019 = 1.0416) to
  reconstructed depositions in simulation and data, because the model was
  trained with the data gain.
- Added the matching SBND data modifier `mod_data_261019.yaml`, which keeps the
  Gen-II database calibration and sets the data drift-coordinate error used in
  flash matching.

### Changed
- Package the production tools as `spine-prod` with the `sprod` command and
  conventional `src/spine_prod` layout. Wheels include configurations, pipelines,
  templates, and runtime defaults; editable installs use checkout resources.
- Move continuation, cache archive/restore, preload, log download, and graceful
  stop tools under `sprod`. Remove the former `scripts/` entry points; retain
  only the root `submit.py` submission convenience entry point.
- Default downloaded weights to a writable user cache (`SPINE_CACHE_DIR`
  remains an override), independent of installed package permissions.
- Generate job and timer commands through the package entry point, retaining
  dependency-free Python 3.9 compute supervision. Existing campaigns should
  finish on their original checkout before migrating.
- Tuned the ICARUS co_261106 candidate after its completed smoke: track and
  interaction minibatches of 256, six-hour training caches, and two-hour
  evaluation. Keep training budgets, GPU counts and scan requests unchanged.
- Audited DUNE candidate calibration against upstream defaults: use the VD
  collection gain and explicit DUNE modified-box coefficients for VD and HD.
- SBND pipelines now target S3DF and use historical SBND training batches as
  starting estimates: 4/25/50/32/32/128 events per GPU for the six trainers.
  Polaris dataset-list paths remain documented placeholders pending S3DF copies.
  Training budgets are five days for deghosting and three days for other trainers,
  anchored to existing detector pipelines and historical SBND job scripts.
- Require SPINE v1.4.4 or newer for initial validation,
  training-compatible shower-primary reporting, and overall semantic recall.
- Full-chain reports consume new node-aligned shower-primary CSVs while retaining
  the legacy group-primary comparison separately. Evaluation policies match each
  model's objective, including older models that disable closest-fragment targets.
  Regenerating the new metric requires rerunning evaluation and reporting.
- Joint inference modifiers now split output by primary input file with
  `io.writer.split_source: primary`, retaining both sources' provenance. Requires
  SPINE v1.4.3 or a runtime containing the new writer policy from SPINE #186.
- Balanced joint surveys now read one reference tree per ROOT file by default.
  Use `--joint-validate-trees` (pipeline: `joint_validate_trees: true`) to validate
  all tree counts. Full validation does not reuse reference-only cached counts.
- Restricted the SBND `mod_data_260501.yaml` data modifier to the 260501
  post-processing.

### Fixed
- ICARUS training MC contains only cryoE. Apply single-cryostat inputs to raw
  training, cache generation and held-out evaluation across all 13 pipeline
  revisions; use cryoE-only scan/filter bundles. Preserve historical feature
  order, model/loss settings and full-detector inference configurations.
- Container jobs disable Python user-site packages so home-directory installs
  cannot override the SPINE version and dependencies supplied by the image.
- Container jobs no longer embed SPINE executables discovered on the submission
  host's PATH. Explicit source overrides and local interactive discovery remain
  supported; regenerate existing batch scripts to pick up the fix.
- Balanced joint sampler overrides now survive both Singularity shell layers,
  avoiding the truncated `{name:` sampler name at runtime.

## [0.9.1] - 2026-09-18

### Changed
- Truth conversion bundles now build and write truth fragments in addition to
  truth particles and interactions, preserving the object representation
  closest to the input LArCV clusters.
- Updated the default SPINE container release to v1.3.0 for materialized GrapPA
  caching, cached-product filtering, graph edge ceilings, scoped checkpoint
  loading, and corrected LArCV sentinel handling.
- Renamed the DUNE horizontal-drift 10 kt module configuration family from
  `dune10kt-1x2x6` to the canonical `dune-hd-10kt-1x2x6` detector name and
  migrated its public model-weight URLs. Deprecated configuration requests
  using the former name continue to resolve with a warning.
- Migrated the ND-LAr 260409 inference model to the shared component
  composition used by its training and cache-production configurations.

### Added
- Added a DUNE vertical-drift 10 kt module 1x8x6 truth conversion bundle using
  the shared DUNE LArCV truth-product contract and canonical VD geometry.
- Added a ProtoDUNE-HD truth conversion bundle based on the pinned
  ProtoDUNE-SP truth-product contract and canonical HD geometry.
- Added canonical composed models and evaluation bundles for all six ND-LAr
  inference revisions, dated historical component-training recipes, and
  staged end-to-end pipelines for the four non-overlay ND-LAr productions.

## [0.9.0] - 2026-09-05

### Added
- Added an SBND Gen-II data modifier for calibrated production.
- Added a generic staged-training reference implementation that trains
  UResNet-PPN,
  materializes its canonical semantic predictions and adapted cluster truth,
  and trains standalone Graph-SPICE from aligned raw data and cache inputs.
- Added pipeline support for CLI-equivalent `source`, `source_list`,
  `val_source`, `val_source_list`, and `set` stage fields.
- Added structured composite `sources` and `validation_sources` pipeline
  fields and module-specific checkpoint forwarding through `module_weight`.
- Added per-stage scheduler resource overrides to pipeline definitions.
- Added versioned common and generic model definitions for UResNet,
  UResNet-PPN, Graph-SPICE, and the shower, track, and interaction GrapPA
  stages, together with dated generic training benchmarks that pin explicit
  model revisions. The `260828` GrapPA revisions follow SPINE's standalone
  examples while preserving historical generic full-chain variants and omit
  inapplicable closest-node relabeling from standalone interaction GrapPA.
- Added first-class training and validation source forwarding through
  `--source`/`--source-list` and `--val-source`/`--val-source-list`.
- Added first-class forwarding for SPINE runtime resource and duration options.

### Changed
- Restricted SBND data modifiers to the calibration stage provided by their
  compatible model and post-processing configurations.
- Separated detector-independent model structures from detector-specific model
  revisions under `config/model/common/` and `config/model/generic/`.
- Moved the standard full-chain analyzer and metric-report recipes under
  `config/test/common/`, with dataset selections recorded by each pipeline.
- Updated the minimum/default SPINE runtime to v1.1.0.
- Replaced generic TensorBoard `--set` overrides with SPINE's native
  `--tensorboard` and `--tensorboard-dir` options.
- Aligned SPINE world size with the effective scheduler GPU allocation and
  rejected conflicting explicit process counts.

### Fixed
- Made `train/...` and other configuration paths resolve relative to the
  standard `config/` search root, consistently with `infer/...` paths.
- Allowed new training runs to use directories containing only empty directory
  structure while continuing to reject material pre-existing content.
- Avoided creating the default `runs/` directory when an explicit run directory
  means it will not be used.
- Fixed lifecycle-generated TensorBoard overrides being split by the scheduler
  shell before reaching SPINE.
- Made re-sourcing `configure.sh` refresh automatically derived container
  version, tag, and path values without replacing explicit user overrides.

Full Changelog: [v0.8.4...v0.9.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.8.4...v0.9.0)

## [0.8.4] - 2026-09-02

### Added
- Added ICARUS -2% and +2% charge-response detector variations which preserve
  the nominal in-chain gain calibration.
- Added an SBND 25% charge-smearing detector variation which retains the
  central response correction.

### Fixed
- Preserved postprocessor scheduling priorities when data modifiers replace
  the full ICARUS or SBND post-processing calibration configuration.

Full Changelog: [v0.8.3...v0.8.4](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.8.3...v0.8.4)

## [0.8.3] - 2026-08-20

### Added
- Added SBND post-deghosting gain detector variations with -5% and +5% charge
  scales.
- Added an SBND 15% charge-smearing detector variation which retains the
  central response correction.

Full Changelog: [v0.8.2...v0.8.3](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.8.2...v0.8.3)

## [0.8.2] - 2026-08-15

### Added
- Added an ICARUS charge-scale detector variation modifier which applies
  response and smearing before the existing in-chain charge calibrations.

### Changed
- Updated the SBND charge-scale response parameters and added charge smearing.
- Updated the default SPINE container release to
  `docker:ghcr.io/deeplearnphysics/spine:0.17.1`.

### Fixed
- Preserved preceding in-chain calibrations when applying downstream charge
  corrections in DUNE10kt-1x2x6, ProtoDUNE-VD, and the SBND charge-scale
  variation.
- Restricted the ICARUS charge-scale modifier to model configurations with
  in-chain calibration and prevented it from replacing the base calibration.

Full Changelog: [v0.8.1...v0.8.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.8.1...v0.8.2)

## [0.8.1] - 2026-08-13

### Added
- Added forward and backward space-charge-effect detector variation modifiers
  for ICARUS and SBND production workflows.
- Added an SBND charge-scale detector variation modifier.

Full Changelog: [v0.8.0...v0.8.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.8.0...v0.8.1)

## [0.8.0] - 2026-08-10

### Added
- Added persistent `--stage train|validation --run-dir ...` workflows with
  deterministic checkpoint resume, stage-specific submission records,
  TensorBoard directories, named validation suites, and incremental validation
  that skips checkpoints with complete associated logs.
- Added optional explicit run directories for inference.
- Added checkpoint-integrity checks for SPINE v0.17.0 SHA-256 sidecars while
  retaining support for legacy checkpoints without sidecars.
- Added a data-only litification modifier for productions that should omit
  truth products.
- Added `SBND_DATA_DIR` environment support for site-specific SBND calibration
  and data resources.

### Changed
- Updated the default SPINE container release to
  `docker:ghcr.io/deeplearnphysics/spine:0.17.0`.
- Training resumes now use SPINE's explicit strict `--resume` interface, which
  restores optimizer, scheduler, epoch, RNG, and loader continuation state.
- Migrated checked-in training recipes to SPINE's canonical top-level `train`
  block.
- Declared maintained configurations with explicit bundle, fragment, or
  modifier metadata and expanded validation of those contracts.
- Refreshed repository, inference, training, and source documentation.
- Renamed the automatic artifact root from `jobs/` to `runs/`.
- Isolated default inference outputs, input lists, and SPINE logs by scheduler
  task under chunked task directories instead of writing every result into one
  flat output directory.

### Fixed
- Normalized the default SPINE version value so GHCR tags do not acquire a
  stray `v`, while retaining the expected `v` in derived S3DF image filenames.
- Aligned environment-summary output emitted by `configure.sh`.

Full Changelog: [v0.7.2...v0.8.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.7.2...v0.8.0)

## [0.7.2] - 2026-07-21

### Changed
- Made deprecated `submit.py --no-writer` a warning-only no-op. Automatic output options are always passed to SPINE, which safely ignores them when no writer is configured.

### Fixed
- Prevented `--no-writer` from suppressing the managed output directory when a configuration does contain a writer, which could place generated HDF5 files in the submission directory.

Full Changelog: [v0.7.1...v0.7.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.7.1...v0.7.2)

## [0.7.1] - 2026-07-20

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:v0.15.3`.
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-15-3.sif`.
- Replaced generic `io.writer.*` overrides with SPINE's dedicated `--output`, `--output-dir`, and `--output-suffix` options.
- Deprecated `submit.py --no-writer`, which is no longer needed with SPINE v0.15.3 or newer.

### Fixed
- Prevented explicit-source jobs using configurations without an `io.writer` block from creating an incomplete writer configuration and crashing.

Full Changelog: [v0.7.0...v0.7.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.7.0...v0.7.1)

## [0.7.0] - 2026-07-17

### Added
- Expanded and reorganized the automated test suite to mirror the source layout and provide complete line and branch coverage for the production Python modules.

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:v0.15.1`.
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-15-1.sif`.
- Declared reusable `*_common.yaml` inference configurations as metadata fragments, preventing missing-metadata warnings during composition.
- Declared versioned modifier configurations as metadata modifiers and the detector-independent litify configuration as a standalone bundle.
- Corrected stale configuration versions, dates, detector labels, and comments using dated filenames as the source of truth.
- Refreshed inference READMEs to match the available configurations, modifiers, and current submission CLI.
- Made configuration validation recognize expected fragment-metadata diagnostics from older SPINE releases without suppressing genuine warnings from fragment-aware releases.

Full Changelog: [v0.6.2...v0.7.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.6.2...v0.7.0)

## [0.6.2] - 2026-06-30

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:v0.14.1`
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-14-1.sif`

### Fixed
- Restored compatibility with Python 3.6-era submit environments by replacing Python 3.9-only string prefix/suffix helpers in submit-time code.
- Normalized leading `v` container versions when deriving the default S3DF Singularity image path.

Full Changelog: [v0.6.1...v0.6.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.6.1...v0.6.2)

## [0.6.1] - 2026-06-26

### Added
- Added `submit.py --no-writer` to suppress automatic `io.writer.*` overrides for explicit `--source` and `--source-list` submissions.
- Added the June 26, 2026 DUNE10kt-1x2x6 full-chain inference configuration, using the May 2026 model weights with updated June post-processing.

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:0.14.0`
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-14-0.sif`

### Fixed
- Fixed NERSC 80 GB GPU profiles to request the `gpu&hbm80g` constraint.
- Updated the DUNE10kt-1x2x6 post-processing configuration to remove the Michel maximum kinetic-energy cut and patch the calibration gain.

Full Changelog: [v0.6.0...v0.6.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.6.0...v0.6.1)

## [0.6.0] - 2026-06-02

### Added
- Added config-owned submissions: when no `--source` or `--source-list` is provided, jobs rely on the input configuration already present in the SPINE config and run as a single task.
- Added a centralized `DEFAULT_SPINE_VERSION` file used by both `configure.sh` and Python fallback container execution.

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:0.13.2`
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-13-2.sif`
- Changed explicit file submissions to default to all files in one job instead of one task per file.
- Changed `--ntasks N` without `--files-per-task` to split explicit input files roughly evenly across `N` tasks.
- Stopped injecting `io.writer.*` overrides for config-owned submissions.
- Refreshed the README and quick reference to describe centralized container version handling.

### Fixed
- Rejected submit-time splitting and output overrides when no explicit file list is provided, avoiding ambiguous training/config-owned behavior.

Full Changelog: [v0.5.3...v0.6.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.5.3...v0.6.0)

## [0.5.3] - 2026-05-12

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:0.12.2`
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-12-2.sif`
- Refreshed the README and quick reference to match the current default container release

### Fixed
- Pulls in SPINE `v0.12.2`, which fixes a critical truth position attribute unit issue in the upstream runtime container

Full Changelog: [v0.5.2...v0.5.3](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.5.2...v0.5.3)

## [0.5.2] - 2026-05-11

### Changed
- Updated the default SPINE container release to `docker:ghcr.io/deeplearnphysics/spine:0.12.1`
- Updated the derived default S3DF Singularity image path to `/sdf/data/neutrino/images/spine_v0-12-1.sif`
- Refreshed the README and quick reference to match the current default container release

### Fixed
- Preserved the standard S3DF `/sdf/` bind root when batch jobs add a custom `--spine-path` checkout to the container bind list

Full Changelog: [v0.5.1...v0.5.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.5.1...v0.5.2)

## [0.5.1] - 2026-05-11

### Added
- Added the `fsd` detector profile with `infer/fsd` as its configuration root and `s3df_ampere` as its default execution profile

### Changed
- Added `--output-suffix` and updated default output naming so SPINE writes HDF5 files under the job `output/` directory using input-derived names and the final config stem as the default suffix
- Updated batch job templates to pass writer output overrides through `--set io.writer.directory` and `--set io.writer.suffix`, while preserving explicit output file paths passed with `--output`

### Fixed
- Prevented nested generated composite configs from accumulating repeated `_composite` suffixes in their filenames

Full Changelog: [v0.5.0...v0.5.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.5.0...v0.5.1)

## [0.5.0] - 2026-05-11

### Breaking Changes
- SPINE is no longer packaged as a git submodule. Production jobs now rely on the tagged SPINE container image instead of a repository-local SPINE checkout.
- Batch and interactive execution now call the container-provided `spine` executable instead of `python3 $SPINE_BASEDIR/bin/run.py`.
- OpT0Finder setup is no longer sourced from `FMATCH_BASEDIR`; OpT0Finder is packaged in the SPINE container.

### Changed
- Documented the container-first runtime model in the README and quick reference
- Set the default SPINE container tag to `docker:ghcr.io/deeplearnphysics/spine:0.12.0`
- Derive the default S3DF Singularity image path from `SPINE_CONTAINER_VERSION` as `/sdf/data/neutrino/images/spine_v0-12-0.sif`
- Added `submit.py --set KEY=VALUE` support for SPINE runtime config overrides
- Added `--flashmatch-path /path/to/flashmatch` to source custom flash-matching setups for interactive or batch execution
- Added `--interactive-runtime` to let interactive mode use local `spine`, force container execution, or fall back to the container automatically
- Added `--spine-path /path/to/spine` support to point interactive and batch execution at a checkout without requiring a released `spine` executable on `PATH`, including container bind propagation where supported
- Renamed `--larcv` to `--larcv-path`
- Docker/Podman interactive fallback now requests `linux/amd64` by default
- Kept `--flashmatch` as a deprecated compatibility option; no external flash-matching setup is needed

### Removed
- Removed the `spine` submodule from version control
- Removed the SPINE submodule update helper script
- Removed `SPINE_BASEDIR` and `FMATCH_BASEDIR` defaults from `configure.sh`

Full Changelog: [v0.4.6...v0.5.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.6...v0.5.0)

## [0.4.6] - 2026-05-10

### Added
- New ICARUS v5 production configurations with corrected calibration handling
- New SBND Gen II production configuration with corrected weights
- New ND-LAr 260409 inference configuration
- Submit-time download preloading support for files referenced by `!download` tags
- PBS client support and ANL Polaris submission profile

### Changed
- Updated SPINE dependency to v0.10.10
- Updated GitHub Actions to current Node.js-supported action versions
- Made CVMFS binding opt-in and improved site submission templates
- Moved ICARUS calibration database lookup to `ICARUS_DATA_DIR`

### Fixed
- Corrected SBND Gen II model weights
- Corrected ICARUS trigger and post-processing configuration details
- Fixed CI preload import coverage and Codecov action parameters

Full Changelog: [v0.4.5...v0.4.6](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.5...v0.4.6)

## [0.4.5] - 2026-03-27

### Fixed
- Critical fix for litification script: now properly builds representation and preserves derived attributes

Full Changelog: [v0.4.4...v0.4.5](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.4...v0.4.5)

## [0.4.4] - 2026-03-25

### Added
- New ICARUS v4 inference configuration with GrapPA shower/track fix
- New SBND configuration with fully transfer trained weights and feature engineering fix
- ND-LAr v1 training weights (preliminary)

### Changed
- Reordered configuration descriptions
- Updated ICARUS and SBND READMEs to include newer configurations

Full Changelog: [v0.4.3...v0.4.4](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.3...v0.4.4)

## [0.4.3] - 2026-03-06

### Added
- New ICARUS MPV/MPR v5 trained configuration
- New SBND v2 configuration with fixed GrapPA feature engineering

Full Changelog: [v0.4.2...v0.4.3](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.2...v0.4.3)

## [0.4.2] - 2026-03-01

### Changed
- Updated SPINE dependency to v0.10.4

Full Changelog: [v0.4.1...v0.4.2](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.1...v0.4.2)

## [0.4.1] - 2026-03-01

### Added
- New SBND configuration without X-Arapuca parsing
- New ICARUS configuration with weights trained on v4, leveraging correct GrapPA feature extraction scheme
- ProtoDUNE-SP weights

### Changed
- Updated SPINE dependency to v0.10.3

### Fixed
- Interactive submitter functionality
- Configuration `!include` parsing issues (SPINE v0.10.2)

Full Changelog: [v0.4.0...v0.4.1](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.4.0...v0.4.1)

## [0.4.0] - 2026-02-10

**Post-reformatting baseline release** - Major architectural overhaul of the configuration system and codebase structure. This release marks a stable reference point before planned architectural evolution.

### ⚠️ Breaking Changes
- **Requires SPINE v0.9.0 or later**
- Configuration directory structure completely reorganized
- Include paths in existing configurations need updating

### What's Changed

- **Complete Configuration System Restructure:**
  - Introduced modular organization with separation of concerns
  - Mode-agnostic model configurations now in `config/common/model/`
  - Mode-specific configs (base/io/post) organized under `config/{infer,train}/{detector}/`
  - Implemented intelligent fallback resolution: detector-specific → common defaults
  - New standardized naming conventions with date-stamped configuration files

- **Submitter Codebase Modularization:**
  - Refactored monolithic submission script into maintainable modules
  - Separated concerns: configuration management, file handling, SLURM client
  - Improved code structure for extensibility and testing

- **Enhanced Job Submission Features:**
  - Local directory mode: jobs write to `--local-dir` by default (use `--central-dir` for production)
  - Better dependency handling for multi-array job requirements
  - Improved chunking logic with sequential execution guarantees
  - Smart job array generation (skips arrays for single-task jobs)

- **Extended Detector Support:**
  - Added DUNE 10kt-1x2x6 inference configurations
  - Improved NERSC cluster integration

### Migration Guide

For users with custom v0.3.x configurations, see detailed migration instructions in `config/common/README.md` and `config/infer/README.md`. Key steps:

1. Reorganize model configs → `config/common/model/`
2. Move detector-specific inference configs → `config/infer/{detector}/`
3. Update include paths in composite configurations
4. Update SPINE dependency to v0.9.0+

Full Changelog: [v0.3.1...v0.4.0](https://github.com/DeepLearnPhysics/spine-prod/compare/v0.3.1...v0.4.0)

## [0.3.1] - 2025-12-19
Fixed issue with `shower_start_merge` blocks in ICARUS configurations.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.3.1) for details.

## [0.3.0] - 2025-12-17
Updated all configurations to reflect SPINE v0.8.0 geometry handling changes. Created new `geo` blocks, renamed `ndlar` to `nd-lar`, restructured detector naming conventions.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.3.0) for details.

## [0.2.5] - 2025-12-12
Last release before geometry handling overhaul. Added lithification configurations, latest ICARUS production configs (250625), new ND-LAr configurations, and single 2x2 module support.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.5) for details.

## [0.2.4] - 2025-09-04
Updated SBND configurations: interaction clustering anchored to tracks, backtracking fixes, containment module updates, MCS resolution modeling improvements.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.4) for details.

## [0.2.3] - 2025-08-18
Updated SBND configurations: containment checks, cathode crosser handling, flash matching improvements.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.3) for details.

## [0.2.2] - 2025-07-30
Bug fixes, shower quality attributes, SBND calibration updates, CRT info integration, cathode crosser post-processor.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.2) for details.

## [0.2.1] - 2025-03-31
Additional configurations for ICARUS and SBND. Compatible with SPINE v0.2.0 through v0.3.X.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.1) for details.

## [0.2.0] - 2025-01-17
All configurations work with SPINE v0.2.X. Flash matching configurations incompatible with SPINE v0.1.3 and below.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.2.0) for details.

## [0.1.0] - 2024-11-25
First reference release. All configurations work with SPINE v0.1.X. Flash matching configurations incompatible with SPINE v0.2.0 and above.

See [GitHub release](https://github.com/DeepLearnPhysics/spine-prod/releases/tag/v0.1.0) for details.
