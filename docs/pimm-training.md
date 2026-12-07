# PIMM production training at S3DF

The production launcher stages all complete pixel tasks discovered by pimm-data,
then trains the five learned components of the generic chain. It uses full-size
networks, checkpoint continuation, validation, cache generation, final checkpoint
assembly and held-out full-chain evaluation. It does not reuse smoke checkpoints
or caches.

```bash
curl -fL https://raw.githubusercontent.com/DeepLearnPhysics/spine-prod/feature/pimm-smoke/scripts/launch_pimm_training_s3df.sh \
  -o launch_pimm_training_s3df.sh
bash launch_pimm_training_s3df.sh
```

Run this on an S3DF login node. The default workspace is a timestamped directory
under `/sdf/data/neutrino/generic/spine/train/pimm/`. Override `--workspace` to
choose a specific new run directory and `--account` to change `neutrino:ml-dev`.
Use `bash`, not `source`. Host bootstrap and submission explicitly use Python
3.12. The SPINE 1.5.7 image supplies compiled dependencies; pinned SPINE PR #192
and pimm-data sources supply the native reader and fixes. The same source pins
as the smoke launcher are recorded in `software.txt`.

The default input is
`/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data`.
No campaign files are downloaded. pimm-data discovers complete paired tasks;
new or incomplete tasks are not added once `splits.yaml` is written. A seeded
permutation divides whole tasks into approximately 90% training, 5% validation
and 5% test. At least three complete tasks are required. Event counts depend on
the discovered tasks. The test tasks never enter checkpoint selection.

Each task gets a CPU preparation job and an independent typed HDF5 output under
`prepared/`. Preparation uses `hits`, on-sensor selection, 4.32 mm voxels and the
temporary endpoint-time correction. Charge remains detector charge, not MeV.
Missing labels remain explicit; preparation does not remove unassigned input.
Original event identities remain in `event_info`; cache joins use physical rows
in each prepared file. This staging uses additional shared disk space comparable
to a complete parsed copy of the selected input, plus prediction/graph caches.

## Training and allocation policy

| Component | Maximum epochs | GPUs | Total runtime budget |
| --- | ---: | ---: | ---: |
| UResNet + PPN | 100 | 4 A100 | 48 hours |
| Graph-SPICE | 75 | 4 A100 | 48 hours |
| Shower GrapPA | 50 | 4 A100 | 48 hours |
| Track GrapPA | 50 | 4 A100 | 48 hours |
| Interaction GrapPA | 75 | 4 A100 | 48 hours |

The two-day budgets follow the 2x2 261007 and ND-LAr 260924 campaigns. Epoch
ceilings follow 2x2 UResNet, ND-LAr Graph-SPICE/interaction, and the generic
shower/track policy. Validation loss selects the best checkpoint; early stopping
has patience five. These are starting budgets, not measured PIMM convergence
times. All stages use one event per GPU (global training batch four), rather than
the much larger generic batch sizes designed for lower-occupancy events.

Each training stage requests 12-hour continuation allocations within its
48-hour budget. Budget exhaustion blocks consumers; it does not silently promote
an unfinished model. `--site s3df` registers the existing spine-prod managed
controller timer. The controller retains the pinned container, Python package
paths and cache/thread settings across fresh timer environments. See
[Training continuation](training-continuation.md) for retry, budget extension,
and cancellation commands.

Preparation and cache stages have 12-hour allocations. Preparation requests two
CPUs and 32 GB per task. Cache stages use one A100 and the standard 224 GB host
memory profile, with two concurrent tasks per split. Better training should
reduce overfragmentation, but it does not guarantee every event fits in memory.

Offset-only scans enforce the ND-LAr per-event training limits: at most 1.6M
shower/track edges and 1M interaction edges. Accepted-entry manifests and filter
reports live under `filter/`; inspect rejection counts before interpreting
training results. These filters apply to GrapPA training and validation, not to
cache creation or held-out full-chain evaluation. Those stages can still expose
pathological graphs and fail visibly. Four GPUs do not pool their device memory.

## CNN augmentation and evaluation

Both UResNet+PPN and Graph-SPICE use independent x/y/z reflections with probability
0.5 and lattice augmentation with `period: auto`, following the 2x2/ND-LAr policy.
Graph-SPICE reflects products after the primary/cache join. PIMM uses its image
metadata center instead of installing an unrelated detector geometry. Reflections
move the frame with the points (`keep_meta: false`); about the image center its
bounds remain unchanged, while missing/outside particle endpoints retain their
rows and particle-table references. Validation and cache production are
unaugmented. Coordinate normalization is 1024 cells throughout the models,
covering the approximately 930-cell image at 4.32 mm pitch.

Full-chain evaluation uses only test tasks. Generic charge-to-MeV calorimetry
and energy-based topology thresholds are removed because no corresponding PIMM
calibration is available. Node metric selections do not require a neutrino ID,
which this generic input does not supply. Metrics assess the supplied labels
and the temporary endpoint projection; they do not establish calibrated energy
performance or resolve the upstream endpoint convention.

## Inspection and restart

`submission.log` records the initial plan. Generated configs, split manifests,
software pins and stage artifacts remain in the workspace. To inspect or advance
the controller from any shell:

```bash
run=/sdf/data/neutrino/generic/spine/train/pimm/run-TIMESTAMP
"$run/submit-env/bin/python" "$run/code/spine-prod/scripts/continue_training.py" \
  status "$run/.spine-prod/continuation_pipeline.json"
bash "$run/.spine-prod/advance.sh"
```

Use the continuation controller's `retry` or `retry-cache` commands after fixing
a failed stage. Do not rerun the bootstrap or independently resubmit stages while
its controller is active. `--dry-run` bootstraps and validates a new workspace
without submitting jobs or registering a timer; use another fresh workspace for
the real launch.

Local validation covers split isolation, all stage dependencies, network/cache
consistency, filters, controller environment preservation, and real-event
augmentation alignment. Production-scale GPU convergence and the complete
campaign require execution at SLAC.

If an older launcher stopped with `Inference run directory is not empty` before
writing any submission scripts, update the spine-prod checkout and run:

```bash
"$run/submit-env/bin/python" "$run/code/spine-prod/scripts/continue_training.py" \
  retry-preflight "$run/.spine-prod/continuation_pipeline.json"
bash "$run/.spine-prod/advance.sh"
```

This narrowly repairs the S3DF preflight-lock collision: only stages stuck in
`submitting`, with no recorded jobs and no artifacts beyond the empty preflight
lock, return to `waiting`. Ambiguous submissions are rejected. Existing jobs,
completed stages and data remain untouched; no workspace deletion is required.

## PPN matching memory

Both launchers now pin SPINE with the PPN matching fix from PR #205, alongside
the PIMM reader fixes. Generated UResNet+PPN training configs set
`model.modules.ppn_loss.max_matching_pairs: 256000000`. Events below this
threshold use the original calculation; larger events use bounded distance
blocks without dropping training examples. The cap does not bound total GPU
memory. Throughput and cap tuning remain to be measured on the campaign.

For a fresh full-size campaign, use `launch_pimm_training_s3df.sh`; the smoke
launcher intentionally uses smaller networks and one epoch. Existing generated
workspaces are not changed by pulling this branch: they retain their source
pins and concrete configs. Do not rerun the bootstrap in an existing workspace
or start a second controller for it.
