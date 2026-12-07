# PIMM one-epoch smoke at SLAC

Run `scripts/launch_pimm_smoke_s3df.sh` on an S3DF login node. It clones isolated
SPINE, pimm-data and spine-prod checkouts, prepares the runtime, and submits the
pipeline through spine-prod. Existing checkouts are untouched.
Host setup and submission use S3DF's `python3.12` explicitly. Container commands
use the image's Python, matching its compiled model dependencies.

```bash
bash scripts/launch_pimm_smoke_s3df.sh \
  --workspace /sdf/data/neutrino/USER/pimm-smoke-001 \
  --account neutrino:ml-dev
```

Use your writable shared workspace and allocation account. The default input is
`/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data`;
no detector files are copied locally. `--tasks` defaults to `j000000-000004`.
`--dry-run` installs dependencies and writes configs and submission plans without
submitting jobs. Use a new workspace for the subsequent real launch.

The SPINE pin includes v1.5.7, PIMM PR #192 and the integer batch-count
conversion fix needed for large graphs. The container defaults to
`/sdf/data/neutrino/images/spine_v1-5-7.sif`; if absent, the launcher pulls the
1.5.7 image into the workspace. `--image` selects an existing SIF. The container
supplies torch, MinkowskiEngine and graph dependencies. Only the HDF5 filter is
installed into a separate dependency directory. `software.txt` records source
commits, the image path and added packages. Source overrides are available through
`SPINE_REF`, `PIMM_REF` and `SPINE_PROD_REF`.

Two preparation jobs read native PIMM hits with on-sensor selection and write
typed SPINE V2 products. Defaults are events 0–7 for training and 8–11 for
validation; `--train-events` and `--validation-events` change these disjoint ranges.
Spatial products use 4.32 mm voxels, and particle, coordinate and PPN parsers all
enable the temporary endpoint-time correction. Source truth identities remain in
the prepared files. Later stages read those files, giving the generic cache joins
a stable, ordinary HDF5 source identity. The HDF5 datasets omit the stored
transport index aliases so cache entries use compact staged-file row numbers;
original campaign indexes remain available in `event_info` and the prepared file.

The pipeline trains UResNet+PPN, Graph-SPICE, shower GrapPA, track GrapPA and
interaction GrapPA for exactly one epoch each, with validation and best-checkpoint
publication. Early stopping is disabled. It generates segmentation, fragment-graph
and particle-graph caches for both splits and exports the assembled checkpoint.
Dependencies enforce producer completion before consumers run. Models use reduced
width/depth consistently across training, cache generation and export; minibatch
size is one. This is an execution smoke, not a convergence or physics benchmark.
In particular, poor one-epoch predictions can leave downstream targets ineligible;
inspect losses and supervised counts before treating a completed job as useful
training. The independent SPINE smoke tests check supervision using controlled
targets and remain a separate diagnostic.

Graph materialization requests the standard single-GPU S3DF profile's 28 CPUs
and 224 GB host-memory allowance: untrained predictions can produce many
fragments. Local checks completed preparation, the UResNet+PPN epoch, both
segmentation caches, and the Graph-SPICE epoch/checkpoint. Fragment-graph
materialization exceeded the local 16 GB Docker memory limit; the remaining
pipeline stages still require execution on SLAC. The SLURM submission itself
has been dry-run validated, not submitted from the development machine.

The launcher does not submit anything during development or local testing. Its
default invocation on SLAC does submit jobs. Inspect `submission.log` and the
stage directories for scheduler IDs, rendered scripts, logs, checkpoints and
cache manifests. The recipe uses explicit S3DF profiles and ordinary SLURM
dependencies; it does not install a continuation service or cron entry.
Keep the workspace and runtime directories until every job has finished.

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
