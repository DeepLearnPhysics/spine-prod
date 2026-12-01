# dune-vd-10kt-1x8x6 inference configurations

## Production release 261130

Use `infer/dune-vd-10kt-1x8x6/full_chain_261130.yaml` for the November 30, 2026 model.
It downloads the public checkpoint with SHA-256 verification and uses the model,
geometry and upstream calibration from training recipe `261117`.

Training dataset: **DUNE-VD MPV/MPR v0**.
The MPV component balances **CC-like and NC-like events 50/50**. This describes
the MPV topology mix, not the ratio of MPV to MPR events.

The release date identifies the trained weights; the training recipe retains its
original date so it can be reused for later datasets and releases.
