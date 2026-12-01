# Installing and operating spine-prod at HPC sites

Use a persistent Python venv on shared storage. Install once for a campaign,
activate it in each new submission shell, and reuse it for all submissions and
controller operations. Jobs do not run `pip install`. The host environment is
small: spine-prod, Jinja2, PyYAML, and their dependencies. GPU training and
reconstruction use the separate SPINE container.

## One-time setup

Select Python 3.10–3.13 before creating the venv. A venv retains its base
interpreter; it does not bundle a portable Python runtime. The interpreter and
any required module libraries must also be usable by the controller host.

| Site | Submission setup | Persistent installation | Training runtime / automation |
| --- | --- | --- | --- |
| S3DF | Use `python3.12`, not the old default Python | Shared `/sdf/...` directory visible to compute nodes and `sdfcron001` | SIF container; automatic SSH registration of cron on `sdfcron001` |
| NERSC | `module load python`, then verify `python3 --version` | Shared project/software directory; keep the venv out of purgeable Scratch | Shifter image; automatic `scrontab` controller; continuation state and working caches on Scratch |
| ALCF Polaris | Select the site's Python 3.11 or 3.13 environment and verify it | Shared project directory visible to submission/compute/controller hosts | Site-local SIF; PBS; continuation still needs external periodic advancement |

Aurora can use the same host installation pattern with a supported Python, but
that does **not** establish support for its accelerator/runtime stack. The
validated ALCF training workflow here is Polaris. Do not reuse a venv across
sites or machines with incompatible Python installations.

For a published release:

```bash
# S3DF; choose an absolute shared path that you own.
ENV=/sdf/data/neutrino/YOUR_PROJECT/software/spine-prod-CAMPAIGN
python3.12 -m venv "$ENV"
"$ENV/bin/python" -m pip install spine-prod
"$ENV/bin/sprod" --version
"$ENV/bin/sprod" paths
```

On NERSC or Polaris, use the selected `python3 -m venv` and a site-local shared
path instead. A regular installation bundles the configuration/pipeline/template
files: the source checkout is not needed for ordinary operation afterward.
Until the first package release is published, replace that install command with
`"$ENV/bin/python" -m pip install /absolute/path/to/spine-prod` using the reviewed
checkout, or install a built wheel. The public index does not yet establish
availability of this CLI. For reproducibility, pin `spine-prod==X.Y.Z` once
that version is released.

For development, `pip install -e /path/to/spine-prod` links to the checkout.
That is convenient for edits but also makes a checkout change visible to queued
jobs and controllers. Prefer a regular, fixed installation for real campaigns.

## Each new submission shell

```bash
# First select the same site Python/module environment used at creation.
source /absolute/shared/path/to/venv/bin/activate
sprod --version
sprod paths
sprod --pipeline dune-vd-10kt-1x8x6/full_chain_261117.yaml --help
```

Activation is optional if using `/absolute/shared/path/to/venv/bin/sprod`.
`sprod` locates its resources itself; sourcing `configure.sh` is unnecessary for
ordinary submission. If external SPINE commands need its exported search paths:

```bash
source "$(sprod paths)/configure.sh"
```

Keep campaign-specific environment overrides in your launch script, including
private calibration paths, an explicit SPINE image override, and the Polaris SIF
path. They are not installed by pip. Select account/resources in the submission:
S3DF `neutrino:ml-dev`, NERSC your allocation (for example `m5252`), or Polaris
`neutrinoGPU::SpineDev` where authorized. These examples do not grant access.
See [runtime overrides](runtime.md) and [continuation storage and automation](training-continuation.md).

For joint ROOT inputs, install the optional dependency once with
`pip install "spine-prod[joint]"`. Host-side asset preloading additionally
needs SPINE's configuration API. Neither is required for ordinary non-joint job
submission; compute-side SPINE comes from its image.

## Updates and lifetime

A `git pull` updates an editable install, but **does not update a regular
installation**. To adopt changes, build a new venv and install the new reviewed
checkout/wheel there. New campaigns use the new environment. Keep old ones until
all jobs, recovery work, and automation that reference them are finished.

Generated scripts and cron registrations contain absolute entry-point and
interpreter paths. Do not move, delete, or upgrade that installation underneath
an active campaign. In particular, moving from the old `scripts/` layout is not
a transparent update of running campaigns. See the
[active-campaign migration note](training-continuation.md#migrating-to-the-packaged-cli).

A useful launch-script header is simply:

```bash
source /absolute/shared/path/to/campaign-venv/bin/activate
# Site module setup, when needed, belongs before activation.
# Optional runtime/calibration environment overrides go here.
sprod --pipeline ... --workspace ...
```

## Why not another container?

Keep the launcher in a venv for now. It must call the site's scheduler clients,
SSH, cron tools, and filesystem services. A launcher image would require exposing
those tools, credentials, and site libraries through another container boundary.
It would not replace the SPINE GPU image or the external continuation controller.
A small wheel plus a reusable venv solves the packaging problem with fewer site
integration requirements. A self-contained Python environment can be considered
later if a site's Python cannot run reliably on its controller host.
