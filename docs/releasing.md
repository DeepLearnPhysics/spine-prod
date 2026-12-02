# Releases and documentation hosting

## One-time maintainer setup

The repository supplies the build configuration; creating external projects is
an account-owner operation. No API-token secret is required for the configured
PyPI Trusted Publisher.

1. In PyPI, register a pending publisher for the new `spine-prod` project (or add
   a publisher to the existing project if already owned). Use:
   - owner: `DeepLearnPhysics`
   - repository: `spine-prod`
   - workflow: `publish.yml`
   - environment: `pypi`
2. In GitHub, create the `pypi` environment and configure the desired release
   protections. The workflow's only upload trigger is a **published GitHub
   release**, not a pull request, merge, or tag push by itself.
3. Import `DeepLearnPhysics/spine-prod` into Read the Docs with project slug
   `spine-prod`, using `.readthedocs.yaml`. Set the default branch to `main`,
   enable pull-request previews, and activate release versions as appropriate.
   Confirm the intended `https://spine-prod.readthedocs.io/` address is available.
4. Confirm the project metadata and MIT `LICENSE` are included in both distributions.
   The license matches SPINE and spinal-tap and was approved for spine-prod.

See the official [new-project Trusted Publishing instructions](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
and [Read the Docs setup guide](https://docs.readthedocs.com/platform/stable/tutorial/).
An existing `PYPI_API_TOKEN` used by sibling repositories is not needed here.

## Release procedure

1. Complete the release's cluster validation and merge the reviewed changes.
2. Update `src/spine_prod/version.py` and `CHANGELOG.md` on `main`. Keep the
   spine-prod version separate from the SPINE runtime in `DEFAULT_SPINE_VERSION`.
3. Require green tests, coverage, strict docs, and package-build checks on the
   exact release commit. The publishing workflow checks artifacts and installed
   behavior; it does not replace the full CI or cluster smoke tests.
4. Tag that commit `vX.Y.Z`, exactly matching the package version. A tag push
   builds/checks distributions but does not upload them.
5. Publish the GitHub release for that tag. The workflow builds an sdist and a
   wheel from the sdist, checks metadata, exercises the installed wheel outside
   the checkout, and publishes those same artifacts via Trusted Publishing.
6. Verify a clean environment can `pip install spine-prod==X.Y.Z` and run
   `sprod --version` and `sprod paths`. Confirm the corresponding RTD version.

PyPI versions are immutable. Fix an erroneous published release with a new
version; do not try to overwrite its files. Pre-releases should use a PEP 440
version such as `1.0.0rc1` and a matching `v1.0.0rc1` tag.

## Building documentation locally

```bash
python -m pip install -e '.[docs]'
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. This uses the same Markdown/MyST, Sphinx,
and Read the Docs theme as the hosted build; the SPINE GPU stack is unnecessary.
CI treats documentation warnings as errors and uploads HTML for review.

`docs/` is the canonical user documentation. Short README pointers remain near
configuration and source directories for repository browsing. Add new guides to
a `toctree` so users can find them through site navigation. Use relative links
between guides and explicit repository links for source/configuration files.

## Keeping the supported-config catalog current

The [supported configurations](_generated/catalog.md) page is generated at build
time from the checked-out configs and pipelines. It invokes the same `latest`
component selector as `sprod`; adding a detector or dated config updates the next
RTD build automatically. Release-version documentation stays tied to that release.

Record `training_set`, `training_recipe`, and `training_description` in the
released bundle/model `__meta__` when publishing weights. The generator uses
those explicit fields, never guesses provenance, and does not download weights
or import SPINE. Curated guides remain responsible for calibration caveats,
recommended usage, and scientific validation; availability alone is not a claim
that a new recipe has been benchmarked.
