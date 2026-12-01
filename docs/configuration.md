# Configuration composition


SPINE uses YAML configurations throughout. User-facing configs are either
versioned `.yaml` files such as `infer/icarus/full_chain_co_260501.yaml` or
detector shorthands such as `infer/icarus` or `infer/icarus/latest`, which
generate a composite YAML config at submission time.

### Config Organization

```
<family>/<detector-or-scope>/
├── ...                           # Family-specific configs and components
└── modifier/                     # Optional family-local modifier YAMLs
```

Named modifiers are resolved within the base configuration's family and scope.
For example, `convert/icarus/truth_*.yaml` uses modifiers under
`convert/icarus/modifier/`, while `train/generic/uresnet/train_*.yaml` uses
modifiers under `train/generic/modifier/`. Explicit modifier file paths remain
available for intentional cross-family composition.

### Example: ICARUS Configurations

```bash
# Latest composite request (generated at submission time)
infer/icarus/latest

# Latest data-only configuration
infer/icarus/latest --apply-mods data

# Latest NuMI configuration
infer/icarus/latest --apply-mods numi

# Specific version with cosmic overlay
infer/icarus/full_chain_co_260501.yaml

# Data with lite outputs
infer/icarus/full_chain_co_260501.yaml --apply-mods data lite
```

See individual config directories for detector-specific documentation.

## Descriptors and ordered stages

Implementation selectors use `provider`. Metadata names, instance identities,
detector fields, and the loader's `collate_fn` field keep their meanings. Parser
schemas remain mappings keyed by output product. A descriptor uses inline
parameters or a nested `config`, never both.

Full-chain, post-processing, analysis, augmentation, SBND model calibration, and
ProtoDUNE-SP model calibration use ordered `stages`. Names are unique within each
list; omit `provider` when it equals `name`. Execution order is explicit. Stages have no `priority`.
Manager settings such as analysis `overwrite` remain outside the list.

```yaml
post:
  stages:
    - name: direction
      run_mode: both
    - name: calorimetry
      provider: calo_ke
      config:
        scaling: 1.0
```

Apply a modifier after its base configuration. Match the target's inline or
nested parameter form:

```yaml
override:
  post.stages~:
    - update:
        name: calorimetry
        changes:
          config:
            scaling: 1.1
    - insert:
        after: calorimetry
        value:
          name: fiducial
          margin: 25.0
          mode: meta
    - remove:
        name: direction
```

An edit requires its list, target, and insertion anchor to exist. It cannot use
`optional_paths`. A later replacement of an entire list discards earlier edits.
Named updates merge parameters; they cannot delete individual fields. Where a
parameter must disappear, the modifier removes and reinserts the complete stage
at its original position. Setting a parameter to `null` does not delete it.

Overrides run before removals at every include boundary. Avoid redundant
removals: a missing target is an error, not an optional operation.

## Calibration exceptions that preserve composition

Two calibration cases deliberately retain the supported mapping form:

- **ICARUS in-model calibration.** Systematic modifiers compose priority-10
  response/gain/field corrections with priority-9 smearing. Their order must stay
  correct in either modifier order. Named edits cannot conditionally anchor a
  correction before smearing when it exists and before gain otherwise. Retaining
  these mappings and their priorities preserves all tested combinations. Their
  implementation selectors still use `provider`.
- **Calibration inside a post-processing stage.** The outer post manager uses
  `stages`, but its calibration corrections remain a mapping. The supported named-edit syntax cannot
  traverse an outer named list to edit an inner named list. Replacing the entire
  inner list for every lifetime/transparency/data modifier would overwrite other
  composed corrections. Outer `post.stages~` updates merge these ordinary nested
  calibration parameters safely.

Keep these mapping forms until a replacement preserves modifier composition.
The optional SBND `predeghost_scale` modifier defaults to **1.03**; production
bases do not enable it. See the [SBND example](../config/infer/sbnd/README.md#pre-deghosting-charge-scale).

## Data modifier compatibility

Prefer automatic compatible modifier selection, or pin a version compatible
with the base model and post-processing stages. Named-list targets are required.

| Pipeline post version | Data modifier |
| --- | --- |
| ICARUS `250303` | `data:250303` |
| ICARUS `>=250625` | `data:250625` |
| SBND `<=250328` (model `<260501`) | `data:240720` or `data:250328`, subject to their other constraints |
| SBND `>=250818` (model `<260501`) | `data:250818`, or `data:250901` for its existing calibration choice |
| SBND model `>=260501` | `data:260501` |

The analyzer fragment `test/common/full_chain/analyzers_v1.yaml` must be loaded
with a full-chain base containing `post.match`; a standalone fragment is not an
executable analysis configuration.
