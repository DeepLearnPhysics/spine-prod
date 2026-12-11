# SPINE Model Configurations

This directory owns model definitions shared by training and inference. Model
files must not own datasets, training schedules, deployed checkpoint paths, or
post-processing settings.

The tree separates two independent forms of versioning:

- `common/` contains detector-independent model structures tied to a SPINE
  model-schema generation, such as `base_v1.yaml` and `network_v1.yaml`.
- detector directories such as `generic/`, `nd-lar/`, and `protodune-sp/`
  contain immutable dated model revisions which derive from a pinned common
  structure and supply all detector-dependent parameters.

For example:

```yaml
include: model/generic/graph_spice/model_240805.yaml
```

Imports are rooted at `config/` through `SPINE_CONFIG_PATH`. `sprod` configures this path for jobs. For direct SPINE use, source
`"$(sprod paths)/configure.sh"` first.

Common structures are not mutable aliases. An incompatible SPINE model-schema
change creates a new common version rather than changing `base_v1.yaml` in
place. Detector revisions use the `YYMMDD` convention and derive directly from
their common version instead of chaining through previous detector revisions.

Component versions evolve independently. The historical generic full-chain
revisions use UResNet, shower GrapPA, and track GrapPA revision `240718`, while
UResNet-PPN, Graph-SPICE, and interaction GrapPA also have `240805` revisions
because their configurations changed. The three GrapPA stages additionally
have `260828` revisions based on SPINE's current standalone examples. The
interaction loss intentionally omits closest-node relabeling because its
particle-group nodes have unambiguous targets. A future full-chain model will
pin the required revision of each component explicitly.

UResNet-PPN composes the common UResNet network and loss because UResNet is its
segmentation component. Graph-SPICE instead owns a dedicated UResNet embedder
configuration, following SPINE's canonical Graph-SPICE example; its input,
kernel, and required spatial extent differ from standalone UResNet.

The three GrapPA directories correspond to the independently trainable
full-chain stages: shower-fragment aggregation and primary identification,
track-fragment aggregation, and particle-interaction aggregation with particle
classification. Their common structures follow SPINE's standalone GrapPA
examples, while dated generic revisions preserve historical detector-specific
radii, grouping behavior, losses, and layer widths.

ProtoDUNE-SP additionally composes a binary UResNet deghosting module and its
detector calibration ahead of UResNet-PPN. Its `260210` leaves preserve the
deployed full-chain definition exactly; proposed migrations to newer SPINE
defaults belong in a new dated model revision.

ND-LAr uses the five learned stages of the generic chain without deghosting.
All six deployed revisions from `240819` through `260409` have canonical full
chain compositions here. They reuse dated component leaves when the network is
unchanged and record changes to spatial extent, graph-distance limits, local
feature radii, the six-class interaction PID head, and interaction-layer width.
The `250806` model deliberately repeats the `250515` component selection: its
distinction is stochastic-overlay training rather than architecture.

2x2 has canonical five-component compositions for both supported releases,
`240719` and `240819`. Inference wrappers add only their deployed checkpoint.
Standalone training and cache producers select the same network and loss
leaves, preserving the July/August PPN and Graph-SPICE differences. The ND-LAr
`240819` debug composition has different settings and is not the 2x2 model
source.

The new 2x2 `261007` candidate adopts current common PPN and shower-primary
losses, local 5-voxel GrapPA features, and overlap-aware reconstructed-particle
supervision. Its standalone and full-chain interaction losses are separate:
only reconstructed-particle/cache targets use the IoU and closest-primary
policy. Full-chain interaction grouping runs through tracks, while the 2x2
six-class PID head and graph-distance limits remain pinned.

ProtoDUNE-VD has canonical compositions for the released `260118` and `260128`
chains; the `261209` release deploys the `261014` model below. Both select the same six learned components and collection-charge
calibration, with `protodunevd_v5` geometry available during checkpoint export.
They retain the five-class PID head and the configured interaction PID,
primary, and edge losses. Their separately versioned evaluation bundles select
the corresponding released post-processing recipe.

The ProtoDUNE-VD `261014` training candidate retains the six deployed network
architectures and widens the interaction PID head to six classes (adding kaons). Its charge calibration uses 200
electrons/ADC, the inverse VD MC calorimetry constant. Reconstructed-particle
PID and primary targets use truth-group IoU filtering and closest-primary
selection, and its existing orientation head receives explicit supervision.
Standalone and full-chain interaction objectives remain separate. The `261209`
inference release deploys this model with checksummed weights.

DUNE-HD `dune-hd-10kt-1x2x6/` provides the `261022` training recipe with
six PID classes and the released FD-HD network architectures. It corrects
collection calibration upstream to `1 / 0.005045` electrons/ADC and uses
IoU-filtered interaction PID/primary supervision plus orientation targets.
Its post-processing removes the historical compensating gain. The released
`261130` inference bundle selects this recipe and the checkpoint trained on
HD MPV/MPR v3; earlier dated inference bundles remain unchanged.

DUNE-VD `dune-vd-10kt-1x8x6/` derives its `261117` recipe from HD, with
VD geometry and collection gain `1 / 0.005292` electrons/ADC. Its released
`261130` inference model was trained on VD MPV/MPR v0. Both FD productions
use a 50/50 balance of CC-like and NC-like MPV events.

Historical FD-HD `260202` and `260510` compositions preserve the released
networks, objectives, and calibration. The `260626` pipeline reuses `260510`
training components and selects the June post-processing revision.

SBND has eight canonical model compositions (`240720`, `240814`, `250328`,
`250901`, `260304`, `260316`, `260501`, `260521`) supporting all 12 deployed
chains. Identical network/loss leaves are shared across revisions. Inference
wrappers add only deployed weights. All models retain five interaction PID
classes and orientation supervision. Geometry changes from `sbndv2-4` to
`sbndv2-6` in May 2026; historical charge rescaling, calibration, PPN policies,
GrapPA radii and grouping remain pinned to the released definitions.

The SBND `261029` candidate retains May networks and moves the simulation gain
correction before recombination. Reconstructed-particle PID/primary objectives
use group IoU filtering and closest-primary supervision, with orientation targets
retained. Its standalone interaction objective remains distinct.

ICARUS now owns canonical compositions for all 12 deployed average-charge and
collection-only chains, from `240719` through `co_260501`. Identical network and
loss leaves are shared; the `co_` qualifier is retained where it distinguishes a
released model. The geometry remains `icarus_v4`, with five interaction PID
classes. Historical inference wrappers retain their checkpoint URLs and hashes.
The August 2024 collection-only deghosting input is owned by its dated IO bundle.

The additional ICARUS `co_261106` candidate retains the May 2026 networks and
dedicated MPV/MPR v05 training gain/lifetime databases, fixed drift velocity,
and public transparency corrections at run 9435. It adds group-IoU-filtered PID/primary
supervision, closest-primary selection, and an explicit orientation objective.
Released ICARUS models have an orientation head but no orientation loss; that
historical distinction is preserved. Standalone cached-graph losses remain
separate from the full-chain target-generation policy. There is no new released
inference checkpoint or change to latest inference selection.
