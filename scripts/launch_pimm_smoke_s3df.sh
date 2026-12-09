#!/usr/bin/env bash
# Bootstrap pinned sources and submit the one-epoch PIMM pipeline at S3DF.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: launch_pimm_smoke_s3df.sh --workspace /sdf/.../new-run [options]

  --account NAME          SLURM account (default: neutrino:ml-dev)
  --data-root PATH        Campaign data directory (default: doraemon_2026_f3_10k)
  --tasks TOKEN           PIMM task selection (default: j000000-000004)
  --train-events N        Training events (default: 8)
  --validation-events N   Following, disjoint validation events (default: 4)
  --image PATH            Existing SPINE v1.5.7 SIF; otherwise pull if absent
  --dry-run               Prepare everything and render jobs without submitting

Run on an S3DF login node with git, python3.12, singularity and sbatch.
Use a fresh workspace visible on worker nodes. No existing checkout is changed.
The default SPINE commit includes v1.5.7, current main and PIMM PR #192.
Override SPINE_REF, PIMM_REF or SPINE_PROD_REF only for deliberate experiments.
EOF
}

workspace=""
account="neutrino:ml-dev"
data_root="/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data"
tasks="j000000-000004"
train_events=8
validation_events=4
image="/sdf/data/neutrino/images/spine_v1-5-7.sif"
dry_run=()
while (($#)); do
    case "$1" in
        --workspace) workspace=$2; shift 2 ;;
        --account) account=$2; shift 2 ;;
        --data-root) data_root=$2; shift 2 ;;
        --tasks) tasks=$2; shift 2 ;;
        --train-events) train_events=$2; shift 2 ;;
        --validation-events) validation_events=$2; shift 2 ;;
        --image) image=$2; shift 2 ;;
        --dry-run) dry_run=(--dry-run); shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$workspace" ]] || { usage >&2; exit 2; }
for command in git python3.12 singularity; do
    command -v "$command" >/dev/null || { echo "Missing command: $command" >&2; exit 1; }
done
python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12."'
if ((${#dry_run[@]} == 0)); then
    command -v sbatch >/dev/null || { echo "Run this on S3DF (sbatch missing)." >&2; exit 1; }
fi
[[ -d "$data_root" ]] || { echo "Campaign not found: $data_root" >&2; exit 1; }
[[ ! -e "$workspace" ]] || { echo "Use a fresh workspace: $workspace" >&2; exit 1; }
mkdir -p "$workspace"
workspace=$(cd "$workspace" && pwd -P)
data_root=$(cd "$data_root" && pwd -P)
# These paths enter generated shell commands and Singularity bind lists.
safe_path='^[a-zA-Z0-9_./-]+$'
for path in "$workspace" "$data_root" "$image"; do
    if [[ ! "$path" =~ $safe_path ]]; then
        echo "Use simple absolute paths without spaces or shell metacharacters: $path" >&2
        exit 2
    fi
done

spine_ref=${SPINE_REF:-9e9a33c1a9079573e28b9bdd7afd4b85dbe2f12b}
pimm_ref=${PIMM_REF:-73b7703923806be86efc7fbcb8aecf1f5800f045}
prod_ref=${SPINE_PROD_REF:-feature/pimm-smoke}
mkdir "$workspace/code" "$workspace/python" "$workspace/cache-env"
clone_ref() {
    local repository=$1 revision=$2 destination=$3 commit
    git clone --filter=blob:none "$repository" "$destination"
    commit=$(git -C "$destination" rev-parse --verify "$revision^{commit}" 2>/dev/null) || \
        commit=$(git -C "$destination" rev-parse --verify "origin/$revision^{commit}")
    git -C "$destination" checkout --detach "$commit"
}
clone_ref https://github.com/DeepLearnPhysics/spine.git "$spine_ref" "$workspace/code/spine"
clone_ref https://github.com/OmarAlterkait/pimm-data.git "$pimm_ref" "$workspace/code/pimm-data"
clone_ref https://github.com/DeepLearnPhysics/spine-prod.git "$prod_ref" "$workspace/code/spine-prod"
spine="$workspace/code/spine"
prod="$workspace/code/spine-prod"
git -C "$spine" merge-base --is-ancestor v1.5.7 HEAD

if [[ ! -f "$image" ]]; then
    image="$workspace/spine_v1-5-7.sif"
    singularity pull "$image" docker://ghcr.io/deeplearnphysics/spine:1.5.7
fi
image=$(cd "$(dirname "$image")" && pwd -P)/$(basename "$image")
export SPINE_CONTAINER_PATH="$image" SPINE_CONTAINER_VERSION=1.5.7
export SPINE_PROD_BASEDIR="$prod" SPINE_CONFIG_PATH="$prod/config"
export SINGULARITYENV_SPINE_CONFIG_PATH="$prod/config"
export SPINE_CONTAINER_PATH_AUTO=0 SPINE_CONTAINER_VERSION_AUTO=0
export SINGULARITYENV_PYTHONPATH="$spine/src:$workspace/code/pimm-data/src:$workspace/python"
export SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_NUMBA_NUM_THREADS=8
export SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_MPLCONFIGDIR="$workspace/cache-env/matplotlib"
export SINGULARITYENV_NUMBA_CACHE_DIR="$workspace/cache-env/numba"
runtime=(singularity exec --bind "$workspace,$data_root" "$image")

# Keep compiled torch/sparse dependencies from the image. Install only the
# HDF5 filter into an isolated directory, never into the user's Python site.
"${runtime[@]}" python3 -m pip install --no-deps --target "$workspace/python" 'hdf5plugin>=4'
"${runtime[@]}" python3 -c 'import torch, MinkowskiEngine, torch_cluster, torch_geometric, hdf5plugin, spine, pimm_data; from spine.version import __version__; print("SPINE", __version__)'
# Use S3DF's explicit host interpreter; the container retains its own Python
# to match its compiled torch and sparse-convolution dependencies.
python3.12 -m venv "$workspace/submit-env"
"$workspace/submit-env/bin/python" -m pip install -r "$prod/requirements.txt"

{
    for repository in spine pimm-data spine-prod; do
        printf '%s ' "$repository"
        git -C "$workspace/code/$repository" rev-parse HEAD
    done
    printf 'image %s\ndata_root %s\ntasks %s\n' "$image" "$data_root" "$tasks"
    "${runtime[@]}" python3 -m pip freeze --path "$workspace/python"
} > "$workspace/software.txt"

"${runtime[@]}" python3 "$prod/scripts/pimm_smoke.py" --workspace "$workspace" \
    --data-root "$data_root" --tasks "$tasks" --train-events "$train_events" \
    --validation-events "$validation_events"

# submit.py records every rendered batch script and scheduler dependency.
"$workspace/submit-env/bin/python" "$prod/submit.py" \
    --pipeline "$workspace/pipeline.yaml" --workspace "$workspace" \
    --spine-path "$spine" --account "$account" \
    --bind-paths "$workspace,$data_root" "${dry_run[@]}" \
    2>&1 | tee "$workspace/submission.log"
