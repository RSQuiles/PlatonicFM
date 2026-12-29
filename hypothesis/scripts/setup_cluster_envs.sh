#!/usr/bin/env bash
# Create every conda env this project needs, on the cluster login node (needs pip/conda + GitHub access only).
# Run from anywhere AFTER the project, data/ and checkpoints/ have been copied over (README: Offline cluster setup).
#
#   bash scripts/setup_cluster_envs.sh                 # all envs
#   bash scripts/setup_cluster_envs.sh uce scgpt       # only some: analysis geneformer scgpt scfoundation uce tf scvi
#
# Environment variables:
#   CONDA_SETUP   command that makes `conda` available, e.g. "module load miniforge3"   (default: none)
#   REPOS         where UCE and scFoundation are cloned                                  (default: ~/repos;
#                 if you change it, update the `repo:` entries in configs/models.yaml)
#   TORCH_INDEX   reinstall torch from this wheel index in the GPU envs, for old drivers,
#                 e.g. https://download.pytorch.org/whl/cu118                            (default: keep PyPI torch)
#   FORCE=1       delete and recreate envs that already exist                            (default: reuse them)
#
# Idempotent: existing envs are updated in place (pip installs re-run), repos are not re-cloned.
# Ends with an import smoke test per env and `platonic-align check`.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPOS="${REPOS:-$HOME/repos}"
SELECTED="${*:-analysis geneformer scgpt scfoundation uce tf scvi}"
LOGDIR="$ROOT/work/env_setup"; mkdir -p "$LOGDIR"
declare -A STATUS

log()  { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
want() { [[ " $SELECTED " == *" $1 "* ]]; }

# ---------------------------------------------------------------------------- conda
[ -n "${CONDA_SETUP:-}" ] && eval "$CONDA_SETUP"
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load it first (e.g. CONDA_SETUP='module load miniforge3' bash $0)"; exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
SOLVER=conda; command -v mamba >/dev/null 2>&1 && SOLVER=mamba
echo "project: $ROOT"
echo "repos:   $REPOS"
echo "solver:  $SOLVER   envs: $SELECTED"

env_exists() { conda env list | awk '{print $1}' | grep -qx "$1"; }

# create_env <env-name> <yml>; leaves the env activated
create_env() {
  local name="$1" yml="$2"
  if env_exists "$name" && [ "${FORCE:-0}" = 1 ]; then
    echo "  FORCE=1: removing $name"; conda env remove -y -n "$name" >/dev/null
  fi
  if env_exists "$name"; then
    echo "  $name exists: updating from $yml"
    $SOLVER env update -n "$name" -f "$yml" || return 1
  else
    echo "  creating $name from $yml"
    $SOLVER env create -f "$yml" || return 1
  fi
  conda activate "$name"
}

maybe_torch_index() {  # reinstall the env's torch version from TORCH_INDEX (keeps the pinned version)
  [ -z "${TORCH_INDEX:-}" ] && return 0
  local v; v="$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
  echo "  reinstalling torch==$v from $TORCH_INDEX"
  pip install --force-reinstall --no-deps "torch==$v" --index-url "$TORCH_INDEX"
}

clone() {  # clone <github-slug> <dest>
  if [ -d "$2/.git" ]; then echo "  have $2"; else git clone --depth 1 "https://github.com/$1" "$2"; fi
}

# importing the subpackages (not just the top level) catches an incomplete checkout
PKG="platonic_align.data.prepare, platonic_align.embeddings.extract"
torch_info='import torch; print("  torch", torch.__version__, "cuda build", torch.version.cuda, "| gpu visible:", torch.cuda.is_available())'

# run_env <key> <function>: run one env's setup, log it, record OK/FAILED
run_env() {
  local key="$1" fn="$2"
  want "$key" || return 0
  log "env: $key  (log: $LOGDIR/$key.log)"
  ( set -e; "$fn" ) 2>&1 | tee "$LOGDIR/$key.log"
  if [ "${PIPESTATUS[0]}" = 0 ]; then STATUS[$key]=OK; else STATUS[$key]=FAILED; fi
  conda activate base 2>/dev/null || true
}

# ---------------------------------------------------------------------------- envs
setup_analysis() {
  create_env platonic_align "$ROOT/envs/platonic_align.yml"
  pip install -e "$ROOT[analysis]"
  maybe_torch_index
  python -c "import $PKG, platonic_align.check, scanpy, sklearn, matplotlib, pyarrow; print('  imports ok')"
  python -c "$torch_info"
}

setup_geneformer() {
  [ -f "$ROOT/checkpoints/Geneformer/setup.py" ] || { echo "  missing checkpoints/Geneformer (copy it first)"; return 1; }
  create_env pfm-geneformer "$ROOT/envs/geneformer.yml"
  pip install -e "$ROOT/checkpoints/Geneformer"
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  python -c "from geneformer import TranscriptomeTokenizer; import transformers, $PKG; print('  imports ok, transformers', transformers.__version__)"
  python -c "$torch_info"
}

setup_scgpt() {
  create_env pfm-scgpt "$ROOT/envs/scgpt.yml"
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  python -c "import scgpt, torchtext, $PKG; print('  imports ok, scgpt', getattr(scgpt, '__version__', '?'))"
  python -c "$torch_info"
}

setup_scfoundation() {
  clone biomap-research/scFoundation "$REPOS/scFoundation"
  create_env pfm-scfoundation "$ROOT/envs/scfoundation.yml"
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  (cd "$REPOS/scFoundation/model" && python -c "import sys; sys.path.insert(0, '.'); import load, einops, local_attention, $PKG; print('  imports ok')")
  python -c "$torch_info"
}

setup_uce() {
  clone snap-stanford/UCE "$REPOS/UCE"
  create_env pfm-uce "$ROOT/envs/uce.yml"
  pip install -r "$REPOS/UCE/requirements.txt"   # pins torch 2.1.1, scanpy 1.10.2, accelerate 0.24
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  (cd "$REPOS/UCE" && python -c "import sys; sys.path.insert(0, '.'); import model, accelerate, $PKG; print('  imports ok')")
  python -c "$torch_info"
}

setup_tf() {
  create_env pfm-transcriptformer "$ROOT/envs/transcriptformer.yml"
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  transcriptformer --help >/dev/null && python -c "import $PKG; print('  transcriptformer CLI ok')"
  python -c "$torch_info"
}

setup_scvi() {
  create_env pfm-scvi "$ROOT/envs/scvi.yml"
  pip install -e "$ROOT" --no-deps
  maybe_torch_index
  python -c "import scvi, $PKG; print('  imports ok, scvi-tools', scvi.__version__)"
  python -c "$torch_info"
}

mkdir -p "$REPOS"
run_env analysis     setup_analysis
run_env geneformer   setup_geneformer
run_env scgpt        setup_scgpt
run_env scfoundation setup_scfoundation
run_env uce          setup_uce
run_env tf           setup_tf
run_env scvi         setup_scvi

# ---------------------------------------------------------------------------- summary
log "summary"
for k in analysis geneformer scgpt scfoundation uce tf scvi; do
  want "$k" && printf '  %-7s %s\n' "${STATUS[$k]:-?}" "$k"
done
echo "  (GPU visibility is false on login nodes; that is expected)"

if env_exists platonic_align; then
  log "platonic-align check (files, repos, probes, envs)"
  conda activate platonic_align && (cd "$ROOT" && platonic-align check --only-missing) || true
fi
for k in "${!STATUS[@]}"; do [ "${STATUS[$k]}" = OK ] || exit 1; done
