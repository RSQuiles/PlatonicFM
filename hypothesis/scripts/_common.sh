# Sourced by 00_check.sh, 01_extract.sh, 02_analysis.sh: loads run.conf, activates the analysis env.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_CONF="${RUN_CONF:-$ROOT/scripts/run.conf}"
[ -f "$RUN_CONF" ] || { echo "run config not found: $RUN_CONF"; exit 1; }
# shellcheck source=run.conf
source "$RUN_CONF"

join() { local IFS=,; echo "$*"; }
MODELS_CSV="$(join "${MODELS[@]}")"
DATASETS_CSV="$(join "${DATASETS[@]}")"
[ -n "$MODELS_CSV" ] && [ -n "$DATASETS_CSV" ] || { echo "MODELS and DATASETS must not be empty ($RUN_CONF)"; exit 1; }

[ -n "${CONDA_SETUP:-}" ] && eval "$CONDA_SETUP"
command -v conda >/dev/null 2>&1 || { echo "conda not found; set CONDA_SETUP in $RUN_CONF"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u; conda activate "${ANALYSIS_ENV:-platonic_align}" || exit 1; set -u
cd "$ROOT"

section() { printf '\n[%s] ==== %s ====\n' "$(date '+%F %T')" "$*"; }
banner() {
  echo "project:  $ROOT"
  echo "config:   $RUN_CONF"
  echo "models:   ${#MODELS[@]}  ($MODELS_CSV)"
  echo "datasets: ${#DATASETS[@]}  ($DATASETS_CSV)"
}
