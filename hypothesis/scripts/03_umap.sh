#!/usr/bin/env bash
# Sanity check: UMAP of every model's embedding for every dataset in run.conf (models not yet
# extracted are skipped). Figures: results/<dataset>/figures/<model>/umap_<key>_<layer>.png
#
#   bash scripts/03_umap.sh                  # one CPU SLURM job for all datasets
#   bash scripts/03_umap.sh --local          # run here (e.g. in an interactive session)
#   bash scripts/03_umap.sh --dry-run        # only write slurm/jobs/pfm_umap.sbatch
#   bash scripts/03_umap.sh --layer 6        # another stored layer instead of the final one (--local or job)
#   bash scripts/03_umap.sh --models scgpt-human,pca50 --datasets census_human_5k   # override run.conf selection
#   bash scripts/03_umap.sh --local --color cell_type,tissue_general   # other obs columns (--local only)
#   bash scripts/03_umap.sh --local --overwrite                        # recompute cached coordinates
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

LOCAL=0; DRY=(); LAYER=final; LOCAL_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --local) LOCAL=1 ;;
    --dry-run) DRY=(--dry-run) ;;
    --layer) LAYER="$2"; shift ;;
    --models) MODELS_CSV="$2"; IFS=, read -r -a MODELS <<< "$2"; shift ;;
    --datasets) DATASETS_CSV="$2"; IFS=, read -r -a DATASETS <<< "$2"; shift ;;
    --color) LOCAL_ARGS+=(--color "$2"); shift ;;
    --overwrite) LOCAL_ARGS+=(--overwrite) ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ "$LOCAL" = 0 ] && [ ${#LOCAL_ARGS[@]} -gt 0 ] && { echo "--color/--overwrite only apply with --local"; exit 2; }

banner
echo "layer:    $LAYER"

section "extracted embeddings"
platonic-align status --models "$MODELS_CSV" --datasets "$DATASETS_CSV" || echo "(missing models are skipped)"

if [ "$LOCAL" = 0 ]; then
  section "submitting UMAP job"
  platonic-align slurm umap --datasets "$DATASETS_CSV" --models "$MODELS_CSV" --layer "$LAYER" ${DRY[@]+"${DRY[@]}"} || exit 1
  echo "monitor: squeue --me ; tail -f slurm/logs/pfm_umap_<jobid>.out"
  echo "figures: results/<dataset>/figures/<model>/umap_*.png"
  exit 0
fi

FAIL=0
for ds in "${DATASETS[@]}"; do
  section "umap ($ds)"
  platonic-align umap --dataset "$ds" --models "$MODELS_CSV" --layer "$LAYER" ${LOCAL_ARGS[@]+"${LOCAL_ARGS[@]}"} \
    || { echo "FAILED: umap $ds"; FAIL=1; }
done
section "figures in results/<dataset>/figures/<model>/umap_*.png"
exit "$FAIL"
