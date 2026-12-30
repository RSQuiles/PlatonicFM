#!/usr/bin/env bash
# Step 2: evaluate -> align -> extras -> plot for every dataset in run.conf, on the models in run.conf.
# Refuses to start while embeddings are missing (see `platonic-align status`), unless --force.
#
#   bash scripts/02_analysis.sh              # SLURM job(s); grouping from run.conf (ANALYSIS_GROUP)
#   bash scripts/02_analysis.sh --group all  # dataset: one job per dataset | all: one job, datasets in sequence
#   bash scripts/02_analysis.sh --time 30:00:00   # time limit for the job(s)
#   bash scripts/02_analysis.sh --dry-run    # only write slurm/jobs/pfm_analysis__*.sbatch
#   bash scripts/02_analysis.sh --force      # run on whatever has been extracted so far
#   bash scripts/02_analysis.sh --local      # run here, in sequence (e.g. inside an interactive GPU session)
#   bash scripts/02_analysis.sh --local --quick   # fast first look: K=99 permutations, no layer grid
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DRY=(); FORCE=0; LOCAL=0; QUICK=0; GROUP="${ANALYSIS_GROUP:-dataset}"; TIME=()
while [ $# -gt 0 ]; do
  a="$1"
  case "$a" in
    --group) GROUP="$2"; shift ;;
    --time) TIME=(--time "$2"); shift ;;
    --dry-run) DRY=(--dry-run) ;;
    --force) FORCE=1 ;;
    --local) LOCAL=1 ;;
    --quick) QUICK=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
  shift
done
[ "$QUICK" = 1 ] && [ "$LOCAL" = 0 ] && { echo "--quick only applies with --local"; exit 2; }

banner

section "extracted embeddings"
if ! platonic-align status --models "$MODELS_CSV" --datasets "$DATASETS_CSV"; then
  if [ "$FORCE" = 1 ]; then
    echo "--force: continuing with missing embeddings (analysis uses only the models extracted per dataset)"
    MFLAG=()     # let each step pick the models that exist for that dataset
  else
    echo "some embeddings are missing: wait for 01_extract.sh jobs, or pass --force"; exit 1
  fi
else
  MFLAG=(--models "$MODELS_CSV")
fi

if [ "$LOCAL" = 0 ]; then
  section "submitting analysis jobs (group=$GROUP)"
  platonic-align slurm analysis --datasets "$DATASETS_CSV" --group "$GROUP" ${MFLAG[@]+"${MFLAG[@]}"} \
    ${TIME[@]+"${TIME[@]}"} ${DRY[@]+"${DRY[@]}"} || exit 1
  cat <<EOF

monitor:  squeue --me ;  tail -f slurm/logs/pfm_analysis_<...>_<jobid>.out
step logs: slurm/logs/steps/<job>_<jobid>/analysis__<dataset>.log
results:  results/<dataset>/{performance,alignment,intrinsic_dim,information_imbalance}.parquet
figures:  results/<dataset>/figures/*.png
EOF
  exit 0
fi

ALIGN=(); [ "$QUICK" = 1 ] && ALIGN=(--K 99 --no-grid)
FAIL=0
for ds in "${DATASETS[@]}"; do
  for step in evaluate align extras plot; do
    section "$step  ($ds)"
    extra=(${MFLAG[@]+"${MFLAG[@]}"}); [ "$step" = plot ] && extra=()
    [ "$step" = align ] && extra+=(${ALIGN[@]+"${ALIGN[@]}"})
    platonic-align "$step" --dataset "$ds" ${extra[@]+"${extra[@]}"} || { echo "FAILED: $step $ds"; FAIL=1; break; }
  done
done
section "done: results/<dataset>/, figures in results/<dataset>/figures/"
exit "$FAIL"
