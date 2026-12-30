#!/usr/bin/env bash
# Step 1: submit embedding extraction for every model x dataset in run.conf (already-extracted pairs are skipped).
#
#   bash scripts/01_extract.sh                    # grouping from run.conf (EXTRACT_GROUP)
#   bash scripts/01_extract.sh --group model      # pair | model | all
#   bash scripts/01_extract.sh --dry-run          # only write slurm/jobs/*.sbatch
#   bash scripts/01_extract.sh --overwrite        # re-extract existing pairs
#   bash scripts/01_extract.sh --time 12:00:00    # time limit for every job
#   bash scripts/01_extract.sh --skip-check       # do not run `platonic-align check` first
#   bash scripts/01_extract.sh --local            # run here, all steps in sequence (group=all), e.g. inside
#                                                 # an interactive GPU allocation; Ctrl-C keeps finished pairs
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

GROUP="${EXTRACT_GROUP:-pair}"; ARGS=(); CHECK=1; LOCAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --group) GROUP="$2"; shift ;;
    --dry-run|--overwrite) ARGS+=("$1") ;;
    --time) ARGS+=(--time "$2"); shift ;;
    --skip-check) CHECK=0 ;;
    --local) LOCAL=1; ARGS+=(--local) ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done

banner
[ "$LOCAL" = 1 ] && GROUP=all && echo "mode:     local (all steps in sequence in this shell)"
echo "group:    $GROUP"

if [ "$CHECK" = 1 ]; then
  section "pre-flight check"
  platonic-align check --models "$MODELS_CSV" --datasets "$DATASETS_CSV" --only-missing \
    || { echo "missing inputs: fix them or pass --skip-check"; exit 1; }
fi

if [ "$LOCAL" = 1 ]; then
  section "running extraction locally"
  platonic-align slurm extract --models "$MODELS_CSV" --datasets "$DATASETS_CSV" ${ARGS[@]+"${ARGS[@]}"}
  rc=$?
  section "next"
  echo "step logs: slurm/logs/steps/pfm_extract_local_<jobid>/<model>__<dataset>.log"
  echo "progress:  platonic-align status --models $MODELS_CSV --datasets $DATASETS_CSV"
  echo "quick analysis of what is extracted: bash scripts/02_analysis.sh --local --quick --force"
  exit "$rc"
fi

section "submitting extraction jobs (group=$GROUP)"
platonic-align slurm extract --models "$MODELS_CSV" --datasets "$DATASETS_CSV" --group "$GROUP" ${ARGS[@]+"${ARGS[@]}"} || exit 1

section "next"
cat <<EOF
monitor:   squeue --me
           sacct -X --starttime today --format=JobID,JobName%45,State,Elapsed
logs:      slurm/logs/<job>_<jobid>.out        (banner + summary per step)
           slurm/logs/steps/<job>_<jobid>/<model>__<dataset>.log
progress:  platonic-align status --models $MODELS_CSV --datasets $DATASETS_CSV
when all are extracted: bash scripts/02_analysis.sh
EOF
