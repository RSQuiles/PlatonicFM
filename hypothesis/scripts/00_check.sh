#!/usr/bin/env bash
# Step 0: verify that every file, repo, probe and conda env needed by the selection in run.conf exists,
# then run the calibration sanity check. Run on the login node.
#
#   bash scripts/00_check.sh               # files + envs + sanity
#   bash scripts/00_check.sh --no-sanity   # skip the (few-minute, CPU) sanity check
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SANITY=1
for a in "$@"; do
  case "$a" in
    --no-sanity) SANITY=0 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

banner
FAIL=0

section "files, repos, probes, envs (platonic-align check)"
platonic-align check --models "$MODELS_CSV" --datasets "$DATASETS_CSV" --only-missing || FAIL=1

section "embeddings already extracted (platonic-align status)"
platonic-align status --models "$MODELS_CSV" --datasets "$DATASETS_CSV" || true

if [ "$SANITY" = 1 ]; then
  section "calibration sanity check (K=$SANITY_K) -> results/sanity/sanity.csv"
  platonic-align sanity --K "$SANITY_K" || FAIL=1
  echo "expected: 'calibrated' near 0 everywhere, 'raw' drifting with d/n and number of layers"
fi

section "result"
if [ "$FAIL" = 0 ]; then echo "OK: ready for bash scripts/01_extract.sh"; else echo "FAILED: fix the MISSING items above"; fi
exit "$FAIL"
