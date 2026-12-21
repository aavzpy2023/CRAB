#!/usr/bin/env bash
# Reproduces the paper's two training runs with their parameters fixed, inside a detached tmux
# session (the job outlives this shell). run_interactive.sh is the one to explore other settings.
#
# Usage, from backend/:  bash app/training/run_experiment.sh [balanced|full|both] [--dry-run]
#   balanced  XGBoost vs Random Forest vs SVM on a 1:1 set: every ncRNA plus as many CDS drawn
#             from cRNA_full.fasta with a declared seed. Justifies the choice of XGBoost.
#   full      XGBoost on every CDS (~141:1), minority class weighted.
#   both      balanced, then full (default).
#
# Inputs in app/training/datasets/:
#   ncRNA.fasta                                  always
#   cRNA_full.fasta                              full; balanced draws its sample from it
#   cRNA_sample_seed<SEED>.fasta                 written by the balanced run; if cRNA_full.fasta
#                                                is absent (e.g. the sample was downloaded from the
#                                                archive), the balanced run uses it as it is and
#                                                gets the same table, since the bytes are the same.
# Env: PYTHON (default: python on PATH), N_JOBS (default: all threads minus 2),
#      SESSION (default crab_paper), SEED (default 42; changing it gives another sample and split).
set -euo pipefail

MODE=both; DRY=0
for arg in "$@"; do
  case "$arg" in
    balanced|full|both) MODE="$arg" ;;
    --dry-run) DRY=1 ;;
    *) echo "usage: bash app/training/run_experiment.sh [balanced|full|both] [--dry-run]" >&2; exit 1 ;;
  esac
done

[ -d app/training ] || { echo "Run this from backend/" >&2; exit 1; }
# Absolute path: tmux may start with another PATH (e.g. conda base) and pick the wrong python.
PY="$(command -v "${PYTHON:-python}")" || { echo "python not found" >&2; exit 1; }
SESSION="${SESSION:-crab_paper}"
SEED="${SEED:-42}"
JOBS="${N_JOBS:-$(( $(nproc 2>/dev/null || echo 4) - 2 ))}"
[ "$JOBS" -lt 1 ] && JOBS=1
DATA="app/training/datasets"
RUNS="app/training/runs"  # outside datasets/ so git tracks the results
STAMP="$(date +%Y%m%d_%H%M)"
FULL="$DATA/cRNA_full.fasta"
NCRNA="$DATA/ncRNA.fasta"
SAMPLE="$DATA/cRNA_sample_seed$SEED.fasta"

"$PY" - <<'PYEOF' || { echo "Missing packages. Install: pip install numpy pandas scikit-learn joblib xgboost biopython pydantic" >&2; exit 1; }
import importlib
for name in ("numpy", "pandas", "sklearn", "joblib", "xgboost", "Bio", "pydantic"):
    importlib.import_module(name)
PYEOF

need() { [ -f "$1" ] || { echo "Missing file: $1" >&2; exit 1; }; }
need "$NCRNA"

COMMON="--test-size 0.2 --cv 5 --min-f1 0.95 --min-species-n 10 --seed $SEED --n-jobs $JOBS"
cmds=(); logs=()

add_run() {  # add_run name "compare arguments"
  local out="$RUNS/${1}_$STAMP"
  cmds+=("$PY -m app.training.cli compare $2 --out $out $COMMON > $out.txt 2>&1")
  logs+=("$out.txt")
}

if [ "$MODE" != full ]; then
  if [ -f "$FULL" ]; then
    # --sample-seed fixes the sample apart from --seed, so the split can move without redrawing it.
    add_run balanced "--coding_protein $FULL --ncRNA $NCRNA --table $DATA/table_balanced_seed$SEED.csv \
--neg-ratio 1 --sample-seed $SEED --save-sample $SAMPLE --models xgboost random_forest svm"
  else
    need "$SAMPLE"
    add_run balanced "--coding_protein $SAMPLE --ncRNA $NCRNA --table $DATA/table_balanced_seed$SEED.csv \
--models xgboost random_forest svm"
  fi
fi
if [ "$MODE" != balanced ]; then
  need "$FULL"
  # SVM does not scale to ~4.3 M rows; the balanced run already compares the three.
  add_run full "--coding_protein $FULL --ncRNA $NCRNA --table $DATA/table_full.csv \
--models xgboost --class-balance auto"
fi

echo "python: $PY ($("$PY" --version 2>&1)) | threads: $JOBS | seed: $SEED"
printf '  %s\n' "${cmds[@]}"
[ "$DRY" = 1 ] && { echo "(dry run: nothing started)"; exit 0; }

mkdir -p "$RUNS"
tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already exists" >&2; exit 1; }
tmux new-session -d -s "$SESSION" -c "$PWD" "$(printf '%s; ' "${cmds[@]}")"
sleep 5
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "The tmux session ended within 5 s: the run probably failed at start. Log:" >&2
  head -n 20 "${logs[0]}" >&2
  exit 1
fi
echo "Started in tmux session '$SESSION'. The window stays blank: output goes to the logs."
echo "Logs: ${logs[*]}"
echo "Done when 'tmux ls' no longer lists $SESSION."
