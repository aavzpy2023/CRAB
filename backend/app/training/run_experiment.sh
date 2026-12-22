#!/usr/bin/env bash
# Reproduces the paper's two training phases with their parameters fixed, inside a detached tmux
# session (the job outlives this shell). run_interactive.sh is the one to explore other settings.
#
# Usage, from backend/:
#   bash app/training/run_experiment.sh [balanced|full|both] [--model NAME | --from RUN_DIR] [--dry-run]
#   balanced  Phase 1. XGBoost vs Random Forest vs SVM on a 1:1 set: every ncRNA plus as many CDS
#             drawn from cRNA_full.fasta with a declared seed. Chooses the algorithm.
#   full      Phase 2. The phase-1 winner on every CDS (~141:1), minority class weighted. Model:
#             --model NAME as given; else the winner of --from RUN_DIR; else the winner of the newest
#             finished runs/balanced_*/. The winner is the highest CV F1 on the train set
#             (`python -m app.training.cli winner RUN_DIR`), so the test split never chooses it.
#   both      Phase 1, then phase 2 with the winner read from phase 1 once it ends (default).
#
# Inputs in app/training/datasets/:
#   ncRNA.fasta                                  always
#   cRNA_full.fasta                              full; balanced draws its sample from it
#   cRNA_sample_seed<SEED>.fasta                 written by the balanced run; if cRNA_full.fasta
#                                                is absent (e.g. the sample was downloaded from the
#                                                archive), the balanced run uses it as it is and
#                                                gets the same table, since the bytes are the same.
# Env: PYTHON (default: python on PATH), N_JOBS (default: all threads minus 2),
#      SESSION (default crab_paper), SEED (default 2027, the seed the paper declares; changing it
#      gives another CDS sample and another split, so the published numbers need it as it is).
set -euo pipefail

USAGE="usage: bash app/training/run_experiment.sh [balanced|full|both] [--model NAME | --from RUN_DIR] [--dry-run]"
MODE=both; DRY=0; MODEL=""; FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    balanced|full|both) MODE="$1" ;;
    --dry-run) DRY=1 ;;
    --model) [ $# -ge 2 ] || { echo "$USAGE" >&2; exit 1; }; MODEL="$2"; shift ;;
    --from) [ $# -ge 2 ] || { echo "$USAGE" >&2; exit 1; }; FROM="$2"; shift ;;
    *) echo "$USAGE" >&2; exit 1 ;;
  esac
  shift
done
[ -n "$MODEL" ] && [ -n "$FROM" ] && { echo "give --model or --from, not both" >&2; exit 1; }
[ "$MODE" != full ] && { [ -n "$MODEL" ] || [ -n "$FROM" ]; } && {
  echo "--model and --from only apply to 'full'; 'both' takes the winner of its own phase 1" >&2; exit 1; }

[ -d app/training ] || { echo "Run this from backend/" >&2; exit 1; }
# Absolute path: tmux may start with another PATH (e.g. conda base) and pick the wrong python.
PY="$(command -v "${PYTHON:-python}")" || { echo "python not found" >&2; exit 1; }
SESSION="${SESSION:-crab_paper}"
SEED="${SEED:-2027}"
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
BALANCED_OUT="$RUNS/balanced_$STAMP"
FULL_OUT="$RUNS/full_$STAMP"

if [ "$MODE" != full ]; then
  if [ -f "$FULL" ]; then
    # --sample-seed fixes the sample apart from --seed, so the split can move without redrawing it.
    args="--coding_protein $FULL --ncRNA $NCRNA --table $DATA/table_balanced_seed$SEED.csv \
--neg-ratio 1 --sample-seed $SEED --save-sample $SAMPLE"
  else
    need "$SAMPLE"
    args="--coding_protein $SAMPLE --ncRNA $NCRNA --table $DATA/table_balanced_seed$SEED.csv"
  fi
  cmds+=("$PY -m app.training.cli compare $args --models xgboost random_forest svm \
--out $BALANCED_OUT $COMMON > $BALANCED_OUT.txt 2>&1")
  logs+=("$BALANCED_OUT.txt")
fi

if [ "$MODE" != balanced ]; then
  need "$FULL"
  # The model is a shell variable inside the tmux command: in 'both' it exists only once phase 1
  # has finished. The log's first line records where it came from.
  if [ "$MODE" = both ]; then
    pick="M=\$($PY -m app.training.cli winner $BALANCED_OUT) && echo \"model: \$M (winner of $BALANCED_OUT)\""
    shown="<winner of $BALANCED_OUT>"
  else
    if [ -n "$MODEL" ]; then
      source_note="given with --model"
    else
      if [ -z "$FROM" ]; then
        for dir in $(ls -d "$RUNS"/balanced_*/ 2>/dev/null | sort -r); do
          [ -f "$dir/run_config.json" ] && { FROM="${dir%/}"; break; }
        done
        [ -n "$FROM" ] || { echo "No finished $RUNS/balanced_*/ run: give --model NAME or --from RUN_DIR" >&2; exit 1; }
      fi
      MODEL="$("$PY" -m app.training.cli winner "$FROM")" || exit 1
      source_note="winner of $FROM"
    fi
    pick="M=$MODEL && echo \"model: \$M ($source_note)\""
    shown="$MODEL ($source_note)"
  fi
  # class-balance auto weights the minority class for any of the three; SVM would not scale to
  # ~4.3 M rows, which is why phase 1 runs on a balanced subset.
  cmds+=("$pick > $FULL_OUT.txt && $PY -m app.training.cli compare --coding_protein $FULL --ncRNA $NCRNA \
--table $DATA/table_full.csv --models \$M --class-balance auto --out $FULL_OUT $COMMON >> $FULL_OUT.txt 2>&1")
  logs+=("$FULL_OUT.txt")
fi

echo "python: $PY ($("$PY" --version 2>&1)) | threads: $JOBS | seed: $SEED"
[ "$MODE" != balanced ] && echo "phase 2 model: $shown"
printf '  %s\n' "${cmds[@]}"
[ "$DRY" = 1 ] && { echo "(dry run: nothing started)"; exit 0; }

mkdir -p "$RUNS"
tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already exists" >&2; exit 1; }
# '&&' between phases: phase 2 must not start from a phase 1 that failed.
script="$(printf '%s && ' "${cmds[@]}")"
tmux new-session -d -s "$SESSION" -c "$PWD" "${script% && }"
sleep 5
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "The tmux session ended within 5 s: the run probably failed at start. Log:" >&2
  head -n 20 "${logs[0]}" >&2
  exit 1
fi
echo "Started in tmux session '$SESSION'. The window stays blank: output goes to the logs."
echo "Logs: ${logs[*]}"
echo "Done when 'tmux ls' no longer lists $SESSION."
