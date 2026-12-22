#!/usr/bin/env bash
# Interactive launcher for the model comparison: asks what to do and the parameters (Enter keeps
# the default in brackets), shows the final commands and starts them in a detached tmux session.
# What to do:
#   all   search the hyper-parameters, then fit and evaluate, in one run (runs/<exp>_<stamp>/)
#   tune  only the search (runs/<exp>_tune_<stamp>/): no model, no test metrics
#   fit   fit and evaluate from a finished search (runs/<exp>_fit_<stamp>/). Data, split and CV
#         settings come from the search, and the run refuses to start if the table came out different.
# Usage, from backend/:  bash app/training/run_interactive.sh [--dry-run]
# --dry-run prints the commands and does not start anything.
set -euo pipefail

# Absolute path: tmux may start with another PATH (e.g. conda base) and pick the wrong python.
PY="$(command -v "${PYTHON:-python}")" || { echo "python not found" >&2; exit 1; }
DATA="app/training/datasets"
RUNS="app/training/runs"  # outside datasets/ so git tracks the results
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

[ -d app/training ] || { echo "Run this from backend/" >&2; exit 1; }

ask() {  # ask "question" "default" -> REPLY
  local answer
  read -r -p "$1 [$2]: " answer || answer=""
  REPLY="${answer:-$2}"
}

ask_choice() {  # ask_choice "question" "default" "a b c" -> REPLY (re-asks until valid)
  while true; do
    ask "$1 ($3)" "$2"
    for option in $3; do [ "$REPLY" = "$option" ] && return 0; done
    echo "  choose one of: $3"
  done
}

echo "== CRAB training launcher =="
"$PY" --version
"$PY" - <<'PYEOF' || { echo "Missing packages. Install: pip install numpy pandas scikit-learn joblib xgboost biopython pydantic" >&2; exit 1; }
import importlib
for name in ("numpy", "pandas", "sklearn", "joblib", "xgboost", "Bio", "pydantic"):
    importlib.import_module(name)
PYEOF
echo "threads available: $(nproc 2>/dev/null || echo '?')"
echo

ask_choice "What do you want to do? all = search + fit, tune = only the hyper-parameter search, fit = fit from a finished search" "all" "all tune fit"
ACTION="$REPLY"
DEFAULT_JOBS=$(( $(nproc 2>/dev/null || echo 4) - 2 )); [ "$DEFAULT_JOBS" -lt 1 ] && DEFAULT_JOBS=1
STAMP="$(date +%Y%m%d_%H%M)"
cmds=()

if [ "$ACTION" = fit ]; then
  searches=()  # finished searches, newest first (run_config.json is written last)
  for dir in $(ls -d "$RUNS"/*_tune_*/ 2>/dev/null | sort -r); do
    [ -f "$dir/run_config.json" ] && searches+=("${dir%/}")
  done
  [ "${#searches[@]}" -gt 0 ] || { echo "No finished search in $RUNS/*_tune_*/: run 'tune' first." >&2; exit 1; }
  echo "Finished searches:"; printf '  %s\n' "${searches[@]}"
  ask "Search folder(s) to fit, space-separated" "${searches[0]}"; FROM="$REPLY"
  ask "Threads (n-jobs)" "$DEFAULT_JOBS"; JOBS="$REPLY"
  ask "tmux session name" "crab_train"; SESSION="$REPLY"
  mkdir -p "$RUNS"
  echo; echo "Runs:"
  for dir in $FROM; do
    [ -f "$dir/run_config.json" ] || { echo "Not a finished search: $dir" >&2; exit 1; }
    base="$(basename "$dir")"; out="$RUNS/${base%%_tune_*}_fit_$STAMP"
    cmds+=("$PY -m app.training.cli compare --from-tuning $dir --out $out --n-jobs $JOBS > $out.txt 2>&1")
    echo "  $dir -> $out  (log: $out.txt)"
  done
else
ask_choice "Which experiment?" "balanced" "balanced full both"
MODE="$REPLY"

MODELS_BAL=""; MODELS_FULL=""; RATIO="all"; BALANCE="none"
if [ "$MODE" = balanced ] || [ "$MODE" = both ]; then
  ask "Models for the balanced run" "xgboost random_forest svm"; MODELS_BAL="$REPLY"
fi
if [ "$MODE" = full ] || [ "$MODE" = both ]; then
  ask "Models for the full (imbalanced) run" "xgboost random_forest"; MODELS_FULL="$REPLY"
  ask "Full run: coding_protein sequences per ncRNA ('all' = every CDS in cRNA_full.fasta, or a number such as 10)" "all"; RATIO="$REPLY"
  ask_choice "Weight the minority class? (the full run is ~1:130, so 'none' biases the model)" "auto" "auto tune none"; BALANCE="$REPLY"
fi
ask "Test fraction" "0.2"; TEST_SIZE="$REPLY"
ask "CV folds" "5"; CV="$REPLY"
ask "Hyper-parameter search: candidates per model ('all' = full grid)" "all"; N_ITER="$REPLY"
ask "min-f1 (widen a grid edge only if CV F1 is below this)" "0.95"; MIN_F1="$REPLY"
ask_choice "Stratify by class?" "yes" "yes no"; STRAT="$REPLY"
ask "Min sequences of EACH class for per-species precision/F1" "10"; MIN_SP="$REPLY"
ask "Seed" "2027"; SEED="$REPLY"
ask "Threads (n-jobs)" "$DEFAULT_JOBS"; JOBS="$REPLY"
ask "tmux session name" "crab_train"; SESSION="$REPLY"

common=(--test-size "$TEST_SIZE" --cv "$CV" --min-f1 "$MIN_F1" --min-species-n "$MIN_SP" --seed "$SEED" --n-jobs "$JOBS")
[ "$N_ITER" != "all" ] && common+=(--n-iter "$N_ITER")
[ "$STRAT" = "no" ] && common+=(--no-stratify)
SUFFIX=""
if [ "$ACTION" = tune ]; then common+=(--tune-only); SUFFIX="_tune"; fi

need() {
  [ -f "$1" ] || { echo "Missing file: $1" >&2; exit 1; }
  local mb=$(( $(stat -c %s "$1") / 1048576 ))
  if [ "$mb" -gt 1000 ]; then
    echo "WARNING: $1 is ${mb} MB. build-table loads a whole FASTA in memory and keeps one Python" >&2
    echo "         row per sequence, so this can exhaust RAM. Run 'estimate' and check free memory first." >&2
    ask_choice "Continue anyway?" "no" "yes no"
    [ "$REPLY" = "yes" ] || { echo "Cancelled."; exit 1; }
  fi
}
add_run() {  # add_run name coding_fasta table models
  need "$2"; need "$DATA/ncRNA.fasta"
  local out="$RUNS/${1}${SUFFIX}_$STAMP" extra=""
  if [ "$1" = full ]; then
    [ "$BALANCE" != none ] && extra="--class-balance $BALANCE"
    if [ "$RATIO" != all ]; then
      extra="$extra --neg-ratio $RATIO"
      local table="${3%.csv}_r$RATIO.csv"
    else
      local table="$3"
    fi
  else
    local table="$3"
  fi
  cmds+=("$PY -m app.training.cli compare --coding_protein $2 --ncRNA $DATA/ncRNA.fasta --table $table --models $4 --out $out $extra ${common[*]} > $out.txt 2>&1")
  echo "  $1 -> $out  (log: $out.txt)"
}

mkdir -p "$RUNS"
echo; echo "Runs:"
case "$MODE" in
  balanced|both) add_run balanced "$DATA/cRNA.fasta" "$DATA/table.csv" "$MODELS_BAL" ;;
esac
case "$MODE" in
  full|both) add_run full "$DATA/cRNA_full.fasta" "$DATA/table_full.csv" "$MODELS_FULL" ;;
esac
fi

echo; echo "Commands:"
printf '  %s\n' "${cmds[@]}"
echo
if [ "$DRY" = 1 ]; then echo "(dry run: nothing started)"; exit 0; fi

tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already exists" >&2; exit 1; }
ask_choice "Start now?" "yes" "yes no"
[ "$REPLY" = "yes" ] || { echo "Cancelled."; exit 0; }

joined=$(printf '%s; ' "${cmds[@]}")
tmux new-session -d -s "$SESSION" -c "$PWD" "$joined"
sleep 5
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "The tmux session ended within 5 s: the run probably failed at start. First log lines:" >&2
  for f in "$RUNS"/*_"$STAMP".txt; do echo "--- $f" >&2; head -n 15 "$f" >&2; done
  exit 1
fi
echo "Started. Watch: tmux attach -t $SESSION (detach with Ctrl+b then d)"
echo "Done when 'tmux ls' no longer lists $SESSION. Results: $RUNS/"
