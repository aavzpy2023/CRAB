#!/usr/bin/env bash
# Runs the model comparison inside a detached tmux session (the job outlives this shell).
# Usage, from backend/:  bash app/training/run_experiment.sh [balanced|full|both]
# Needs in app/training/datasets/: cRNA.fasta + ncRNA.fasta (balanced) and cRNA_full.fasta (full).
# Env: SESSION (default crab_train), N_JOBS (default: all logical threads minus 2).
set -euo pipefail

MODE="${1:-both}"
SESSION="${SESSION:-crab_train}"
DATA="app/training/datasets"
RUNS="app/training/runs"  # outside datasets/ so git tracks the results
JOBS=()
[ -n "${N_JOBS:-}" ] && JOBS=(--n-jobs "$N_JOBS")

[ -d app/training ] || { echo "run this from backend/" >&2; exit 1; }
need() { [ -f "$1" ] || { echo "missing $1" >&2; exit 1; }; }
mkdir -p "$RUNS"

cmds=()
if [ "$MODE" = balanced ] || [ "$MODE" = both ]; then
  need "$DATA/cRNA.fasta"; need "$DATA/ncRNA.fasta"
  cmds+=("python -m app.training.cli compare --coding_protein $DATA/cRNA.fasta --ncRNA $DATA/ncRNA.fasta --table $DATA/table.csv --out $RUNS/balanced ${JOBS[*]:-} > $RUNS/balanced.txt 2>&1")
fi
if [ "$MODE" = full ] || [ "$MODE" = both ]; then
  need "$DATA/cRNA_full.fasta"; need "$DATA/ncRNA.fasta"
  # SVM is left out: it does not scale to the full imbalanced set.
  cmds+=("python -m app.training.cli compare --coding_protein $DATA/cRNA_full.fasta --ncRNA $DATA/ncRNA.fasta --table $DATA/table_full.csv --models xgboost random_forest --out $RUNS/full ${JOBS[*]:-} > $RUNS/full.txt 2>&1")
fi
[ ${#cmds[@]} -gt 0 ] || { echo "mode must be balanced, full or both" >&2; exit 1; }

tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session $SESSION already exists" >&2; exit 1; }
joined=$(printf '%s; ' "${cmds[@]}")
tmux new-session -d -s "$SESSION" "$joined"
echo "started: tmux attach -t $SESSION   | logs: $RUNS/balanced.txt, $RUNS/full.txt"
