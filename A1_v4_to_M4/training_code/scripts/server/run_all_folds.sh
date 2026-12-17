#!/usr/bin/env bash
# Run the given folds one after another on ONE GPU, then summarise.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/server/run_all_folds.sh 0 1 2 3 4 2>&1 | tee logs/baseline_cv.log
# Progress-bar updates (0-99 %) are filtered out of the console/logs; the 100 % line of every
# epoch, validation results and errors are kept. Per-epoch table: scripts/server/watch_training.py
set -euo pipefail
NAME=${NAME:-baseline}
FOLDS=${@:-0 1 2 3 4}
mkdir -p logs
for F in $FOLDS; do
    NAME=$NAME bash scripts/server/run_fold.sh "$F" 2>&1 \
        | { grep --line-buffered -vE '(^|[^0-9])[0-9]{1,2}% ' || true; } \
        | tee "logs/${NAME}_f${F}.log"
done
python scripts/phase2/p2_5_summarize_cv.py --name "$NAME"
