#!/usr/bin/env bash
# Final baseline: train on ALL training data (same settings as the CV runs), predict the test set
# with the CV-selected post-processing, write the submission and run make_submission.py --check.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/server/run_final.sh 2>&1 | tee logs/baseline_final.log
# Overridable: NAME (baseline) MODEL IMGSZ EPOCHS BATCH, PP (post-processing config)
set -euo pipefail
NAME=${NAME:-baseline}
MODEL=${MODEL:-yolo11m-seg.pt}
IMGSZ=${IMGSZ:-1280}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
PP=${PP:-outputs/phase2/08_postprocess/baseline/postprocess_final.json}
RUN=${NAME}_all
mkdir -p logs outputs/phase2/preds

python scripts/phase2/p2_1_export_yolo.py --fold -1
python scripts/phase2/p2_2_train.py --data "datasets/yolo_fold_site_f-1/data.yaml" --no-val \
    --model "$MODEL" --imgsz "$IMGSZ" --epochs "$EPOCHS" --batch "$BATCH" --name "$RUN" \
    2>&1 | { grep --line-buffered -vE '(^|[^0-9])[0-9]{1,2}% ' || true; }
python scripts/phase2/p2_3_predict.py --weights "runs/phase2/$RUN/weights/last.pt" --split test --imgsz "$IMGSZ" \
    --postprocess-json "$PP" --out "outputs/phase2/preds/${RUN}_test.json"
echo "submission: outputs/phase2/preds/${RUN}_test_submission.json"
