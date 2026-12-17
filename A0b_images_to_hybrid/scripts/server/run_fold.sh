#!/usr/bin/env bash
# Train + evaluate one CV fold on ONE GPU.
#   CUDA_VISIBLE_DEVICES=1 NAME=ogcv FOLD_COL=fold_group bash scripts/server/run_fold.sh 0
# Overridable: NAME (baseline) FOLD_COL (fold_site | fold_group = official groups) MODEL (yolo11m-seg.pt)
#              IMGSZ (1280) EPOCHS (100) BATCH (16) RT (0; 1 = also predict val with IR pseudocolor round trip)
set -euo pipefail
FOLD=${1:?usage: run_fold.sh FOLD}
NAME=${NAME:-baseline}
FOLD_COL=${FOLD_COL:-fold_site}
MODEL=${MODEL:-yolo11m-seg.pt}
IMGSZ=${IMGSZ:-1280}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-16}
RT=${RT:-0}
RUN=${NAME}_f${FOLD}
PRED=outputs/phase2/preds
mkdir -p logs "$PRED"

python scripts/phase2/p2_1_export_yolo.py --fold-col "$FOLD_COL" --fold "$FOLD"
python scripts/phase2/p2_2_train.py --data "datasets/yolo_${FOLD_COL}_f${FOLD}/data.yaml" \
    --model "$MODEL" --imgsz "$IMGSZ" --epochs "$EPOCHS" --batch "$BATCH" --name "$RUN"
W=runs/phase2/$RUN/weights/best.pt
python scripts/phase2/p2_3_predict.py --weights "$W" --split val --fold-col "$FOLD_COL" --fold "$FOLD" --imgsz "$IMGSZ" \
    --out "$PRED/${RUN}_val.json"
python scripts/phase2/p2_4_evaluate.py --pred "$PRED/${RUN}_val.json" --fold-col "$FOLD_COL" --fold "$FOLD"
if [ "$RT" = "1" ]; then
    python scripts/phase2/p2_3_predict.py --weights "$W" --split val --fold-col "$FOLD_COL" --fold "$FOLD" --imgsz "$IMGSZ" \
        --ir-roundtrip-eval --out "$PRED/${RUN}_val_rt.json"
    python scripts/phase2/p2_4_evaluate.py --pred "$PRED/${RUN}_val_rt.json" --fold-col "$FOLD_COL" --fold "$FOLD"
fi
echo "done fold $FOLD"
