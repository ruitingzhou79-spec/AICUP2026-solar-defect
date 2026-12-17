#!/usr/bin/env bash
# Usage: bash scripts/server/run_separate_seg.sh EO 0
#        bash scripts/server/run_separate_seg.sh IR all
# fish: env DEVICE=0,1,2,3 BATCH=32 WORKERS=4 RUN_TAG=seg_a100x4 bash scripts/server/run_separate_seg.sh all all
set -euo pipefail
cd "$(dirname "$0")/../.."
modality="${1:?Usage: run_separate_seg.sh EO|IR|all 0|1|2|3|4|all}"
fold="${2:-0}"
case "$modality" in EO|IR) modalities=("$modality");; all) modalities=(EO IR);; *) echo "Invalid modality" >&2; exit 2;; esac
case "$fold" in 0|1|2|3|4) folds=("$fold");; all) folds=(0 1 2 3 4);; *) echo "Invalid fold" >&2; exit 2;; esac
python_bin="${PYTHON:-python}"
data_root="${DATA_ROOT:-datasets/separate_seg}"
run_tag="${RUN_TAG:-seg_v1}"
device="${DEVICE:-0}"
predict_device="${PREDICT_DEVICE:-${device%%,*}}"
project="runs/separate_seg/$run_tag"
result_root="outputs/separate_seg/$run_tag"
if [[ "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "$result_root"; fi
echo "Training device=$device; global batch=${BATCH:-config}; prediction device=$predict_device"
extra=()
[[ -z "${BATCH:-}" ]] || extra+=(--batch "$BATCH")
[[ -z "${WORKERS:-}" ]] || extra+=(--workers "$WORKERS")
[[ -z "${IMGSZ:-}" ]] || extra+=(--imgsz "$IMGSZ")
[[ -z "${EPOCHS:-}" ]] || extra+=(--epochs "$EPOCHS")
[[ -z "${MODEL:-}" ]] || extra+=(--model "$MODEL")
[[ "${RESUME:-0}" != 1 ]] || extra+=(--resume)
[[ "${DRY_RUN:-0}" != 1 ]] || extra+=(--dry-run)
for m in "${modalities[@]}"; do
  for f in "${folds[@]}"; do
    name="${m}_fold${f}"
    data="$data_root/$m/fold$f/data.yaml"
    [[ -f "$data" ]] || { echo "Export data on THIS host first: python scripts/separate_seg/prepare.py" >&2; exit 2; }
    # SKIP_TRAIN supports re-running validation after training completed; existing output JSONs still refuse overwrite.
    if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then
      "$python_bin" -u scripts/separate_seg/train.py --data "$data" --project "$project" --name "$name" --device "$device" "${extra[@]}"
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      echo "Dry-run only: held-out prediction will use device=$predict_device; no training or outputs written."
      continue
    fi
    pred="$result_root/${name}.json"
    "$python_bin" -u scripts/separate_seg/predict.py --data "$data" --weights "$project/$name/weights/best.pt" --device "$predict_device" --out "$pred"
    "$python_bin" -u scripts/separate_seg/evaluate.py --predictions "$pred" --out "$result_root/${name}.metrics.json" --sweep 0.05 0.1 0.2 0.25 0.4 0.5 0.7
    if [[ "$m" == IR && "${RT_EVAL:-1}" == 1 ]]; then
      rt="$result_root/${name}.roundtrip.json"
      "$python_bin" -u scripts/separate_seg/predict.py --data "$data" --weights "$project/$name/weights/best.pt" --device "$predict_device" --roundtrip-val --out "$rt"
      "$python_bin" -u scripts/separate_seg/evaluate.py --predictions "$rt" --out "$result_root/${name}.roundtrip.metrics.json"
    fi
  done
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "Dry-run checks finished; no training or predictions performed."
else
  echo "Finished requested folds. Predictions and metrics: $result_root"
fi
