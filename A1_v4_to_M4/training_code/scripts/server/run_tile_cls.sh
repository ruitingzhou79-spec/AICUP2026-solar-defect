#!/usr/bin/env bash
# tile_cls experiment runner. Usage: bash scripts/server/run_tile_cls.sh <stage>
#   check | smoke | crops | gray | pseudo | final | sam2-train | sam2-test
# Environment: TAG (default v1), ARCH (default convnext_tiny), SEEDS (final models, default 3),
#              EXTRA (extra run_oof.py options), PYTHON (default python).
# Pick the GPU with CUDA_VISIBLE_DEVICES; the scripts always use the first visible one.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage="${1:?Usage: run_tile_cls.sh check|smoke|crops|gray|pseudo|final|sam2-train|sam2-test}"
py="${PYTHON:-python}"
tag="${TAG:-v1}"
arch="${ARCH:-convnext_tiny}"
crops="datasets/tile_cls/crops"
index="datasets/tile_cls/index"
mkdir -p logs

case "$stage" in
  check)
    "$py" -c 'import torch, torchvision, ultralytics, cv2, sklearn, shapely; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count()); assert torch.cuda.is_available()'
    for d in train_add/images/ism/hotspot train_add/images/pvf10/hotspot train_set/9_16_train_set/train/IR/image test_set/9_30_test_set/test/IR/image "$index"; do
      [[ -d "$d" ]] || { echo "MISSING: $d" >&2; exit 2; }
      echo "$(find "$d" -type f | wc -l) files  $d"
    done
    ;;
  smoke)
    # ~5 minutes: every stage on a handful of frames. Numbers are meaningless; it only proves the pipeline runs.
    # Every smoke run gets its own time-stamped folders, so nothing is ever overwritten or deleted.
    s="smoke_$(date +%m%d_%H%M%S)"
    "$py" -u scripts/tile_cls/build_crops.py --out "datasets/tile_cls/crops_$s" --limit-images 12 --limit-external 400
    for d in gray pseudo; do
      "$py" -u scripts/tile_cls/run_oof.py --domain "$d" --name "${s}_$d" --crops "datasets/tile_cls/crops_$s" \
        --arch "$arch" --epochs-pre 1 --draws-pre 1024 --epochs-ft 1 --draws-ft 1024
      "$py" -u scripts/tile_cls/run_final.py --name "${s}_$d" --crops "datasets/tile_cls/crops_$s"
    done
    if [[ "${SAM2:-0}" == 1 ]]; then   # optional: downloads sam2.1_l.pt (428 MB) on first use
      "$py" -u scripts/tile_cls/sam2_refine.py --pred "$index/base_predictions.json" --gt "$index/ground_truth_raw.json" \
        --image-root train_set/9_16_train_set --min-score 0.25 --limit 4 --out "outputs/tile_cls/${s}_sam2"
    fi
    echo "SMOKE OK ($s)"
    ;;
  crops)
    "$py" -u scripts/tile_cls/build_crops.py --out "$crops"
    ;;
  gray|pseudo)
    # EXTRA passes further run_oof.py options, e.g. EXTRA="--ext-mix 0.5 --epochs-ft 8" (use a new TAG with it).
    # shellcheck disable=SC2086
    "$py" -u scripts/tile_cls/run_oof.py --domain "$stage" --name "${tag}_${stage}" --crops "$crops" --arch "$arch" ${EXTRA:-}
    ;;
  final)
    for d in gray pseudo; do
      "$py" -u scripts/tile_cls/run_final.py --name "${tag}_${d}" --crops "$crops" --seeds "${SEEDS:-3}"
    done
    ;;
  sam2-train)
    "$py" -u scripts/tile_cls/sam2_refine.py --pred "$index/base_predictions.json" --gt "$index/ground_truth_raw.json" \
      --image-root train_set/9_16_train_set --min-score 0.25 --out "outputs/tile_cls/${tag}_sam2_train"
    ;;
  sam2-test)
    "$py" -u scripts/tile_cls/sam2_refine.py --pred "$index/base_submission.json" \
      --image-root test_set/9_30_test_set --out "outputs/tile_cls/${tag}_sam2_test"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2;;
esac
echo "done: $stage"
