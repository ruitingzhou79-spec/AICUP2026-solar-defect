"""Phase 2 step 2: train the 3-class YOLO-seg baseline (runs on the GPU server).

Augmentations follow the plan: geometric (flips, +-10 deg, scale, slight perspective) and only
mild global photometric changes (HSV value/saturation; no hue, no local brightness ops).
Albumentations is deliberately not installed, so Ultralytics adds no blur / JPEG ops.

Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/phase2/p2_2_train.py \
        --data datasets/yolo_fold_site_f0/data.yaml --name baseline_f0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.data import REPO
from aicup.manifest import SEED, seed_everything, write_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default="yolo11m-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="index inside CUDA_VISIBLE_DEVICES")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="false", help="false | ram | disk")
    ap.add_argument("--project", type=Path, default=REPO / "runs" / "phase2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--no-val", action="store_true", help="final model on all data: skip per-epoch validation")
    args = ap.parse_args()
    seed_everything()
    from ultralytics import YOLO
    import ultralytics

    hyp = dict(
        degrees=10.0, translate=0.1, scale=0.5, perspective=0.0005, shear=0.0,
        fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, mixup=0.0, copy_paste=0.0,
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.2,
    )
    cache = {"false": False, "ram": "ram", "disk": "disk"}[args.cache]
    model = YOLO(args.model)
    model.train(
        data=str(args.data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
        workers=args.workers, cache=cache, project=str(args.project), name=args.name, exist_ok=True,
        seed=SEED, deterministic=True, patience=args.patience, plots=True, val=not args.no_val, **hyp,
    )
    out = args.project / args.name
    write_manifest(out, __file__, vars(args), {"ultralytics": ultralytics.__version__, "hyp": hyp})
    print(json.dumps({"weights": str(out / "weights" / "best.pt")}))


if __name__ == "__main__":
    main()
