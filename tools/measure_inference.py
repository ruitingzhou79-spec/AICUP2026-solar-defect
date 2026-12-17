"""Measure inference time and peak GPU memory of one Ultralytics YOLO model on the test images.

Run it once per model, with the same imgsz / conf that the real pipeline uses, on the GPU you used:

    python measure_inference.py --model core/models/teammate_base_3class/last.pt --images test_set/9_30_test_set/test/IR/image --imgsz 1280 --conf 0.25 --device 0
    python measure_inference.py --model core/models/IR_pseudocolor_finetuned/best.pt --images .../test/IR/image --imgsz 640 --conf 0.02 --device 0
    python measure_inference.py --model core/models/EO_crack_domain_finetuned/best.pt --images .../test/EO/image --imgsz 640 --conf 0.25 --device 0

It prints one JSON line (also appended to inference_measurements.jsonl): image count, total seconds, seconds per
image, Ultralytics' own preprocess / inference / postprocess ms, peak GPU memory allocated and reserved by PyTorch
(MiB), GPU name, and library versions. The first image is a warm-up and is not counted. Nothing is written besides
the .jsonl line; no prediction files are saved.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help="folder with the test images of one modality")
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0", help="GPU index such as 0, or cpu")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--log", default="inference_measurements.jsonl")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.limit:
        files = files[: args.limit + 1]
    if len(files) < 2:
        raise SystemExit(f"need at least 2 images in {args.images}")
    cuda = args.device != "cpu" and torch.cuda.is_available()
    model = YOLO(args.model)
    opts = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False, save=False)

    model.predict(source=str(files[0]), **opts)          # warm-up (model load, CUDA kernels)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    pre = inf = post = 0.0
    start = time.perf_counter()
    for f in files[1:]:
        r = model.predict(source=str(f), **opts)[0]
        pre += r.speed.get("preprocess", 0.0)
        inf += r.speed.get("inference", 0.0)
        post += r.speed.get("postprocess", 0.0)
    if cuda:
        torch.cuda.synchronize()
    total = time.perf_counter() - start
    n = len(files) - 1
    row = {
        "model": args.model, "images": args.images, "n_images": n, "imgsz": args.imgsz, "conf": args.conf,
        "total_seconds": round(total, 2), "seconds_per_image": round(total / n, 4),
        "ms_per_image": {"preprocess": round(pre / n, 2), "inference": round(inf / n, 2), "postprocess": round(post / n, 2)},
        "peak_gpu_mib_allocated": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
        "peak_gpu_mib_reserved": round(torch.cuda.max_memory_reserved() / 2**20) if cuda else None,
        "device": torch.cuda.get_device_name(0) if cuda else platform.processor() or "cpu",
        "python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "os": platform.platform(),
    }
    line = json.dumps(row, ensure_ascii=False)
    print(line)
    with open(args.log, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main()
