"""Phase 2 step 3: YOLO-seg inference -> 4-point quads -> predictions / submission JSON.

Per detection: full-resolution mask -> quad (approxPolyDP, Phase 2 check: 0.991 F1 for perfect
masks vs 0.958 for min-area rectangles) -> clipped to the image -> dropped if less than
--fg-min of it lies on the non-black foreground (allowed post-processing: foreground == union
of modules). Decode labels from checkpoint names; drop modality-incompatible anomalies.
Reasons: cross-modal cue rule (aicup.reasons), partner presence = any partner anomaly with
score >= --cue-thr.

Outputs
  --split val : predictions with scores for the fold's validation stems (keys train/...),
                optionally with IR passed through a pseudocolor round trip (--ir-roundtrip-eval)
  --split test: predictions with scores + a submission file checked with make_submission.py --check.
                With --postprocess-json the CV-selected pipeline (aicup.postprocess.finalize) is
                applied (also saved as <out>_final.json); otherwise only per-class thresholds.

Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/phase2/p2_3_predict.py --weights runs/phase2/baseline_f0/weights/best.pt \
        --split val --fold 0 --out outputs/phase2/preds/baseline_f0_val.json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO, SUBMISSION_TOOL, TEST_ROOT
from aicup.detector_labels import detection_label
from aicup.geometry import clip_to_image, contour_to_quad, mask_to_quad
from aicup.ir_palette import Inverter, palette_by_name, simulate_pseudocolor
from aicup.labels import key_of
from aicup.manifest import seed_everything, write_manifest
from aicup.postprocess import finalize
from aicup.preprocess import load_image, normalize_ir
from aicup.reasons import reason_for

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"
TEST_CSV = REPO / "derived" / "submission" / "test_images.csv"


def roundtrip_ir(bgr, ir_norm):
    """Fixed, deterministic pseudocolor round trip for the Phase 1 score check."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sim = simulate_pseudocolor(g, palette_by_name("inferno+fire"), g > 15, camera_q=90, camera_sub=2)
    out, _ = Inverter(method="lightness")(sim)
    if ir_norm:
        out = normalize_ir(out)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def predict_image(model, img, modality, args):
    H, W = img.shape[:2]
    r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det,
                      retina_masks=True, verbose=False, device=args.device)[0]
    if r.masks is None or len(r.boxes) == 0:
        return []
    fg = img.max(axis=2) > 15
    masks = r.masks.data.cpu().numpy() > 0.5
    xy = r.masks.xy
    out = []
    for i in range(len(r.boxes)):
        label = detection_label(model.names, int(r.boxes.cls[i]), modality)
        if label is None:
            continue
        q = mask_to_quad(masks[i], args.quad) if masks[i].any() else np.zeros((0, 2))
        if len(q) != 4 and len(xy[i]) >= 3:
            q = contour_to_quad(xy[i], args.quad)
        q = clip_to_image(q, W, H) if len(q) >= 3 else q
        if len(q) < 3:
            continue
        # fraction of the quad lying on the non-black foreground (computed inside its bbox only)
        qi = np.round(q).astype(np.int32)
        x0, y0 = np.clip(qi.min(0), 0, [W - 1, H - 1])
        x1, y1 = np.clip(qi.max(0) + 1, 1, [W, H])
        pm = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(pm, [qi - [x0, y0]], 1)
        area = pm.sum()
        if area == 0 or (pm.astype(bool) & fg[y0:y1, x0:x1]).sum() / area < args.fg_min:
            continue
        out.append({"label": label, "points": np.round(q, 2).tolist(), "score": round(float(r.boxes.conf[i]), 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--quad", default="approx", choices=("approx", "minrect"))
    ap.add_argument("--fg-min", type=float, default=0.5)
    ap.add_argument("--cue-thr", type=float, default=0.25)
    ap.add_argument("--reason-mode", default="cue", choices=("cue", "single"))
    ap.add_argument("--ir-norm", action="store_true", help="must match the training export")
    ap.add_argument("--ir-roundtrip-eval", action="store_true", help="val only: IR through a pseudocolor round trip")
    ap.add_argument("--device", default="0")
    ap.add_argument("--postprocess-json", type=Path, default=None,
                    help="test: full post-processing config (p2_9 postprocess_final.json); overrides --thr/--thr-json")
    ap.add_argument("--thr-json", type=Path, default=None, help="per-class thresholds for the submission")
    ap.add_argument("--thr", type=float, default=0.25, help="threshold for all classes if no --thr-json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N stems only")
    args = ap.parse_args()
    seed_everything()
    from ultralytics import YOLO

    model = YOLO(args.weights)
    if args.split == "val":
        with open(GROUPS, encoding="utf-8") as f:
            stems = [r["stem"] for r in csv.DictReader(f) if int(r[args.fold_col]) == args.fold]
        src_split = "train"
    else:
        stems = sorted(p.stem for p in (TEST_ROOT / "EO" / "image").glob("*.jpg"))
        src_split = "test"

    if args.limit:
        stems = stems[:args.limit]
    preds = {}
    for n, s in enumerate(stems):
        per = {}
        for m in ("EO", "IR"):
            img = load_image(s, m, src_split, ir_norm=args.ir_norm and not args.ir_roundtrip_eval)
            if m == "IR" and args.ir_roundtrip_eval:
                img = roundtrip_ir(img, args.ir_norm)
            per[m] = predict_image(model, img, m, args)
        for m, other in (("EO", "IR"), ("IR", "EO")):
            partner = any(o["label"] != "solar_panel" and o["score"] >= args.cue_thr for o in per[other])
            for o in per[m]:
                if o["label"] != "solar_panel":
                    o["reason"] = reason_for(o["label"], partner, args.reason_mode)
            preds[key_of(s, m, src_split)] = per[m]
        if n % 50 == 0:
            print(f"{n}/{len(stems)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False)
    print("wrote", args.out)

    if args.split == "test":
        if args.postprocess_json:
            # CV-selected pipeline: thresholds, NMS, cross-class, margins, reasons from kept anomalies
            cfg = json.loads(args.postprocess_json.read_text(encoding="utf-8"))
            final = finalize(preds, cfg, reason_mode=args.reason_mode)
            with open(args.out.with_name(args.out.stem + "_final.json"), "w", encoding="utf-8") as f:
                json.dump(final, f, ensure_ascii=False)
            sub = {k: [{kk: vv for kk, vv in o.items() if kk != "score"} for o in v] for k, v in final.items()}
        else:
            thr = json.loads(args.thr_json.read_text(encoding="utf-8")) if args.thr_json else {}
            sub = {k: [{kk: vv for kk, vv in o.items() if kk != "score"} for o in v
                       if o["score"] >= thr.get(o["label"], args.thr)] for k, v in preds.items()}
        sub_path = args.out.with_name(args.out.stem + "_submission.json")
        with open(sub_path, "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False)
        p = subprocess.run([sys.executable, str(SUBMISSION_TOOL), "--check", str(sub_path), "--test-images", str(TEST_CSV)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")  # Windows console output may not be UTF-8
        print(p.stdout, p.stderr)
    write_manifest(args.out.parent, __file__, vars(args))


if __name__ == "__main__":
    main()
