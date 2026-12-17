"""Phase 2 step 10: sanity checks of a test submission (no labels needed).

  * counts per modality / test sub-domain (pseudocolor-IR pairs vs grayscale-IR pairs):
    objects per image, anomalies, images with anomalies, reasons, vertex counts
  * label-free quality proxies from the mask leak (visible foreground == union of GT modules):
      fg_cov      fraction of non-black pixels covered by predicted polygons (low -> missed modules)
      poly_black  fraction of predicted polygon area that is black (high -> predictions off panels)
    The same proxies are computed on CV validation predictions (finalized, LOFO config) where the
    true score is known, as a reference for what "normal" looks like.
  * overlay sheets: random test images per sub-domain and the lowest-coverage ones

Usage:
    python scripts/phase2/p2_10_check_submission.py --final server_results/phase2_final/baseline_all_test_final.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO, TEST_ROOT, TRAIN_ROOT
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.postprocess import finalize
from aicup.preprocess import load_image

PC_CSV = REPO / "outputs" / "phase0" / "07_testset" / "test_ir_pseudocolor.csv"
GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def proxies(img_bgr, objs):
    fg = img_bgr.max(axis=2) > 15
    pm = np.zeros(fg.shape, np.uint8)
    for o in objs:
        cv2.fillPoly(pm, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
    k = np.ones((5, 5), np.uint8)
    cov = (fg & cv2.dilate(pm, k).astype(bool)).sum() / max(fg.sum(), 1)
    inner = cv2.erode(pm, k).astype(bool)
    black = (inner & ~fg).sum() / max(inner.sum(), 1)
    return float(cov), float(black)


def q(v):
    v = np.asarray(v, float)
    return [round(float(np.percentile(v, p)), 4) for p in (1, 5, 25, 50)] if len(v) else None


def draw(img, objs):
    out = img.copy()
    for o in objs:
        col = (0, 255, 0) if o["label"] == "solar_panel" else (0, 0, 255)
        cv2.polylines(out, [np.round(np.asarray(o["points"])).astype(np.int32)], True, col, 2 if o["label"] != "solar_panel" else 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, required=True, help="<run>_test_final.json (with scores) or the submission")
    ap.add_argument("--cv-preds-dir", type=Path, default=REPO / "server_results" / "phase2_baseline" / "outputs" / "phase2" / "preds")
    ap.add_argument("--cv-name", default="baseline")
    ap.add_argument("--pp-dir", type=Path, default=REPO / "outputs" / "phase2" / "08_postprocess" / "baseline")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seed_everything()
    out = args.out or REPO / "outputs" / "phase2" / "10_submission_check" / args.final.stem
    out.mkdir(parents=True, exist_ok=True)
    sub = json.loads(args.final.read_text(encoding="utf-8"))
    with open(PC_CSV, encoding="utf-8") as f:
        pc = {r["stem"] for r in csv.DictReader(f) if r["pseudocolor"] == "1"}

    rep = {}
    stats = collections.defaultdict(list)
    for key, objs in sub.items():
        _, mod, _, fn = key.split("/")
        stem = fn[:-4]
        dom = "pseudocolorIR_pair" if stem in pc else "grayIR_pair"
        img = load_image(stem, mod, "test")
        cov, black = proxies(img, objs)
        n_an = sum(o["label"] != "solar_panel" for o in objs)
        stats[(mod, dom)].append({"stem": stem, "n": len(objs), "n_an": n_an, "cov": cov, "black": black,
                                  "nv": [len(o["points"]) for o in objs],
                                  "reasons": [o.get("reason") for o in objs if o["label"] != "solar_panel"]})
    for (mod, dom), S in sorted(stats.items()):
        rep[f"{mod}|{dom}"] = {
            "images": len(S), "objects_per_image_p50/p95/max": [int(np.median([s["n"] for s in S])), int(np.percentile([s["n"] for s in S], 95)), max(s["n"] for s in S)],
            "anomalies": sum(s["n_an"] for s in S), "images_with_anomaly": sum(s["n_an"] > 0 for s in S),
            "fg_cov_p1/p5/p25/p50": q([s["cov"] for s in S]), "poly_black_p50/p95": [round(float(np.median([s["black"] for s in S])), 4), round(float(np.percentile([s["black"] for s in S], 95)), 4)],
            "images_fg_cov_below_0.9": sum(s["cov"] < 0.9 for s in S),
            "vertex_counts": dict(collections.Counter(v for s in S for v in s["nv"])),
            "reasons": dict(collections.Counter(r for s in S for r in s["reasons"])),
        }

    # reference: CV validation predictions after the same finalize (LOFO config)
    lofo = json.loads(next(args.pp_dir.glob("results_*.json")).read_text(encoding="utf-8"))["lofo"]
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ref = collections.defaultdict(list)
    for k, cfg in lofo.items():
        p = args.cv_preds_dir / f"{args.cv_name}_f{k}_val.json"
        if not p.exists():
            continue
        fin = finalize(json.loads(p.read_text(encoding="utf-8")), dict(cfg, thresholds=cfg["thr"], steps=["nms", "cross_anom", "margin"], margin_factor=0.5))
        for key, objs in fin.items():
            _, mod, _, fn = key.split("/")
            cov, black = proxies(load_image(fn[:-4], mod, "train"), objs)
            ref[mod].append((cov, black))
    rep["CV_reference"] = {m: {"fg_cov_p1/p5/p25/p50": q([c for c, _ in v]), "poly_black_p50/p95": [round(float(np.median([b for _, b in v])), 4), round(float(np.percentile([b for _, b in v], 95)), 4)],
                               "images_fg_cov_below_0.9": f"{sum(c < 0.9 for c, _ in v)}/{len(v)}"} for m, v in ref.items()}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    (out / "check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

    # sheets
    rng = np.random.default_rng(SEED)
    for (mod, dom), S in sorted(stats.items()):
        pick = [S[i] for i in rng.choice(len(S), min(6, len(S)), replace=False)]
        worst = sorted(S, key=lambda s: s["cov"])[:6]
        for name, items in (("random", pick), ("lowest_cov", worst)):
            tiles = []
            for s in items:
                img = load_image(s["stem"], mod, "test")
                t = cv2.resize(draw(img, sub[f"test/{mod}/image/{s['stem']}.jpg"]), (480, 270) if mod == "EO" else (400, 320))
                cv2.putText(t, f"{s['stem']} cov={s['cov']:.2f} an={s['n_an']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(t)
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / f"{mod}_{dom}_{name}.jpg"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    write_manifest(out, __file__, vars(args))


if __name__ == "__main__":
    main()
