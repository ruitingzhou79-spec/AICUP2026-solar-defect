"""Phase 2 step 0: sanity checks of the local evaluator + quad-representation upper bound.

Checks on the fold_site validation fold (default fold 0):
  1. GT vs GT                       -> every score must be 1.0
  2. empty prediction               -> 0
  3. GT shifted by s px / scaled    -> TIoU < plain-IoU F1, monotone in s
  4. GT duplicated                  -> precision halves
  5. reasons = single best / cue rule (GT boxes) -> text-only effect of the reason policy
  6. "perfect mask -> quad": rasterise each GT polygon, fit a quad (approx / minrect), score it
     -> the loss caused by the 4-point output format alone.

Usage:
    python scripts/phase2/p2_0_evaluator_checks.py [--fold 0] [--out DIR]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import IMG_SIZE, REPO
from aicup.evaluate import EvalConfig, aggregate, match_all
from aicup.geometry import mask_to_quad
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.reasons import reason_for

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def summarize(r):
    return {k: round(v, 4) for k, v in {
        "final": r["final"], "F1_macro": r["F1_macro"], "F1_micro": r["F1_micro"], "F1_agnostic": r["F1_agnostic"],
        "text_soft_f1": r["text"]["soft_f1"], "text_mean_matched": r["text"]["mean_matched"],
        "F1_panel": r["per_class"]["solar_panel"]["F1"], "F1_crack": r["per_class"]["crack"]["F1"],
        "F1_hotspot": r["per_class"]["hotspot"]["F1"]}.items()}


def transform(gts, fn):
    out = copy.deepcopy(gts)
    for k, objs in out.items():
        for o in objs:
            o["points"] = fn(np.asarray(o["points"], float), k).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase2" / "00_evaluator_checks")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(GROUPS, encoding="utf-8") as f:
        val = [r["stem"] for r in csv.DictReader(f) if int(r[args.fold_col]) == args.fold]
    gts = gt_dict(val)
    cfg = EvalConfig()
    res = {"n_val_stems": len(val)}

    res["1_gt_vs_gt"] = summarize(aggregate(match_all(gts, gts, cfg)))
    res["2_empty"] = summarize(aggregate(match_all({}, gts, cfg)))
    for s in (2, 5, 10):
        shifted = transform(gts, lambda p, k, s=s: p + [s, 0])
        r_t = aggregate(match_all(shifted, gts, cfg, with_text=False))
        r_p = aggregate(match_all(shifted, gts, EvalConfig(tiou=False), with_text=False))
        res[f"3_shift_{s}px"] = {"F1_macro_tiou": round(r_t["F1_macro"], 4), "F1_macro_plain": round(r_p["F1_macro"], 4)}
    grow = transform(gts, lambda p, k: (p - p.mean(0)) * 1.1 + p.mean(0))
    res["3_scale_1.1"] = {"F1_macro_tiou": round(aggregate(match_all(grow, gts, cfg, with_text=False))["F1_macro"], 4)}
    dup = {k: v + copy.deepcopy(v) for k, v in gts.items()}
    r = aggregate(match_all(dup, gts, cfg, with_text=False))
    res["4_duplicated"] = {"P_panel": round(r["per_class"]["solar_panel"]["P"], 4), "R_panel": round(r["per_class"]["solar_panel"]["R"], 4)}

    # 5. reason policies on perfect boxes
    has_an = {k: any(o["label"] in ("crack", "hotspot") for o in v) for k, v in gts.items()}
    partner = lambda k: k.replace("/EO/", "/IR/") if "/EO/" in k else k.replace("/IR/", "/EO/")
    for mode in ("single", "cue"):
        pol = copy.deepcopy(gts)
        for k, objs in pol.items():
            for o in objs:
                if o["label"] in ("crack", "hotspot"):
                    o["reason"] = reason_for(o["label"], has_an[partner(k)], mode)
        res[f"5_reasons_{mode}"] = summarize(aggregate(match_all(pol, gts, cfg)))

    # 6. perfect mask -> quad
    for method in ("approx", "minrect"):
        def to_quad(p, k, method=method):
            W, H = IMG_SIZE["EO" if "/EO/" in k else "IR"]
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            q = mask_to_quad(m, method)
            return q if len(q) == 4 else p
        quads = transform(gts, to_quad)
        res[f"6_mask_to_quad_{method}"] = summarize(aggregate(match_all(quads, gts, cfg, with_text=False)))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    with open(args.out / f"checks_fold{args.fold}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
