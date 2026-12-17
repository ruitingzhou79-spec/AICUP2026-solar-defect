"""Phase 2 step 5: summarise the CV folds of one run name and average the swept thresholds.

Reads outputs/phase2/preds/<name>_f<k>_val[_rt].metrics.json (and .thr.json) for every fold
present, prints per-fold and mean scores, and writes <name>_cv_summary.json plus
<name>_cv_thr.json (mean of the per-fold swept thresholds, to be used on the test set).

Usage:
    python scripts/phase2/p2_5_summarize_cv.py --name baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aicup.data import REPO

KEYS = ("final", "F1_TIoU(macro)", "F1_micro", "F1_agnostic", "text_soft_f1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--dir", type=Path, default=REPO / "outputs" / "phase2" / "preds")
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()
    summary, thrs = {}, []
    for variant in ("val", "val_rt"):
        rows = {}
        for k in map(int, args.folds.split(",")):
            p = args.dir / f"{args.name}_f{k}_{variant}.metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            rows[k] = {"thr0.25": {x: m["at_thr_0.25"][x] for x in KEYS}, "swept": {x: m["at_swept_thr"][x] for x in KEYS},
                       "per_class_F1@0.25": {c: m["at_thr_0.25"][f"{c}_P/R/F1"][2] for c in ("solar_panel", "crack", "hotspot")}}
            if variant == "val":
                thrs.append(json.loads(p.with_suffix("").with_suffix(".thr.json").read_text(encoding="utf-8")))
        if rows:
            mean = {s: {x: round(float(np.mean([r[s][x] for r in rows.values()])), 4) for x in KEYS} for s in ("thr0.25", "swept")}
            summary[variant] = {"folds": rows, "mean": mean}
    if thrs:
        cv_thr = {c: round(float(np.mean([t[c] for t in thrs])), 3) for c in thrs[0]}
        (args.dir / f"{args.name}_cv_thr.json").write_text(json.dumps(cv_thr, indent=1), encoding="utf-8")
        summary["cv_thresholds"] = cv_thr
    (args.dir / f"{args.name}_cv_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
