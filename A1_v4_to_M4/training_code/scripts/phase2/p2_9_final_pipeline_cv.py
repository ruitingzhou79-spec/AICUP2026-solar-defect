"""Phase 2 step 9: CV score of the exact submission pipeline + its config for the test set.

Pipeline = aicup.postprocess.finalize with the CV-selected variant (V7: thresholds, same-class
NMS, keep-the-anomaly cross-class suppression, half of the fitted margins) and reasons re-derived
from the surviving partner anomalies. For fold k, thresholds and margins are leave-one-fold-out
(read from p2_8's results file). Writes postprocess_final.json (fitted on all folds).

Usage:
    python scripts/phase2/p2_9_final_pipeline_cv.py --preds-dir server_results/phase2_baseline/outputs/phase2/preds --name baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aicup.data import REPO
from aicup.evaluate import EvalConfig, aggregate, match_all
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.postprocess import SIZE_EDGES, finalize

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"
STEPS = ["nms", "cross_anom", "margin"]
MARGIN_FACTOR = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--pp-dir", type=Path, default=None, help="p2_8 output dir (default outputs/phase2/08_postprocess/<name>)")
    args = ap.parse_args()
    seed_everything()
    pp = args.pp_dir or REPO / "outputs" / "phase2" / "08_postprocess" / args.name
    lofo = json.loads(next(pp.glob("results_*.json")).read_text(encoding="utf-8"))["lofo"]
    allfit = json.loads((pp / "postprocess.json").read_text(encoding="utf-8"))
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    res = {}
    for k in sorted(lofo, key=int):
        preds = json.loads((args.preds_dir / f"{args.name}_f{k}_val.json").read_text(encoding="utf-8"))
        gts = gt_dict([r["stem"] for r in rows if r[args.fold_col] == k])
        cfg = {"thresholds": lofo[k]["thr"], "margins": lofo[k]["margins"], "steps": STEPS, "margin_factor": MARGIN_FACTOR}
        r = aggregate(match_all(finalize(preds, cfg), gts, EvalConfig()))
        res[k] = {"final": r["final"], "F1_macro": r["F1_macro"], "F1_micro": r["F1_micro"], "text": r["text"]["soft_f1"],
                  **{f"F1_{c}": r["per_class"][c]["F1"] for c in r["per_class"]}}
        print(k, {a: round(b, 4) for a, b in res[k].items()}, flush=True)
    mean = {m: round(float(np.mean([v[m] for k, v in res.items() if not (m == "F1_crack" and k == "4")])), 4) for m in res["0"]}
    print("CV mean (final pipeline):", mean)
    final_cfg = {"thresholds": allfit["thresholds"], "margins": allfit["margins"], "steps": STEPS,
                 "margin_factor": MARGIN_FACTOR, "size_edges": list(SIZE_EDGES),
                 "cv_estimate": mean, "note": "variant V7 selected by leave-one-fold-out CV (p2_8)"}
    (pp / "postprocess_final.json").write_text(json.dumps(final_cfg, indent=1), encoding="utf-8")
    (pp / "final_pipeline_cv.json").write_text(json.dumps({"per_fold": res, "mean": mean}, indent=1), encoding="utf-8")
    write_manifest(pp, __file__, vars(args))


if __name__ == "__main__":
    main()
