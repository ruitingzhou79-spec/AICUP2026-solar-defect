"""Phase 3 step 6: official-metric scores of a CV run (default: official-group CV 'ogcv').

For raw detector output at several score thresholds and for the Phase 2 post-processing config,
reports every fold and all folds pooled as ONE subset (like a leaderboard subset), with per-class
recall/precision. Text uses the local proxy (keyword families + training sentences).

Usage:
    python scripts/phase3/p3_6_ogcv_eval.py --preds-dir server_results/ogcv/outputs/phase2/preds --name ogcv --fold-col fold_group
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.data import REPO
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.official_eval import evaluate
from aicup.postprocess import finalize
from aicup.reasons import local_text_proxy

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def brief(r):
    pc = r["per_class"]
    return {"score": round(r["score"], 4), "F1_TIoU": round(r["F1_TIoU"], 4), "F1_TEXT": round(r["F1_TEXT"], 4),
            **{c: f"F1 {pc[c]['F1']:.3f} (R {pc[c]['R']:.3f} P {pc[c]['P']:.3f}, gt {pc[c]['n_gt']} pred {pc[c]['n_pred']})" for c in pc},
            "text_cats": {k: v["n_matched"] for k, v in r["text_categories"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--name", default="ogcv")
    ap.add_argument("--fold-col", default="fold_group")
    ap.add_argument("--pp-config", type=Path, default=REPO / "outputs" / "phase2" / "08_postprocess" / "baseline" / "postprocess_final.json")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "06_ogcv_eval")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    folds = sorted({r[args.fold_col] for r in rows})
    pp = json.loads(args.pp_config.read_text(encoding="utf-8"))
    preds, gts, fold_keys = {}, {}, {}
    for k in folds:
        p = args.preds_dir / f"{args.name}_f{k}_val.json"
        preds.update(json.loads(p.read_text(encoding="utf-8")))
        g = gt_dict([r["stem"] for r in rows if r[args.fold_col] == k])
        gts.update(g)
        fold_keys[k] = set(g)
    refs = local_text_proxy(gts)
    variants = {f"raw@{t}": {kk: [o for o in v if o.get("score", 1) >= t] for kk, v in preds.items()} for t in (0.1, 0.25, 0.5)}
    variants["postprocess_final"] = finalize(preds, pp)
    res = {}
    for name, P in variants.items():
        res[name] = {"pooled": brief(evaluate(P, gts, refs))}
        for k in folds:
            res[name][f"fold{k}"] = brief(evaluate(P, {kk: gts[kk] for kk in fold_keys[k]}, refs))
        print(name, json.dumps(res[name]["pooled"], ensure_ascii=False), flush=True)
    (args.out / f"{args.name}_official.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
