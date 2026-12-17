"""Phase 2 step 4: score a predictions JSON on its CV fold with the local evaluator.

Reports every variant (macro / micro / agnostic TIoU F1, both text aggregations, per-class
P/R/F1 incl. plain-IoU counts) at a fixed threshold and at per-class thresholds found by a
coordinate sweep on this fold (optimistic; average thresholds over folds before using them on
the test set), plus the OFFICIAL metric (aicup.official_eval, kit author-kit_1012) at the fixed
threshold and after the post-processing config. Writes <pred>.metrics.json and <pred>.thr.json.

Usage:
    python scripts/phase2/p2_4_evaluate.py --pred outputs/phase2/preds/baseline_f0_val.json --fold 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.data import REPO
from aicup.evaluate import EvalConfig, aggregate, match_all, sweep_thresholds
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.official_eval import evaluate as official_evaluate
from aicup.postprocess import finalize
from aicup.reasons import local_text_proxy

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def brief(r):
    pc = r["per_class"]
    return {
        "final": round(r["final"], 4), "F1_TIoU(macro)": round(r["F1_macro"], 4), "F1_micro": round(r["F1_micro"], 4),
        "F1_agnostic": round(r["F1_agnostic"], 4), "text_soft_f1": round(r["text"]["soft_f1"], 4),
        "text_mean_matched": round(r["text"]["mean_matched"], 4),
        **{f"{c}_P/R/F1": [round(pc[c]["P"], 3), round(pc[c]["R"], 3), round(pc[c]["F1"], 3)] for c in pc},
        **{f"{c}_plain_P/R": [round(pc[c]["plain_P"], 3), round(pc[c]["plain_R"], 3)] for c in pc},
        **{f"{c}_n_gt/det": [pc[c]["n_gt"], pc[c]["n_det"]] for c in pc},
        "thresholds": r["thresholds"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--class-mode", default="macro", choices=("macro", "micro", "agnostic"))
    ap.add_argument("--text-mode", default="soft_f1", choices=("soft_f1", "mean_matched"))
    ap.add_argument("--bert-model", default="bert-base-chinese")
    ap.add_argument("--no-rescale", action="store_true")
    ap.add_argument("--limit", action="store_true", help="smoke test: evaluate only stems present in --pred")
    ap.add_argument("--postprocess-json", type=Path, default=REPO / "outputs" / "phase2" / "08_postprocess" / "baseline" / "postprocess_final.json")
    args = ap.parse_args()
    seed_everything()
    with open(GROUPS, encoding="utf-8") as f:
        val = [r["stem"] for r in csv.DictReader(f) if int(r[args.fold_col]) == args.fold]
    preds = json.loads(args.pred.read_text(encoding="utf-8"))
    if args.limit:
        val = [s for s in val if f"train/EO/image/{s}.jpg" in preds]
    gts = gt_dict(val)
    cfg = EvalConfig(class_mode=args.class_mode, text_mode=args.text_mode, bert_model=args.bert_model,
                     bert_rescale=not args.no_rescale)
    M = match_all(preds, gts, cfg)
    fixed = aggregate(M, {c: args.thr for c in ("solar_panel", "crack", "hotspot")})
    thr, best = sweep_thresholds(M)
    out = {"pred": str(args.pred), "fold": args.fold, "n_val_stems": len(val),
           f"at_thr_{args.thr}": brief(fixed), "at_swept_thr": brief(best), "config": fixed["config"]}
    # official metric (evaluation kit; text with a local proxy for the hidden references)
    refs = local_text_proxy(gts)
    off = lambda r: {k: round(r[k], 4) for k in ("score", "F1_TIoU", "F1_TEXT", "TIoU_solar_panel", "TIoU_hotspot", "TIoU_crack")}
    out["official"] = {f"thr_{args.thr}": off(official_evaluate({k: [o for o in v if o.get("score", 1) >= args.thr] for k, v in preds.items()}, gts, refs))}
    if args.postprocess_json and args.postprocess_json.exists():
        cfg_pp = json.loads(args.postprocess_json.read_text(encoding="utf-8"))
        out["official"]["postprocess_final"] = off(official_evaluate(finalize(preds, cfg_pp), gts, refs))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    args.pred.with_suffix(".metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    args.pred.with_suffix(".thr.json").write_text(json.dumps(thr, indent=1), encoding="utf-8")
    write_manifest(args.pred.parent, __file__, vars(args))


if __name__ == "__main__":
    main()
