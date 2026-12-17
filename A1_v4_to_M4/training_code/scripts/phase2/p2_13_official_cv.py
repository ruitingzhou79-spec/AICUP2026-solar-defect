"""Phase 2 step 13: re-score CV predictions with the official metric (aicup.official_eval).

Each fold and the union of all folds (one "subset", like a leaderboard subset) are scored for:
  raw@0.25   detector output, all classes at score >= 0.25
  V7         CV-selected post-processing (aicup.postprocess.finalize, leave-one-fold-out config)
  V7_nocrack V7 with every crack prediction removed (what the class-inclusion rule does)
Local text proxy: GT cause category = Phase 0 keyword family; references = all distinct training
reasons of that family (the official categories/references are hidden).

Usage:
    python scripts/phase2/p2_13_official_cv.py --preds-dir server_results/phase2_baseline/outputs/phase2/preds --name baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.data import REPO
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.official_eval import evaluate
from aicup.postprocess import finalize

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def family_of(label, reason):
    sys.path.insert(0, str(REPO / "scripts" / "phase0"))
    from p0_5_reasons import family_of as f

    return f(label, reason or "")


def with_categories(gts):
    refs = defaultdict(set)
    for objs in gts.values():
        for o in objs:
            if o["label"] != "solar_panel":
                o["category"] = family_of(o["label"], o.get("reason"))
                refs[o["category"]].add(o["reason"])
    return gts, {k: sorted(v) for k, v in refs.items()}


def brief(r):
    return {k: round(r[k], 4) for k in ("score", "F1_TIoU", "F1_TEXT", "raw_text", "TIoU_solar_panel", "TIoU_hotspot", "TIoU_crack")} | {
        "text_categories": {k: (v["n_matched"], None if v["mean_s"] is None else round(v["mean_s"], 3)) for k, v in r["text_categories"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--pp-dir", type=Path, default=REPO / "outputs" / "phase2" / "08_postprocess" / "baseline")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase2" / "13_official_cv")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lofo = json.loads(next(args.pp_dir.glob("results_*.json")).read_text(encoding="utf-8"))["lofo"]
    all_gt, variants = {}, defaultdict(dict)
    for k in range(5):
        p = args.preds_dir / f"{args.name}_f{k}_val.json"
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        gts = gt_dict([r["stem"] for r in rows if int(r[args.fold_col]) == k])
        all_gt.update(gts)
        cfg = dict(lofo[str(k)], thresholds=lofo[str(k)]["thr"], steps=["nms", "cross_anom", "margin"], margin_factor=0.5)
        v7 = finalize(raw, cfg)
        variants["raw@0.25"].update({kk: [o for o in v if o.get("score", 1) >= 0.25] for kk, v in raw.items()})
        variants["V7"].update(v7)
        variants["V7_nocrack"].update({kk: [o for o in v if o["label"] != "crack"] for kk, v in v7.items()})
    all_gt, refs = with_categories(all_gt)
    res = {}
    for name, preds in variants.items():
        res[name] = {"all_folds_as_one_subset": brief(evaluate(preds, all_gt, refs))}
        for k in range(5):
            sub = {kk: v for kk, v in all_gt.items() if rows and any(kk.endswith(f"/{r['stem']}.jpg") for r in rows if int(r[args.fold_col]) == k)}
            res[name][f"fold{k}"] = brief(evaluate(preds, sub, refs))
        print(name, json.dumps(res[name]["all_folds_as_one_subset"], ensure_ascii=False), flush=True)
    (args.out / f"{args.name}_official_cv.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["| variant | subset | score | F1_TIoU | F1_TEXT | panel | hotspot | crack |", "|---|---|---|---|---|---|---|---|"]
    for name, d in res.items():
        for sub, r in d.items():
            lines.append(f"| {name} | {sub} | {r['score']} | {r['F1_TIoU']} | {r['F1_TEXT']} | {r['TIoU_solar_panel']} | {r['TIoU_hotspot']} | {r['TIoU_crack']} |")
    (args.out / f"{args.name}_official_cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
