"""Phase 3 step 1: module candidates + features from raw detector predictions.

  --split oof : the 5 CV validation prediction files (out-of-fold for every training pair);
                candidates are labelled by matching the cleaned GT (IoU > 0.5):
                gt_label in {solar_panel, crack, hotspot, none} (+ cause family for anomalies)
  --split test: raw test predictions (<run>_test.json, NOT the post-processed one), no labels

Features: detector scores of the merged predictions, geometry, image-relative photometric
statistics of the rectified module (aicup.modules), and the partner image's anomaly evidence.
Writes a pandas pickle (features + points) to outputs/phase3/01_candidates/.

Usage:
    python scripts/phase3/p3_1_build_candidates.py --split oof --preds-dir server_results/phase2_baseline/outputs/phase2/preds --name baseline
    python scripts/phase3/p3_1_build_candidates.py --split test --test-preds server_results/phase2_final/baseline_all_test.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from aicup.data import REPO
from aicup.geometry import iou, to_polygon
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.modules import cluster_candidates, image_features
from aicup.preprocess import load_image

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def gt_family(label, reason):
    sys.path.insert(0, str(REPO / "scripts" / "phase0"))
    from p0_5_reasons import family_of

    return family_of(label, reason or "")


def partner_key(key):
    return key.replace("/EO/", "/IR/") if "/EO/" in key else key.replace("/IR/", "/EO/")


def build(preds: dict, split: str, gts: dict | None, fold_of: dict | None, site_of: dict | None) -> list[dict]:
    rows = []
    for key, objs in sorted(preds.items()):
        _, mod, _, fn = key.split("/")
        stem = fn[:-4]
        cands = cluster_candidates(objs)
        if not cands:
            continue
        feats = image_features(load_image(stem, mod, "train" if split == "oof" else "test"), cands, mod)
        pobj = preds.get(partner_key(key), [])
        p_an = [o.get("score", 1.0) for o in pobj if o["label"] != "solar_panel"]
        g = gts.get(key, []) if gts is not None else []
        gpolys = [to_polygon(o["points"]) for o in g]
        for c, f in zip(cands, feats):
            r = {"key": key, "stem": stem, "modality": mod, "points": c["points"],
                 "panel_score": c["panel_score"], "anomaly_score": c["anomaly_score"], "n_members": c["n_members"],
                 "partner_max_anom": max(p_an, default=0.0), "partner_n_anom25": float(sum(s >= 0.25 for s in p_an)),
                 "img_max_anom": max((x["anomaly_score"] for x in cands), default=0.0), **f}
            if gts is not None:
                d = to_polygon(c["points"])
                best = max(range(len(g)), key=lambda j: iou(d, gpolys[j]), default=-1)
                bi = iou(d, gpolys[best]) if best >= 0 else 0.0
                lab = g[best]["label"] if bi > 0.5 else "none"
                r.update(gt_label=lab, gt_iou=bi, fold=fold_of[stem], site=site_of[stem],
                         gt_family=gt_family(lab, g[best].get("reason")) if lab in ("crack", "hotspot") else "")
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("oof", "test"), required=True)
    ap.add_argument("--preds-dir", type=Path, default=REPO / "server_results" / "phase2_baseline" / "outputs" / "phase2" / "preds")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--test-preds", type=Path, default=None)
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "01_candidates")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.split == "oof":
        with open(GROUPS, encoding="utf-8") as f:
            grp = list(csv.DictReader(f))
        fold_of = {r["stem"]: int(r[args.fold_col]) for r in grp}
        site_of = {r["stem"]: r["site_group"] for r in grp}
        rows = []
        for k in range(5):
            preds = json.loads((args.preds_dir / f"{args.name}_f{k}_val.json").read_text(encoding="utf-8"))
            gts = gt_dict(sorted({key.split("/")[-1][:-4] for key in preds}))
            rows += build(preds, "oof", gts, fold_of, site_of)
            print(f"fold {k}: {len(rows)} candidates so far", flush=True)
        name = f"{args.name}_oof"
    else:
        preds = json.loads(args.test_preds.read_text(encoding="utf-8"))
        rows = build(preds, "test", None, None, None)
        name = f"{args.test_preds.stem}"
    df = pd.DataFrame(rows)
    df.to_pickle(args.out / f"{name}.pkl")
    if "gt_label" in df:
        print(df.groupby(["modality", "gt_label"]).size())
        print("anomaly GT with a candidate:", df[df.gt_label.isin(["crack", "hotspot"])].groupby("gt_label").size().to_dict())
    print(f"wrote {args.out / (name + '.pkl')} ({len(df)} candidates)")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
