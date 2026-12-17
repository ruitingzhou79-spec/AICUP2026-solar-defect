"""Phase 3 step 5: EO crack classifier on DINOv2 module embeddings.

Training data: OOF EO candidates (labels from GT) with embeddings (one or more npz files from
p3_2_embed.py). Model: standardise + logistic regression (class-balanced). The detector score is
NOT used (it comes from fold_site models and leaks across official groups).

  1. leave-one-official-group-out: AUC, AP and precision/recall at score thresholds per held-out
     group that contains cracks
  2. final model on all training candidates -> scores for the test candidates that have
     embeddings; writes a CSV and renders the top-scoring test modules

Usage:
    python scripts/phase3/p3_5_crack_classifier.py \
        --train-emb outputs/phase3/01_candidates/baseline_oof_emb_EO.npz [more npz ...] \
        --test-emb outputs/phase3/01_candidates/baseline_all_test_final_emb_EO.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aicup.data import REPO
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.preprocess import load_image

CANDS = REPO / "outputs" / "phase3" / "01_candidates"
GROUPS = REPO / "external" / "supplement" / "SolarDefectDataset_supplement" / "train_groups.csv"
PC_CSV = REPO / "outputs" / "phase0" / "07_testset" / "test_ir_pseudocolor.csv"


def load(cands_pkl, npz_files):
    df = pd.read_pickle(cands_pkl)
    idx, emb = [], []
    for f in npz_files:
        z = np.load(f)
        idx.append(z["index"])
        emb.append(z["emb"])
    idx, emb = np.concatenate(idx), np.concatenate(emb)
    _, first = np.unique(idx, return_index=True)  # drop duplicates if npz files overlap
    return df.loc[idx[first]].copy(), emb[first]


def model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=SEED))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-emb", type=Path, nargs="+", required=True)
    ap.add_argument("--test-emb", type=Path, default=None)
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "05_crack_classifier")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    grp = pd.read_csv(GROUPS).set_index("frame_id")["group"]
    d, E = load(CANDS / "baseline_oof.pkl", args.train_emb)
    d["group"] = d.stem.map(grp)
    y = (d.gt_label == "crack").values
    print(f"train candidates {len(d)} (cracks {y.sum()}), short side range {d.short.min():.0f}-{d.short.max():.0f}")

    report = {"logo": {}}
    for held in sorted(d.group[y].unique()):
        tr, te = (d.group != held).values, (d.group == held).values
        p = model(args.C).fit(E[tr], y[tr]).predict_proba(E[te])[:, 1]
        yt = y[te]
        pr = {}
        for t in (0.5, 0.7, 0.9, 0.95, 0.99):
            k = p >= t
            pr[str(t)] = {"pred": int(k.sum()), "tp": int((k & yt).sum()), "precision": round(float((k & yt).sum() / max(k.sum(), 1)), 3),
                          "recall": round(float((k & yt).sum() / max(yt.sum(), 1)), 3)}
        report["logo"][held] = {"n": int(te.sum()), "cracks": int(yt.sum()), "AUC": round(float(roc_auc_score(yt, p)), 4),
                                "AP": round(float(average_precision_score(yt, p)), 4), "at_threshold": pr}
        print(held, json.dumps(report["logo"][held]))

    if args.test_emb:
        final = model(args.C).fit(E, y)
        t, Et = load(CANDS / "baseline_all_test_final.pkl", [args.test_emb])
        t["crack_prob"] = final.predict_proba(Et)[:, 1]
        with open(PC_CSV, encoding="utf-8") as f:
            pc = {r["stem"] for r in csv.DictReader(f) if r["pseudocolor"] == "1"}
        t["domain"] = np.where(t.stem.isin(pc), "pseudocolorIR_pair", "grayIR_pair")
        t["baseline_crack"] = t.anomaly_score > 0
        report["test"] = {
            "embedded": len(t),
            "prob_ge": {str(th): int((t.crack_prob >= th).sum()) for th in (0.5, 0.7, 0.9, 0.95, 0.99)},
            "prob_ge_0.9_by_domain": t[t.crack_prob >= 0.9].domain.value_counts().to_dict(),
            "baseline_cracks_among_embedded": int(t.baseline_crack.sum()),
            "baseline_cracks_prob_ge_0.5": int((t.baseline_crack & (t.crack_prob >= 0.5)).sum()),
        }
        print(json.dumps(report["test"], indent=1))
        t[["key", "stem", "domain", "short", "crack_prob", "baseline_crack"]].assign(points=t.points.map(json.dumps)) \
            .sort_values("crack_prob", ascending=False).to_csv(args.out / "test_crack_scores.csv", index=False)
        tiles = []
        for r in t.sort_values("crack_prob", ascending=False).head(48).itertuples():
            img = load_image(r.stem, "EO", "test")
            q = np.asarray(r.points)
            side = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
            x0, y0 = np.maximum(q.min(0) - 0.3 * side, 0).astype(int)
            x1, y1 = np.minimum(q.max(0) + 0.3 * side, [img.shape[1], img.shape[0]]).astype(int)
            v = img.copy()
            cv2.polylines(v, [np.round(q).astype(np.int32)], True, (0, 0, 255) if r.baseline_crack else (0, 255, 0), 2)
            c = v[y0:y1, x0:x1]
            s = 200 / max(c.shape[:2])
            c = cv2.resize(c, None, fx=s, fy=s)
            tile = np.full((214, 200, 3), 40, np.uint8)
            tile[14:14 + c.shape[0], :c.shape[1]] = c[:200, :200]
            cv2.putText(tile, f"{r.stem[-3:]} p={r.crack_prob:.3f} {'pc' if r.domain.startswith('pseudo') else 'gr'}", (2, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        cv2.imwrite(str(args.out / "test_top48_crack_candidates.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, 48, 8)]))
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
