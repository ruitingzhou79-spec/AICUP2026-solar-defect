"""Phase 3 step 8: test submission with the CV-selected module-level anomaly decisions.

Modules (quads, already margin-adjusted) come from the all-data detector's post-processed test
predictions (<run>_test_final.json -> p3_1 candidates). The detector's own anomaly decisions are
discarded (official-group CV: hotspot F1 0.02). Each module is re-labelled:
  crack    EO, DINOv2 logistic regression (trained on all training EO candidates) >= --t-crack
  hotspot  IR, any of
             GBM on image-relative photometric features (trained on all training IR candidates) >= --t-gbm
             z_p99_med >= --t-zspot and area_rel >= 0.4                      (hot spot)
             partner EO image has a crack and GBM >= --t-gbm-partner         (H1/H4 co-occur with cracks)
             band rule (hot_frac >= 0.12, third_range >= 8, col_dev >= 8)   (H3 strings; reason = H3)
  else     solar_panel
Reasons: cross-modal rule (aicup.reasons.reason_for) from the final anomalies of the partner image.
Official-group CV of this configuration (p3_7 + union variant): pooled official score 0.743
(F1_TIoU 0.632; F1_TEXT 1.0 with the local proxy references, optimistic).
--crack-min-short 120: training cracks only exist on modules with short side >= 180 px; on 60-120 px
modules the OOF false-positive rate (38/7015 at 0.3) equals the test hit rate in the pseudocolor domain
(195/21k), so those are dropped. CV: 0.7436 (crack F1 0.641 -> 0.685, P 0.73 -> 0.85). --t-crack 0.9
loses a whole cause category in CV (F1_TEXT 0, score 0.34).

Usage:
    python scripts/phase3/p3_8_make_submission_stack.py --name stack_v2 --crack-min-short 120
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aicup.data import REPO
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.preprocess import load_image
from aicup.reasons import FAMILY_REP, reason_for

C = REPO / "outputs" / "phase3" / "01_candidates"
KIT = REPO / "external" / "evaluation_kit" / "author-kit_1012"
PC_CSV = REPO / "outputs" / "phase0" / "07_testset" / "test_ir_pseudocolor.csv"
IR_FEATS = ["z_mean", "z_p99", "z_max", "z_p99_med", "z_std", "z_hot_frac", "z_col_dev", "z_row_dev", "z_third_range",
            "z_grad", "nb_contrast", "area_rel", "aspect", "edge_touch", "raw_hot_frac"]


def load_emb(df, files):
    idx, emb = [], []
    for f in files:
        z = np.load(f)
        idx.append(z["index"])
        emb.append(z["emb"])
    idx, emb = np.concatenate(idx), np.concatenate(emb)
    _, first = np.unique(idx, return_index=True)
    return idx[first], emb[first]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stack_v1")
    ap.add_argument("--test-cands", type=Path, default=C / "baseline_all_test_final.pkl")
    ap.add_argument("--test-emb", type=Path, nargs="+", default=[C / "baseline_all_test_final_emb_EO.npz", C / "baseline_all_test_final_emb_EO_rest.npz"])
    ap.add_argument("--train-ir-cands", type=Path, default=C / "ogcv_oof.pkl")
    ap.add_argument("--train-eo-cands", type=Path, default=C / "baseline_oof.pkl")
    ap.add_argument("--train-emb", type=Path, nargs="+", default=[C / "baseline_oof_emb_EO.npz", C / "baseline_oof_emb_EO_60_120.npz"])
    ap.add_argument("--t-crack", type=float, default=0.3)
    ap.add_argument("--crack-min-short", type=float, default=0.0,
                    help="EO modules with a shorter side below this get no crack (training cracks: short side >= 180 px)")
    ap.add_argument("--t-gbm", type=float, default=0.9)
    ap.add_argument("--t-zspot", type=float, default=10.0)
    ap.add_argument("--t-gbm-partner", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "08_submissions")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- train the scorers on all training candidates
    tr_eo = pd.read_pickle(args.train_eo_cands)
    i_tr, E_tr = load_emb(tr_eo, args.train_emb)
    y_tr = (tr_eo.loc[i_tr, "gt_label"] == "crack").values
    crack_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced", random_state=SEED)).fit(E_tr, y_tr)
    tr_ir = pd.read_pickle(args.train_ir_cands)
    tr_ir = tr_ir[tr_ir.modality == "IR"]
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                         class_weight="balanced", random_state=SEED).fit(tr_ir[IR_FEATS].values, (tr_ir.gt_label == "hotspot").values)

    # ---- score the test modules
    t = pd.read_pickle(args.test_cands)
    t["crack_p"] = 0.0
    i_te, E_te = load_emb(t, args.test_emb)
    t.loc[i_te, "crack_p"] = crack_model.predict_proba(E_te)[:, 1]
    ir = t.modality == "IR"
    t["gbm"] = 0.0
    t.loc[ir, "gbm"] = gbm.predict_proba(t.loc[ir, IR_FEATS].values)[:, 1]
    eo_emb_missing = int(((t.modality == "EO") & (t.short >= 60) & ~t.index.isin(i_te)).sum())
    t["is_crack"] = (t.modality == "EO") & (t.crack_p >= args.t_crack) & (t.short >= args.crack_min_short)
    crack_stems = set(t.loc[t.is_crack, "stem"])
    t["strip"] = ir & (t.area_rel >= 0.5) & (t.raw_hot_frac >= 0.12) & (t.z_third_range >= 8) & (t.z_col_dev >= 8)
    t["is_hot"] = ir & ((t.gbm >= args.t_gbm) | ((t.area_rel >= 0.4) & (t.z_p99_med >= args.t_zspot))
                        | (t.stem.isin(crack_stems) & (t.gbm >= args.t_gbm_partner)) | t.strip)

    # ---- assemble the submission
    sub = {}
    for key, g in t.groupby("key", sort=False):
        objs = []
        for r in g.itertuples():
            if r.is_crack:
                objs.append({"label": "crack", "points": r.points})
            elif r.is_hot:
                objs.append({"label": "hotspot", "points": r.points, "_strip": bool(r.strip)})
            else:
                objs.append({"label": "solar_panel", "points": r.points})
        sub[key] = objs
    with open(KIT / "test_images.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sub.setdefault(row["filename"], [])
    for key, objs in sub.items():
        partner = key.replace("/EO/", "/IR/") if "/EO/" in key else key.replace("/IR/", "/EO/")
        has = any(o["label"] != "solar_panel" for o in sub.get(partner, []))
        for o in objs:
            if o["label"] != "solar_panel":
                o["reason"] = FAMILY_REP["H3_bypass_string"] if o.pop("_strip", False) else reason_for(o["label"], has)
            o.pop("_strip", None)
    path = args.out / f"{args.name}_submission.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(path), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONUTF8": "1"})
    print(r.stdout)

    # ---- summary + overlay sheets
    with open(PC_CSV, encoding="utf-8") as f:
        pc = {row["stem"] for row in csv.DictReader(f) if row["pseudocolor"] == "1"}
    t["domain"] = np.where(t.stem.isin(pc), "pseudocolorIR_pair", "grayIR_pair")
    summary = {"eo_modules_without_embedding(>=60px)": eo_emb_missing,
               "cracks": t[t.is_crack].domain.value_counts().to_dict(),
               "hotspots": t[t.is_hot].domain.value_counts().to_dict(),
               "hotspot_sources": {"gbm": int((ir & (t.gbm >= args.t_gbm)).sum()),
                                   "zspot": int((ir & (t.area_rel >= 0.4) & (t.z_p99_med >= args.t_zspot)).sum()),
                                   "partner_crack": int((ir & t.stem.isin(crack_stems) & (t.gbm >= args.t_gbm_partner)).sum()),
                                   "strip": int(t.strip.sum())},
               "reasons": dict(collections.Counter(o.get("reason") for v in sub.values() for o in v if o["label"] != "solar_panel"))}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    t.drop(columns=["points"]).to_pickle(args.out / f"{args.name}_scored.pkl")
    (args.out / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for lab, mod, mask in (("crack", "EO", t.is_crack), ("hotspot", "IR", t.is_hot)):
        tiles = []
        sel = t[mask].sort_values("crack_p" if lab == "crack" else "gbm", ascending=False)
        for rr in sel.head(48).itertuples():
            img = load_image(rr.stem, mod, "test")
            q = np.asarray(rr.points)
            side = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
            x0, y0 = np.maximum(q.min(0) - 0.4 * side, 0).astype(int)
            x1, y1 = np.minimum(q.max(0) + 0.4 * side, [img.shape[1], img.shape[0]]).astype(int)
            v = img.copy()
            cv2.polylines(v, [np.round(q).astype(np.int32)], True, (0, 0, 255), 2 if mod == "EO" else 1)
            c = v[y0:y1, x0:x1]
            s = 180 / max(c.shape[:2])
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            tile = np.full((194, 180, 3), 40, np.uint8)
            tile[14:14 + c.shape[0], :c.shape[1]] = c[:180, :180]
            cv2.putText(tile, f"{rr.stem[-3:]} {'pc' if rr.stem in pc else 'gr'} {rr.crack_p if lab == 'crack' else rr.gbm:.2f}", (2, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        if tiles:
            while len(tiles) % 8:
                tiles.append(np.full_like(tiles[0], 40))
            cv2.imwrite(str(args.out / f"{args.name}_{lab}_top48.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
