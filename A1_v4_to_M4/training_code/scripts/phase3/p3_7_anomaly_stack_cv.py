"""Phase 3 step 7: end-to-end official-group CV of module-level anomaly decisions.

Candidates come from the official-group CV detector predictions (ogcv, out-of-fold). For every
held-out fold k, anomaly scorers are trained on the other folds only (labels from GT):
  EO crack   : DINOv2 embedding -> logistic regression (embeddings reused from the fold_site
               candidates by quad matching, IoU > 0.7; candidates without one get score 0)
  IR hotspot : several options, compared:
               det    detector anomaly score (what the pipeline does now)
               gbm    gradient boosting on the image-relative photometric features
               zspot  single feature z_p99_med (hot spot inside the module)
               strip  band rule (H3: hot_frac >= 0.12, third_range >= 8, col_dev >= 8)
A candidate is output as the anomaly when its score passes the threshold, else as solar_panel
if panel_score >= --panel-thr (detector evidence that a module is there); quads get the Phase 2
half margins; reasons come from the cross-modal rule (H3 sentence for strip hits).
Thresholds are picked to maximise the pooled official score over a small grid (one per scorer),
so the reported best values are slightly optimistic; the grid is printed for robustness.

Usage:
    python scripts/phase3/p3_7_anomaly_stack_cv.py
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aicup.data import IMG_SIZE, REPO
from aicup.geometry import iou, to_polygon
from aicup.labels import gt_dict
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.official_eval import evaluate
from aicup.postprocess import apply_margins
from aicup.reasons import FAMILY_REP, local_text_proxy, reason_for

C = REPO / "outputs" / "phase3" / "01_candidates"
GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"
IR_FEATS = ["z_mean", "z_p99", "z_max", "z_p99_med", "z_std", "z_hot_frac", "z_col_dev", "z_row_dev", "z_third_range",
            "z_grad", "nb_contrast", "area_rel", "aspect", "edge_touch", "raw_hot_frac"]


def map_embeddings(dst: pd.DataFrame, src_pkl: Path, npz_files: list[Path]) -> np.ndarray:
    """Embedding for each EO row of dst taken from the best-matching src candidate (IoU > 0.7)."""
    src = pd.read_pickle(src_pkl)
    idx, emb = [], []
    for f in npz_files:
        z = np.load(f)
        idx.append(z["index"])
        emb.append(z["emb"])
    lookup = dict(zip(np.concatenate(idx).tolist(), np.concatenate(emb)))
    src = src.loc[[i for i in src.index if i in lookup]]
    by_key = {k: [(i, to_polygon(p)) for i, p in zip(g.index, g.points)] for k, g in src.groupby("key")}
    out = np.full((len(dst), 768), np.nan, np.float32)
    for n, (k, pts) in enumerate(zip(dst.key, dst.points)):
        if k not in by_key:
            continue
        d = to_polygon(pts)
        best, bi = 0.7, None
        for i, p in by_key[k]:
            v = iou(d, p)
            if v > best:
                best, bi = v, i
        if bi is not None:
            out[n] = lookup[bi]
    return out


def logo_scores(X, y, folds, make):
    s = np.zeros(len(y))
    ok = ~np.isnan(X).any(1)
    for k in np.unique(folds):
        tr, te = (folds != k) & ok, (folds == k) & ok
        if te.sum() == 0 or y[tr].sum() == 0:
            continue
        s[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def build_preds(df, crack_s, hot_s, t_crack, t_hot, panel_thr, margins, strip=None):
    preds = {}
    is_hot = (df.modality == "IR").values & (hot_s >= t_hot)
    if strip is not None:
        is_hot |= strip
    is_crack = (df.modality == "EO").values & (crack_s >= t_crack)
    for key, g in df.groupby("key", sort=False):
        mod = key.split("/")[1]
        objs = []
        for i, r in zip(g.index, g.itertuples()):
            j = df.index.get_loc(i)
            if is_crack[j]:
                objs.append({"label": "crack", "points": r.points})
            elif is_hot[j]:
                objs.append({"label": "hotspot", "points": r.points, "_strip": bool(strip is not None and strip[j])})
            elif r.panel_score >= panel_thr:
                objs.append({"label": "solar_panel", "points": r.points})
        W, H = IMG_SIZE[mod]
        preds[key] = apply_margins(objs, mod, margins, W, H)
    for key, objs in preds.items():  # reasons from the partner image's surviving anomalies
        partner = key.replace("/EO/", "/IR/") if "/EO/" in key else key.replace("/IR/", "/EO/")
        has = any(o["label"] != "solar_panel" for o in preds.get(partner, []))
        for o in objs:
            if o["label"] != "solar_panel":
                o["reason"] = FAMILY_REP["H3_bypass_string"] if o.pop("_strip", False) else reason_for(o["label"], has)
            o.pop("_strip", None)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", type=Path, default=C / "ogcv_oof.pkl")
    ap.add_argument("--panel-thr", type=float, default=0.67)
    ap.add_argument("--pp-config", type=Path, default=REPO / "outputs" / "phase2" / "08_postprocess" / "baseline" / "postprocess_final.json")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "07_anomaly_stack")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(args.cands).reset_index(drop=True)
    folds = df.fold.values
    pp = json.loads(args.pp_config.read_text(encoding="utf-8"))
    margins = {m: [pp["margin_factor"] * x for x in v] for m, v in pp["margins"].items()}
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gts = gt_dict(sorted(df.stem.unique()))
    refs = local_text_proxy(gts)

    eo, ir = (df.modality == "EO").values, (df.modality == "IR").values
    y_crack = (df.gt_label == "crack").values
    y_hot = (df.gt_label == "hotspot").values
    E = map_embeddings(df, C / "baseline_oof.pkl", [C / "baseline_oof_emb_EO.npz", C / "baseline_oof_emb_EO_60_120.npz"])
    print("EO candidates with an embedding:", int((~np.isnan(E[:, 0]) & eo).sum()), "of", int(eo.sum()), flush=True)
    crack_s = np.zeros(len(df))
    crack_s[eo] = logo_scores(E[eo], y_crack[eo], folds[eo],
                              lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced", random_state=SEED)))
    X = df[IR_FEATS].values
    hot = {"det": df.anomaly_score.values.copy(), "zspot": df.z_p99_med.values.copy()}
    gbm = np.zeros(len(df))
    gbm[ir] = logo_scores(X[ir], y_hot[ir], folds[ir],
                          lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                                 class_weight="balanced", random_state=SEED))
    hot["gbm"] = gbm
    strip = ir & (df.area_rel >= 0.5).values & (df.raw_hot_frac >= 0.12).values & (df.z_third_range >= 8).values & (df.z_col_dev >= 8).values
    print("strip rule hits:", int(strip.sum()), "true hotspots among them:", int((strip & y_hot).sum()), flush=True)

    grids = {"det": [0.25, 0.5, 0.67, 0.8], "gbm": [0.5, 0.8, 0.9, 0.95, 0.98], "zspot": [10, 15, 20, 30]}
    crack_grid = [0.3, 0.5, 0.7, 0.9]
    results = []

    def run(hname, th, use_strip, tc, tag=""):
        P = build_preds(df, crack_s, hot[hname], tc, th, args.panel_thr, margins, strip if use_strip else None)
        r = evaluate(P, gts, refs)
        rec = {"stage": tag, "hot": hname, "t_hot": th, "strip": use_strip, "t_crack": tc, "score": round(r["score"], 4),
               "F1_TIoU": round(r["F1_TIoU"], 4), "F1_TEXT": round(r["F1_TEXT"], 4),
               "panel": round(r["TIoU_solar_panel"], 4), "hotspot": round(r["TIoU_hotspot"], 4), "crack": round(r["TIoU_crack"], 4),
               "text_cats": {k: v["n_matched"] for k, v in r["text_categories"].items()}}
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        return rec

    # stage 1: crack threshold (TIoU per class is independent of the hotspot choice)
    best_c = max((run("det", 0.67, False, tc, "crack") for tc in crack_grid), key=lambda r: r["crack"])["t_crack"]
    # stage 2: hotspot scorers with the chosen crack threshold
    for hname in grids:
        for th in grids[hname]:
            for use_strip in (False, True):
                run(hname, th, use_strip, best_c, "hot")
    run("det", 1e9, True, best_c, "hot")  # strip rule alone
    # detector-only reference (crack also from the detector)
    det_crack = df.anomaly_score.values * eo
    for t in (0.08, 0.25, 0.5):
        P = build_preds(df, det_crack, hot["det"], t, 0.67, args.panel_thr, margins, None)
        r = evaluate(P, gts, refs)
        rec = {"hot": "det", "t_hot": 0.67, "strip": False, "t_crack": f"detector@{t}", "score": round(r["score"], 4),
               "F1_TIoU": round(r["F1_TIoU"], 4), "F1_TEXT": round(r["F1_TEXT"], 4), "panel": round(r["TIoU_solar_panel"], 4),
               "hotspot": round(r["TIoU_hotspot"], 4), "crack": round(r["TIoU_crack"], 4)}
        results.append(rec)
        print("REF", json.dumps(rec, ensure_ascii=False), flush=True)
    pd.DataFrame(results).to_csv(args.out / "grid.csv", index=False)
    best = max((r for r in results if not str(r["t_crack"]).startswith("detector")), key=lambda r: r["score"])
    print("BEST", json.dumps(best, ensure_ascii=False))
    np.savez_compressed(args.out / "oof_scores.npz", crack=crack_s, gbm=gbm, strip=strip)
    (args.out / "best.json").write_text(json.dumps(best, indent=1, ensure_ascii=False), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
