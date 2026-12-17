r"""Grayscale IR hotspot detector: cross-validated on the official training set, then applied to the
grayscale test frames.

Why: the training IR set is entirely grayscale, and 496 of the 696 test IR frames are grayscale too, so
unlike the pseudo-colour frames this part can be validated locally without spending leaderboard uploads.
Training has 0.42 hotspots per frame; our submission has 0.18 per grayscale test frame, so we are probably
missing well over a hundred of them.

    python src\gray_hotspot_cv.py --root C:\Users\User\AI_CUP_Solar --submission results\submission_m11b_fill_both.json

Writes results\gray_hotspot_cv\ : cv_report.json, test_gray_scores.csv, feature_importance.csv
Nothing is uploaded and no submission is modified; this only measures and scores.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

FEATS = ["med_rel", "p99_rel", "inner_range", "iqr", "med_z", "p99_z", "med_vs_neigh",
         "hot_frac", "blob_frac", "blob_lin", "blob_x", "blob_y", "blob_dx_edge", "blob_dy_edge",
         "area", "std_rel"]


def saturation(img):
    fg = img.max(2) > 15
    return float((img.max(2).astype(int) - img.min(2))[fg].mean()) if fg.any() else 0.0


def frame_features(img, polys):
    """One frame: per-module thermal features, all relative to the frame itself."""
    g = img.max(2).astype(np.float32)
    H, W = g.shape
    fg = g > 15
    base = float(np.percentile(g[fg], 50)) if fg.any() else 1.0
    spread = max(float(np.percentile(g[fg], 90) - np.percentile(g[fg], 10)), 1.0) if fg.any() else 1.0
    vals, masks = [], []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.float32(p)).astype(np.int32)], 1)
        masks.append(m)
        v = g[m > 0]
        vals.append(v if v.size else np.zeros(1, np.float32))
    med = np.array([np.percentile(v, 50) for v in vals], np.float32)
    p99v = np.array([np.percentile(v, 99) for v in vals], np.float32)
    fmed, fstd = float(np.median(med)), max(float(med.std()), 1e-3)
    pmed, pstd = float(np.median(p99v)), max(float(p99v.std()), 1e-3)
    cents = np.array([np.float64(p).mean(0) for p in polys])
    rows = []
    for i, (m, v, p) in enumerate(zip(masks, vals, polys)):
        q = np.percentile(v, [10, 50, 75, 90, 99])
        hot = v > (q[1] + 2.5 * max(q[3] - q[1], 1.0))
        thr = q[1] + 0.6 * max(q[4] - q[1], 1.0)
        bm = ((g > thr) & (m > 0)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(bm, 8)
        ai = int(st[1:, 4].argmax()) + 1 if n > 1 else 0
        blob = int(st[ai, 4]) if ai else 0
        pts = np.float64(p)
        x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
        if ai:
            rx = (cen[ai][0] - x0) / max(x1 - x0, 1); ry = (cen[ai][1] - y0) / max(y1 - y0, 1)
        else:
            rx = ry = 0.5
        d = np.linalg.norm(cents - cents[i], axis=1)
        nb = np.argsort(d)[1:5]
        nbmed = float(med[nb].mean()) if len(nb) else fmed
        area = max(int(m.sum()), 1)
        rows.append([(q[1] - base) / spread, (q[4] - base) / spread, (q[4] - q[1]) / spread, (q[3] - q[0]) / spread,
                     (med[i] - fmed) / fstd, (p99v[i] - pmed) / pstd, (med[i] - nbmed) / fstd,
                     float(hot.mean()), blob / area, np.sqrt(blob) / np.sqrt(area),
                     rx, ry, min(rx, 1 - rx), min(ry, 1 - ry), area / (H * W) * 1e3, float(v.std()) / spread])
    return np.array(rows, np.float32)


def read(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help=r"project root, e.g. C:\Users\User\AI_CUP_Solar")
    ap.add_argument("--submission", type=Path, required=True, help="current best submission, relative to --root or absolute")
    ap.add_argument("--folds", type=Path, default=None, help="stem_folds.json; default: look in the handoff package")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-sat", type=float, default=12.0, help="frames above this mean saturation are pseudo-colour")
    a = ap.parse_args()
    root = a.root
    sub_path = a.submission if a.submission.is_absolute() else root / a.submission
    out = a.out or (root / "results/gray_hotspot_cv")
    out.mkdir(parents=True, exist_ok=True)
    folds_path = a.folds or (root / "aicup_handoff_20261116/datasets_index_stem_folds.json")
    if not folds_path.exists():
        for c in [root / "aicup_handoff_20261116/scores/stem_folds.json",
                  Path(r"C:\Users\User\AI_CUP_Solar_tilecls/datasets/tile_cls/index/stem_folds.json")]:
            if c.exists():
                folds_path = c
                break
    folds = json.loads(folds_path.read_text()) if folds_path.exists() else {}
    print(f"folds file: {folds_path if folds else 'NOT FOUND - falling back to per-frame groups'}")

    # ---------- training ----------
    lab_dir, img_dir = root / "data/raw/IR/labels", root / "data/raw/IR/images"
    files = sorted(lab_dir.glob("*.json"))
    if not files:
        sys.exit(f"no training labels under {lab_dir}")
    X, y, grp, pseudo_train, t0 = [], [], [], 0, time.time()
    for n, f in enumerate(files, 1):
        img = read(img_dir / (f.stem + ".jpg"))
        if saturation(img) > a.max_sat:
            pseudo_train += 1
            continue
        shapes = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if not shapes:
            continue
        X.append(frame_features(img, [s["points"] for s in shapes]))
        y += [1 if s["label"] == "hotspot" else 0 for s in shapes]
        grp += [folds.get(f.stem, hash(f.stem) % 5)] * len(shapes)
        if n % 200 == 0:
            print(f"  training {n}/{len(files)}  {time.time()-t0:.0f}s", flush=True)
    X, y, grp = np.vstack(X), np.array(y), np.array(grp)
    print(f"training: {len(files)} frames ({pseudo_train} pseudo-colour, skipped), {len(y)} modules, {y.sum()} hotspots")

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.inspection import permutation_importance
    mk = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.06,
                                                min_samples_leaf=10, random_state=0)
    nf = min(5, len(set(grp.tolist())))
    cv = GroupKFold(nf)
    oof = cross_val_predict(mk(), X, y, cv=cv, groups=grp, method="predict_proba")[:, 1]
    # two sanity references: a linear model on the same features, and the single strongest feature alone
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lin = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                            X, y, cv=cv, groups=grp, method="predict_proba")[:, 1]
    one = X[:, FEATS.index("p99_z")]
    print(f"reference AUC  logistic {roc_auc_score(y, lin):.4f}   p99_z alone {roc_auc_score(y, one):.4f}")
    rep = {"frames": len(files), "pseudo_skipped": pseudo_train, "modules": int(len(y)),
           "hotspots": int(y.sum()), "folds": nf,
           "AUC": round(float(roc_auc_score(y, oof)), 4),
           "AP": round(float(average_precision_score(y, oof)), 4),
           "base_rate": round(float(y.mean()), 5),
           "AUC_logistic": round(float(roc_auc_score(y, lin)), 4),
           "AUC_p99_z_alone": round(float(roc_auc_score(y, one)), 4), "thresholds": {}}
    print(f"\ncross-validated: AUC {rep['AUC']}  AP {rep['AP']}  (base rate {rep['base_rate']})")
    print("  thr   picked  precision  recall   <- precision is the expected hit rate; break-even is about 0.32")
    for t in (0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        s = oof >= t
        pr = float(y[s].mean()) if s.sum() else 0.0
        rc = float(y[s].sum() / max(y.sum(), 1))
        rep["thresholds"][f"{t:.2f}"] = {"picked": int(s.sum()), "precision": round(pr, 3), "recall": round(rc, 3)}
        print(f"  {t:.2f}  {s.sum():6d}   {pr:8.3f}  {rc:6.3f}")

    model = mk().fit(X, y)
    imp = permutation_importance(model, X, y, n_repeats=5, random_state=0, scoring="roc_auc")
    pd.DataFrame({"feature": FEATS, "importance": imp.importances_mean}).sort_values(
        "importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)

    # ---------- test, grayscale frames only ----------
    sub = json.loads(sub_path.read_text(encoding="utf-8"))
    rows, t0 = [], time.time()
    ir = sorted(k for k in sub if "/IR/" in k)
    for n, key in enumerate(ir, 1):
        img = read(root / key)
        if saturation(img) > a.max_sat:
            continue
        objs = [(i, o) for i, o in enumerate(sub[key]) if len(o["points"]) >= 3]
        if not objs:
            continue
        F = frame_features(img, [o["points"] for _, o in objs])
        p = model.predict_proba(F)[:, 1]
        for (i, o), s, f in zip(objs, p, F):
            r = {"key": key, "object_index": i, "label": o["label"], "score": round(float(s), 5)}
            for nm in ("p99_z", "med_z", "inner_range", "blob_frac"):
                r[nm] = round(float(f[FEATS.index(nm)]), 4)
            rows.append(r)
        if n % 200 == 0:
            print(f"  test {n}/{len(ir)}  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv(out / "test_gray_scores.csv", index=False)
    cur = df[df.label == "hotspot"]
    cand = df[df.label == "solar_panel"]
    rep["test_gray"] = {"frames": int(df.key.nunique()), "modules": int(len(df)),
                        "current_hotspots": int(len(cur)),
                        "current_hotspot_score_median": round(float(cur.score.median()), 3) if len(cur) else None,
                        "current_hotspots_below_0.3": int((cur.score < 0.3).sum()),
                        "new_candidates": {f"{t:.2f}": int((cand.score >= t).sum()) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)}}
    print(f"\ngrayscale test frames {rep['test_gray']['frames']}, modules {rep['test_gray']['modules']}")
    if len(cur):
        rank = [float((df.score < v).mean()) for v in cur.score]
        rep["test_gray"]["current_hotspot_median_percentile"] = round(float(np.median(rank)) * 100, 1)
        rep["test_gray"]["current_hotspot_p99z_median"] = round(float(cur.p99_z.median()), 3)
        rep["test_gray"]["other_module_p99z_median"] = round(float(cand.p99_z.median()), 3)
    print(f"our {len(cur)} existing grayscale hotspots: median score {rep['test_gray']['current_hotspot_score_median']}, "
          f"{rep['test_gray']['current_hotspots_below_0.3']} of them score below 0.30")
    if len(cur):
        print(f"  they sit at the {rep['test_gray']['current_hotspot_median_percentile']}th percentile of all grayscale modules; "
              f"median p99_z {rep['test_gray']['current_hotspot_p99z_median']} vs {rep['test_gray']['other_module_p99z_median']} for the rest")
    print("new candidates currently labelled solar_panel:")
    for t, c in rep["test_gray"]["new_candidates"].items():
        pr = rep["thresholds"].get(t, {}).get("precision")
        print(f"  score >= {t}: {c:5d} modules   (cross-validated precision {pr})")
    (out / "cv_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
