r"""Thermal features for every module of the pseudo-colour test IR frames.

The frames are converted to a scalar "temperature" image (CIE lightness, monotonic for the fire-type palette),
then each module is described relative to its own frame: how hot, how localized, where, and how it compares
with its neighbours. The output is one table that is joined to scores/module_table.csv, so that each feature
can be checked against the group hit rates already measured on the leaderboard before any upload is spent.

    python src\pseudo_features.py --root C:\Users\User\AI_CUP_Solar --submission results\submission_m12b_gray16.json

Writes results\pseudo_features\pseudo_module_features_v2.csv.  Changes no submission.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, pandas as pd


def read(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img


def to_scalar(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    return lab[..., 0] * 2.55


def module_rows(img, polys):
    fg = img.max(2) > 15
    T = to_scalar(img)
    sat = (img.max(2).astype(np.float32) - img.min(2))
    H, W = T.shape
    base = float(np.percentile(T[fg], 50)); spread = max(float(np.percentile(T[fg], 90) - np.percentile(T[fg], 10)), 1.0)
    f99 = float(np.percentile(T[fg], 99))
    info = []
    for p in polys:
        q = np.float32(p)
        x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int) + 1
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W), min(y1, H)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(q - [x0, y0]).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) if m.sum() > 60 else m      # keep clear of the seams
        info.append((x0, y0, x1, y1, m))
    stats = []
    for (x0, y0, x1, y1, m), p in zip(info, polys):
        t = T[y0:y1, x0:x1]; v = t[m > 0]
        if v.size < 8:
            stats.append(None); continue
        stats.append((np.percentile(v, [10, 50, 90, 99]), float(v.max()), float(v.std())))
    med = np.array([s[0][1] if s else np.nan for s in stats]); p99 = np.array([s[0][3] if s else np.nan for s in stats])
    cents = np.array([np.float64(p).mean(0) for p in polys])
    fm, fs = np.nanmedian(med), max(np.nanstd(med), 1e-3); pm, pstd = np.nanmedian(p99), max(np.nanstd(p99), 1e-3)
    rows = []
    for i, ((x0, y0, x1, y1, m), p, s) in enumerate(zip(info, polys, stats)):
        if s is None:
            rows.append(None); continue
        (q10, q50, q90, q99), vmax, vstd = s
        t = T[y0:y1, x0:x1]
        # hot blobs inside the module
        thr = q50 + max(2.5 * (q90 - q50), 0.08 * spread)
        bm = ((t > thr) & (m > 0)).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(bm, 8)
        areas = st[1:, 4] if n > 1 else np.array([0])
        big = int(areas.argmax()) + 1 if n > 1 else 0
        area = int(m.sum())
        if big:
            bu = (cen[big][0]) / max(x1 - x0, 1); bv = (cen[big][1]) / max(y1 - y0, 1)
            bpeak = float(t[lab == big].max()); bw = st[big, 2] / max(x1 - x0, 1); bh = st[big, 3] / max(y1 - y0, 1)
        else:
            bu = bv = 0.5; bpeak = q99; bw = bh = 0.0
        # thirds along both axes (sub-string patterns)
        ys, xs = np.nonzero(m)
        def bands(coord):
            c = (coord - coord.min()) / max(np.ptp(coord), 1); vals = t[ys, xs]
            b = [vals[(c >= a) & (c < b2)].mean() if ((c >= a) & (c < b2)).any() else q50 for a, b2 in ((0, 1/3), (1/3, 2/3), (2/3, 1.01))]
            return (max(b) - np.median(b)) / spread, (np.median(b) - min(b)) / spread
        bx_hot, bx_cold = bands(xs); by_hot, by_cold = bands(ys)
        d = np.linalg.norm(cents - cents[i], axis=1); nb = np.argsort(d)[1:5]
        nbm, nbp = np.nanmean(med[nb]), np.nanmean(p99[nb])
        rows.append({
            "t_med_rel": (q50 - base) / spread, "t_p99_rel": (q99 - base) / spread, "t_max_rel": (vmax - f99) / spread,
            "t_inner": (q99 - q50) / spread, "t_iqr": (q90 - q10) / spread, "t_std": vstd / spread,
            "t_med_z": (q50 - fm) / fs, "t_p99_z": (q99 - pm) / pstd,
            "t_med_vs_nb": (q50 - nbm) / spread, "t_p99_vs_nb": (q99 - nbp) / spread,
            "blob_n": int((areas >= max(3, 0.004 * area)).sum()), "blob_frac": float(areas.max()) / area,
            "blob_all_frac": float(bm.sum()) / area, "blob_u": bu, "blob_v": bv, "blob_w": bw, "blob_h": bh,
            "blob_peak_rel": (bpeak - q50) / spread,
            "band_x_hot": bx_hot, "band_x_cold": bx_cold, "band_y_hot": by_hot, "band_y_cold": by_cold,
            "white_frac": float(((t >= 247) & (m > 0)).sum()) / area,
            "sat_med": float(np.median(sat[y0:y1, x0:x1][m > 0])), "area_px": area,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None, help="module_table.csv (default: handoff package under --root)")
    a = ap.parse_args()
    root = a.root; out = root / "results/pseudo_features"; out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(a.table or root / "aicup_handoff_20261116/scores/module_table.csv")
    sub = json.loads((a.submission if a.submission.is_absolute() else root / a.submission).read_text(encoding="utf-8"))
    recs, t0 = [], time.time()
    keys = sorted(set(table.key))
    for n, key in enumerate(keys, 1):
        img = read(root / key)
        objs = sub[key]
        for i, (o, r) in enumerate(zip(objs, module_rows(img, [o["points"] for o in objs]))):
            if r is not None:
                recs.append({"key": key, "object_index": i, "label_now": o["label"], **r})
        if n % 50 == 0:
            print(f"  {n}/{len(keys)}  {time.time()-t0:.0f}s", flush=True)
    F = pd.DataFrame(recs)
    for c in ("t_p99_rel", "t_inner", "blob_peak_rel", "t_p99_vs_nb"):
        F[c + "_rank"] = F.groupby("key")[c].rank(ascending=False, method="first")
    F["n_modules"] = F.groupby("key")["t_inner"].transform("size")
    M = table.merge(F, on=["key", "object_index"], how="left")
    M.to_csv(out / "pseudo_module_features_v2.csv", index=False)
    print(f"{len(keys)} frames, {len(F)} modules with features, {M.t_inner.isna().sum()} without -> {out}")


if __name__ == "__main__":
    main()
