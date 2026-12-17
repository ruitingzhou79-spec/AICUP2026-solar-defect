r"""Compact-hot-cell ("spot") features for every module of the pseudo-colour test IR frames.

Looking at crops by measured group showed the difference t_inner cannot see: confirmed hotspots carry a small,
round, near-white spot about one cell wide (sometimes a hollow square when the palette overflows), while the
never-labelled modules with a high t_inner (measured hit rate 0.04) carry wide, soft gradients or smears along
an edge. These features describe the strongest spot of a module: how sharp, how small, how round, how white.

    python src\pseudo_spots.py --root C:\Users\User\AI_CUP_Solar --submission results\submission_m12b_gray16.json

Writes results\pseudo_features\pseudo_module_spots_v3.csv (joined with the v2 table if it is there).
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, pandas as pd


def read(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(p)
    return img


def spots(img, polys):
    fg = img.max(2) > 15
    T = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0] * 2.55
    H, W = T.shape
    spread = max(float(np.percentile(T[fg], 90) - np.percentile(T[fg], 10)), 1.0)
    out = []
    for p in polys:
        q = np.float32(p); (cx, cy), (rw, rh), _ = cv2.minAreaRect(q); w = max(min(rw, rh), 4.0)
        pad = int(0.35 * w) + 2
        x0, y0 = np.floor(q.min(0)).astype(int) - pad; x1, y1 = np.ceil(q.max(0)).astype(int) + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        t = T[y0:y1, x0:x1]
        m = np.zeros(t.shape, np.uint8); cv2.fillPoly(m, [np.round(q - [x0, y0]).astype(np.int32)], 1)
        k = max(1, int(round(0.04 * w))); m_in = cv2.erode(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        if m_in.sum() < 12: out.append(None); continue
        s1, s2 = max(0.05 * w, 0.8), max(0.16 * w, 2.0)
        dog = cv2.GaussianBlur(t, (0, 0), s1) - cv2.GaussianBlur(t, (0, 0), s2)
        dm = np.where(m_in > 0, dog, -1e9)
        py, px = np.unravel_index(int(dm.argmax()), dm.shape)
        peak = float(cv2.GaussianBlur(t, (0, 0), max(0.03 * w, 0.6))[py, px])
        yy, xx = np.ogrid[:t.shape[0], :t.shape[1]]; r = np.hypot(yy - py, xx - px)
        ring = (r > 0.22 * w) & (r < 0.36 * w) & (m > 0)
        bg = float(np.median(t[ring])) if ring.sum() >= 5 else float(np.median(t[m > 0]))
        prom = peak - bg
        # region around the peak above half prominence
        half = ((t > bg + 0.5 * prom) & (m > 0)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(half, 8)
        li = lab[py, px]
        if li == 0 or prom <= 0:
            area = bw = bh = 0
        else:
            area, bw, bh = int(st[li, 4]), int(st[li, 2]), int(st[li, 3])
        marea = float(m.sum())
        # second spot: suppress the first
        dm2 = dm.copy(); dm2[r < 0.3 * w] = -1e9
        # steepness: mean gradient magnitude on the rim of the spot
        gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3); gm = np.hypot(gx, gy)
        rim = (r > 0.04 * w) & (r < 0.14 * w)
        u = (px + x0 - q[:, 0].min()) / max(np.ptp(q[:, 0]), 1); v = (py + y0 - q[:, 1].min()) / max(np.ptp(q[:, 1]), 1)
        out.append({
            "spot_dog": float(dm[py, px]) / spread, "spot_dog2": float(max(dm2.max(), -1e8)) / spread if (dm2 > -1e8).any() else 0.0,
            "spot_prom": prom / spread, "spot_peak": peak, "spot_white": float(peak >= 235),
            "spot_area": area / marea, "spot_size": np.sqrt(area) / w, "spot_fill": area / max(bw * bh, 1),
            "spot_elong": max(bw, bh) / max(min(bw, bh), 1), "spot_extent": max(bw, bh) / w,
            "spot_rim_grad": float(gm[rim].mean()) / spread * w if rim.any() else 0.0,
            "spot_u": float(u), "spot_v": float(v), "mod_w": float(w),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None)
    a = ap.parse_args()
    root = a.root; out = root / "results/pseudo_features"; out.mkdir(parents=True, exist_ok=True)
    v2 = out / "pseudo_module_features_v2.csv"
    table = pd.read_csv(a.table) if a.table else (pd.read_csv(v2) if v2.exists() else pd.read_csv(root / "aicup_handoff_20261116/scores/module_table.csv"))
    sub = json.loads((a.submission if a.submission.is_absolute() else root / a.submission).read_text(encoding="utf-8"))
    recs, t0 = [], time.time(); keys = sorted(set(table.key))
    for n, key in enumerate(keys, 1):
        img = read(root / key)
        for i, r in enumerate(spots(img, [o["points"] for o in sub[key]])):
            if r is not None: recs.append({"key": key, "object_index": i, **r})
        if n % 50 == 0: print(f"  {n}/{len(keys)}  {time.time()-t0:.0f}s", flush=True)
    F = pd.DataFrame(recs)
    for c in ("spot_dog", "spot_prom"):
        F[c + "_rank"] = F.groupby("key")[c].rank(ascending=False, method="first")
        F[c + "_z"] = (F[c] - F.groupby("key")[c].transform("median")) / (F.groupby("key")[c].transform(lambda s: s.quantile(.75) - s.quantile(.25)) + 1e-6)
    M = table.merge(F, on=["key", "object_index"], how="left")
    M.to_csv(out / "pseudo_module_spots_v3.csv", index=False)
    print(f"{len(keys)} frames, {len(F)} modules -> {out / 'pseudo_module_spots_v3.csv'}")


if __name__ == "__main__":
    main()
