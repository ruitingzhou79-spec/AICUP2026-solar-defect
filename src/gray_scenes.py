r"""Group the grayscale IR frames (training + test) into scene types and count hotspots per type.

Why: on the training set a hotspot rule is 98% right in one scene and 0% in another, and 404 of the 444
training hotspots sit in two scenes. Before generating synthetic data we need to know which scene types exist,
which of them the test set contains, and where training has no positive (or no negative) examples.

    python src\gray_scenes.py --root C:\Users\User\AI_CUP_Solar --submission results\submission_m13b_inner69.json

Writes results\gray_scenes\ : scenes.csv, summary.csv, montage_<cluster>.jpg.  Changes nothing else.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, pandas as pd


def read(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(p)
    return img


def describe(img, polys):
    g = img.max(2)
    fg = (g > 15).astype(np.uint8)
    H, W = fg.shape
    small = cv2.resize(fg * 255, (30, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    areas = np.array([cv2.contourArea(np.float32(p)) for p in polys]) / (H * W)
    asp = np.array([max(cv2.minAreaRect(np.float32(p))[1]) / max(min(cv2.minAreaRect(np.float32(p))[1]), 1) for p in polys])
    v = g[fg > 0]
    return small, {"n_modules": len(polys), "fg_frac": float(fg.mean()), "mod_area": float(np.median(areas)) if len(areas) else 0,
                   "mod_aspect": float(np.median(asp)) if len(asp) else 0, "bright_med": float(np.median(v)) if v.size else 0,
                   "bright_spread": float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size else 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--k", type=int, default=14); ap.add_argument("--max-sat", type=float, default=12.0)
    a = ap.parse_args()
    root = a.root; out = root / "results/gray_scenes"; out.mkdir(parents=True, exist_ok=True)
    sub = json.loads((a.submission if a.submission.is_absolute() else root / a.submission).read_text(encoding="utf-8"))
    rows, vecs, thumbs, t0 = [], [], {}, time.time()
    for f in sorted((root / "data/raw/IR/labels").glob("*.json")):
        img = read(root / "data/raw/IR/images" / (f.stem + ".jpg"))
        sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if not sh: continue
        v, d = describe(img, [s["points"] for s in sh])
        nh = sum(s["label"] == "hotspot" for s in sh)
        rows.append({"frame": f.stem, "split": "train", "n_hot": nh, **d}); vecs.append(v); thumbs[f.stem] = cv2.resize(img, (160, 128))
    print(f"training frames {len(rows)}  {time.time()-t0:.0f}s", flush=True)
    for key in sorted(k for k in sub if "/IR/" in k):
        img = read(root / key)
        fgm = img.max(2) > 15
        if not fgm.any() or float((img.max(2).astype(int) - img.min(2))[fgm].mean()) > a.max_sat or not sub[key]: continue
        v, d = describe(img, [o["points"] for o in sub[key]])
        st = Path(key).stem
        rows.append({"frame": st, "split": "test", "n_hot": sum(o["label"] == "hotspot" for o in sub[key]), **d}); vecs.append(v); thumbs[st] = cv2.resize(img, (160, 128))
    D = pd.DataFrame(rows); V = np.array(vecs)
    print(f"all grayscale frames {len(D)}  {time.time()-t0:.0f}s", flush=True)
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    extra = StandardScaler().fit_transform(np.c_[np.log1p(D.n_modules), D.mod_area ** 0.5, D.fg_frac, D.mod_aspect])
    X = np.c_[V * (3.0 / np.sqrt(V.shape[1])) * 4, extra]            # layout mask and four layout numbers on a similar footing
    D["scene"] = KMeans(n_clusters=a.k, n_init=10, random_state=0).fit_predict(X)
    D.to_csv(out / "scenes.csv", index=False)
    g = D.groupby("scene")
    S = pd.DataFrame({"train_frames": g.apply(lambda x: (x.split == "train").sum()),
                      "train_with_hot": g.apply(lambda x: ((x.split == "train") & (x.n_hot > 0)).sum()),
                      "train_hotspots": g.apply(lambda x: x.n_hot[x.split == "train"].sum()),
                      "test_frames": g.apply(lambda x: (x.split == "test").sum()),
                      "test_with_our_hot": g.apply(lambda x: ((x.split == "test") & (x.n_hot > 0)).sum()),
                      "test_our_hotspots": g.apply(lambda x: x.n_hot[x.split == "test"].sum()),
                      "modules_med": g.n_modules.median()})
    S["train_hot_rate"] = (S.train_with_hot / S.train_frames.clip(lower=1)).round(2)
    S["test_hot_rate"] = (S.test_with_our_hot / S.test_frames.clip(lower=1)).round(2)
    S = S.sort_values("modules_med"); S.to_csv(out / "summary.csv")
    pd.set_option("display.width", 220)
    print(S.to_string())
    for sc, x in D.groupby("scene"):
        tiles = []
        for split in ("train", "test"):
            pick = x[x.split == split].sample(min(6, (x.split == split).sum()), random_state=0)
            for _, r in pick.iterrows():
                t = thumbs[r.frame].copy()
                cv2.putText(t, f"{split} {r.frame[-4:]} h{int(r.n_hot)}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
                tiles.append(t)
            tiles += [np.zeros((128, 160, 3), np.uint8)] * (6 - len(pick))
        cv2.imwrite(str(out / f"montage_{sc:02d}.jpg"), np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
