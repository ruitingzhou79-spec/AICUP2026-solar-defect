r"""Grow every IR module polygon into the uncovered image foreground next to it (labels, reasons, order unchanged).

Why: the black background of an image is the complement of the annotated modules (training: union of GT vs
foreground IoU 0.987), but the predicted quads leave ~4% of the IR foreground uncovered and almost never
leave it, i.e. they are ~0.5 px too small per side. Each uncovered foreground pixel within --maxd px goes to
the nearest module, the result is refitted as a 4-vertex polygon.

    python src\fill_polygons_v2.py --input results\BASE.json --out results\NEW.json --image-root C:\Users\User\AI_CUP_Solar
    (optional) --only-keys keys.txt   --modality IR|EO|both (default IR)
"""
import argparse, json, hashlib
from pathlib import Path
import cv2, numpy as np
S = 4   # supersampling; set by --scale
def rast(points, H, W):
    p = (np.float64(points) + 0.5) * S - 0.5
    m = np.zeros((H * S, W * S), np.uint8)
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    return m
def quad_from_mask(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 4: return None
    hull = cv2.convexHull(c); per = cv2.arcLength(hull, True); best = None
    for eps in np.linspace(0.01, 0.08, 15):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4: best = ap; break
    if best is None: return None
    p = best[:, 0, :].astype(np.float64)
    ctr = p.mean(0); d = p - ctr; n = np.linalg.norm(d, axis=1, keepdims=True)
    p = p + d / np.maximum(n, 1e-6) * 0.5 * np.sqrt(2)      # contour runs through pixel centres
    return (p + 0.5) / S - 0.5
def fill_foreground(polys, img, thr, maxd, clip=False):
    H, W = img.shape[:2]
    fg = cv2.resize((img.max(2) > thr).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    lab = np.zeros((H * S, W * S), np.int32)
    for k, p in enumerate(polys):
        lab[(rast(p, H, W) > 0) & (lab == 0)] = k + 1
    if lab.max() == 0: return [None] * len(polys)
    dist, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lab > 0); src = np.zeros(idx.max() + 1, np.int32); src[idx[ys, xs]] = lab[ys, xs]
    grown = np.where((lab == 0) & (fg > 0) & (dist <= maxd * S), src[idx], lab)
    if clip: grown[fg == 0] = 0
    out = []
    for k, p in enumerate(polys):
        q = np.float64(p); x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        a, b = int(max(0, (y0 - maxd - 2) * S)), int((y1 + maxd + 3) * S); c, d = int(max(0, (x0 - maxd - 2) * S)), int((x1 + maxd + 3) * S)
        new = quad_from_mask((grown[a:b, c:d] == k + 1).astype(np.uint8))
        if new is None: out.append(None); continue
        new = new + [c / S, a / S]
        old_area, new_area = cv2.contourArea(np.float32(p)), cv2.contourArea(np.float32(new))
        out.append(new.round(2).tolist() if old_area > 0 and 0.9 <= new_area / old_area <= 1.3 else None)
    return out
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--modality", default="IR", choices=["IR", "EO", "both"])
    ap.add_argument("--thr-ir", type=int, default=15); ap.add_argument("--thr-eo", type=int, default=12)
    ap.add_argument("--maxd-ir", type=float, default=3.0); ap.add_argument("--maxd-eo", type=float, default=4.0)
    ap.add_argument("--scale-ir", type=int, default=4); ap.add_argument("--scale-eo", type=int, default=2)
    ap.add_argument("--clip", action="store_true", help="also cut polygons back to the foreground (default: only grow)")
    ap.add_argument("--only-keys", type=Path, default=None)
    a = ap.parse_args()
    global S
    if a.out.exists(): raise FileExistsError(a.out)
    sub = json.loads(a.input.read_text(encoding="utf-8")); out = json.loads(json.dumps(sub))
    only = set(a.only_keys.read_text().split()) if a.only_keys else None
    stat = {"images": 0, "changed": 0, "kept": 0, "skipped_labels": 0}
    for key in sub:
        mod = "IR" if "/IR/" in key else "EO"
        if (a.modality != "both" and mod != a.modality) or (only is not None and key not in only) or not sub[key]: continue
        img = cv2.imdecode(np.fromfile(str(a.image_root / key), np.uint8), cv2.IMREAD_COLOR)
        if img is None: raise FileNotFoundError(a.image_root / key)
        idxs = [i for i, o in enumerate(sub[key]) if o["label"] != "crack" and len(o["points"]) >= 3]   # cracks are already snapped
        stat["skipped_labels"] += len(sub[key]) - len(idxs)
        S = a.scale_ir if mod == "IR" else a.scale_eo
        new = fill_foreground([sub[key][i]["points"] for i in idxs], img, a.thr_ir if mod == "IR" else a.thr_eo, a.maxd_ir if mod == "IR" else a.maxd_eo, a.clip)
        for i, q in zip(idxs, new):
            if q is None: stat["kept"] += 1
            else: out[key][i]["points"] = q; stat["changed"] += 1
        stat["images"] += 1
    for key in sub:   # nothing but points may differ
        assert len(sub[key]) == len(out[key])
        for x, y in zip(sub[key], out[key]):
            assert {k: v for k, v in x.items() if k != "points"} == {k: v for k, v in y.items() if k != "points"}
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    stat["sha256"] = hashlib.sha256(a.out.read_bytes()).hexdigest(); print(stat)
if __name__ == "__main__":
    main()
