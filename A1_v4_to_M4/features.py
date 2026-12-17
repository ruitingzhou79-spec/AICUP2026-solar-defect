"""Recompute the label-free test features from the test images (optional; cached copies are in features/).

  test_ir_pseudocolor.csv     : per IR test image, mean channel spread (max-min of RGB) over foreground (max RGB > 15);
                                pseudocolor = spread > 12
  pseudo_module_features.csv  : per module (every object of the v4 file) in pseudocolor IR images
      doh_peak        strongest white-dot peak assigned to the module (DoH on min(R,G,B), sigma 1.5 and 2.5, bright blobs
                      only, 7x7 local maxima > 2000; a peak belongs only to the module whose 3x3-eroded polygon holds it)
      doh_peak_defect same, peaks > 20000, ignoring 'structural' peaks: a 4x8 cell of the module box in which >= 15% of
                      the image's modules hold a peak
      wmax, n235      max / count of min(R,G,B) >= 235 inside the 5x5-eroded polygon (near-white pixels)
      ring_like       a near-white 8-connected component with 5 <= area <= 40 and bbox max side <= 12 (compact spot / ring)
No labels are used. Usage:
  python features.py --test-root /path/to/test     (folder that holds IR/image/test_001.jpg ...)
Writes features_recomputed/ and compares with the cached features/ (exact match expected with OpenCV 4.13 / NumPy 2.5)."""
import argparse
import collections
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import FEATURES, HERE, INPUTS, load, stem

FG_THR, PC_THR = 15, 12.0


def chan_spread(bgr):
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    mx = np.maximum(np.maximum(r, g), b)
    fg = mx > FG_THR
    spread = mx - np.minimum(np.minimum(r, g), b)
    return float(spread[fg].mean()) if fg.any() else 0.0


def doh(x, s):
    g = cv2.GaussianBlur(x, (0, 0), s)
    xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    d = (xx * yy - xy * xy) * s ** 4
    d[(xx + yy) >= 0] = 0  # bright blobs only
    return d


def dot_map(img):
    wm = np.min(img, 2).astype(np.float32)
    return np.maximum(doh(wm, 1.5), doh(wm, 2.5))


def module_rows(key, objs, img):
    D = dot_map(img)
    mn = img.min(2)
    lab = np.full(D.shape, -1, np.int32)
    boxes, masks5 = {}, {}
    for i, o in objs:
        pts = np.round(np.float32(o['points'])).astype(np.int32)
        m = np.zeros(D.shape, np.uint8)
        cv2.fillPoly(m, [pts], 1)
        me3 = cv2.erode(m, np.ones((3, 3), np.uint8))
        lab[(me3 > 0) & (lab < 0)] = i
        boxes[i] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        masks5[i] = cv2.erode(m, np.ones((5, 5), np.uint8))
    is_max = D == cv2.dilate(D, np.ones((7, 7), np.uint8))
    # doh_peak (threshold 2000)
    best = {}
    for y, x in zip(*np.where(is_max & (D > 2000))):
        i = lab[y, x]
        if i >= 0:
            best[i] = max(best.get(i, 0), float(D[y, x]))
    # doh_peak_defect (threshold 20000, structural cells removed)
    pk = []
    for y, x in zip(*np.where(is_max & (D > 20000))):
        i = lab[y, x]
        if i < 0:
            continue
        x0, y0, x1, y1 = boxes[i]
        cu = min(3, int(4 * (x - x0) / max(1, x1 - x0)))
        cv = min(7, int(8 * (y - y0) / max(1, y1 - y0)))
        pk.append((i, (cu, cv), float(D[y, x])))
    cell_mods = collections.defaultdict(set)
    for i, c, s in pk:
        cell_mods[c].add(i)
    n = max(1, len(objs))
    structural = {c for c, ms in cell_mods.items() if len(ms) / n >= 0.15}
    best_def = collections.defaultdict(float)
    for i, c, s in pk:
        if c not in structural:
            best_def[i] = max(best_def[i], s)
    rows = []
    for i, o in objs:
        v = mn[masks5[i] > 0]
        wmax = int(v.max()) if v.size else 0
        n235 = int((v >= 235).sum()) if v.size else 0
        w = ((mn >= 235) & (masks5[i] > 0)).astype(np.uint8)
        nc, _, st, _ = cv2.connectedComponentsWithStats(w, 8)
        ring = any(5 <= st[j, 4] <= 40 and max(st[j, 2], st[j, 3]) <= 12 for j in range(1, nc))
        rows.append((key, i, best.get(i, 0.0), wmax, n235, best_def[i], int(ring)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-root', required=True, help='folder that holds IR/image/test_XXX.jpg (e.g. .../9_30_test_set/test)')
    ap.add_argument('--v4', default=str(INPUTS / 'v4_submission.json'))
    ap.add_argument('--out', default=str(HERE / 'features_recomputed'))
    a = ap.parse_args()
    root, out = Path(a.test_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub = load(a.v4)
    pcs, feats = [], []
    for key, v in sub.items():
        if '/IR/' not in key:
            continue
        img = cv2.imread(str(root / key.split('test/', 1)[1]))
        assert img is not None, f'cannot read {root / key.split("test/", 1)[1]}'
        sp = chan_spread(img)
        pcs.append((stem(key), round(sp, 3), int(sp > PC_THR)))
        if sp > PC_THR:
            objs = [(i, o) for i, o in enumerate(v) if o['label'] in ('solar_panel', 'hotspot')]
            feats += module_rows(key, objs, img)
    pc = pd.DataFrame(pcs, columns=['stem', 'chan_spread_fg', 'pseudocolor']).sort_values('stem')
    pc.to_csv(out / 'test_ir_pseudocolor.csv', index=False)
    f = pd.DataFrame(feats, columns=['key', 'idx', 'doh_peak', 'wmax', 'n235', 'doh_peak_defect', 'ring_like'])
    f.to_csv(out / 'pseudo_module_features.csv', index=False)
    print(f'pseudocolor images: {int(pc.pseudocolor.sum())} / {len(pc)}; pseudocolor modules: {len(f)}')
    # compare with the cached features that produced the public submissions (only if a cached copy is present)
    if not (FEATURES / 'pseudo_module_features.csv').exists() or FEATURES.resolve() == out.resolve():
        return
    c_pc = pd.read_csv(FEATURES / 'test_ir_pseudocolor.csv').set_index('stem').pseudocolor.sort_index()
    print('pseudocolor flags identical:', c_pc.equals(pc.set_index('stem').pseudocolor.sort_index()))
    c = pd.read_csv(FEATURES / 'pseudo_module_features.csv').merge(f, on=['key', 'idx'], suffixes=('_cached', '_new'))
    print('modules compared:', len(c))
    for col in ['doh_peak', 'wmax', 'n235', 'doh_peak_defect', 'ring_like']:
        d = (c[col + '_cached'] - c[col + '_new']).abs()
        print(f'  {col:16s} max |diff| = {d.max():.6g}   modules with any diff = {int((d > 0).sum())}')
    for col, t in [('doh_peak', 20000), ('doh_peak', 45000), ('doh_peak_defect', 27000), ('wmax', 235)]:
        flips = int(((c[col + '_cached'] >= t) != (c[col + '_new'] >= t)).sum())
        print(f'  decision flips at {col} >= {t}: {flips}')


if __name__ == '__main__':
    main()
