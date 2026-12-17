"""White-blotch count per large EO module (the G01-type surface crack = bright module with white blotches).

A blotch is a compact saturated-white spot that survives a 5x5 opening (the thin white cell grid does not).
Scans every module whose short side is at least --min-short px in every EO frame of a submission and writes
key, object_index, label, short side, number of blotches, blotch area.

    python scripts/crack/blotch_scan.py --input SUB.json --out outputs/crack_20261115/blotch_test.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def blotches(img: np.ndarray, pts: np.ndarray, white: int, min_area: int):
    x0, y0 = max(int(pts[:, 0].min()), 0), max(int(pts[:, 1].min()), 0)
    x1, y1 = min(int(pts[:, 0].max()) + 1, img.shape[1]), min(int(pts[:, 1].max()) + 1, img.shape[0])
    if x1 - x0 < 20 or y1 - y0 < 20:
        return 0, 0, []
    crop = img[y0:y1, x0:x1]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(m, [pts - [x0, y0]], 1)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))                      # stay off the bright frame of the module
    w = ((crop.min(axis=2) >= white) & (m > 0)).astype(np.uint8)
    w = cv2.morphologyEx(w, cv2.MORPH_OPEN, OPEN)
    n, lab, st, cen = cv2.connectedComponentsWithStats(w, 8)
    keep = [j for j in range(1, n) if st[j, 4] >= min_area and max(st[j, 2], st[j, 3]) <= 40]
    return len(keep), int(sum(st[j, 4] for j in keep)), [(float(cen[j][0] + x0), float(cen[j][1] + y0)) for j in keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--min-short", type=float, default=90.0)
    ap.add_argument("--white", type=int, default=242)
    ap.add_argument("--min-area", type=int, default=14)
    args = ap.parse_args()
    sub = json.loads(args.input.read_text(encoding="utf-8"))
    rows = []
    for key in sorted(k for k in sub if "/EO/" in k):
        img = None
        for i, o in enumerate(sub[key]):
            pts = np.round(np.float32(o["points"])).astype(np.int32)
            (_, _), (a, b), _ = cv2.minAreaRect(pts)
            if min(a, b) < args.min_short:
                continue
            if img is None:
                img = cv2.imdecode(np.fromfile(str(args.image_root / key), np.uint8), cv2.IMREAD_COLOR)
            n, area, _ = blotches(img, pts, args.white, args.min_area)
            rows.append((key, i, o["label"], round(float(min(a, b)), 1), n, area))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "object_index", "label", "short_side", "blotches", "blotch_area"])
        w.writerows(rows)
    lab = np.array([r[2] for r in rows])
    nb = np.array([r[4] for r in rows])
    print("large EO modules scanned:", len(rows), "in", len({r[0] for r in rows}), "frames")
    for name in ("crack", "solar_panel"):
        v = nb[lab == name]
        print(f"   {name:12s} n={len(v):5d}  blotches 0/1/2/3+: {(v == 0).sum()} / {(v == 1).sum()} / {(v == 2).sum()} / {(v >= 3).sum()}")


if __name__ == "__main__":
    main()
