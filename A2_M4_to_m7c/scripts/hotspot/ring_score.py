"""Ring score: a saturated cell-sized core enclosed by a ring that is darker than BOTH the core and what lies outside.

On the pseudocolour frames a really hot cell is rendered as a small white square with a thin dark outline and
a bright halo (the camera's sharpening overshoots around a saturated, sharp-edged source). Soft warm blobs and
reflections fade monotonically and have no such ring. The 113 modules of this kind that m5b added were ~80%
right on Public (m5b 0.55345 -> without them 0.47455), so the ring is a usable, image-only definition.

For every module (polygon shrunk by 2 px, so the dark frame between modules cannot act as a ring) and two
sizes, with masked means of the luminance over a core square C, a square ring R around it and an outer
square ring O:      score = max over pixels of  min(C - R, O - R)   subject to  C >= --core-min.

    python scripts/hotspot/ring_score.py --out outputs/hotspot_20261115/ring/test_ring_score.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCALES = ((1, 3, 5), (2, 4, 6))      # half-widths: core, ring outer edge, outer-ring outer edge


def box_sum(a: np.ndarray, hw: int) -> np.ndarray:
    return cv2.boxFilter(a, cv2.CV_32F, (2 * hw + 1, 2 * hw + 1), normalize=False, borderType=cv2.BORDER_CONSTANT)


def ring_score(lum: np.ndarray, mask: np.ndarray, core_min: float):
    """Best min(C-R, O-R) inside one module crop; returns (score, core mean, y, x, scale index)."""
    lum = lum.astype(np.float32) * mask
    best = (0.0, 0.0, -1, -1, -1)
    for si, (c, r, o) in enumerate(SCALES):
        s_c, n_c = box_sum(lum, c), box_sum(mask, c)
        s_r, n_r = box_sum(lum, r), box_sum(mask, r)
        s_o, n_o = box_sum(lum, o), box_sum(mask, o)
        full_c, full_r, full_o = (2 * c + 1) ** 2, (2 * r + 1) ** 2 - (2 * c + 1) ** 2, (2 * o + 1) ** 2 - (2 * r + 1) ** 2
        ring_n, outer_n = n_r - n_c, n_o - n_r
        ok = (n_c >= full_c) & (ring_n >= 0.5 * full_r) & (outer_n >= 0.35 * full_o)
        with np.errstate(divide="ignore", invalid="ignore"):
            core = s_c / n_c
            ring = (s_r - s_c) / ring_n
            outer = (s_o - s_r) / outer_n
        score = np.where(ok & (core >= core_min), np.minimum(core - ring, outer - ring), 0.0)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        y, x = np.unravel_index(int(score.argmax()), score.shape)
        if score[y, x] > best[0]:
            best = (float(score[y, x]), float(core[y, x]), int(y), int(x), si)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=ROOT / "datasets/tile_cls/index/base_submission.json")
    ap.add_argument("--keys", type=Path, default=ROOT / "outputs/pvf10_types/v1/test_types.csv", help="CSV with a key column: frames to score")
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--core-min", type=float, default=235.0)
    ap.add_argument("--shrink", type=int, default=2)
    args = ap.parse_args()
    with args.keys.open(encoding="utf-8") as f:
        keys = sorted({r["key"] for r in csv.DictReader(f)})
    base = json.loads(args.base.read_text(encoding="utf-8"))
    kernel = np.ones((2 * args.shrink + 1, 2 * args.shrink + 1), np.uint8)
    rows = []
    for key in keys:
        img = cv2.imdecode(np.fromfile(str(args.image_root / key), np.uint8), cv2.IMREAD_COLOR)
        lum_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = lum_full.shape
        for i, obj in enumerate(base[key]):
            pts = np.round(np.float32(obj["points"])).astype(np.int32)
            x0, y0 = max(int(pts[:, 0].min()) - 1, 0), max(int(pts[:, 1].min()) - 1, 0)
            x1, y1 = min(int(pts[:, 0].max()) + 2, w), min(int(pts[:, 1].max()) + 2, h)
            if x1 - x0 < 12 or y1 - y0 < 12:
                rows.append((key, i, 0.0, 0.0, -1, -1, -1))
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m, [pts - [x0, y0]], 1)
            m = cv2.erode(m, kernel).astype(np.float32)
            lum = lum_full[y0:y1, x0:x1]
            m *= (lum > 20)
            s, core, y, x, si = ring_score(lum, m, args.core_min)
            rows.append((key, i, round(s, 2), round(core, 1), x + x0 if x >= 0 else -1, y + y0 if y >= 0 else -1, si))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w_ = csv.writer(f)
        w_.writerow(["key", "object_index", "ring", "core", "x", "y", "scale"])
        w_.writerows(rows)
    v = np.array([r[2] for r in rows])
    print("modules", len(rows), "| ring score quantiles 50/90/99/99.9:", np.percentile(v, [50, 90, 99, 99.9]).round(1).tolist(),
          "| >= 10:", int((v >= 10).sum()), ">= 20:", int((v >= 20).sum()), ">= 30:", int((v >= 30).sum()))


if __name__ == "__main__":
    main()
