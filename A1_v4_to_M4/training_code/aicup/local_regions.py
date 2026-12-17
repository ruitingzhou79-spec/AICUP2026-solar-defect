"""Local defect regions inside an anomalous module (sample_submission.json convention).

The organizers' sample shows anomalies as small polygons INSIDE a module that is itself also
labelled solar_panel. Training labels only have whole-module anomalies, so the local region is
derived from the image itself, unsupervised:

  IR hotspot : largest connected component of pixels much hotter than the module's own median
  EO crack   : difference between the module and a position-aligned template (pixel-wise median
               of the other, normal-looking modules of the same image, all rectified to the same
               canonical frame). Modules share the same cell grid, so grid lines cancel out and
               chips, white spots and broken patches remain. Box = bounding rectangle of the
               significant blobs, mapped back to image coordinates.
Both return a 4-point polygon in image coordinates, or None if nothing stands out.
"""
from __future__ import annotations

import cv2
import numpy as np

from aicup.modules import order_quad

RECT = (96, 192)  # canonical (w, h) for template comparison


def _homography(quad, size):
    w, h = size
    src = order_quad(quad)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def _box_back(x0, y0, x1, y1, M, W, H):
    pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    back = cv2.perspectiveTransform(pts, np.linalg.inv(M)).reshape(-1, 2)
    return np.round(np.clip(back, 0, [W - 1, H - 1]), 2).tolist()


def hot_region_ir(gray: np.ndarray, quad, k_mad: float = 4.0, min_px: int = 6, pad: float = 0.15):
    H, W = gray.shape
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad)).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    v = gray[m].astype(np.float32)
    if len(v) < 20:
        return None
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1.0
    thr = max(med + k_mad * mad, med + 0.5 * (np.percentile(v, 99.5) - med))
    hot = ((gray.astype(np.float32) > thr) & m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hot, 8)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[j, cv2.CC_STAT_AREA] < min_px:
        return None
    ys, xs = np.nonzero(lab == j)
    box = cv2.boxPoints(cv2.minAreaRect(np.c_[xs, ys].astype(np.float32)))
    c = box.mean(0)
    box = c + (box - c) * (1 + pad) + np.sign(box - c) * 1.0
    return np.round(np.clip(box, 0, [W - 1, H - 1]), 2).tolist()


def crack_region_eo(img_bgr: np.ndarray, quad, normal_quads: list, k: float = 4.0,
                    min_frac: float = 0.002, max_ref: int = 24, rng=None):
    """Template-difference crack region; normal_quads = other modules of the same image."""
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def rect(q):
        r = cv2.warpPerspective(gray, _homography(q, RECT), RECT, flags=cv2.INTER_AREA)
        med, mad = np.median(r), np.median(np.abs(r - np.median(r))) + 1.0
        return (r - med) / mad  # per-module brightness/contrast normalisation

    M = _homography(quad, RECT)
    target = rect(quad)
    refs = normal_quads
    if rng is not None and len(refs) > max_ref:
        refs = [refs[i] for i in rng.choice(len(refs), max_ref, replace=False)]
    if len(refs) >= 3:
        stack = np.stack([rect(q) for q in refs])
        template = np.median(stack, 0)
        spread = np.median(np.abs(stack - template), 0) + 0.5
        diff = np.abs(target - template) / spread
    else:  # too few references: deviation from the module's own smoothed version
        diff = np.abs(target - cv2.medianBlur(target.astype(np.float32), 5))
        diff = diff / (np.median(diff) + 1e-3)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    b = 6  # ignore the frame border (alignment errors)
    diff[:b], diff[-b:], diff[:, :b], diff[:, -b:] = 0, 0, 0, 0
    thr = np.median(diff) + k * (np.median(np.abs(diff - np.median(diff))) + 1e-3)
    mask = (diff > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = [j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= min_frac * RECT[0] * RECT[1]]
    if not keep:
        return None
    ys, xs = np.nonzero(np.isin(lab, keep))
    pad = 3
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, RECT[0] - 1)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, RECT[1] - 1)
    return _box_back(x0, y0, x1, y1, M, W, H)
