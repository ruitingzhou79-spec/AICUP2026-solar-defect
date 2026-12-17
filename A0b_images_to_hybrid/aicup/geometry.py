"""Polygon helpers: validity repair, clipping, de-duplication, mask/contour -> 4-point quad."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.validation import make_valid


def to_polygon(pts) -> Polygon:
    """Valid shapely Polygon from a point list (largest part if the input self-intersects)."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) == 2:  # submission convention: 2 points = opposite corners of a rectangle
        (x0, y0), (x1, y1) = pts
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if len(pts) < 3:
        return Polygon()
    p = Polygon(pts)
    if not p.is_valid:
        p = make_valid(p)
        if p.geom_type != "Polygon":
            parts = [g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"]
            p = max(parts, key=lambda g: g.area) if parts else Polygon()
    return p


def poly_coords(p: Polygon) -> np.ndarray:
    return np.asarray(p.exterior.coords)[:-1] if not p.is_empty else np.zeros((0, 2))


def clip_to_image(pts, w: int, h: int) -> np.ndarray:
    p = to_polygon(pts).intersection(box(0, 0, w, h))
    if p.is_empty or p.geom_type != "Polygon":
        parts = [g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"]
        if not parts:
            return np.zeros((0, 2))
        p = max(parts, key=lambda g: g.area)
    return poly_coords(p)


def iou(a: Polygon, b: Polygon) -> float:
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def dedupe(items, iou_thr: float = 0.5, priority=lambda it: 0):
    """Drop near-duplicate polygons. items: list of (label, Polygon, extra...). Among a duplicate
    pair the one with the higher priority (then the earlier one) is kept."""
    order = sorted(range(len(items)), key=lambda i: (-priority(items[i]), i))
    kept = []
    for i in order:
        pi = items[i][1]
        if all(iou(pi, items[j][1]) <= iou_thr for j in kept):
            kept.append(i)
    return [items[i] for i in sorted(kept)]


# ------------------------------------------------------------------ quad fitting

def contour_to_quad(contour: np.ndarray, method: str = "approx") -> np.ndarray:
    """(N, 2) contour -> (4, 2) quad.
    minrect: minimum-area rotated rectangle.
    approx : approxPolyDP with the smallest epsilon that yields <= 4 vertices on the convex hull;
             falls back to minrect if it cannot reach exactly 4.
    """
    c = np.asarray(contour, np.float32).reshape(-1, 1, 2)
    if len(c) < 3:
        return np.zeros((0, 2))
    if method == "minrect":
        return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    lo, hi, best = 0.0, 0.2 * peri, None
    for _ in range(30):  # binary search epsilon
        mid = (lo + hi) / 2
        ap = cv2.approxPolyDP(hull, mid, True)
        if len(ap) > 4:
            lo = mid
        else:
            hi = mid
            if len(ap) == 4:
                best = ap
    if best is None:
        return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
    return best.reshape(-1, 2).astype(np.float64)


def mask_to_quad(mask: np.ndarray, method: str = "approx") -> np.ndarray:
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    return contour_to_quad(c, method)
