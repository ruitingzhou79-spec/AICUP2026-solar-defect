"""Panel-interior intensity descriptors inspired by PV thermography papers.

These are 8-bit visual intensity proxies, NOT temperatures. Both GT and detector
polygons take the same minimum-rectangle transform. Geometry is never modified.
Local anomaly contrast and same-image panel context complement each other: a
whole uniformly bright module need not contain a small local bright spot.
"""
from __future__ import annotations

import cv2
import numpy as np

from aicup.modules import order_quad


RECIPE = {
    "version": 1, "size": [64, 128], "transform": "minimum_rectangle_for_all_polygons",
    "mask": "polygon, one_pixel_erosion; outside filled with interior median",
    "temperature": False, "gaussian_sigmas": [2., 5., 12.],
    "tophat_kernels": [5, 13, 25], "nearest_panels": 4,
}


def panel_patch(rgb, points):
    pts = np.asarray(points, np.float32)
    if len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("Invalid polygon")
    rect = cv2.minAreaRect(pts)
    if min(rect[1]) < 1:
        raise ValueError("Degenerate rectangle")
    # Always pass a rectangle, including for four-vertex GT annotations.
    src = order_quad(cv2.boxPoints(rect))
    w, h = RECIPE["size"]
    matrix = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
    patch = cv2.warpPerspective(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR)
    warped = cv2.perspectiveTransform(pts[None], matrix)[0]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(warped).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if mask.sum() < 24:
        raise ValueError("Insufficient interior pixels")
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray[~mask] = np.median(gray[mask])
    return gray, mask, patch


def _components(hit, mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((hit & mask).astype(np.uint8), 8)
    if n <= 1:
        return [0., 0., 0., 0.]
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[i, cv2.CC_STAT_AREA])
    w, h = float(stats[i, cv2.CC_STAT_WIDTH]), float(stats[i, cv2.CC_STAT_HEIGHT])
    return [float((hit & mask).sum() / mask.sum()), area / mask.sum(),
            area / max(w*h, 1.), min(w, h) / max(w, h, 1.)]


def panel_features(rgb, points):
    gray, mask, patch = panel_patch(rgb, points)
    values = gray[mask]
    q05, q25, med, q75, q90, q95, q99 = np.percentile(values, [5, 25, 50, 75, 90, 95, 99])
    mad = float(np.median(np.abs(values-med)))
    scale = max(float(q75-q25), 4.)
    out = {"mean": float(values.mean()), "median": float(med), "q95": float(q95), "q99": float(q99),
           "std": float(values.std()), "mad": mad, "iqr": float(q75-q25),
           "p99_minus_median": float(q99-med),
           "upper_tail": float((q99-med)/scale), "lower_tail": float((med-q05)/scale),
           "mean_minus_median": float((values.mean()-med)/scale),
           "coverage": float(mask.mean()), "saturation": float((values >= 250).mean()),
           "dark_fraction": float((values <= 5).mean()),
           "chroma": float(np.ptp(patch.astype(np.float32), axis=2)[mask].mean()/255.)}
    for z in (1.5, 3., 6.):
        for sign in (1, -1):
            hit = sign*(gray-med) > z*max(mad, 2.)
            for key, value in zip(("fraction", "largest", "fill", "aspect"), _components(hit, mask)):
                out[f"{'bright' if sign==1 else 'dark'}_{z}_{key}"] = value
    weight = mask.astype(np.float32)
    for sigma in RECIPE["gaussian_sigmas"]:
        # Weighted blur prevents filled/background pixels from creating a false halo.
        bg = cv2.GaussianBlur(gray*weight, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-6)
        residual = (gray-bg)/scale
        rv = residual[mask]
        for name, val in zip(("q90", "q99", "maximum", "negative_q99"),
                             (np.percentile(rv, 90), np.percentile(rv, 99), rv.max(), np.percentile(-rv, 99))):
            out[f"residual_{sigma}_{name}"] = float(val)
        for level in (.5, 1., 2.):
            for key, value in zip(("fraction", "largest", "fill", "aspect"), _components(residual > level, mask)):
                out[f"residual_{sigma}_{level}_{key}"] = value
    for width in RECIPE["tophat_kernels"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        residual = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)/scale
        rv = residual[mask]
        out[f"tophat_{width}_q95"] = float(np.percentile(rv, 95))
        out[f"tophat_{width}_q99"] = float(np.percentile(rv, 99))
        for key, value in zip(("fraction", "largest", "fill", "aspect"), _components(residual > 1., mask)):
            out[f"tophat_{width}_{key}"] = value
    # Normalized row/column structure captures extended cell/string heating too.
    profiles = []
    for axis in (0, 1):
        counts = weight.sum(axis=axis)
        v = (gray*weight).sum(axis=axis)/np.maximum(counts, 1.)
        v = v[counts >= 3]
        profiles.append(float((np.percentile(v, 90)-np.percentile(v, 10))/scale))
    out["profile_smaller"], out["profile_larger"] = sorted(profiles)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    hot = (gray > med+3*max(mad, 2.)) & mask
    out["bright_edge_fraction"] = float((hot & (distance <= 4)).sum()/max(hot.sum(), 1))
    return out


CONTEXT = ("mean", "median", "q95", "q99", "std", "p99_minus_median", "upper_tail", "profile_larger")


def image_features(rgb, objects):
    """Return one feature dictionary or None per object, retaining input order.

    Neighbors use only unlabeled image/polygon information. Polygon density and
    source/group identity are never classifier inputs.
    """
    result = []
    for obj in objects:
        try:
            result.append(panel_features(rgb, obj["points"]))
        except (ValueError, cv2.error):
            result.append(None)
    valid = [i for i, row in enumerate(result) if row is not None]
    if not valid:
        return result
    centers = np.array([cv2.minAreaRect(np.asarray(objects[i]["points"], np.float32))[0] for i in valid])
    for field in CONTEXT:
        values = np.array([result[i][field] for i in valid])
        floor = 4. if field in ("mean", "median", "q95", "q99", "std", "p99_minus_median") else .25
        scale = max(float(np.median(np.abs(values-np.median(values)))), floor)
        for j, index in enumerate(valid):
            distances = np.linalg.norm(centers-centers[j], axis=1)
            distances[j] = np.inf
            neighbors = np.argsort(distances)[:min(RECIPE["nearest_panels"], len(valid)-1)]
            result[index][f"image_z_{field}"] = float(np.clip((values[j]-np.median(values))/scale, -50, 50))
            result[index][f"neighbor_z_{field}"] = float(np.clip((values[j]-np.median(values[neighbors]))/scale, -50, 50)) if len(neighbors) else 0.
    return result
