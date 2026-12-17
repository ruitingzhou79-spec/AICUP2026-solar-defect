"""Module candidates from raw detector output + per-module features (Phase 3, anomaly decision).

A candidate = a cluster of raw predictions (any class) that cover the same module (quad IoU > 0.5).
It keeps the best quad (highest score among its predictions) and the best score per class, so a
module predicted both as solar_panel and as an anomaly becomes ONE candidate with two scores.

Photometric features are computed on the module rectified to a canonical, long-axis-vertical
crop and are made relative to the other candidates of the same image (robust z-scores), so they
do not depend on absolute brightness (IR gain differs between images and sources).
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.strtree import STRtree

from aicup.geometry import iou, to_polygon

CANON = (32, 64)  # (w, h) of the rectified crop, long axis vertical


def cluster_candidates(objs: list, min_score: float = 0.05, iou_thr: float = 0.5) -> list[dict]:
    objs = [o for o in objs if o.get("score", 1.0) >= min_score and len(o["points"]) >= 3]
    objs = sorted(objs, key=lambda o: -o.get("score", 1.0))
    polys = [to_polygon(o["points"]) for o in objs]
    used = [False] * len(objs)
    tree = STRtree(polys) if polys else None
    out = []
    for i, o in enumerate(objs):
        if used[i]:
            continue
        members = [i]
        used[i] = True
        for j in tree.query(polys[i]):
            j = int(j)
            if not used[j] and iou(polys[i], polys[j]) > iou_thr:
                used[j] = True
                members.append(j)
        sc = {"solar_panel": 0.0, "anomaly": 0.0}
        for m in members:
            k = "solar_panel" if objs[m]["label"] == "solar_panel" else "anomaly"
            sc[k] = max(sc[k], objs[m].get("score", 1.0))
        out.append({"points": objs[i]["points"], "panel_score": sc["solar_panel"], "anomaly_score": sc["anomaly"],
                    "n_members": len(members), "top_label": o["label"]})
    return out


def order_quad(pts) -> np.ndarray:
    """4 corners ordered so that edge 0->1 is a SHORT side (top), going clockwise."""
    p = np.asarray(pts, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    e = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
    if e[0] + e[2] > e[1] + e[3]:  # make edge 0 a short edge
        p = np.roll(p, -1, 0)
    return p


def rectify(img: np.ndarray, pts, size=CANON) -> np.ndarray:
    w, h = size
    src = order_quad(pts)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_AREA if img.ndim == 2 else cv2.INTER_LINEAR)


def raw_stats(gray_crop: np.ndarray) -> dict:
    """Per-module photometric statistics on a rectified gray crop (inner 80% to avoid frame/gaps)."""
    h, w = gray_crop.shape
    c = gray_crop[int(0.1 * h): int(0.9 * h), int(0.1 * w): int(0.9 * w)].astype(np.float32)
    v = c.ravel()
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) + 1.0
    rows, cols = c.mean(1), c.mean(0)
    # stripe: a bright band along the long axis (bypass-diode string) shows up as a column-profile step
    col_dev = float((cols.max() - np.median(cols)) / mad)
    row_dev = float((rows.max() - np.median(rows)) / mad)
    thirds = [c[:, i * c.shape[1] // 3:(i + 1) * c.shape[1] // 3].mean() for i in range(3)]
    gy, gx = np.gradient(c)
    return {"mean": float(v.mean()), "median": med, "p99": float(np.percentile(v, 99)), "max": float(v.max()),
            "p99_med": float(np.percentile(v, 99) - med), "std": float(v.std()), "mad": mad,
            "hot_frac": float((v > med + 6 * mad).mean()), "col_dev": col_dev, "row_dev": row_dev,
            "third_range": float(max(thirds) - min(thirds)), "grad": float(np.hypot(gx, gy).mean())}


RELATIVE = ("mean", "p99", "max", "p99_med", "std", "hot_frac", "col_dev", "row_dev", "third_range", "grad")


def image_features(img_bgr: np.ndarray, cands: list[dict], modality: str) -> list[dict]:
    """Geometry + photometric features of every candidate, photometrics relative to the image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    feats = []
    for c in cands:
        p = np.asarray(c["points"], np.float32)
        (_, _), (a, b), _ = cv2.minAreaRect(p)
        s = raw_stats(rectify(gray, p))
        feats.append({"short": float(min(a, b)), "long": float(max(a, b)), "aspect": float(max(a, b) / max(min(a, b), 1)),
                      "edge_touch": float(((p[:, 0] <= 2) | (p[:, 1] <= 2) | (p[:, 0] >= W - 3) | (p[:, 1] >= H - 3)).any()),
                      **{f"raw_{k}": v for k, v in s.items()}})
    if not feats:
        return feats
    area = np.array([f["short"] * f["long"] for f in feats])
    med_area = np.median(area)
    centers = np.array([np.asarray(c["points"], float).mean(0) for c in cands])
    for k in RELATIVE:
        v = np.array([f[f"raw_{k}"] for f in feats])
        m, d = np.median(v), np.median(np.abs(v - np.median(v))) + 1e-3
        for f, x in zip(feats, v):
            f[f"z_{k}"] = float((x - m) / d)
    # contrast with the nearest neighbouring modules (local, not image-wide)
    means = np.array([f["raw_mean"] for f in feats])
    for i, f in enumerate(feats):
        d = np.linalg.norm(centers - centers[i], axis=1)
        nn = np.argsort(d)[1:5]
        f["nb_contrast"] = float((means[i] - np.median(means[nn])) / (np.std(means) + 1e-3)) if len(nn) else 0.0
        f["area_rel"] = float(area[i] / med_area)
        f["n_cands_img"] = float(len(feats))
    return feats
