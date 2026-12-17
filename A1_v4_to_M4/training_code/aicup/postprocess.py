"""Post-processing of predicted quads (Phase 2 error analysis findings).

  * same-class NMS on quads (Ultralytics NMS runs on axis-aligned boxes at IoU 0.7, so tilted
    modules can leave duplicates with polygon IoU 0.5-0.7)
  * cross-class suppression: GT modules never carry two labels, so when a solar_panel and an
    anomaly prediction cover the same module only one is kept
  * margin calibration: YOLO masks shrink, predicted quads are systematically smaller than GT
    (area ratio 0.94-0.98, worst for small modules). Each quad is offset outward by a margin
    (pixels) looked up by modality and the quad's own short side.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from aicup.geometry import clip_to_image, iou, poly_coords, to_polygon

SIZE_EDGES = (20, 40, 80, 160)  # bins on the predicted quad's short side (px)


def short_side(pts) -> float:
    import cv2

    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(pts, np.float32))
    return float(min(w, h))


def size_bin(pts) -> int:
    return int(np.digitize(short_side(pts), SIZE_EDGES))


def nms_same_class(objs: list, thr: float = 0.5) -> list:
    keep = []
    for o in sorted(objs, key=lambda o: -o.get("score", 1.0)):
        p = to_polygon(o["points"])
        if all(k["label"] != o["label"] or iou(p, to_polygon(k["points"])) <= thr for k in keep):
            keep.append(o)
    return keep


def cross_class(objs: list, rule: str = "score", thr: float = 0.5, anomaly_min: float = 0.0) -> list:
    """rule: 'score' keep the higher score; 'anomaly' keep the anomaly if its score >= anomaly_min;
    'none' keep both."""
    if rule == "none":
        return objs
    drop = set()
    polys = [to_polygon(o["points"]) for o in objs]
    for a in range(len(objs)):
        for b in range(a + 1, len(objs)):
            la, lb = objs[a]["label"], objs[b]["label"]
            if (la == "solar_panel") == (lb == "solar_panel") or iou(polys[a], polys[b]) <= thr:
                continue
            pi, ai = (a, b) if la == "solar_panel" else (b, a)
            if rule == "anomaly":
                drop.add(pi if objs[ai].get("score", 1) >= anomaly_min else ai)
            else:
                drop.add(pi if objs[ai].get("score", 1) >= objs[pi].get("score", 1) else ai)
    return [o for i, o in enumerate(objs) if i not in drop]


def offset_quad(pts, margin: float, w: int, h: int):
    """Move every edge outward by `margin` px (mitre joins keep 4 vertices)."""
    if abs(margin) < 1e-6:
        return pts
    p = to_polygon(pts).buffer(margin, join_style=2, mitre_limit=10.0)
    if p.is_empty or p.geom_type != "Polygon":
        return pts
    q = poly_coords(p)
    q = clip_to_image(q, w, h)
    return np.round(q, 2).tolist() if len(q) >= 3 else pts


def apply_margins(objs: list, modality: str, margins: dict, w: int, h: int) -> list:
    """margins: {'EO': [m_bin0..m_bin4], 'IR': [...]}"""
    out = []
    for o in objs:
        m = margins.get(modality, [0] * (len(SIZE_EDGES) + 1))[size_bin(o["points"])]
        out.append(dict(o, points=offset_quad(o["points"], m, w, h)))
    return out


def finalize(preds: dict, cfg: dict, reassign_reasons: bool = True, reason_mode: str = "cue") -> dict:
    """Full post-processing used for submissions (CV-selected variant V7 by default).

    cfg = {"thresholds": {cls: t}, "steps": [...], "margins": {...}, "margin_factor": f}
    steps: 'nms', 'cross' (keep higher score), 'cross_anom' (keep the anomaly), 'margin'.
    Reasons are re-derived from the anomalies that survive in the partner image.
    """
    from aicup.data import IMG_SIZE
    from aicup.reasons import reason_for

    thr, steps = cfg.get("thresholds", {}), cfg.get("steps", [])
    f = cfg.get("margin_factor", 1.0)
    margins = {m: [f * x for x in v] for m, v in cfg.get("margins", {}).items()}
    out = {}
    for key, objs in preds.items():
        mod = key.split("/")[1]
        W, H = IMG_SIZE[mod]
        o = [x for x in objs if x.get("score", 1.0) >= thr.get(x["label"], 0.0)]
        if "nms" in steps:
            o = nms_same_class(o)
        if "cross" in steps:
            o = cross_class(o, "score")
        if "cross_anom" in steps:
            o = cross_class(o, "anomaly", anomaly_min=0.0)
        if "margin" in steps and margins:
            o = apply_margins(o, mod, margins, W, H)
        out[key] = [dict(x) for x in o]
    if reassign_reasons:
        for key, objs in out.items():
            partner = key.replace("/EO/", "/IR/") if "/EO/" in key else key.replace("/IR/", "/EO/")
            has = any(x["label"] != "solar_panel" for x in out.get(partner, []))
            for x in objs:
                if x["label"] != "solar_panel":
                    x["reason"] = reason_for(x["label"], has, reason_mode)
                else:
                    x.pop("reason", None)
    return out
