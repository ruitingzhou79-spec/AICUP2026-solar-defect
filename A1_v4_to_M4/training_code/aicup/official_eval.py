"""Exact re-implementation of the official scoring (evaluation kit author-kit_1012, README sec. 3-8).

score = 0.7 * F1_TIoU + 0.3 * F1_TEXT, computed over one subset (the GT keys given).

Localisation, per class c (sec. 5), within each image:
  r(g) = IoU(g, p) * inter(g, p) / |g|,  p = prediction of class c with the LARGEST INTERSECTION
         with g (tie -> earlier prediction); 0 if nothing overlaps.
  s(p) = IoU(p, g) * (1 - o),            g = GT of class c with the largest intersection with p
         (tie -> earlier GT); o = |(p ∩ union(other GTs of class c)) \\ g| / |p|; 0 if no overlap.
  duplicates: predictions sharing the same g keep only the best s(p) (tie -> earlier), others 0.
  R_c = Σ r / #GT_c,  P_c = Σ s / #pred_c (invalid and duplicate predictions included),
  F1_TIoU = mean of F1_c over classes with any GT or any prediction in the subset.
Polygons: 2 points = axis-aligned rectangle; invalid -> shapely buffer(0); zero area = invalid
(never overlaps anything). Coordinates are not clipped.

Matching for text (sec. 6): same image, same anomaly class, IoU >= 0.5, greedy by IoU desc
(ties: GT order, then prediction order), one-to-one.
Text (sec. 7): s = max over the GT category's reference descriptions of rescaled BERTScore F1
(bert-base-chinese, layer 8, lang zh, zh baseline, idf off, not clipped); blank reason -> 0.
m_k = mean s over matched GTs of category k; G = categories present in the subset GT.
raw = 0 if any k in G has no matched GT or m_k <= 0, else harmonic mean of m_k.
F1_TEXT = clip((raw - 0.30) / 0.40, 0, 1); 0 if G is empty.

GT objects need "label", "points", and for anomalies "category" (cause category) — locally the
Phase 0 keyword family is used. References: {category: [sentences]} (hidden officially; locally a
proxy, so local F1_TEXT is only indicative, as the README says).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def kit_polygon(points):
    """Kit conversion of `points` to a geometry; None for invalid (zero-area) polygons."""
    try:
        pts = [(float(x), float(y)) for x, y in points]
    except Exception:
        return None
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        g = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    elif len(pts) >= 3:
        try:
            g = Polygon(pts)
        except Exception:
            return None
        if not g.is_valid:
            g = g.buffer(0)
    else:
        return None
    return g if (g is not None and not g.is_empty and g.area > 0) else None


def _iou(a, b, inter=None):
    inter = a.intersection(b).area if inter is None else inter
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def tiou_image(gts: list, preds: list):
    """One image, one class. Returns (sum_r, sum_s, n_gt, n_pred)."""
    G = [kit_polygon(o["points"]) for o in gts]
    P = [kit_polygon(o["points"]) for o in preds]
    inter = np.zeros((len(G), len(P)))
    for i, g in enumerate(G):
        if g is None:
            continue
        for j, p in enumerate(P):
            if p is not None and g.intersects(p):
                inter[i, j] = g.intersection(p).area
    sum_r = 0.0
    for i, g in enumerate(G):
        if g is None or len(P) == 0 or inter[i].max() <= 0:
            continue
        j = int(np.argmax(inter[i]))  # argmax returns the first (earliest) on ties
        sum_r += _iou(g, P[j], inter[i, j]) * inter[i, j] / g.area
    s = np.zeros(len(P))
    target = np.full(len(P), -1)
    for j, p in enumerate(P):
        if p is None or len(G) == 0 or inter[:, j].max() <= 0:
            continue
        i = int(np.argmax(inter[:, j]))
        others = [G[k] for k in range(len(G)) if k != i and G[k] is not None and inter[k, j] > 0]
        o = 0.0
        if others:
            u = unary_union(others)
            pin = p.intersection(u)
            o = max(pin.area - pin.intersection(G[i]).area, 0.0) / p.area
        s[j] = _iou(p, G[i], inter[i, j]) * (1 - o)
        target[j] = i
    for i in set(target[target >= 0].tolist()):  # duplicates: keep the best s (earliest on ties)
        js = np.nonzero(target == i)[0]
        best = js[int(np.argmax(s[js]))]
        for j in js:
            if j != best:
                s[j] = 0.0
    return sum_r, float(s.sum()), len(G), len(P)


def match_image(gts: list, preds: list):
    """Text matching for one image and one anomaly class -> list of (gt_index, pred_index)."""
    G = [kit_polygon(o["points"]) for o in gts]
    P = [kit_polygon(o["points"]) for o in preds]
    cands = []
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            if g is not None and p is not None and g.intersects(p):
                v = _iou(g, p)
                if v >= 0.5:
                    cands.append((-v, i, j))
    cands.sort()
    used_g, used_p, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            pairs.append((i, j))
    return pairs


_SCORER = None


def _scorer():
    global _SCORER
    if _SCORER is None:
        from bert_score import BERTScorer

        _SCORER = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
    return _SCORER


def sentence_scores(reasons: list, ref_lists: list) -> list:
    """s for each matched GT: blank -> 0, else max rescaled BERTScore F1 over its references."""
    out = [0.0] * len(reasons)
    idx = [k for k, r in enumerate(reasons) if isinstance(r, str) and r.strip()]
    if idx:
        _, _, F = _scorer().score([reasons[k].strip() for k in idx], [ref_lists[k] for k in idx])
        for k, f in zip(idx, F.tolist()):
            out[k] = f if math.isfinite(f) else 0.0
    return out


def text_from_category_scores(cat_scores: dict, categories_in_gt: set) -> tuple[float, float]:
    """Sec. 7.5 aggregation. cat_scores: {category: [s of matched GTs]} -> (raw, F1_TEXT)."""
    if not categories_in_gt:
        return 0.0, 0.0
    ms = []
    for k in categories_in_gt:
        v = cat_scores.get(k, [])
        if not v:
            return 0.0, 0.0
        m = float(np.mean(v))
        if m <= 0:
            return 0.0, 0.0
        ms.append(m)
    raw = len(ms) / sum(1.0 / m for m in ms)
    return raw, min(max((raw - 0.30) / 0.40, 0.0), 1.0)


def evaluate(preds: dict, gts: dict, references: dict | None = None, with_text: bool = True) -> dict:
    """preds/gts: {key: [objects]}; the GT keys define the subset."""
    acc = {c: [0.0, 0.0, 0, 0] for c in CLASSES}
    reasons, refs, cats, n_unmatched = [], [], [], 0
    cats_in_gt = set()
    for key, g_all in gts.items():
        p_all = preds.get(key, [])
        for c in CLASSES:
            g = [o for o in g_all if o.get("label") == c]
            p = [o for o in p_all if o.get("label") == c]
            if not g and not p:
                continue
            r_, s_, ng, npred = tiou_image(g, p)
            a = acc[c]
            a[0] += r_
            a[1] += s_
            a[2] += ng
            a[3] += npred
            if c in ANOMALY and with_text:
                for o in g:
                    cats_in_gt.add(o.get("category"))
                for i, j in match_image(g, p):
                    reasons.append(p[j].get("reason") if isinstance(p[j], dict) else None)
                    refs.append((references or {}).get(g[i].get("category"), [""]))
                    cats.append(g[i].get("category"))
    per_class = {}
    for c, (sr, ss, ng, npred) in acc.items():
        R = sr / ng if ng else 0.0
        P = ss / npred if npred else 0.0
        per_class[c] = {"F1": 2 * R * P / (R + P) if R + P > 0 else 0.0, "R": R, "P": P, "n_gt": ng, "n_pred": npred}
    present = [c for c in CLASSES if per_class[c]["n_gt"] or per_class[c]["n_pred"]]
    f1_tiou = float(np.mean([per_class[c]["F1"] for c in present])) if present else 0.0
    raw = f1_text = 0.0
    cat_mean = {}
    if with_text:
        s = sentence_scores(reasons, refs) if reasons else []
        cat_scores = defaultdict(list)
        for k, v in zip(cats, s):
            cat_scores[k].append(v)
        raw, f1_text = text_from_category_scores(cat_scores, cats_in_gt)
        cat_mean = {k: {"n_matched": len(cat_scores.get(k, [])), "mean_s": float(np.mean(cat_scores[k])) if cat_scores.get(k) else None}
                    for k in sorted(cats_in_gt, key=str)}
    return {"score": 0.7 * f1_tiou + 0.3 * f1_text, "F1_TIoU": f1_tiou, "F1_TEXT": f1_text, "raw_text": raw,
            "TIoU_solar_panel": per_class["solar_panel"]["F1"], "TIoU_hotspot": per_class["hotspot"]["F1"],
            "TIoU_crack": per_class["crack"]["F1"], "per_class": per_class, "text_categories": cat_mean}
