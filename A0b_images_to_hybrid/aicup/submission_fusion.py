"""Combine a panel locator with a separate, trusted anomaly prediction branch.

The reference mode copies every anomaly, including its polygon, reason and order.
Under author-kit_1012, changing only solar_panel predictions cannot change either
anomaly-class TIoU or text matching/scoring. This is a preservation guarantee, not
an assertion that the reference predictions are ground truth.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from aicup.official_eval import kit_polygon

ANOMALIES = frozenset(("crack", "hotspot"))


def anomaly_projection(submission, label=None):
    return {k: [o for o in objs if o["label"] in ANOMALIES
                and (label is None or o["label"] == label)]
            for k, objs in sorted(submission.items())}


def projection_digest(submission, label=None):
    data = json.dumps(anomaly_projection(submission, label), ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def overlap(a, b):
    if a is None or b is None or not a.intersects(b):
        return 0.0, 0.0
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter), inter / a.area


def compose(base, reference, panel_iou=0.5, panel_coverage=0.8,
            hotspot_mode="reference", hotspot_union_iou=0.1):
    """Keep base module geometry; replace its anomaly decisions with reference.

    Base-only anomalies become normal panels. Suppress base panels that substantially
    overlap a selected anomaly. Never simplify, clip, relabel, rescore, regenerate
    reasons for, or NMS the reference anomalies.

    'union' additionally appends non-overlapping base hotspots and is EXPERIMENTAL:
    extra hotspots may change text matching and its category means.
    """
    if hotspot_mode not in ("reference", "union"):
        raise ValueError("hotspot_mode must be reference or union")
    for name, v in (("panel_iou", panel_iou), ("panel_coverage", panel_coverage),
                    ("hotspot_union_iou", hotspot_union_iou)):
        if not 0 < v <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if set(base) != set(reference):
        raise ValueError("Input image keys differ; explicit complete matching inputs required")
    result, events = {}, []
    for key, base_objs in base.items():
        selected = deepcopy([o for o in reference[key] if o["label"] in ANOMALIES])
        polys = [kit_polygon(o["points"]) for o in selected]
        if any(p is None for p in polys):
            raise ValueError(f"Invalid reference anomaly polygon: {key}")
        extra_indices = set()
        if hotspot_mode == "union":
            for i, obj in enumerate(base_objs):
                if obj["label"] != "hotspot":
                    continue
                poly = kit_polygon(obj["points"])
                if poly is None:
                    raise ValueError(f"Invalid base hotspot polygon: {key}")
                if any(overlap(poly, q)[0] >= hotspot_union_iou for q in polys):
                    continue
                selected.append(deepcopy(obj))
                polys.append(poly)
                extra_indices.add(i)
                events.append({"key": key, "base_index": i, "action": "append_base_hotspot"})
        panels = []
        for i, obj in enumerate(base_objs):
            if i in extra_indices:
                continue
            poly = kit_polygon(obj["points"])
            if poly is None:
                raise ValueError(f"Invalid base polygon: {key}, {i}")
            ovs = [overlap(poly, q) for q in polys]
            mi = max((x[0] for x in ovs), default=0.0)
            mc = max((x[1] for x in ovs), default=0.0)
            if mi >= panel_iou or mc >= panel_coverage:
                events.append({"key": key, "base_index": i, "base_label": obj["label"],
                               "action": "suppress_conflicting_panel", "max_iou": mi,
                               "max_panel_coverage": mc})
                continue
            panels.append({"label": "solar_panel", "points": deepcopy(obj["points"])})
            if obj["label"] in ANOMALIES:
                events.append({"key": key, "base_index": i, "base_label": obj["label"],
                               "action": "reclassify_base_only_anomaly_as_panel"})
        result[key] = panels + selected
    if anomaly_projection(result, "crack") != anomaly_projection(reference, "crack"):
        raise AssertionError("Reference crack branch changed")
    if hotspot_mode == "reference" and anomaly_projection(result) != anomaly_projection(reference):
        raise AssertionError("Reference anomaly branch changed")
    return result, events
