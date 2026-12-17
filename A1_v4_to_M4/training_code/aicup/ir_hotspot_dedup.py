"""GT-free, label-only NMS for thresholded IR hotspot decisions.

Return binary decisions for one subsequent ``apply_scores(base, decisions, .5)``.
No polygons, object order, detector scores, or reasons are modified here. The IoU
rule is fixed in advance; no labels or statistics from ground truth are accepted.
"""
from __future__ import annotations

from numbers import Integral
from typing import Mapping, Sequence

from aicup.ir_hotspot_eval import IR_LABELS, _probability, _validate_predictions, modality_of
from aicup.official_eval import kit_polygon


IOU_THRESHOLD = .5


def deduplicate_decisions(base_preds: dict,
                          score_by_object: Mapping[str, Sequence[float]],
                          threshold: float, protected=()):
    """Return ``(complete_ir_binary_score_map, audit_metadata)`` without mutation.

    Scores obey the exact key/cardinality/probability contract of ``apply_scores``.
    Only IR ``solar_panel``/``hotspot`` objects participate. A probability equal
    to ``threshold`` is positive. Greedy NMS uses descending classifier score,
    descending detector ``score`` (missing means zero), then ascending original
    object index, independently per image. Suppression requires polygon IoU > .5.

    ``protected`` is an iterable of unique ``(IR image key, object index)`` pairs
    within this input. These retain their baseline label and neither suppress nor
    are suppressed by other objects. Invalid/empty polygons are automatically
    protected in the same way and reported. Other IR classes and non-IR objects
    stay unchanged when the returned decisions are passed to ``apply_scores``.
    Polygon conversion follows the official evaluator, including its repair of
    self-intersections; the submitted points themselves are never changed.
    """
    _validate_predictions(base_preds)
    threshold = _probability(threshold, "threshold")
    if not isinstance(score_by_object, Mapping):
        raise ValueError("Scores must be an image-key mapping")
    expected = {key for key in base_preds if modality_of(key) == "IR"}
    for key in score_by_object:
        modality_of(key)
    if set(score_by_object) != expected:
        missing = sorted(expected - set(score_by_object))
        extra = sorted(set(score_by_object) - expected)
        raise ValueError(f"IR score keys differ: missing={missing[:5]}, extra={extra[:5]}")
    scores = {}
    for key in base_preds:
        if key not in expected:
            continue
        raw = score_by_object[key]
        if isinstance(raw, (str, bytes)) or not hasattr(raw, "__len__"):
            raise ValueError(f"Score values must be a sequence: {key}")
        if len(raw) != len(base_preds[key]):
            raise ValueError(f"Score cardinality differs: {key}")
        scores[key] = [_probability(p, f"score {key}[{i}]") for i, p in enumerate(raw)]

    if isinstance(protected, (str, bytes, Mapping)):
        raise ValueError("Protected objects must be (IR key, index) pairs")
    try:
        protected_rows = list(protected)
    except TypeError as exc:
        raise ValueError("Protected objects must be (IR key, index) pairs") from exc
    protected_set = set()
    for pair in protected_rows:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Protected objects must be (IR key, index) pairs")
        key, index = pair
        if (not isinstance(key, str) or key not in expected
                or isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < len(base_preds[key])):
            raise ValueError(f"Invalid protected object: {pair!r}")
        location = (key, int(index))
        if location in protected_set:
            raise ValueError(f"Duplicate protected object: {location!r}")
        protected_set.add(location)

    decisions = {}
    metadata = {
        "method": "label_only_greedy_hotspot_nms", "classifier_threshold": threshold,
        "iou_threshold": IOU_THRESHOLD, "iou_comparison": "strictly_greater",
        "sort_order": ["classifier_probability_desc", "detector_score_desc", "object_index_asc"],
        "polygon_conversion": "official_eval.kit_polygon; original points unchanged",
        "protected_excluded_from_nms": True, "protected_count": len(protected_set),
        "invalid_geometry": [], "suppressed": [], "per_image": {},
        "missing_detector_scores": 0,
    }
    for key, probabilities in scores.items():
        objects = base_preds[key]
        row = [int(obj["label"] == "hotspot") for obj in objects]
        eligible, polygons, detector_scores = [], {}, {}
        for index, (obj, probability) in enumerate(zip(objects, probabilities)):
            label = obj["label"]
            if not isinstance(label, str):
                raise ValueError(f"Prediction labels must be strings: {key}[{index}]")
            if label not in IR_LABELS or (key, index) in protected_set:
                continue
            detector_scores[index] = _probability(obj.get("score", 0.), f"detector score {key}[{index}]")
            if "score" not in obj:
                metadata["missing_detector_scores"] += 1
            polygon = kit_polygon(obj["points"])
            if polygon is None:
                metadata["invalid_geometry"].append({"key": key, "object_index": index})
                continue
            row[index] = int(probability >= threshold)
            if row[index]:
                eligible.append(index)
                polygons[index] = polygon
        ordered = sorted(eligible, key=lambda i: (-probabilities[i], -detector_scores[i], i))
        retained = []
        for index in ordered:
            polygon = polygons[index]
            for winner in retained:
                intersection = float(polygon.intersection(polygons[winner]).area)
                union = float(polygon.area + polygons[winner].area - intersection)
                overlap = intersection / union if union > 0 else 0.
                if overlap > IOU_THRESHOLD:
                    row[index] = 0
                    metadata["suppressed"].append({"key": key, "object_index": index,
                                                   "retained_object_index": winner, "iou": overlap})
                    break
            else:
                retained.append(index)
        decisions[key] = row
        metadata["per_image"][key] = {"nms_eligible": len(ordered), "nms_retained": len(retained),
                                     "suppressed": len(ordered) - len(retained),
                                     "final_hotspots": sum(row)}
    metadata["suppressed_count"] = len(metadata["suppressed"])
    metadata["invalid_geometry_count"] = len(metadata["invalid_geometry"])
    metadata["nms_eligible_count"] = sum(r["nms_eligible"] for r in metadata["per_image"].values())
    metadata["nms_retained_count"] = sum(r["nms_retained"] for r in metadata["per_image"].values())
    return decisions, metadata
