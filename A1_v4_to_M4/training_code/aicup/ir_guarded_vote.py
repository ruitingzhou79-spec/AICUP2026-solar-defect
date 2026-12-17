"""V4-preserving IR additions from complete, outer-safe voting bundles.

This is a GT-free inference rule. It preserves every baseline hotspot and its
reason, blocks overlapping additions, and never promises monotone GT matching
or text scores. Those must be checked on held-out data with the actual matcher.
"""
from __future__ import annotations

from numbers import Integral

from aicup.ir_hotspot_eval import apply_scores, assert_preserved, modality_of
from aicup.ir_source_ensemble import strict_majority_maps
from aicup.official_eval import kit_polygon


def guarded_additions(base, baseline_predictions, bundle_maps, required_votes, protected=()):
    """Return predictions and an audit; all decisions use original object indices.

    Five bundle maps contain already calibrated and label-NMSed binary decisions.
    Keep all baseline hotspot labels. New additions need ``required_votes``
    votes and polygon IoU <= .5 with every baseline hotspot and earlier accepted
    addition. Sort additions by votes, detector score, then original index.
    Apply final labels ONCE to the original teammate base to preserve original
    reasons on restored original hotspots (never cascade promotion templates).
    """
    if isinstance(required_votes, bool) or not isinstance(required_votes, Integral) or required_votes not in (3, 4, 5):
        raise ValueError("required_votes must be one of the fixed integers 3,4,5")
    if len(bundle_maps) != 5:
        raise ValueError("Exactly five complete bundle maps are required")
    assert_preserved(base, baseline_predictions)
    _, votes, vote_metadata = strict_majority_maps(base, bundle_maps)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    protected_set = set()
    for pair in protected:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Protected rows must be (IR key, original index)")
        key, index = pair
        if key not in ir_keys or isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(base[key]):
            raise ValueError("Invalid protected row")
        location = (key, int(index))
        if location in protected_set:
            raise ValueError("Duplicate protected row")
        if base[key][index] != baseline_predictions[key][index]:
            raise ValueError("Baseline already changed a protected object")
        protected_set.add(location)
    decisions = {key: [int(obj["label"] == "hotspot") for obj in baseline_predictions[key]] for key in ir_keys}
    metadata = {"schema": 1, "required_votes": int(required_votes), "bundle_count": 5,
                "policy": "keep all v4 positives; add source-consensus positives with fixed overlap guard",
                "overlap_rule": "reject new addition if polygon IoU > 0.5 with a baseline hotspot or accepted addition",
                "sort_order": ["bundle_votes_desc", "detector_score_desc", "original_index_asc"],
                "reason_policy": "apply labels once to original base; baseline hotspots unchanged",
                "guarantee_limit": "label/reason retention does not guarantee official GT matching or semantic score retention",
                "protected_count": len(protected_set), "invalid_geometry": [],
                "added": [], "rejected_overlap": [], "voting": vote_metadata}

    def overlap(first, second):
        intersection = float(first.intersection(second).area)
        union = float(first.area + second.area - intersection)
        return intersection / union if union > 0 else 0.

    for key in ir_keys:
        polygons = {i: kit_polygon(obj["points"]) for i, obj in enumerate(base[key]) if obj["label"] in ("solar_panel", "hotspot")}
        anchors = [i for i, obj in enumerate(baseline_predictions[key]) if obj["label"] == "hotspot" and polygons.get(i) is not None]
        eligible = []
        for index, obj in enumerate(base[key]):
            if obj["label"] not in ("solar_panel", "hotspot") or decisions[key][index] or (key, index) in protected_set:
                continue
            if polygons[index] is None:
                metadata["invalid_geometry"].append({"key": key, "index": index})
                continue
            if votes[key][index] >= required_votes:
                eligible.append(index)
        eligible.sort(key=lambda i: (-votes[key][i], -float(base[key][i].get("score", 0.)), i))
        accepted = []
        for index in eligible:
            for prior in anchors + accepted:
                iou = overlap(polygons[index], polygons[prior])
                if iou > .5:
                    metadata["rejected_overlap"].append({"key": key, "index": index, "conflict_index": prior,
                                                        "conflict_is_baseline": prior in anchors, "iou": iou})
                    break
            else:
                decisions[key][index] = 1
                accepted.append(index)
                metadata["added"].append({"key": key, "index": index, "bundle_votes": votes[key][index]})
    predictions = apply_scores(base, decisions, .5)
    preservation = assert_preserved(base, predictions)
    retained = 0
    for key in ir_keys:
        for index, obj in enumerate(baseline_predictions[key]):
            if obj["label"] == "hotspot":
                if obj != predictions[key][index]:
                    raise RuntimeError("A baseline hotspot or its reason changed")
                retained += 1
    if any(predictions[key][index] != base[key][index] for key, index in protected_set):
        raise RuntimeError("Protected object changed")
    metadata.update({"baseline_hotspots_retained": retained, "added_count": len(metadata["added"]),
                     "rejected_overlap_count": len(metadata["rejected_overlap"]), "preservation": preservation})
    return predictions, metadata
