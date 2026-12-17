"""Equal-bundle fractional support and fixed, v4-preserving IR additions.

Each of five bundles contributes twelve integer units. Every actual post-NMS
head in a bundle contributes 12/head_count per positive vote, with head_count
restricted to 2, 3 or 4. This represents mean bundle support exactly over60.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

from aicup.ir_hotspot_eval import apply_scores, assert_preserved, modality_of
from aicup.ir_source_ensemble import strict_majority_maps
from aicup.official_eval import kit_polygon


THRESHOLDS = {"guarded_fraction_80": 48, "guarded_fraction_70": 42, "guarded_fraction_60": 36}


def equal_bundle_support(base, head_maps_by_bundle):
    """Return complete IR integer support map and a reproducible support audit."""
    if not isinstance(head_maps_by_bundle, Sequence) or isinstance(head_maps_by_bundle, (str, bytes)) or len(head_maps_by_bundle) != 5:
        raise ValueError("Exactly five bundles of actual binary head maps are required")
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    support = {key: [0]*len(base[key]) for key in ir_keys}
    audits, counts = [], []
    for heads in head_maps_by_bundle:
        if not isinstance(heads, Sequence) or isinstance(heads, (str, bytes)) or len(heads) not in (2, 3, 4):
            raise ValueError("Each bundle must contain2,3 or4 actual heads")
        # Validate real head maps using the shared numeric/binary/cardinality
        # contract. Only the integer counts are used, never the hard decision.
        _, votes, validation = strict_majority_maps(base, heads)
        units = 12//len(heads)
        for key in ir_keys:
            support[key] = [total + units*count for total, count in zip(support[key], votes[key])]
        counts.append(votes)
        audits.append({"head_count": len(heads), "units_per_positive_head": units,
                       "maximum_bundle_units": 12, "head_validation": validation})
    return support, {"schema": 1, "formula": "sum_b((12//n_b)*positive_head_votes_b)",
                     "denominator": 60, "equal_bundle_weight": True, "bundles": audits,
                     "bundle_vote_counts": counts}


def guarded_fraction_additions(base, baseline_predictions, support_units, required_units, protected=()):
    """Keep reference hotspots, then add candidates at a fixed integer threshold.

No GT or scores fitted on evaluation data enter this function. New additions
must have polygon IoU<=.5 with every reference hotspot and earlier addition.
The original object list and all coordinates are retained unchanged.
"""
    if isinstance(required_units, bool) or not isinstance(required_units, Integral) or required_units not in (48, 42, 36):
        raise ValueError("required_units must be48,42 or36 (80%,70%,60%)")
    assert_preserved(base, baseline_predictions)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if not isinstance(support_units, Mapping) or set(support_units) != set(ir_keys):
        raise ValueError("Support map must contain exactly all IR keys")
    for key in ir_keys:
        values = support_units[key]
        if isinstance(values, (str, bytes)) or not hasattr(values, "__len__") or len(values) != len(base[key]):
            raise ValueError("Support cardinality differs from original objects")
        if any(isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 60 for value in values):
            raise ValueError("Support units must be integer values from0 to60")
    protected_set = set()
    for pair in protected:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Protected entries must be(key,original index)")
        key, index = pair
        if key not in ir_keys or isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(base[key]):
            raise ValueError("Invalid protected object")
        location = (key, int(index))
        if location in protected_set:
            raise ValueError("Duplicate protected object")
        if base[key][index] != baseline_predictions[key][index]:
            raise ValueError("Reference already changed a protected object")
        protected_set.add(location)
    decisions = {key: [int(obj["label"] == "hotspot") for obj in baseline_predictions[key]] for key in ir_keys}
    metadata = {
        "schema": 1, "required_units": int(required_units), "support_denominator": 60,
        "policy": "Retain every full-v4-reference positive; add fixed equal-bundle fractional consensus positives",
        "overlap_rule": "reject additions with polygon IoU>.5 to any baseline hotspot or prior accepted addition",
        "sort_order": ["support_units_desc", "detector_score_desc", "original_index_asc"],
        "reason_policy": "apply final decisions once to original base; preserve all reference hotspot dictionaries",
        "protected_count": len(protected_set), "invalid_geometry": [], "added": [], "rejected_overlap": [],
        "guarantee_limit": "Label/reason retention does not guarantee official hidden-category TEXT; held-out gates remain required",
    }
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
            if support_units[key][index] >= required_units:
                eligible.append(index)
        eligible.sort(key=lambda index: (-support_units[key][index], -float(base[key][index].get("score", 0.)), index))
        accepted = []
        for index in eligible:
            for prior in anchors+accepted:
                intersection = float(polygons[index].intersection(polygons[prior]).area)
                union = float(polygons[index].area + polygons[prior].area - intersection)
                iou = intersection/union if union > 0 else 0.
                if iou > .5:
                    metadata["rejected_overlap"].append({"key": key, "index": index, "conflict_index": prior,
                                                        "conflict_is_baseline": prior in anchors, "iou": iou})
                    break
            else:
                decisions[key][index] = 1
                accepted.append(index)
                metadata["added"].append({"key": key, "index": index, "support_units": int(support_units[key][index])})
    predictions = apply_scores(base, decisions, .5)
    preservation = assert_preserved(base, predictions)
    retained = 0
    for key in ir_keys:
        for index, obj in enumerate(baseline_predictions[key]):
            if obj["label"] == "hotspot":
                if predictions[key][index] != obj:
                    raise RuntimeError("A reference hotspot dictionary changed")
                retained += 1
    if any(predictions[key][index] != base[key][index] for key, index in protected_set):
        raise RuntimeError("A protected object changed")
    metadata.update({"baseline_hotspots_retained": retained, "added_count": len(metadata["added"]),
                     "rejected_overlap_count": len(metadata["rejected_overlap"]), "preservation": preservation})
    return predictions, metadata
