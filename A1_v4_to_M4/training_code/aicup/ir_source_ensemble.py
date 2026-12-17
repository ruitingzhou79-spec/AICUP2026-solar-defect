"""Training-only image cluster weights and fixed IR ensemble decision helpers.

No calibration or outer-fold data are accepted for weighting. Callers must pass
only their training rows and keep the raw unique-label prior separate from these
weights. Majority voting consumes complete, already-produced binary head maps.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

from aicup.ir_hotspot_eval import apply_scores, assert_preserved, modality_of
from aicup.ir_reclassification import group_class_weights


EXCLUDED_ABSOLUTE_FEATURES = frozenset({"mean", "median", "q95", "q99", "std", "mad", "iqr",
                                        "p99_minus_median", "saturation", "dark_fraction", "chroma"})


def _identifiers(values, length, name, *, unique=False):
    data = np.asarray(values)
    if data.ndim != 1 or len(data) != length or data.dtype.kind not in "US":
        raise ValueError(f"{name} must be an aligned string vector")
    data = data.astype(str)
    if any(not item.strip() for item in data):
        raise ValueError(f"{name} contains empty identifiers")
    if unique and len(set(data.tolist())) != length:
        raise ValueError(f"{name} must identify unique original rows")
    return data


def image_cluster_weights(labels, groups, stems, ids, seed, power=.5):
    """Exp(1) image multiplier, renormalized within each original group/class cell.

Start with ``group_class_weights``. Each unique image stem receives one draw,
in lexicographically sorted stem order. Every panel in that image shares that
raw draw. Preserve each baseline group/class cell's total mass exactly; hence
an image containing both classes may have different final normalization factors
for its two class cells. Metadata contains every draw and cell normalization.
    """
    base, base_metadata = group_class_weights(labels, groups, power=power)
    y = np.asarray(labels, np.int64)
    group = _identifiers(groups, len(y), "groups")
    stem = _identifiers(stems, len(y), "stems")
    identity = _identifiers(ids, len(y), "ids", unique=True)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    seed = int(seed)
    stem_groups = {}
    for image, source in zip(stem.tolist(), group.tolist()):
        if image in stem_groups and stem_groups[image] != source:
            raise ValueError("Each image stem must belong to exactly one training group")
        stem_groups[image] = source
    ordered_stems = sorted(stem_groups)
    draws = np.random.default_rng(seed).exponential(1., len(ordered_stems))
    if not np.isfinite(draws).all() or not (draws > 0).all():
        raise ValueError("Image-cluster draws must be finite and positive")
    factors = dict(zip(ordered_stems, draws.tolist()))
    weights = base * np.asarray([factors[image] for image in stem], np.float64)
    cells = []
    for cell in base_metadata["cells"]:
        mask = (group == cell["group"]) & (y == cell["label"])
        target_mass = float(base[mask].sum())
        raw_mass = float(weights[mask].sum())
        if not np.isfinite(raw_mass) or raw_mass <= 0:
            raise ValueError("Image weighting produced an invalid group/class mass")
        normalization = target_mass/raw_mass
        weights[mask] *= normalization
        actual_mass = float(weights[mask].sum())
        if not np.isclose(actual_mass, target_mass, rtol=1e-12, atol=1e-12):
            raise RuntimeError("Cluster weights changed group/class mass")
        cells.append({"group": cell["group"], "label": cell["label"], "n": cell["n"],
                      "baseline_mass": target_mass, "raw_cluster_mass": raw_mass,
                      "normalization_multiplier": float(normalization), "final_mass": actual_mass})
    if not np.isfinite(weights).all() or not (weights > 0).all() or not np.isclose(weights.sum(), len(y), rtol=1e-12, atol=1e-12):
        raise RuntimeError("Invalid final image cluster weights")
    metadata = {"schema": 1, "seed": seed, "power": float(power), "n": len(y),
                "unique_ids": len(identity), "unique_stems": len(ordered_stems), "total_weight": float(weights.sum()),
                "distribution": "numpy.default_rng(seed).exponential(scale=1), one draw per sorted unique stem",
                "stem_factors": [{"stem": image, "group": stem_groups[image], "factor": factors[image]} for image in ordered_stems],
                "cells": cells, "base_weights": base_metadata,
                "policy": "Multiply baseline weights by one shared image factor; renormalize each group/class cell to its baseline mass",
                "prior_policy": "Use unique raw training labels for calibration prior, never these weighted masses",
                "input_domain": "Caller-supplied training rows only; no calibration/outer arguments"}
    return weights, metadata


def relative_feature_indices(names):
    """Return retained column indices, dropping exactly eleven fixed raw features."""
    raw = np.asarray(names)
    if raw.ndim != 1 or not len(raw) or raw.dtype.kind not in "US":
        raise ValueError("Feature names must be a nonempty string vector")
    values = raw.astype(str).tolist()
    if any(not name.strip() for name in values) or len(set(values)) != len(values):
        raise ValueError("Feature names must be nonempty and unique")
    missing = EXCLUDED_ABSOLUTE_FEATURES-set(values)
    if missing:
        raise ValueError(f"Feature schema lacks required absolute columns: {sorted(missing)}")
    return np.asarray([index for index, name in enumerate(values) if name not in EXCLUDED_ABSOLUTE_FEATURES], np.int64)


def strict_majority_maps(base, list_of_binary_IR_maps):
    """Apply strict majority once; return predictions, integer vote map, metadata.

Input maps must each contain exactly the IR keys and one numeric 0/1 decision
per original object. An even-head tie becomes normal for editable IR objects.
Reasons, all other fields, object order and EO behavior follow apply_scores.
When every head has already used the same label-NMS conflict graph, strict
majority preserves pairwise conflict exclusion among eligible objects. Protected
objects remain outside that NMS guarantee and must already agree across heads.
    """
    assert_preserved(base, base)
    heads = list_of_binary_IR_maps
    if not isinstance(heads, Sequence) or isinstance(heads, (str, bytes)) or len(heads) < 2:
        raise ValueError("At least two binary IR head maps are required")
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    expected = set(ir_keys)
    votes = {key: [0]*len(base[key]) for key in ir_keys}
    for head_index, mapping in enumerate(heads):
        if not isinstance(mapping, Mapping) or set(mapping) != expected:
            raise ValueError(f"Head {head_index} must contain exactly all IR image keys")
        for key in ir_keys:
            values = mapping[key]
            if isinstance(values, (str, bytes)) or not hasattr(values, "__len__") or len(values) != len(base[key]):
                raise ValueError(f"Head {head_index} decision cardinality differs: {key}")
            for index, value in enumerate(values):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value not in (0, 1):
                    raise ValueError("Head maps must contain finite numeric binary 0/1 decisions")
                votes[key][index] += int(value)
    required = len(heads)//2+1
    decisions = {key: [float(value >= required) for value in values] for key, values in votes.items()}
    predictions = apply_scores(base, decisions, .5)  # Exactly one application against the original artifact.
    preservation = assert_preserved(base, predictions)
    metadata = {"head_count": len(heads), "required_votes": required, "decision": "votes >= floor(head_count/2)+1",
                "even_tie_policy": "normal for editable IR objects", "ir_images": len(ir_keys),
                "vote_histogram": {str(count): sum(value == count for values in votes.values() for value in values) for count in range(len(heads)+1)},
                "preservation": preservation,
                "nms_assumption": "Heads already used the same eligible-object conflict graph; protected objects are excluded from that guarantee"}
    return predictions, votes, metadata
