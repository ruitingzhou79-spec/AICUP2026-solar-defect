"""Evaluate a panel-crop IR classifier without changing locator or EO outputs.

All thresholds must be chosen independently of the evaluation labels. This module
reports localisation only: it does not compute a competition total or text score.
It never writes or submits a prediction artifact. Call ``apply_scores`` explicitly
and save its returned dictionary when a new prediction file is wanted.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from numbers import Real
from typing import Mapping, Sequence

from aicup.official_eval import evaluate


PROMOTION_REASON = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
IR_LABELS = frozenset(("solar_panel", "hotspot"))


def modality_of(key: str) -> str | None:
    """Recognise a complete EO/IR path segment; never infer from a filename."""
    if not isinstance(key, str):
        raise ValueError("Prediction image keys must be strings")
    found = {p for p in key.replace("\\", "/").split("/") if p in ("EO", "IR")}
    if len(found) > 1:
        raise ValueError(f"Ambiguous modality in image key: {key}")
    return next(iter(found), None)


def _encoded(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_encoded(value)).hexdigest()


def _probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite numeric probability in [0, 1]")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite numeric probability in [0, 1]")
    return value


def _validate_predictions(preds: Mapping) -> None:
    if not isinstance(preds, Mapping):
        raise ValueError("Predictions must be an image-key mapping")
    for key, objects in preds.items():
        modality_of(key)
        if not isinstance(objects, list):
            raise ValueError(f"Objects must be a list: {key}")
        for i, obj in enumerate(objects):
            if not isinstance(obj, dict) or "label" not in obj or "points" not in obj:
                raise ValueError(f"Object must contain label and points: {key}[{i}]")
    # Fail before mutation if the input is not a finite JSON artifact.
    _encoded(preds)


def apply_scores(preds: dict, score_by_object: Mapping[str, Sequence[float]],
                 threshold: float) -> dict:
    """Return a deep copy, reclassifying existing IR panel objects only.

    ``score_by_object`` must contain every IR image key, and no other keys. Each
    value must have one finite [0,1] probability for every object, in its original
    order. Scores for any unexpected IR label are validated but not applied.
    Empty IR images need an empty score list. Missing predictions/scores never
    fall back to ground truth, a detector score, or a normal-class assumption.

    Existing hotspot reasons survive unchanged when the label is retained.
    Promotions get one fixed template; demotions set ``reason`` to ``None``.
    Existing normal objects that remain normal retain all their original fields.
    """
    _validate_predictions(preds)
    threshold = _probability(threshold, "threshold")
    if not isinstance(score_by_object, Mapping):
        raise ValueError("Scores must be an image-key mapping")
    expected = {key for key in preds if modality_of(key) == "IR"}
    if set(score_by_object) != expected:
        missing = sorted(expected - set(score_by_object))
        extra = sorted(set(score_by_object) - expected)
        raise ValueError(f"IR score keys differ: missing={missing[:5]}, extra={extra[:5]}")
    validated = {}
    for key in expected:
        raw = score_by_object[key]
        if isinstance(raw, (str, bytes)) or not hasattr(raw, "__len__"):
            raise ValueError(f"Score values must be a sequence: {key}")
        if len(raw) != len(preds[key]):
            raise ValueError(f"Score cardinality differs: {key}: {len(raw)} != {len(preds[key])}")
        validated[key] = [_probability(p, f"score {key}[{i}]") for i, p in enumerate(raw)]
    out = deepcopy(preds)
    for key, probabilities in validated.items():
        for obj, probability in zip(out[key], probabilities):
            before = obj["label"]
            if before not in IR_LABELS:
                continue
            after = "hotspot" if probability >= threshold else "solar_panel"
            if after == before:
                continue
            obj["label"] = after
            obj["reason"] = PROMOTION_REASON if after == "hotspot" else None
    assert_preserved(preds, out)
    return out


def assert_preserved(base: dict, changed: dict) -> dict:
    """Raise if anything outside the authorised IR decision fields changed."""
    _validate_predictions(base)
    _validate_predictions(changed)
    if list(base) != list(changed):
        raise ValueError("Prediction image keys or their order changed")
    counts = {"promoted": 0, "demoted": 0, "ir_objects": 0,
              "eo_objects": 0, "total_objects": 0}
    for key, objects in base.items():
        after_objects = changed[key]
        if len(objects) != len(after_objects):
            raise ValueError(f"Object count changed: {key}")
        modality = modality_of(key)
        counts["total_objects"] += len(objects)
        if modality == "EO":
            counts["eo_objects"] += len(objects)
        if modality != "IR":
            if _encoded(objects) != _encoded(after_objects):
                raise ValueError(f"Protected non-IR branch changed: {key}")
            continue
        counts["ir_objects"] += len(objects)
        for i, (before, after) in enumerate(zip(objects, after_objects)):
            location = f"{key}[{i}]"
            if before["label"] not in IR_LABELS:
                if _encoded(before) != _encoded(after):
                    raise ValueError(f"Protected IR object changed: {location}")
                continue
            if after["label"] not in IR_LABELS:
                raise ValueError(f"IR object changed to an unsupported class: {location}")
            before_fixed = {k: v for k, v in before.items() if k not in ("label", "reason")}
            after_fixed = {k: v for k, v in after.items() if k not in ("label", "reason")}
            if _encoded(before_fixed) != _encoded(after_fixed):
                raise ValueError(f"Geometry, order, or other object fields changed: {location}")
            if before["label"] == after["label"]:
                if _encoded(before) != _encoded(after):
                    raise ValueError(f"Unchanged classification altered object fields: {location}")
            elif after["label"] == "hotspot":
                if after.get("reason") != PROMOTION_REASON:
                    raise ValueError(f"Promotion reason differs from fixed template: {location}")
                counts["promoted"] += 1
            else:
                if "reason" not in after or after["reason"] is not None:
                    raise ValueError(f"Demoted hotspot must have a null reason: {location}")
                counts["demoted"] += 1
    geometry = {key: [obj["points"] for obj in objects] for key, objects in base.items()}
    eo = {key: objects for key, objects in base.items() if modality_of(key) == "EO"}
    return {**counts, "geometry_sha256": _digest(geometry), "eo_sha256": _digest(eo),
            "geometry_preserved": True, "eo_preserved": True}


def localisation_metrics(preds: dict, gts: dict) -> dict:
    """Official localisation formula without misleading zero text/total scores."""
    if set(preds) != set(gts):
        raise ValueError("Validation prediction and ground-truth image keys must match exactly")
    metrics = evaluate(preds, gts, with_text=False)
    fields = ("F1_TIoU", "TIoU_solar_panel", "TIoU_hotspot", "TIoU_crack", "per_class")
    return {name: metrics[name] for name in fields}


def evaluate_variants(base_preds: dict, gts: dict,
                      score_by_object: Mapping[str, Sequence[float]],
                      thresholds: Sequence[float]) -> dict:
    """Compare fixed thresholds; never select a winner on the evaluation labels.

    ``F1_TIoU`` is averaged over classes present in these validation images. An
    IR-only subset therefore has a different class population from a full EO+IR
    leaderboard evaluation. This result makes no text/overall improvement claim.
    """
    _validate_predictions(base_preds)
    if not thresholds:
        raise ValueError("At least one independently chosen threshold is required")
    values = [_probability(t, "threshold") for t in thresholds]
    if len(set(values)) != len(values):
        raise ValueError("Duplicate thresholds are not allowed")
    variants = []
    for threshold in values:
        predictions = apply_scores(base_preds, score_by_object, threshold)
        variants.append({"threshold": threshold,
                         "metrics": localisation_metrics(predictions, gts),
                         "preservation": assert_preserved(base_preds, predictions)})
    return {"evaluation": "localisation_only", "text_evaluated": False,
            "threshold_selection": "none; thresholds must be fixed using training/calibration data",
            "base_sha256": _digest(base_preds), "n_images": len(gts),
            "baseline": localisation_metrics(base_preds, gts), "variants": variants}
