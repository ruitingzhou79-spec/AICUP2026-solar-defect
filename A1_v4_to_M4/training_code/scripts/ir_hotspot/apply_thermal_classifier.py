"""Apply a trusted local thermal fold model using its fixed promotion policy.

Write a new local prediction artifact; never submit or replace an existing file.
Every object and all EO/geometry remain present. Only confidence>=.25 IR panels
participate in feature context; lower-confidence/invalid objects stay unchanged.
A fold model is not a final full-data model or a new independent validation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from aicup.data import TRAIN_ROOT, TEST_ROOT
from aicup.ir_hotspot_crops import load_rgb, read_json_unique, sha256_file
from aicup.ir_hotspot_eval import IR_LABELS, assert_preserved, modality_of
from aicup.ir_thermal_features import RECIPE, image_features
from scripts.ir_hotspot.apply_classifier import resolve_ir_image
from scripts.ir_hotspot.compare_thermal import PRIMARY, apply_policy, fingerprint, write_json


def load_bundle(args):
    """Validate local reports/code/hash binding before trusted joblib deserialization."""
    directory = args.model_dir.resolve()
    config_path = directory.parent / "config.json"
    saved = read_json_unique(config_path)
    config, identity = saved["config"], saved["run_fingerprint"]
    if fingerprint(config) != identity:
        raise ValueError("Invalid saved configuration fingerprint")
    report_path = directory / "report.json"
    report = read_json_unique(report_path)
    if report["run_fingerprint"] != identity:
        raise ValueError("Fold and configuration belong to different runs")
    run_path = args.run_report
    if run_path is None:
        run_path = next((directory.parent / name for name in ("comparison.json", "comparison.partial.json")
                         if (directory.parent / name).is_file()), None)
    if run_path is None:
        raise FileNotFoundError("A completed/partial comparison report is required to bind the fold model")
    run_report = read_json_unique(run_path)
    if run_report["run_fingerprint"] != identity or run_report["config"] != config:
        raise ValueError("Comparison and model configuration differ")
    membership = [fold for fold in run_report["folds"] if fold["outer_fold"] == report["outer_fold"]]
    if len(membership) != 1 or fingerprint(membership[0]) != fingerprint(report):
        raise ValueError("Fold report is not exactly listed in the comparison")
    if config["primary"] != PRIMARY or config["detector_confidence"] != .25:
        raise ValueError("Only the original confidence=.25 promotion protocol is supported")
    if config["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the recorded sklearn version for this local joblib model")
    recipe = config["feature_recipe"]
    if fingerprint(recipe) != config["feature_fingerprint"] or recipe["feature_recipe"] != RECIPE or recipe["confidence"] != .25:
        raise ValueError("Feature recipe differs from the trained model")
    for filename in ("aicup/ir_thermal_features.py", "scripts/ir_hotspot/extract_thermal.py", "aicup/modules.py", "aicup/ir_hotspot_crops.py"):
        if config["code"].get(filename) != sha256_file(ROOT / filename):
            raise ValueError(f"Feature code differs from training: {filename}")
    for filename, checksum in recipe["code"].items():
        if config["code"].get(filename) != checksum:
            raise ValueError("Extraction and training feature code differ")
    names = config["feature_names"]
    if not names or names != sorted(set(names)):
        raise ValueError("Feature columns must be unique and sorted as during extraction")
    policy = report["policies"][PRIMARY]["calibration"]
    if type(policy["enabled"]) is not bool:
        raise ValueError("Invalid promotion enable flag")
    threshold = policy["threshold"]
    if policy["enabled"]:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Promotion threshold must be a finite probability")
        if policy["tp"] < 1 or policy["fpr"] > .001:
            raise ValueError("Promotion policy violates its predeclared calibration support")
    elif threshold is not None:
        raise ValueError("Disabled promotions must have no active threshold")
    model_path = directory / "model.joblib"
    if sha256_file(model_path) != report["artifacts"]["model.joblib"]:
        raise ValueError("Trained model checksum differs from its report")
    # This explicit adapter accepts locally generated trusted artifacts only.
    model = joblib.load(model_path)
    if not isinstance(model, HistGradientBoostingClassifier) or model.classes_.tolist() != [0, 1] or model.n_features_in_ != len(names):
        raise ValueError("Unsupported model or feature/class schema")
    expected = {**config["model_parameters"], "random_state": config["seed"] + report["outer_fold"]}
    if any(model.get_params().get(key) != value for key, value in expected.items()):
        raise ValueError("Model parameters differ from the recorded training protocol")
    audit = {"run_fingerprint": identity, "outer_fold": report["outer_fold"],
             "training_groups": report["training_groups"], "calibration_groups": report["calibration_groups"],
             "validation_groups": report["validation_groups"], "feature_recipe": recipe, "feature_names": names,
             "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
             "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
             "run_report": {"path": str(run_path.resolve()), "sha256": sha256_file(run_path)},
             "config": {"path": str(config_path), "sha256": sha256_file(config_path)}}
    return model, names, policy, audit


def run(args):
    if args.threads < 1:
        raise ValueError("Threads must be positive")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    model, names, policy, bundle = load_bundle(args)
    base = read_json_unique(args.base)
    assert_preserved(base, base)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if not ir_keys:
        raise ValueError("The base artifact contains no IR images")
    paths = {key: resolve_ir_image(key, image_root=args.image_root, train_root=args.train_root, test_root=args.test_root)
             for key in ir_keys}
    cv2.setNumThreads(1)
    scores = {key: [None] * len(base[key]) for key in ir_keys}
    exclusions, sources, scored = [], [], 0
    with threadpool_limits(limits=args.threads):
        for number, key in enumerate(ir_keys, 1):
            rgb = load_rgb(paths[key])
            sources.append({"key": key, "path": str(paths[key]), "sha256": sha256_file(paths[key])})
            context_indices = [index for index, obj in enumerate(base[key]) if float(obj.get("score", 1.)) >= .25]
            features = image_features(rgb, [base[key][index] for index in context_indices])
            if len(features) != len(context_indices):
                raise ValueError("Feature rows no longer align with context polygons")
            by_index = dict(zip(context_indices, features))
            rows, indices = [], []
            for index, obj in enumerate(base[key]):
                reason = ("below_confidence" if index not in by_index else
                          "unsupported_ir_label" if obj["label"] not in IR_LABELS else
                          "invalid_patch" if by_index[index] is None else None)
                if reason:
                    exclusions.append({"key": key, "object_index": index, "reason": reason, "baseline_label": obj["label"]})
                    scores[key][index] = float(obj["label"] == "hotspot")
                    continue
                values = by_index[index]
                if sorted(values) != names:
                    raise ValueError("Computed feature schema differs from training")
                rows.append([values[name] for name in names])
                indices.append(index)
            if rows:
                matrix = np.asarray(rows, np.float32)  # Identical precision to the feature cache.
                if not np.isfinite(matrix).all():
                    raise ValueError("Nonfinite thermal features")
                probabilities = model.predict_proba(matrix)[:, 1]
                if len(probabilities) != len(indices) or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                    raise ValueError("Classifier returned invalid probabilities")
                for index, probability in zip(indices, probabilities):
                    scores[key][index] = float(probability)
                scored += len(indices)
            if number % 100 == 0:
                print(f"IR images {number}/{len(ir_keys)}; scored={scored}", flush=True)
    if any(value is None for row in scores.values() for value in row):
        raise ValueError("Every original IR object requires a score or explicit exclusion")
    protected = [(row["key"], row["object_index"]) for row in exclusions]
    changed = apply_policy(base, scores, policy, preserve_hotspots=True, unscorable=protected)
    preservation = assert_preserved(base, changed)
    if preservation["demoted"] or any(changed[key][index] != base[key][index] for key, index in protected):
        raise ValueError("An original hotspot or excluded object changed")
    out.mkdir(parents=True, exist_ok=False)
    output = out / "predictions.json"
    output.write_text(json.dumps(changed, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    write_json(out / "scores.json", scores)
    audit = {"schema": 1, "bundle": bundle, "policy": policy,
             "base": {"path": str(args.base.resolve()), "sha256": sha256_file(args.base)},
             "output": {"path": str(output), "sha256": sha256_file(output)},
             "preservation": preservation, "ir_images": len(ir_keys), "scored_objects": scored,
             "unscorable_count": len(exclusions), "unscorable_objects": exclusions,
             "unscorable_reasons": dict(Counter(row["reason"] for row in exclusions)), "source_images": sources,
             "context": "Only confidence>=.25 IR objects enter context; all original objects remain in output",
             "validation_claim": "None; a fold model is not an independent validation or leaderboard improvement",
             "deployment": "Local output only; no submission or automatic replacement",
             "code": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}}
    write_json(out / "audit.json", audit)
    print(json.dumps({"output": str(output), "scored": scored, "preservation": preservation}), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Trusted local fold directory containing model.joblib/report.json")
    parser.add_argument("--run-report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, help="Directory containing IR/image")
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
