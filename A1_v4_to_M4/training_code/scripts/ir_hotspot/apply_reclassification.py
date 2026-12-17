"""Apply one verified v4 fold/method to a new local prediction artifact.

Full IR relabeling and fixed label-only duplicate suppression keep every original
polygon, object order and EO object. Low-confidence/invalid objects are protected.
Use trusted local HGB joblib artifacts or safe prototype NPZ heads; never submit.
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
from aicup.ir_fewshot import FewShotHead
from aicup.ir_hotspot_crops import load_rgb, read_json_unique, sha256_file
from aicup.ir_hotspot_eval import IR_LABELS, assert_preserved, modality_of
from aicup.ir_pretrained import FrozenEncoder, MOBILENET_WEIGHTS
from aicup.ir_thermal_features import RECIPE, image_features
from scripts.ir_hotspot.apply_classifier import resolve_ir_image
from scripts.ir_hotspot.compare_reclassification import ABLATION, SECONDARY, METHODS, FEWSHOT_METHODS, apply_method, fingerprint, write_json
from scripts.ir_hotspot.extract_fewshot_embeddings import rgb_panel_patch


def load_bundle(args):
    directory = args.model_dir.resolve()
    run_root = directory.parents[1]
    saved = read_json_unique(run_root / "config.json")
    config, identity = saved["config"], saved["run_fingerprint"]
    if fingerprint(config) != identity:
        raise ValueError("Configuration fingerprint differs")
    result = read_json_unique(directory / "report.json")
    method = result["method"]
    if method not in METHODS or (args.method is not None and args.method != method):
        raise ValueError("Selected method differs from the model report")
    fold = read_json_unique(directory.parent / "report.json")
    if result["run_fingerprint"] != identity or fold["run_fingerprint"] != identity or fold["methods"][method] != result:
        raise ValueError("Method, fold and configuration do not belong to the same run")
    run_path = args.run_report or next((run_root / name for name in ("comparison.json", "comparison.partial.json") if (run_root / name).is_file()), None)
    if run_path is None:
        raise FileNotFoundError("A completed/partial comparison report is required")
    report = read_json_unique(run_path)
    matches = [row for row in report["folds"] if row["outer_fold"] == fold["outer_fold"]]
    if report["config"] != config or report["run_fingerprint"] != identity or len(matches) != 1 or matches[0] != fold:
        raise ValueError("Fold is not exactly bound to this comparison")
    for filename, checksum in config["code"].items():
        if sha256_file(ROOT / filename) != checksum or sha256_file(run_root / "source_snapshot" / filename) != checksum:
            raise ValueError(f"Recorded source code differs: {filename}")
    source = config["source_config"]
    names = source["feature_names"]
    if source["detector_confidence"] != .25 or source["feature_recipe"]["feature_recipe"] != RECIPE or names != sorted(set(names)):
        raise ValueError("Thermal feature recipe/schema differs")
    threshold = result["threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite probability")
    if threshold != result["calibration"]["threshold"] or not result["calibration"]["ids_checked_unique_and_disjoint"]:
        raise ValueError("Threshold lacks the recorded train-only calibration provenance")
    is_fewshot = method in FEWSHOT_METHODS
    filename = "head.npz" if is_fewshot else "model.joblib"
    model_path = directory / filename
    if sha256_file(model_path) != result["artifacts"][filename]:
        raise ValueError("Model artifact checksum differs")
    encoder = None
    if is_fewshot:
        model = FewShotHead.load(model_path)
        if model.method != FEWSHOT_METHODS[method] or len(model.thermal_mean) != len(names):
            raise ValueError("Few-shot head kind/dimension differs")
        recipe = config["mobile_features"]["gt"]["recipe"]
        expected = recipe["encoder"]
        if recipe["crop_recipe"] != RECIPE or expected["backbone"] != "mobilenet_v3_small" or expected["feature_dim"] != 576:
            raise ValueError("Unsupported frozen encoder/crop recipe")
        size = expected["resize"]
        if size != [128, 128]:
            raise ValueError("Only the recorded 128px Mobile recipe is supported")
        encoder = FrozenEncoder(args.backbone_weights, backbone="mobilenet_v3_small", size=128,
                                batch=args.batch, threads=args.threads, device="cpu")
        runtime_fields = {"batch", "threads", "device", "source_resolution_note"}
        for field, value in expected.items():
            if field not in runtime_fields and encoder.metadata.get(field) != value:
                raise ValueError(f"Live frozen encoder identity differs: {field}")
    else:
        if config["sklearn_version"] != sklearn.__version__:
            raise ValueError("Use the recorded sklearn version for trusted local joblib artifacts")
        model = joblib.load(model_path)  # Local checkpoint is hash-bound above; never load arbitrary external pickle.
        expected = config["secondary_model_parameters"] if method == SECONDARY else source["model_parameters"]
        expected = {**expected, "random_state": config["seed"]+fold["outer_fold"]}
        if not isinstance(model, HistGradientBoostingClassifier) or model.classes_.tolist() != [0, 1] or model.n_features_in_ != len(names) or any(model.get_params().get(key) != value for key, value in expected.items()):
            raise ValueError("HGB parameters/feature schema differ")
    audit = {"run_fingerprint": identity, "method": method, "outer_fold": fold["outer_fold"],
             "training_groups": fold["training_groups"], "calibration_groups": fold["calibration_groups"], "validation_groups": fold["validation_groups"],
             "threshold": threshold, "calibration": result["calibration"], "feature_names": names,
             "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
             "config": {"path": str(run_root / "config.json"), "sha256": sha256_file(run_root / "config.json")},
             "report": {"path": str(directory / "report.json"), "sha256": sha256_file(directory / "report.json")},
             "comparison": {"path": str(run_path.resolve()), "sha256": sha256_file(run_path)},
             "thermal_recipe": source["feature_recipe"], "mobile_recipe": config["mobile_features"]["gt"]["recipe"] if is_fewshot else None}
    return {"model": model, "encoder": encoder, "names": names, "threshold": float(threshold), "method": method, "audit": audit}


def run(args):
    if args.threads < 1 or args.batch < 1:
        raise ValueError("Threads and batch must be positive")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    bundle = load_bundle(args)
    base = read_json_unique(args.base)
    assert_preserved(base, base)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if not ir_keys:
        raise ValueError("No IR images in base artifact")
    paths = {key: resolve_ir_image(key, image_root=args.image_root, train_root=args.train_root, test_root=args.test_root) for key in ir_keys}
    cv2.setNumThreads(1)
    scores = {key: [None]*len(base[key]) for key in ir_keys}
    exclusions, source_images, scored = [], [], 0
    with threadpool_limits(limits=args.threads):
        for number, key in enumerate(ir_keys, 1):
            rgb = load_rgb(paths[key])
            source_images.append({"key": key, "path": str(paths[key]), "sha256": sha256_file(paths[key])})
            context_indices = [index for index, obj in enumerate(base[key]) if float(obj.get("score", 1.)) >= .25]
            features = image_features(rgb, [base[key][index] for index in context_indices])
            if len(features) != len(context_indices):
                raise ValueError("Context features lost object alignment")
            by_index = dict(zip(context_indices, features))
            rows, patches, indices = [], [], []
            for index, obj in enumerate(base[key]):
                reason = ("below_confidence" if index not in by_index else "unsupported_ir_label" if obj["label"] not in IR_LABELS else "invalid_patch" if by_index[index] is None else None)
                if reason:
                    exclusions.append({"key": key, "object_index": index, "reason": reason, "baseline_label": obj["label"]})
                    scores[key][index] = float(obj["label"] == "hotspot")
                    continue
                values = by_index[index]
                if sorted(values) != bundle["names"]:
                    raise ValueError("Thermal feature schema differs")
                rows.append([values[name] for name in bundle["names"]])
                indices.append(index)
                if bundle["encoder"] is not None:
                    patches.append(rgb_panel_patch(rgb, obj["points"]))
            if rows:
                thermal = np.asarray(rows, np.float32)
                if not np.isfinite(thermal).all():
                    raise ValueError("Nonfinite thermal features")
                if bundle["encoder"] is None:
                    probabilities = bundle["model"].predict_proba(thermal)[:, 1]
                else:
                    mobile = bundle["encoder"].encode(np.stack(patches))
                    probabilities = bundle["model"].predict_proba(mobile, thermal)
                if np.shape(probabilities) != (len(indices),) or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                    raise ValueError("Invalid model probabilities")
                for index, value in zip(indices, probabilities):
                    scores[key][index] = float(value)
                scored += len(indices)
            if number % 100 == 0:
                print(f"IR images {number}/{len(ir_keys)}, scored={scored}", flush=True)
    if any(value is None for row in scores.values() for value in row):
        raise ValueError("An original object lacks a score or explicit exclusion")
    protected = [(row["key"], row["object_index"]) for row in exclusions]
    changed, dedup = apply_method(base, scores, bundle["threshold"], dedup=bundle["method"] != ABLATION, protected=protected)
    preservation = assert_preserved(base, changed)
    if any(changed[key][index] != base[key][index] for key, index in protected):
        raise ValueError("An explicitly protected object changed")
    out.mkdir(parents=True, exist_ok=False)
    output = out / "predictions.json"
    output.write_text(json.dumps(changed, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    write_json(out / "scores.json", scores)
    audit = {"schema": 1, "bundle": bundle["audit"], "method": bundle["method"], "threshold": bundle["threshold"],
             "base": {"path": str(args.base.resolve()), "sha256": sha256_file(args.base)},
             "output": {"path": str(output), "sha256": sha256_file(output)}, "preservation": preservation,
             "deduplication": dedup, "scored_objects": scored, "unscorable_count": len(exclusions), "unscorable_objects": exclusions,
             "unscorable_reasons": dict(Counter(row["reason"] for row in exclusions)), "source_images": source_images,
             "context": "All confidence>=.25 original IR objects; no filtering of output objects",
             "validation_claim": "None; applying a fold model is not independent validation or a leaderboard result",
             "deployment": "New local files only; no automatic replacement or submission",
             "code": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}}
    write_json(out / "audit.json", audit)
    print(json.dumps({"output": str(output), "method": bundle["method"], "preservation": preservation, "suppressed": dedup["suppressed_count"]}), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Verified run/fold/method directory")
    parser.add_argument("--method", choices=METHODS, help="Optional explicit check against the selected model directory")
    parser.add_argument("--run-report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--backbone-weights", type=Path, default=MOBILENET_WEIGHTS)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
