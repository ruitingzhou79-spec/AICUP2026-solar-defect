"""Apply a verified frozen-backbone IR head to an existing local prediction JSON.

No confidence filtering or submission occurs. All EO objects, panel polygons and
object ordering remain fixed. A fold checkpoint is not a fully trained final model;
applying it creates no new validation or leaderboard claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from aicup.data import TRAIN_ROOT, TEST_ROOT
from aicup.ir_hotspot_crops import load_rgb, polygon_problem, read_json_unique, rgb_module_crop
from aicup.ir_hotspot_eval import IR_LABELS, apply_scores, assert_preserved, modality_of
from aicup.ir_pretrained import DEFAULT_MODEL_DIR, MOBILENET_WEIGHTS, FrozenEncoder, sha256_file
from aicup.ir_pretrained_head import FrozenFeatureHead
from scripts.ir_hotspot.apply_classifier import resolve_ir_image


POLICIES = {"legacy_grid": "legacy_grid", "exact": "exact_calibration", "fixed": "fixed_0.5",
            "exact_calibration": "exact_calibration", "fixed_0.5": "fixed_0.5"}


def verify_identity(actual, expected):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Backbone feature recipe differs from trained head: {key}")


def load_bundle(args):
    directory = args.model_dir.resolve()
    report_path, head_path = directory / "report.json", directory / "head.npz"
    report = read_json_unique(report_path)
    if sha256_file(head_path) != report["head_sha256"]:
        raise ValueError("Trained head hash differs from its report")
    run_report_path = args.run_report
    if run_report_path is None:
        run_root = directory.parents[1]
        run_report_path = next((run_root / name for name in ("comparison.json", "comparison.partial.json")
                                if (run_root / name).is_file()), None)
    if run_report_path is None:
        raise FileNotFoundError("A comparison report binding this head to its encoder is required; supply --run-report")
    run_report = read_json_unique(run_report_path)
    if report["run_fingerprint"] != run_report["run_fingerprint"]:
        raise ValueError("Head and comparison reports belong to different runs")
    membership = [(fold, method) for fold in run_report["folds"] for method, item in fold["methods"].items()
                  if item["head_sha256"] == report["head_sha256"] and item["run_fingerprint"] == report["run_fingerprint"]]
    if not membership:
        raise ValueError("Head is not listed in the supplied comparison report")
    feature_meta = read_json_unique(args.feature_meta)
    if not feature_meta.get("complete"):
        raise ValueError("Incomplete feature metadata cannot define the inference encoder")
    identity = run_report["config"]["encoder"]
    recipe = feature_meta["recipe"]["encoder"]
    verify_identity(recipe, identity)
    policy = POLICIES[args.policy]
    threshold = report["thresholds"][policy]
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("A finite calibrated threshold in [0,1] is required")
    head = FrozenFeatureHead.load(head_path)
    if len(head.mean) != recipe["feature_dim"] or report["fit"]["feature_dim"] != len(head.mean):
        raise ValueError("Head and backbone feature dimensions differ")
    backbone = recipe.get("backbone")
    if backbone is None:
        backbone = "dinov2_small" if recipe["encoder"] == "facebook/dinov2-small" else "mobilenet_v3_small"
    size = recipe["resize"]
    if not isinstance(size, list) or len(size) != 2 or size[0] != size[1]:
        raise ValueError("Only the recorded square encoder resize is supported")
    weights = args.backbone_weights if backbone == "mobilenet_v3_small" else args.backbone_model_dir
    encoder = FrozenEncoder(weights, backbone=backbone, size=size[0], batch=args.batch,
                            device=args.device, threads=args.threads)
    verify_identity(encoder.metadata, identity)
    return head, encoder, float(threshold), {
        "policy": policy, "head": {"path": str(head_path), "sha256": sha256_file(head_path)},
        "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "run_report": {"path": str(Path(run_report_path).resolve()), "sha256": sha256_file(run_report_path)},
        "feature_meta": {"path": str(args.feature_meta.resolve()), "sha256": sha256_file(args.feature_meta)},
        "run_fingerprint": report["run_fingerprint"],
        "checkpoint_membership": [{"outer_fold": fold["outer_fold"], "method": method,
            "training_groups": fold.get("training_groups"), "calibration_groups": fold.get("calibration_groups"),
            "validation_groups": fold.get("validation_groups")} for fold, method in membership],
    }


def run(args):
    if min(args.batch, args.threads) <= 0:
        raise ValueError("Batch size and threads must be positive")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    head, encoder, threshold, bundle = load_bundle(args)
    base = read_json_unique(args.base)
    assert_preserved(base, base)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if not ir_keys:
        raise ValueError("Base prediction artifact contains no IR images")
    paths = {key: resolve_ir_image(key, image_root=args.image_root, train_root=args.train_root,
                                   test_root=args.test_root) for key in ir_keys}
    scores = {key: [None] * len(base[key]) for key in ir_keys}
    pending, locations, exclusions, source_images = [], [], [], []
    scored = 0

    def flush():
        nonlocal scored
        if not pending:
            return
        values = head.predict_proba(encoder.encode(np.stack(pending)))
        if len(values) != len(locations) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Classifier returned invalid probabilities")
        for (key, index), probability in zip(locations, values):
            scores[key][index] = float(probability)
        scored += len(values)
        pending.clear()
        locations.clear()

    for n, key in enumerate(ir_keys, 1):
        image = load_rgb(paths[key])
        source_images.append({"key": key, "path": str(paths[key]), "sha256": sha256_file(paths[key])})
        for index, obj in enumerate(base[key]):
            problem = "unsupported_ir_label" if obj["label"] not in IR_LABELS else polygon_problem(obj["points"], image.shape[1], image.shape[0])
            if problem:
                exclusions.append({"key": key, "object_index": index, "reason": problem,
                                   "baseline_label": obj["label"]})
                scores[key][index] = 1.0 if obj["label"] == "hotspot" else 0.0
                continue
            pending.append(rgb_module_crop(image, obj["points"], size=(32, 64)))
            locations.append((key, index))
            if len(pending) >= args.batch:
                flush()
        if n % 100 == 0:
            print(f"IR images {n}/{len(ir_keys)}; scored={scored}", flush=True)
    flush()
    if any(value is None for row in scores.values() for value in row):
        raise ValueError("Not every IR object has a score or explicit exclusion")
    changed = apply_scores(base, scores, threshold)
    for excluded in exclusions:
        key, index = excluded["key"], excluded["object_index"]
        changed[key][index] = deepcopy(base[key][index])
    preservation = assert_preserved(base, changed)
    if any(changed[r["key"]][r["object_index"]] != base[r["key"]][r["object_index"]] for r in exclusions):
        raise ValueError("An explicitly unscorable baseline object changed")
    out.mkdir(parents=True, exist_ok=False)
    predictions_path = out / "predictions.json"
    predictions_path.write_text(json.dumps(changed, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    audit = {"schema": 1, "bundle": bundle, "encoder": encoder.metadata, "threshold": threshold,
             "base": {"path": str(args.base.resolve()), "sha256": sha256_file(args.base)},
             "output": {"path": str(predictions_path), "sha256": sha256_file(predictions_path)},
             "preservation": preservation, "ir_images": len(ir_keys), "scored_objects": scored,
             "unscorable_count": len(exclusions), "unscorable_objects": exclusions,
             "unscorable_reasons": dict(Counter(row["reason"] for row in exclusions)),
             "unscorable_policy": "Entire original object restored, including threshold=0", "source_images": source_images,
             "crop": {"width": 32, "height": 64, "color": "RGB", "mask": "black outside polygon"},
             "policy": "No confidence filtering; no objects added/removed; EO and all geometry preserved; local output only",
             "validation_claim": "None; a fold model applied to another artifact is not new independent validation or a leaderboard improvement",
             "code": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(predictions_path), "scored": scored, "unscorable": len(exclusions),
                      "preservation": preservation}, ensure_ascii=False), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Fold/method directory containing head.npz and report.json")
    parser.add_argument("--run-report", type=Path, help="Override parent comparison.json/partial.json")
    parser.add_argument("--feature-meta", type=Path, default=ROOT / "datasets/ir_hotspot_pretrained/mobilenet_s128/gt_original.meta.json")
    parser.add_argument("--policy", choices=tuple(POLICIES), default="legacy_grid")
    parser.add_argument("--backbone-weights", type=Path, default=MOBILENET_WEIGHTS)
    parser.add_argument("--backbone-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
