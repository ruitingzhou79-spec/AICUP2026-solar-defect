"""Build a local test submission from the exact teammate best JSON.

Reuse all five verified tempered HGB models, each original calibration threshold
and label-only NMS. A panel becomes hotspot with >=3 post-NMS votes. No fitting,
test-label use, test-dependent threshold selection, geometry change or upload.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from aicup.data import TEST_ROOT, TRAIN_ROOT
from aicup.ir_hotspot_crops import load_rgb, read_json_unique, sha256_file
from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import IR_LABELS, apply_scores, assert_preserved, modality_of
from aicup.ir_thermal_features import image_features
from scripts.ir_hotspot.apply_classifier import resolve_ir_image
from scripts.ir_hotspot.apply_reclassification import load_bundle

METHOD = "tempered_prior_dedup"
BASE_MEMBER = "core/submission/submission_hotspot_union_conf_0.020.json"
BASE_SHA256 = "5979e524836398b7775edfd6431d551227ef6c2d7eb3d3f9347235ee00b44ee1"
SUBMISSION_NAME = "submission_ir_hotspot_tempered_5fold.json"
POLICY = {
    "method": METHOD,
    "folds": [0, 1, 2, 3, 4],
    "order": "each saved model -> its saved inner threshold -> original label-only NMS -> >=3/5 majority",
    "required_votes": 3,
    "raw_probability_averaging": False,
    "refitting": False,
    "test_dependent_tuning": False,
    "test_labels_used": False,
    "test_pseudocolor": "unchanged raw-RGB thermal feature recipe, internally RGB2GRAY; no inverse palette or special threshold",
    "geometry": "all objects, original points, order and fixed fields retained",
    "eo": "entire exact teammate best EO output retained",
    "reasons": "retained labels keep original reason; promoted hotspot uses existing fixed template; demoted hotspot reason=null",
    "validation_claim": "0.456081 is the chosen method's single-held-out-fold pooled development result, NOT a measured five-model ensemble result",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def class_counts(predictions):
    return {mod: dict(Counter(obj["label"] for key, objects in predictions.items()
                             if modality_of(key) == mod for obj in objects)) for mod in ("EO", "IR")}


def combine_votes(base, fold_decisions):
    """Apply >=3/5 votes once, preserving untouched reasons and all EO fields."""
    if len(fold_decisions) != 5:
        raise ValueError("Exactly five post-NMS decision maps are required")
    keys = [key for key in base if modality_of(key) == "IR"]
    totals = {key: np.zeros(len(base[key]), dtype=np.uint8) for key in keys}
    for decisions in fold_decisions:
        if set(decisions) != set(keys):
            raise ValueError("Voting decision keys differ from base IR images")
        for key in keys:
            row = np.asarray(decisions[key])
            if row.shape != (len(base[key]),) or not np.isin(row, [0, 1]).all():
                raise ValueError("Voting requires one binary decision per original object")
            totals[key] += row.astype(np.uint8)
    final = {key: (value >= 3).astype(np.uint8).tolist() for key, value in totals.items()}
    return apply_scores(base, final, .5), {key: value.tolist() for key, value in totals.items()}


def run(args):
    if args.threads < 1:
        raise ValueError("Threads must be positive")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    with zipfile.ZipFile(args.base_zip) as archive:
        if archive.namelist().count(BASE_MEMBER) != 1:
            raise ValueError("Exact best submission member must be unique in the ZIP")
        base_bytes = archive.read(BASE_MEMBER)
    if hashlib.sha256(base_bytes).hexdigest() != BASE_SHA256:
        raise ValueError("Base does not match the audited 0.6324079 submission")

    # Strictly bind all deployable heads to the independently audited fresh run.
    independent = read_json_unique(args.verification)
    comparison = args.run / "comparison.json"
    if independent["comparison_sha256"] != sha256_file(comparison):
        raise ValueError("Comparison differs from the independently verified run")
    checks = [key for key in independent if key.startswith("all_")] + ["source_snapshots_match"]
    if not checks or not all(independent[key] is True for key in checks):
        raise ValueError("Independent development verification is incomplete")
    bundles = [load_bundle(SimpleNamespace(
        model_dir=args.run / f"fold{fold}" / METHOD, method=METHOD, run_report=comparison,
        threads=args.threads, batch=64, backbone_weights=None)) for fold in range(5)]
    if any(bundle["audit"]["run_fingerprint"] != independent["run_fingerprint"] for bundle in bundles):
        raise ValueError("Models belong to a different verified run")
    names = bundles[0]["names"]
    if any(bundle["names"] != names or bundle["encoder"] is not None for bundle in bundles):
        raise ValueError("All five models must use the same thermal-only feature schema")

    out.mkdir(parents=True, exist_ok=False)
    base_path = out / "base_teammate_0.6324079.json"
    base_path.write_bytes(base_bytes)
    base = read_json_unique(base_path)
    assert_preserved(base, base)
    with args.test_images.open(encoding="utf-8-sig", newline="") as handle:
        expected_keys = [row["filename"] for row in csv.DictReader(handle)]
    if len(set(expected_keys)) != len(expected_keys) or list(base) != expected_keys:
        raise ValueError("Base keys/order do not exactly match the official test image list")
    for key in expected_keys:
        parts = key.split("/")
        if len(parts) != 4 or parts[0] != "test" or parts[1] not in ("EO", "IR") or parts[2] != "image" or Path(parts[3]).name != parts[3]:
            raise ValueError(f"Unexpected image key: {key}")
        if not (args.test_root / parts[1] / "image" / parts[3]).is_file():
            raise FileNotFoundError(key)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    # The exact teammate best contains no IR scores. Do not invent/filter scores.
    if any(obj["label"] not in IR_LABELS or "score" in obj or "confidence" in obj
           for key in ir_keys for obj in base[key]):
        raise ValueError("Expected score-free IR panel objects in the exact base")
    paths = {key: resolve_ir_image(key, test_root=args.test_root, train_root=TRAIN_ROOT) for key in ir_keys}
    code_names = ["scripts/ir_hotspot/make_test_submission.py", "scripts/ir_hotspot/apply_reclassification.py",
                  "scripts/ir_hotspot/apply_classifier.py", "aicup/ir_thermal_features.py",
                  "aicup/ir_hotspot_dedup.py", "aicup/ir_hotspot_eval.py", "aicup/ir_hotspot_crops.py"]
    manifest = {"schema": 1, "policy": POLICY, "run_fingerprint": independent["run_fingerprint"],
                "base": {"zip": str(args.base_zip.resolve()), "zip_sha256": sha256_file(args.base_zip),
                         "member": BASE_MEMBER, "sha256": BASE_SHA256},
                "test_images": {"path": str(args.test_images.resolve()), "sha256": sha256_file(args.test_images)},
                "verification": {"path": str(args.verification.resolve()), "sha256": sha256_file(args.verification)},
                "bundles": [bundle["audit"] for bundle in bundles],
                "code": {name: sha256_file(ROOT / name) for name in code_names}}
    write_json(out / "manifest.json", manifest)  # Fixed before any test prediction.
    snapshot = out / "source_snapshot"
    for name in code_names:
        dest = snapshot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())

    locations = [(key, index) for key in ir_keys for index in range(len(base[key]))]
    location_to_row = {loc: row for row, loc in enumerate(locations)}
    features = np.zeros((len(locations), len(names)), np.float32)
    valid = np.zeros(len(locations), bool)
    exclusions, source_images = [], []
    cv2.setNumThreads(1)
    for number, key in enumerate(ir_keys, 1):
        rgb = load_rgb(paths[key])
        rows = image_features(rgb, base[key])
        if len(rows) != len(base[key]):
            raise ValueError("Thermal extraction lost candidate alignment")
        for index, values in enumerate(rows):
            row = location_to_row[(key, index)]
            if values is None:
                exclusions.append({"key": key, "object_index": index, "reason": "invalid_patch"})
                continue
            if sorted(values) != names:
                raise ValueError("Thermal feature names differ from the verified model")
            features[row] = [values[name] for name in names]
            valid[row] = True
        source_images.append({"key": key, "path": str(paths[key]), "sha256": sha256_file(paths[key]),
                              "is_color": bool(np.any(rgb[:, :, 0] != rgb[:, :, 1]) or np.any(rgb[:, :, 0] != rgb[:, :, 2])),
                              "objects": len(base[key])})
        if number % 25 == 0 or number == len(ir_keys):
            print(f"IR features {number}/{len(ir_keys)}; valid objects={int(valid.sum())}", flush=True)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite thermal features")
    object_keys = np.asarray([key for key, index in locations])
    object_indices = np.asarray([index for key, index in locations], np.int32)
    np.savez_compressed(out / "test_features.npz", features=features, valid=valid,
                        object_keys=object_keys, object_indices=object_indices, feature_names=np.asarray(names))
    write_json(out / "source_images.json", source_images)
    protected = [(row["key"], row["object_index"]) for row in exclusions]
    baseline_binary = np.asarray([int(base[key][index]["label"] == "hotspot") for key, index in locations], np.uint8)
    all_scores, all_decisions, decision_maps, fold_reports = [], [], [], []
    with threadpool_limits(limits=args.threads):
        for fold, bundle in enumerate(bundles):
            probabilities = baseline_binary.astype(np.float64)
            probabilities[valid] = bundle["model"].predict_proba(features[valid])[:, 1]
            if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
                raise ValueError("Invalid classifier probability")
            scores = {key: [float(probabilities[location_to_row[(key, index)]]) for index in range(len(base[key]))] for key in ir_keys}
            decisions, dedup = deduplicate_decisions(base, scores, bundle["threshold"], protected=protected)
            all_scores.append(probabilities)
            all_decisions.append(np.asarray([decisions[key][index] for key, index in locations], np.uint8))
            decision_maps.append(decisions)
            fold_reports.append({"fold": fold, "threshold": bundle["threshold"], "deduplication": dedup,
                                 "hotspot_objects": int(all_decisions[-1].sum())})
            print(f"Fold {fold}: hotspots={int(all_decisions[-1].sum())}, suppressed={dedup['suppressed_count']}", flush=True)
    output, votes = combine_votes(base, decision_maps)
    preservation = assert_preserved(base, output)
    if any(output[key][index] != base[key][index] for key, index in protected):
        raise ValueError("Protected invalid object changed")
    vote_counts = np.asarray([votes[key][index] for key, index in locations], np.uint8)
    np.savez_compressed(out / "test_scores_votes.npz", object_keys=object_keys, object_indices=object_indices,
                        raw_scores=np.stack(all_scores), post_nms_decisions=np.stack(all_decisions),
                        vote_counts=vote_counts, final_decisions=(vote_counts >= 3).astype(np.uint8),
                        thresholds=np.asarray([bundle["threshold"] for bundle in bundles]), protected=~valid)
    changes = [{"key": key, "object_index": index, "before": base[key][index]["label"],
                "after": output[key][index]["label"], "votes": int(vote_counts[row]),
                "fold_scores": [float(scores[row]) for scores in all_scores]}
               for row, (key, index) in enumerate(locations)
               if base[key][index]["label"] != output[key][index]["label"]]
    write_json(out / "label_changes.json", changes)
    by_color = {}
    for tag, is_color in (("grayscale", False), ("color", True)):
        keys = {row["key"] for row in source_images if row["is_color"] == is_color}
        by_color[tag] = {"images": len(keys), "objects": sum(len(base[key]) for key in keys),
                         "baseline_hotspots": sum(obj["label"] == "hotspot" for key in keys for obj in base[key]),
                         "final_hotspots": sum(obj["label"] == "hotspot" for key in keys for obj in output[key]),
                         "promoted": sum(row["key"] in keys and row["after"] == "hotspot" for row in changes),
                         "demoted": sum(row["key"] in keys and row["after"] == "solar_panel" for row in changes)}
    submission = out / SUBMISSION_NAME
    submission.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    checker = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"
    command = [sys.executable, "-X", "utf8", str(checker), "--check", str(submission), "--test-images", str(args.test_images)]
    checked = subprocess.run(command, text=True, encoding="utf-8", capture_output=True, check=False)
    (out / "official_format_check.log").write_text(checked.stdout + checked.stderr, encoding="utf-8")
    if checked.returncode:
        raise ValueError(f"Official submission checker failed: {checked.stdout}{checked.stderr}")
    if any(sha256_file(ROOT / name) != sha for name, sha in manifest["code"].items()):
        raise ValueError("Source code changed during production")
    artifacts = ["test_features.npz", "test_scores_votes.npz", "source_images.json", "label_changes.json",
                 "manifest.json", "base_teammate_0.6324079.json", "official_format_check.log", SUBMISSION_NAME]
    summary = {"schema": 1, "complete": True, "uploaded": False, "policy": POLICY,
               "submission": str(submission), "submission_bytes": submission.stat().st_size,
               "test_image_count": len(base), "ir_image_count": len(ir_keys), "valid_ir_objects": int(valid.sum()),
               "unscorable_objects": exclusions, "before": class_counts(base), "after": class_counts(output),
               "preservation": preservation, "folds": fold_reports, "votes_histogram": dict(Counter(map(int, vote_counts))),
               "by_color": by_color, "color_diagnostic": "Any RGB channel difference; report only, no influence on inference",
               "official_check": {"exit_code": checked.returncode, "checker_sha256": sha256_file(checker), "command": command},
               "artifacts": {name: sha256_file(out / name) for name in artifacts}}
    write_json(out / "summary.json", summary)
    print(json.dumps({"output": str(submission), "preservation": preservation, "by_color": by_color}, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, default=ROOT / "others/AI_CUP_best_submission_0.6324079.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4_audit/v4_independent_verification.json")
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--test-images", type=Path, default=ROOT / "external/evaluation_kit/author-kit_1012/test_images.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/test_tempered_v4_20261111")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
