"""Deploy verified v5 nested source voting, preserving exact teammate geometry/EO.

Within outer bundles: each calibrated head -> fixed label NMS -> strict majority.
Across the five bundle decisions: equal 3/5 vote. Reuse the audited, immutable
test feature cache after checking its entire source/hash/alignment chain.
Only write new local artifacts; never upload, retrain or tune on test data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from aicup.data import TEST_ROOT
from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import IR_LABELS, assert_preserved, modality_of
from aicup.ir_source_ensemble import strict_majority_maps
from aicup.ir_thermal_features import RECIPE
from scripts.ir_hotspot.compare_pretrained import fingerprint, write_json
from scripts.ir_hotspot.make_test_submission import BASE_MEMBER, BASE_SHA256, class_counts

METHOD = "nested_source_vote"
SCHEDULE = {0: [1, 2, 3], 1: [0, 2, 3], 2: [0, 1, 3], 3: [0, 1, 2], 4: [0, 1, 2, 3]}
SUBMISSION_NAME = "submission_ir_hotspot_source_vote_v5.json"
POLICY = {
    "method": METHOD,
    "head_order": "outer fold ascending, then calibration fold ascending",
    "within_bundle": "each original model threshold -> original label-only NMS -> strict majority",
    "bundle_heads": [3, 3, 3, 3, 4], "bundle_required_votes": [2, 2, 2, 2, 3],
    "across_bundles": "equal five-bundle strict majority, at least3/5",
    "flatten_sixteen_heads": False, "raw_probability_averaging": False,
    "refit": False, "test_dependent_tuning": False, "test_labels_used": False,
    "geometry_eo": "all objects/points/order/fixed fields and the entire exact teammate EO output retained",
    "reason": "Apply final labels to original teammate base once; retained labels keep original reasons, promotion fixed existing template, demotion null",
    "features": "unchanged124-dimensional thermal recipe on exact same teammate test polygons; audited cache reused only after full identity verification",
    "pseudocolor": "original RGB2GRAY intensity features, no new inverse palette or special threshold",
    "validation_claim": "0.571271 is pooled held-out evaluation of one bundle per outer fold, NOT a measured score of this final two-level test ensemble",
    "uploaded": False,
}


def load_verified_heads(run_root, verification_path):
    run_root = run_root.resolve()
    saved = read_json_unique(run_root / "config.json")
    config, identity = saved["config"], saved["run_fingerprint"]
    comparison_path = run_root / "comparison.json"
    comparison = read_json_unique(comparison_path)
    independent = read_json_unique(verification_path)
    if fingerprint(config) != identity or comparison["config"] != config or comparison["run_fingerprint"] != identity:
        raise ValueError("V5 configuration/comparison fingerprint mismatch")
    if independent["run_fingerprint"] != identity or independent["comparison_sha256"] != sha256_file(comparison_path):
        raise ValueError("V5 independent verification does not bind this comparison")
    if independent["verified_heads"] != 46 or not independent["original_five_tempered_heads_reproduced"]:
        raise ValueError("Incomplete V5 model verification")
    required_checks = ("source_snapshots_match", "all_five_folds", "all_partitions_outer_safe",
                       "all_training_weights_independently_rebuilt", "all_model_scores_reproduced",
                       "all_calibrations_independently_recomputed", "all_saved_predictions_replayed_exactly",
                       "all_majority_votes_reproduced", "all_full_hotspot_rescores_match",
                       "all_changed_normal_statistics_match", "all_pooled_statistics_match")
    if not all(independent.get(key) is True for key in required_checks):
        raise ValueError("V5 independent checks did not all pass")
    if comparison["gate"]["method"] != METHOD or comparison["gate"]["passed"] is not True:
        raise ValueError("Selected method did not pass the recorded development gate")
    if config["nested_calibration_folds"] != {str(k): v for k, v in SCHEDULE.items()}:
        raise ValueError("Unexpected calibrated head membership")
    if config["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the recorded sklearn version for trusted local checkpoints")
    for name, digest in config["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(run_root / "source_snapshot" / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    if [row["outer_fold"] for row in comparison["folds"]] != list(range(5)):
        raise ValueError("Expected exactly the five ordered outer bundles")
    names = config["feature_names"]
    if len(names) != 124 or names != sorted(set(names)):
        raise ValueError("Expected original124 sorted thermal feature columns")
    bundles, audits = [], []
    for fold in comparison["folds"]:
        outer = fold["outer_fold"]
        directory = run_root / f"fold{outer}"
        if read_json_unique(directory / "report.json") != fold:
            raise ValueError("Saved fold report differs from comparison")
        method = fold["methods"][METHOD]
        if read_json_unique(directory / METHOD / "report.json") != method or method["run_fingerprint"] != identity:
            raise ValueError("Saved method report differs")
        aggregation = method["aggregation"]
        expected_cal = SCHEDULE[outer]
        if aggregation["head_count"] != len(expected_cal) or aggregation["required_votes"] != len(expected_cal)//2+1:
            raise ValueError("Original bundle vote rule differs")
        if [head["directory"] for head in method["heads"]] != [f"cal{cal}" for cal in expected_cal]:
            raise ValueError("Head order/membership differs")
        members, member_audits = [], []
        for cal, head in zip(expected_cal, method["heads"]):
            head_dir = directory / METHOD / f"cal{cal}"
            fit = head["fit"]
            if read_json_unique(head_dir / "fit.json") != fit:
                raise ValueError("Head fit metadata differs")
            calibration = read_json_unique(head_dir / "calibration.json")
            if calibration != {key: head[key] for key in ("threshold", "calibration", "deduplication")}:
                raise ValueError("Head calibration metadata differs")
            split = fit["split"]
            if split["outer_fold"] != outer or split["calibration_fold"] != cal or split["ids_groups_frames_disjoint"] is not True:
                raise ValueError("Head provenance has the wrong outer/calibration split")
            if fit["feature_names"] != names or fit["feature_indices"] != list(range(124)) or fit["parameters"] != config["parameters"] or fit["seed"] != config["seed"]+outer:
                raise ValueError("Head feature/parameter/seed recipe differs")
            # Check every selected head artifact through both independent chains.
            for name in [*fit["artifacts"], "fit.json", "calibration.json", "decisions.json"]:
                path = head_dir / name
                digest = sha256_file(path)
                relative = f"{METHOD}/cal{cal}/{name}"
                if fold["artifacts"].get(relative) != digest or (name in fit["artifacts"] and fit["artifacts"][name] != digest):
                    raise ValueError(f"Head artifact changed: {relative}")
            threshold = head["threshold"]
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Invalid calibrated probability threshold")
            if threshold != head["calibration"]["threshold"] or head["calibration"]["ids_checked_unique_and_disjoint"] is not True:
                raise ValueError("Threshold lacks original calibration provenance")
            model_path = head_dir / "model.joblib"
            model = joblib.load(model_path)  # Only the hash-verified local checkpoint above.
            params = {**config["parameters"], "random_state": fit["seed"]}
            if not isinstance(model, HistGradientBoostingClassifier) or model.classes_.tolist() != [0, 1] or model.n_features_in_ != 124 or any(model.get_params().get(key) != val for key, val in params.items()):
                raise ValueError("Checkpoint does not match the verified HGB recipe")
            audit = {"id": f"outer{outer}_cal{cal}", "outer_fold": outer, "calibration_fold": cal,
                     "threshold": float(threshold), "seed": fit["seed"],
                     "model_path": str(model_path), "model_sha256": sha256_file(model_path),
                     "fit_path": str(head_dir / "fit.json"), "fit_sha256": sha256_file(head_dir / "fit.json"),
                     "calibration_path": str(head_dir / "calibration.json"), "calibration_sha256": sha256_file(head_dir / "calibration.json")}
            members.append({"model": model, "threshold": float(threshold), "audit": audit})
            member_audits.append(audit)
        bundles.append(members)
        audits.append({"outer_fold": outer, "heads": member_audits, "head_count": len(members), "required_votes": len(members)//2+1})
    return bundles, config, identity, audits


def load_cached_test(args, base, config):
    root = args.feature_cache.resolve()
    summary = read_json_unique(root / "summary.json")
    manifest = read_json_unique(root / "manifest.json")
    audit = read_json_unique(args.cache_verification)
    if summary["complete"] is not True or audit["complete"] is not True or audit["producer_summary_sha256"] != sha256_file(root / "summary.json"):
        raise ValueError("Test feature cache lacks matching independent verification")
    if audit["source_images_all_696_hash_verified"] is not True or audit["deterministic_feature_replay"]["bit_exact"] is not True:
        raise ValueError("Test feature source/pixel alignment was not verified")
    for name in ("test_features.npz", "source_images.json", "manifest.json", "base_teammate_0.6324079.json"):
        if sha256_file(root / name) != summary["artifacts"][name]:
            raise ValueError(f"Audited test cache changed: {name}")
    if summary["artifacts"]["base_teammate_0.6324079.json"] != BASE_SHA256 or read_json_unique(root / "base_teammate_0.6324079.json") != base:
        raise ValueError("Cached features were extracted from different base objects")
    if manifest["run_fingerprint"] != config["source_run_fingerprint"] or audit["source_run_fingerprint"] != config["source_run_fingerprint"] or audit["source_comparison_sha256"] != config["source_comparison_sha256"]:
        raise ValueError("Feature cache is not bound to the same source v4 method")
    for name, digest in manifest["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(root / "source_snapshot" / name) != digest:
            raise ValueError(f"Cached test extraction code changed: {name}")
    source_comparison = ROOT / "outputs/ir_hotspot/reclassification_v4/comparison.json"
    if sha256_file(source_comparison) != config["source_comparison_sha256"]:
        raise ValueError("Source v4 comparison differs")
    source = read_json_unique(source_comparison)
    if source["run_fingerprint"] != config["source_run_fingerprint"] or fingerprint(source["config"]) != source["run_fingerprint"]:
        raise ValueError("Source v4 fingerprint differs")
    source_recipe = source["config"]["source_config"]
    if source_recipe["feature_recipe"]["feature_recipe"] != RECIPE or source_recipe["feature_names"] != config["feature_names"] or source_recipe["features"] != config["features"]:
        raise ValueError("Live/cache/training thermal recipes differ")
    if any(bundle["thermal_recipe"] != source_recipe["feature_recipe"] or bundle["feature_names"] != config["feature_names"] for bundle in manifest["bundles"]):
        raise ValueError("Test cache used a different thermal recipe/schema")
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    locations = [(key, index) for key in ir_keys for index in range(len(base[key]))]
    with np.load(root / "test_features.npz", allow_pickle=False) as handle:
        data = {name: handle[name] for name in handle.files}
    if data["feature_names"].tolist() != config["feature_names"] or data["features"].shape != (len(locations), 124) or data["features"].dtype != np.float32:
        raise ValueError("Test feature schema/dimension differs")
    if list(zip(data["object_keys"].tolist(), data["object_indices"].tolist())) != locations:
        raise ValueError("Test feature rows differ from exact base key/index order")
    valid = data["valid"]
    if valid.dtype != np.bool_ or valid.shape != (len(locations),) or not np.isfinite(data["features"]).all():
        raise ValueError("Invalid feature validity mask or values")
    expected_excluded = {(key, index) for (key, index), keep in zip(locations, valid) if not keep}
    if expected_excluded != {(row["key"], row["object_index"]) for row in summary["unscorable_objects"]}:
        raise ValueError("Protected test object mask differs")
    images = read_json_unique(root / "source_images.json")
    if [row["key"] for row in images] != ir_keys:
        raise ValueError("Cached source image keys/order differ")
    for row in images:
        path = args.test_root / "IR/image" / Path(row["key"]).name
        if sha256_file(path) != row["sha256"] or row["objects"] != len(base[row["key"]]):
            raise ValueError("A source IR image or original object count changed")
    return data, images, summary, locations


def hierarchical_votes(base, head_maps_by_bundle):
    """Keep calibrated bundle semantics; never flatten16 heads or cascade reasons."""
    if len(head_maps_by_bundle) != 5 or [len(heads) for heads in head_maps_by_bundle] != [3, 3, 3, 3, 4]:
        raise ValueError("Expected five original bundles with 3/3/3/3/4 heads")
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    bundle_maps, bundle_votes, metadata = [], [], []
    for heads in head_maps_by_bundle:
        pred, votes, info = strict_majority_maps(base, heads)
        bundle_maps.append({key: [int(obj["label"] == "hotspot") for obj in pred[key]] for key in ir_keys})
        bundle_votes.append(votes)
        metadata.append(info)
    output, final_votes, final_info = strict_majority_maps(base, bundle_maps)
    return output, bundle_maps, bundle_votes, final_votes, {"bundles": metadata, "final": final_info}


def run(args):
    if args.threads < 1 or args.out.exists():
        raise ValueError("Positive thread count and a new output directory are required")
    with zipfile.ZipFile(args.base_zip) as archive:
        if archive.namelist().count(BASE_MEMBER) != 1:
            raise ValueError("Base ZIP must have exactly one best submission member")
        raw = archive.read(BASE_MEMBER)
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Base differs from the exact teammate0.6324079 submission")
    bundles, config, identity, bundle_audits = load_verified_heads(args.run, args.verification)
    # The audited cache is itself strict-parsed and exactly hash-matches raw.
    base = read_json_unique(args.feature_cache / "base_teammate_0.6324079.json")
    if sha256_file(args.feature_cache / "base_teammate_0.6324079.json") != BASE_SHA256:
        raise ValueError("Cached base bytes differ from the ZIP")
    assert_preserved(base, base)
    with args.test_images.open(encoding="utf-8-sig", newline="") as handle:
        official_keys = [row["filename"] for row in csv.DictReader(handle)]
    if list(base) != official_keys or len(set(official_keys)) != len(official_keys):
        raise ValueError("Test keys/order differ from the official image list")
    for key in official_keys:
        parts = key.split("/")
        if len(parts) != 4 or parts[:1] != ["test"] or parts[1] not in ("EO", "IR") or parts[2] != "image" or Path(parts[3]).name != parts[3]:
            raise ValueError("Unexpected/unsafe image key")
        if not (args.test_root / parts[1] / "image" / parts[3]).is_file():
            raise FileNotFoundError(key)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if any(obj["label"] not in IR_LABELS or "score" in obj or "confidence" in obj for key in ir_keys for obj in base[key]):
        raise ValueError("Expected original score-free IR panel candidates")
    data, images, old_summary, locations = load_cached_test(args, base, config)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "base_teammate_0.6324079.json").write_bytes(raw)
    for name in ("test_features.npz", "source_images.json"):
        shutil.copyfile(args.feature_cache / name, out / name)
    code_names = ["scripts/ir_hotspot/make_source_vote_submission.py", "scripts/ir_hotspot/make_test_submission.py",
                  "scripts/ir_hotspot/compare_pretrained.py", "aicup/ir_source_ensemble.py", "aicup/ir_hotspot_dedup.py",
                  "aicup/ir_hotspot_eval.py", "aicup/ir_thermal_features.py", "aicup/ir_hotspot_crops.py", "aicup/official_eval.py"]
    manifest = {"schema": 1, "policy": POLICY, "run_fingerprint": identity,
                "run": str(args.run.resolve()), "comparison_sha256": sha256_file(args.run / "comparison.json"),
                "verification": {"path": str(args.verification.resolve()), "sha256": sha256_file(args.verification)},
                "base": {"zip": str(args.base_zip.resolve()), "zip_sha256": sha256_file(args.base_zip), "member": BASE_MEMBER, "sha256": BASE_SHA256},
                "feature_cache": {"path": str(args.feature_cache.resolve()), "summary_sha256": sha256_file(args.feature_cache / "summary.json"),
                                  "verification": str(args.cache_verification.resolve()), "verification_sha256": sha256_file(args.cache_verification),
                                  "features_sha256": sha256_file(out / "test_features.npz"), "source_images_sha256": sha256_file(out / "source_images.json")},
                "test_images": {"path": str(args.test_images.resolve()), "sha256": sha256_file(args.test_images)},
                "bundles": bundle_audits, "code": {name: sha256_file(ROOT / name) for name in code_names}}
    write_json(out / "manifest.json", manifest)  # Fixed before test score generation.
    for name in code_names:
        dest = out / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    rows = {location: index for index, location in enumerate(locations)}
    valid, features = data["valid"], data["features"]
    protected = [location for location, keep in zip(locations, valid) if not keep]
    baseline_binary = np.asarray([int(base[key][index]["label"] == "hotspot") for key, index in locations], np.uint8)
    scores_all, decisions_all, head_ids, head_bundles, thresholds, head_reports, bundle_head_maps = [], [], [], [], [], [], []
    with threadpool_limits(limits=args.threads):
        for outer, members in enumerate(bundles):
            maps = []
            for head in members:
                audit = head["audit"]
                values = baseline_binary.astype(np.float64)
                values[valid] = head["model"].predict_proba(features[valid])[:, 1]
                if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                    raise ValueError("Invalid classifier probability")
                mapping = {key: [float(values[rows[(key, index)]]) for index in range(len(base[key]))] for key in ir_keys}
                decision, nms = deduplicate_decisions(base, mapping, head["threshold"], protected=protected)
                if any(decision[key][index] != int(base[key][index]["label"] == "hotspot") for key, index in protected):
                    raise ValueError("Protected object changed before voting")
                write_json(out / "heads" / audit["id"] / "nms.json", nms)
                maps.append(decision)
                scores_all.append(values)
                decisions_all.append(np.asarray([decision[key][index] for key, index in locations], np.uint8))
                head_ids.append(audit["id"])
                head_bundles.append(outer)
                thresholds.append(head["threshold"])
                head_reports.append({**audit, "hotspots_after_nms": int(decisions_all[-1].sum()), "suppressed": nms["suppressed_count"]})
                print(f"{audit['id']}: hotspots={int(decisions_all[-1].sum())}", flush=True)
            bundle_head_maps.append(maps)
    output, bundle_maps, bundle_votes, final_votes, aggregation = hierarchical_votes(base, bundle_head_maps)
    preservation = assert_preserved(base, output)
    if any(output[key][index] != base[key][index] for key, index in protected):
        raise ValueError("Protected object changed in final output")
    flatten = lambda mapping: np.asarray([mapping[key][index] for key, index in locations], np.uint8)
    final_counts = flatten(final_votes)
    np.savez_compressed(out / "test_scores_votes.npz", object_keys=data["object_keys"], object_indices=data["object_indices"],
                        head_ids=np.asarray(head_ids), head_bundles=np.asarray(head_bundles, np.int8), thresholds=np.asarray(thresholds),
                        raw_scores=np.stack(scores_all), post_nms_decisions=np.stack(decisions_all),
                        bundle_vote_counts=np.stack([flatten(mapping) for mapping in bundle_votes]),
                        bundle_decisions=np.stack([flatten(mapping) for mapping in bundle_maps]),
                        bundle_required_votes=np.asarray([2, 2, 2, 2, 3], np.uint8),
                        final_vote_counts=final_counts, final_decisions=(final_counts >= 3).astype(np.uint8), protected=~valid)
    changes = [{"key": key, "object_index": index, "before": base[key][index]["label"], "after": output[key][index]["label"],
                "bundle_votes": int(final_counts[row]), "inner_votes": [int(mapping[key][index]) for mapping in bundle_votes]}
               for row, (key, index) in enumerate(locations) if base[key][index]["label"] != output[key][index]["label"]]
    write_json(out / "label_changes.json", changes)
    old_submission = args.feature_cache / "submission_ir_hotspot_tempered_5fold.json"
    if sha256_file(old_submission) != old_summary["artifacts"][old_submission.name]:
        raise ValueError("Previous submission changed")
    previous = read_json_unique(old_submission)
    assert_preserved(base, previous)
    delta_previous = Counter(f"{old['label']}->{new['label']}" for key in ir_keys for old, new in zip(previous[key], output[key]) if old["label"] != new["label"])
    by_color = {}
    for name, colored in (("grayscale", False), ("color", True)):
        keys = {row["key"] for row in images if row["is_color"] == colored}
        by_color[name] = {"images": len(keys), "objects": sum(len(base[key]) for key in keys),
                          "base_hotspots": sum(obj["label"] == "hotspot" for key in keys for obj in base[key]),
                          "previous_v4_hotspots": sum(obj["label"] == "hotspot" for key in keys for obj in previous[key]),
                          "final_hotspots": sum(obj["label"] == "hotspot" for key in keys for obj in output[key]),
                          "promoted_from_base": sum(row["key"] in keys and row["after"] == "hotspot" for row in changes),
                          "demoted_from_base": sum(row["key"] in keys and row["after"] == "solar_panel" for row in changes)}
    submission = out / SUBMISSION_NAME
    submission.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    checker = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"
    command = [sys.executable, "-X", "utf8", str(checker), "--check", str(submission), "--test-images", str(args.test_images)]
    checked = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=False)
    (out / "official_format_check.log").write_text(checked.stdout+checked.stderr, encoding="utf-8")
    if checked.returncode:
        raise ValueError(f"Official checker failed: {checked.stdout}{checked.stderr}")
    if any(sha256_file(ROOT / name) != digest for name, digest in manifest["code"].items()):
        raise ValueError("Producer code changed during inference")
    artifacts = {str(path.relative_to(out)).replace("\\", "/"): sha256_file(path) for path in sorted(out.rglob("*")) if path.is_file()}
    summary = {"schema": 1, "complete": True, "uploaded": False, "policy": POLICY, "run_fingerprint": identity,
               "submission": str(submission), "submission_bytes": submission.stat().st_size, "test_image_count": len(base),
               "valid_ir_objects": int(valid.sum()), "unscorable_objects": [list(loc) for loc in protected],
               "before": class_counts(base), "previous_v4": class_counts(previous), "after": class_counts(output),
               "changes_vs_previous_v4": dict(delta_previous), "preservation": preservation, "by_color": by_color,
               "heads": head_reports, "aggregation": aggregation,
               "official_check": {"exit_code": checked.returncode, "checker_sha256": sha256_file(checker), "command": command},
               "artifacts": artifacts}
    write_json(out / "summary.json", summary)
    print(json.dumps({"output": str(submission), "preservation": preservation, "after": summary["after"],
                      "changes_vs_previous_v4": dict(delta_previous), "by_color": by_color}, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, default=ROOT / "others/AI_CUP_best_submission_0.6324079.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5_audit/v5_independent_verification.json")
    parser.add_argument("--feature-cache", type=Path, default=ROOT / "outputs/ir_hotspot/test_tempered_v4_20261111")
    parser.add_argument("--cache-verification", type=Path, default=ROOT / "outputs/ir_hotspot/test_submission_audit_20261111/scores_votes_independent_verification.json")
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--test-images", type=Path, default=ROOT / "external/evaluation_kit/author-kit_1012/test_images.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/test_source_vote_v5_20261111")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
