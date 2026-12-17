"""Fixed five-fold GT-trained thermal descriptors with conservative IR promotions.

Global OOF candidates are used ONLY for their own outer-fold evaluation. They
never enter classifier fitting or calibration: another fold's detector may have
trained on this outer fold. Thresholds therefore use GT-domain calibration, not
candidate-TIoU calibration. Existing detector/OOF selection limitations remain.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from aicup.ir_hotspot_classifier import binary_metrics
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of
from aicup.ir_hotspot_crops import sha256_file, read_json_unique
from aicup.ir_pretrained_head import calibrate_threshold_exact
from scripts.ir_hotspot.compare_pretrained import fingerprint, pool_metrics, score_map, metrics_with_fixed_eo, write_json


PRIMARY = "baseline_preserving_promotions"
SECONDARY = "full_replacement_diagnostic"
MODEL_CONFIG = {"max_iter": 150, "learning_rate": .05, "max_leaf_nodes": 7,
                "min_samples_leaf": 40, "l2_regularization": 10.,
                "class_weight": "balanced", "early_stopping": False}


def calibrate_promotions(labels, scores, max_fpr=.001):
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not np.isin(y, (0, 1)).all():
        raise ValueError("Calibration needs aligned binary labels and scores")
    if not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError("Calibration scores must be finite probabilities")
    if not np.isfinite(max_fpr) or not 0 <= max_fpr < 1:
        raise ValueError("Invalid calibration FPR budget")
    positives, negatives = int(y.sum()), int((y == 0).sum())
    result = {"enabled": False, "threshold": None, "n": len(y), "positives": positives,
              "negatives": negatives, "max_fpr": float(max_fpr), "allowed_fp": int(np.floor(max_fpr * negatives)),
              "tp": 0, "fp": 0, "recall": 0., "precision": 0., "fpr": 0.,
              "selection": "maximize recall under empirical FPR budget; ties higher precision then threshold; require >=1 TP",
              "calibration_domain": "inner official GT polygons only; not candidate TIoU or an outer FPR guarantee"}
    if not positives or not negatives:
        return {**result, "reason": "calibration_requires_both_classes"}
    order = np.argsort(-s, kind="stable")
    sy, ss = y[order], s[order]
    ends = np.flatnonzero(np.r_[ss[:-1] != ss[1:], True])
    tp = np.cumsum(sy, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    eligible = (tp >= 1) & (fp <= result["allowed_fp"])
    if not eligible.any():
        return {**result, "reason": "no_calibration_true_positive_within_fpr_budget"}
    candidates = np.flatnonzero(eligible)
    precision, recall = tp / (ends + 1), tp / positives
    chosen = candidates[np.lexsort((ss[ends][candidates], precision[candidates], recall[candidates]))[-1]]
    return {**result, "enabled": True, "threshold": float(ss[ends][chosen]),
            "tp": int(tp[chosen]), "fp": int(fp[chosen]), "recall": float(recall[chosen]),
            "precision": float(precision[chosen]), "fpr": float(fp[chosen] / negatives), "reason": "eligible_calibration_threshold"}


def apply_policy(base, scores, policy, *, preserve_hotspots, unscorable=()):
    if not policy["enabled"]:
        changed = deepcopy(base)
    else:
        changed = apply_scores(base, scores, policy["threshold"])
        if preserve_hotspots:
            for key, objects in base.items():
                if modality_of(key) == "IR":
                    for index, obj in enumerate(objects):
                        if obj["label"] == "hotspot":
                            changed[key][index] = deepcopy(obj)
    for key, index in unscorable:
        if key in base:
            changed[key][index] = deepcopy(base[key][index])
    invariant = assert_preserved(base, changed)
    if preserve_hotspots and invariant["demoted"]:
        raise ValueError("Primary promotion policy demoted an existing hotspot")
    return changed


def load_thermal(features_root, name, competition_meta, competition):
    path, meta_path = features_root / f"{name}.npz", features_root / f"{name}.meta.json"
    meta = read_json_unique(meta_path)
    if not meta.get("complete") or sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Incomplete/modified thermal feature cache: {name}")
    source_name = "gt_crops.npz" if name == "gt" else "candidate_crops.npz"
    if meta["recipe"]["source_sha256"] != competition_meta["outputs"][source_name]["sha256"]:
        raise ValueError("Thermal features came from different source crops")
    with np.load(path, allow_pickle=False) as handle:
        data = {key: handle[key] for key in handle.files}
    x, ids = data["features"], data["ids"]
    if x.ndim != 2 or ids.ndim != 1 or len(x) != len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Invalid thermal feature rows/IDs")
    names = data["feature_names"]
    if names.ndim != 1 or len(names) != x.shape[1] or len(set(names.tolist())) != len(names):
        raise ValueError("Feature names must uniquely identify every feature column")
    valid = data.get("valid", np.ones(len(ids), dtype=bool))
    if valid.shape != (len(ids),) or valid.dtype != np.bool_ or not np.isfinite(x[valid]).all():
        raise ValueError("Invalid feature validity mask or nonfinite valid rows")
    data["valid"] = valid
    with np.load(competition / source_name, allow_pickle=False) as old:
        for field in old.files:
            if field != "images" and (field not in data or not np.array_equal(old[field], data[field])):
                raise ValueError(f"Thermal feature source alignment changed: {name}/{field}")
    return data, meta


def validate_recipes(gt_meta, candidate_meta, competition):
    """Reject mixed feature implementations and stale source/image provenance."""
    recipes = [{key: value for key, value in meta["recipe"].items() if key != "source_sha256"}
               for meta in (gt_meta, candidate_meta)]
    if recipes[0] != recipes[1] or gt_meta["fingerprint"] != candidate_meta["fingerprint"]:
        raise ValueError("GT and candidate thermal recipes/fingerprints differ")
    recipe = recipes[0]
    if fingerprint(recipe) != gt_meta["fingerprint"]:
        raise ValueError("Thermal recipe fingerprint is invalid")
    if recipe["confidence"] != .25 or recipe["source_manifest_sha256"] != sha256_file(competition / "metadata.json"):
        raise ValueError("Thermal source manifest/confidence differs")
    if recipe["image_hashes_sha256"] != sha256_file(competition / "source_image_hashes.json"):
        raise ValueError("Thermal source image hash manifest differs")
    expected_code = {"aicup/ir_thermal_features.py", "scripts/ir_hotspot/extract_thermal.py"}
    if set(recipe["code"]) != expected_code:
        raise ValueError("Thermal recipe must bind both feature and extractor code")
    for filename, digest in recipe["code"].items():
        if sha256_file(ROOT / filename) != digest:
            raise ValueError(f"Thermal feature code changed since extraction: {filename}")
    for filename in ("base_predictions.json", "ground_truth_raw.json"):
        if recipe["object_sources"].get(filename) != sha256_file(competition / filename):
            raise ValueError("Thermal object sources differ")
    return recipe


def run(args):
    previous = read_json_unique(args.reference)
    if sorted(f["outer_fold"] for f in previous["folds"]) != list(range(5)):
        raise ValueError("Exactly the same five outer folds are required")
    data = args.competition
    meta = read_json_unique(data / "metadata.json")
    if sha256_file(data / "metadata.json") != previous["competition_manifest_sha256"]:
        raise ValueError("Competition provenance differs from the reference")
    for name in ("gt_crops.npz", "candidate_crops.npz", "base_predictions.json", "ground_truth_raw.json", "excluded_crops.json", "source_image_hashes.json"):
        if sha256_file(data / name) != meta["outputs"][name]["sha256"]:
            raise ValueError(f"Competition source changed: {name}")
    gt, gm = load_thermal(args.features, "gt", meta, data)
    candidate, cm = load_thermal(args.features, "candidates", meta, data)
    feature_recipe = validate_recipes(gm, cm, data)
    if not np.array_equal(gt["feature_names"], candidate["feature_names"]):
        raise ValueError("GT and candidate feature columns differ")
    base_raw, truth = read_json_unique(data / "base_predictions.json"), read_json_unique(data / "ground_truth_raw.json")
    confidence = previous["protocol"]["detector_confidence"]
    if confidence != .25:
        raise ValueError("This predeclared comparison uses the unchanged .25 baseline")
    base, remap = {}, {}
    for key, objects in base_raw.items():
        base[key] = []
        for index, obj in enumerate(objects):
            if float(obj.get("score", 1.)) >= confidence:
                remap[(key, index)] = len(base[key])
                base[key].append(obj)
    invariant = assert_preserved(base, base)
    old_invariant = previous["pooled"]["official_only"]["preservation"]
    if any(invariant[k] != old_invariant[k] for k in ("geometry_sha256", "eo_sha256", "total_objects")):
        raise ValueError("Fixed geometry/EO differs from previous comparison")
    retained = np.array([(key, int(index)) in remap for key, index in zip(candidate["keys"], candidate["object_indices"])])
    selected = retained & candidate["valid"]
    keys = candidate["keys"][selected]
    indices = np.array([remap[(key, int(index))] for key, index in zip(keys, candidate["object_indices"][selected])])
    folds = candidate["folds"][selected]
    excluded = read_json_unique(data / "excluded_crops.json")
    excluded_ids = {(r["key"], r["object_index"]) for r in excluded if r["kind"] == "candidate"}
    excluded_ids.update((key, int(index)) for key, index in zip(candidate["keys"][retained & ~candidate["valid"]], candidate["object_indices"][retained & ~candidate["valid"]]))
    unscorable = [(key, remap[(key, index)]) for key, index in sorted(excluded_ids) if (key, index) in remap]
    config = {"schema": 1, "model": "HistGradientBoostingClassifier", "model_parameters": MODEL_CONFIG,
        "seed": args.seed, "threads": args.threads, "max_calibration_fpr": args.max_fpr,
        "features": {"gt": gm["output_sha256"], "candidates": cm["output_sha256"]},
        "feature_metadata": {"gt": sha256_file(args.features / "gt.meta.json"), "candidates": sha256_file(args.features / "candidates.meta.json")},
        "feature_recipe": feature_recipe, "feature_names": gt["feature_names"].tolist(),
        "feature_fingerprint": gm["fingerprint"],
        "reference_sha256": sha256_file(args.reference), "sklearn_version": sklearn.__version__,
        "code": {p: sha256_file(ROOT / p) for p in ("scripts/ir_hotspot/compare_thermal.py", "aicup/ir_thermal_features.py", "scripts/ir_hotspot/extract_thermal.py", "scripts/ir_hotspot/compare_pretrained.py", "aicup/modules.py", "aicup/ir_hotspot_crops.py")},
        "primary": PRIMARY, "secondary": SECONDARY, "detector_confidence": confidence}
    run_id = fingerprint(config)
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if config_path.exists() and read_json_unique(config_path)["run_fingerprint"] != run_id:
        raise ValueError("Data/code/protocol changed; choose a new output directory")
    write_json(config_path, {"run_fingerprint": run_id, "config": config})  # Before any model fit.
    for filename, checksum in config["code"].items():
        snapshot = args.out / "source_snapshot" / filename
        if snapshot.exists() and sha256_file(snapshot) != checksum:
            raise ValueError("Archived source code changed")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, snapshot)
    report = {"schema": 1, "run_fingerprint": run_id, "config": config, "preservation": invariant,
        "protocol": {"training": "GT features from training groups only; no candidate model outputs or labels used",
            "calibration": "GT-domain, inner fold only; not candidate-TIoU optimization",
            "upstream_leakage": "Global OOF candidates from other folds may originate from detectors trained on the current outer fold; forbidden for fitting/calibration",
            "primary": "Preserve every original hotspot, promote normal panels only with >=1 calibration TP and empirical GT FPR<=0.001",
            "secondary": "Full replacement exact GT-calibration F1 threshold; diagnostic, never selected on outer results",
            "outer": "All five original outer folds including the zero-hotspot fold; image list comes from provenance",
            "limitations": ["Detector best.pt selection used validation; these are reused development folds, not an untouched test",
                "GT vs candidate geometry/context distribution can still differ despite identical feature computation",
                "An empirical calibration FPR budget does not bound outer candidate FPR",
                "Thermal visual intensity is not radiometric temperature; all official training IR is grayscale",
                "No external data in this first feature/context ablation; no text or competition total score"],
            "deployment": "No automatic replacement or submission"}, "reference": previous["pooled"], "folds": []}
    for prior in previous["folds"]:
        outer, cal = prior["outer_fold"], prior["calibration_fold"]
        if outer == cal:
            raise ValueError("Calibration fold equals outer fold")
        masks = {"training_groups": (gt["folds"] != outer) & (gt["folds"] != cal),
                 "calibration_groups": gt["folds"] == cal, "validation_groups": gt["folds"] == outer}
        for field, mask in masks.items():
            if sorted(set(gt["groups"][mask].tolist())) != prior[field]:
                raise ValueError("Fold groups changed from reference")
        groups = [set(gt["groups"][mask].tolist()) for mask in masks.values()]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Training/calibration/outer group leakage")
        train, calibration, validation = [mask & gt["valid"] for mask in masks.values()]
        stems = set(next(row["val_stems"] for row in meta["fold_metadata"] if row["modality"] == "IR" and row["fold"] == outer))
        base_fold = {key: value for key, value in base.items() if Path(key).stem in stems}
        truth_fold = {key: truth[key] for key in base_fold}
        directory, done = args.out / f"fold{outer}", args.out / f"fold{outer}/report.json"
        if done.exists():
            row = read_json_unique(done)
            if row["run_fingerprint"] != run_id:
                raise ValueError("Fold result belongs to another run")
            for filename, checksum in row["artifacts"].items():
                if sha256_file(directory / filename) != checksum:
                    raise ValueError("Completed fold artifact changed")
            assert_preserved(base_fold, read_json_unique(directory / "predictions_primary.json"))
            report["folds"].append(row)
            print(f"Verified completed fold{outer}", flush=True)
            continue
        if set(gt["labels"][train].tolist()) != {0, 1}:
            raise ValueError("Training partition lost a binary class")
        print(f"fold{outer}: train={train.sum()} cal={calibration.sum()} outer={validation.sum()}", flush=True)
        started = time.perf_counter()
        model = HistGradientBoostingClassifier(**MODEL_CONFIG, random_state=args.seed + outer)
        with threadpool_limits(limits=args.threads):
            model.fit(gt["features"][train], gt["labels"][train])
            if model.classes_.tolist() != [0, 1]:
                raise ValueError("Unexpected classifier class order")
            cal_scores = model.predict_proba(gt["features"][calibration])[:, 1] if calibration.any() else np.empty(0)
            primary = calibrate_promotions(gt["labels"][calibration], cal_scores, args.max_fpr)
            if len(set(gt["labels"][calibration].tolist())) == 2:
                threshold, info = calibrate_threshold_exact(gt["labels"][calibration], cal_scores)
                secondary = {"enabled": True, "threshold": threshold, "calibration": info}
            else:
                secondary = {"enabled": False, "threshold": None, "reason": "calibration_requires_both_classes"}
            validation_scores = model.predict_proba(gt["features"][validation])[:, 1] if validation.any() else np.empty(0)
            candidate_mask = folds == outer
            probabilities = model.predict_proba(candidate["features"][selected][candidate_mask])[:, 1] if candidate_mask.any() else np.empty(0)
        scores = score_map(base_fold, keys[candidate_mask], indices[candidate_mask], probabilities, unscorable)
        eo = {key: value for key, value in base_fold.items() if modality_of(key) == "EO"}
        eo_metrics = localisation_metrics(eo, {key: truth_fold[key] for key in eo})
        row = {**{k: prior[k] for k in ("outer_fold", "calibration_fold", "training_groups", "calibration_groups", "validation_groups")},
               "run_fingerprint": run_id, "baseline": metrics_with_fixed_eo(base_fold, truth_fold, eo_metrics),
               "train_n": int(train.sum()), "calibration_n": int(calibration.sum()), "validation_n": int(validation.sum()),
               "validation_positives": int(gt["labels"][validation].sum()), "policies": {}}
        directory.mkdir(parents=True, exist_ok=True)
        for name, policy in ((PRIMARY, primary), (SECONDARY, secondary)):
            changed = apply_policy(base_fold, scores, policy, preserve_hotspots=name == PRIMARY, unscorable=unscorable)
            row["policies"][name] = {"calibration": policy, "metrics": metrics_with_fixed_eo(changed, truth_fold, eo_metrics),
                                      "preservation": assert_preserved(base_fold, changed)}
            if validation.any() and policy["enabled"]:
                row["policies"][name]["gt_classification_diagnostic"] = binary_metrics(gt["labels"][validation], validation_scores, policy["threshold"])
            if name == PRIMARY:
                write_json(directory / "predictions_primary.json", changed)
        joblib.dump(model, directory / "model.joblib", compress=3)
        np.savez_compressed(directory / "candidate_scores.npz", ids=candidate["ids"][selected][candidate_mask], scores=probabilities)
        np.savez_compressed(directory / "calibration_scores.npz", ids=gt["ids"][calibration], labels=gt["labels"][calibration], scores=cal_scores)
        row["artifacts"] = {name: sha256_file(directory / name) for name in ("model.joblib", "predictions_primary.json", "candidate_scores.npz", "calibration_scores.npz")}
        row["model_serialization"] = "joblib; locally produced trusted artifact, never load arbitrary external pickle"
        row["seconds"] = time.perf_counter() - started
        write_json(done, row)
        report["folds"].append(row)
        write_json(args.out / "comparison.partial.json", report)
        print(f"fold{outer} primary hotspot={row['policies'][PRIMARY]['metrics']['TIoU_hotspot']:.6f}", flush=True)
    report["pooled"] = {"fixed_detector": pool_metrics([row["baseline"] for row in report["folds"]]),
                        **{name: pool_metrics([row["policies"][name]["metrics"] for row in report["folds"]]) for name in (PRIMARY, SECONDARY)}}
    baseline, primary_metrics = report["pooled"]["fixed_detector"], report["pooled"][PRIMARY]
    report["primary_delta_hotspot"] = primary_metrics["TIoU_hotspot"] - baseline["TIoU_hotspot"]
    report["recommendation"] = "development_candidate_only" if report["primary_delta_hotspot"] > 0 and primary_metrics["F1_TIoU"] >= baseline["F1_TIoU"] else "do_not_replace"
    if any(abs(value["TIoU_crack"] - baseline["TIoU_crack"]) > 1e-12 for value in report["pooled"].values()):
        raise ValueError("EO crack metric changed")
    write_json(args.out / "comparison.json", report)
    print(json.dumps({"pooled": report["pooled"], "recommendation": report["recommendation"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "datasets/ir_hotspot_thermal/v1")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1/comparison.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/thermal_v3")
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-fpr", type=float, default=.001)
    args = parser.parse_args()
    if args.threads < 1 or args.max_fpr != .001:
        raise ValueError("This predeclared run requires positive threads and FPR budget .001")
    run(args)


if __name__ == "__main__":
    main()
