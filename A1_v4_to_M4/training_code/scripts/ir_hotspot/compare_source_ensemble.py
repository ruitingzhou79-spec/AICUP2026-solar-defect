"""Predeclared v5 source-generalization experiments on the fixed five outer folds.

Primary: calibrated inner-source voting, with every member excluding the outer
fold. Secondary: image-cluster random-weight bagging and relative-feature HGB.
No test_set data or leaderboard labels enter any fit, threshold, or evaluation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of
from aicup.ir_reclassification import calibrate_prior_weighted_f1, group_class_weights
from aicup.ir_source_ensemble import image_cluster_weights, relative_feature_indices, strict_majority_maps
from scripts.ir_hotspot.apply_reclassification import load_bundle
from scripts.ir_hotspot.compare_pretrained import fingerprint, metrics_with_fixed_eo, pool_metrics, score_map, write_json
from scripts.ir_hotspot.compare_thermal import load_thermal, validate_recipes

BASELINE = "tempered_prior_dedup"
PRIMARY = "nested_source_vote"
BAGGING = "image_cluster_bagging"
RELATIVE = "relative_thermal"
METHODS = (PRIMARY, BAGGING, RELATIVE)
PROTOCOL = {
    "primary": PRIMARY,
    "secondary": [BAGGING, RELATIVE],
    "outer": "All five original development folds, including the all-normal fold4",
    "primary_training": "For each outer k, use every other two-class fold c as inner calibration; train only folds other than k,c. No outer model from another fold may be reused.",
    "primary_aggregation": "Each head uses its own training-prior inner-F1 threshold and original label-only NMS; then strict majority floor(n/2)+1. Heads equal, never ranked by outer results.",
    "primary_single_class_calibration": "Omit folds without both labels from calibration eligibility only; retain these rows in legal training and their own outer evaluation",
    "bagging": "Five HGB heads on the original train/cal split. One Exp(1) weight per training frame, then normalize each group/class cell to its original sqrt-group mass. Average head probabilities first; recalibrate the average on original inner GT.",
    "relative": "Original split/weights/HGB; exclude fixed eleven absolute-intensity/chroma columns, retain all remaining relative/shape/context features. No claimed exact intensity invariance.",
    "weights": "sqrt group/class mass, equal total mass per class, unchanged unique raw training prior",
    "threshold": "unchanged calibrate_prior_weighted_f1; unique unweighted original training labels only",
    "candidate_use": "Own-outer candidates only for evaluation; fitting and threshold calibration use GT rows",
    "geometry_eo": "unchanged original .25 detector candidate geometry, object order, and entire EO branch",
    "gate": "primary pooled hotspot TIoU > v4 tempered and F1_TIoU >= v4 tempered",
    "limits": ["Repeated development folds, not an untouched benchmark", "Original detector used validation best.pt selection",
               "No text/overall score evaluated", "No test_set inference, threshold tuning, automatic deployment or upload",
               "Gray training/validation does not establish real pseudocolor improvement",
               "Nested protocol changes inner partitions while keeping outer folds fixed; secondary ablations keep old inner split",
               "Image-cluster weighted bagging is a project adaptation, not posterior uncertainty inference"],
}


def load_context(args):
    previous = read_json_unique(args.source / "comparison.json")
    saved = read_json_unique(args.source / "config.json")
    verification = read_json_unique(args.verification)
    identity = fingerprint(saved["config"])
    if saved["run_fingerprint"] != identity or previous["run_fingerprint"] != identity or previous["config"] != saved["config"]:
        raise ValueError("Source v4 configuration fingerprint differs")
    if verification["run_fingerprint"] != identity or verification["comparison_sha256"] != sha256_file(args.source / "comparison.json"):
        raise ValueError("Source comparison lacks matching independent verification")
    if not all(value is True for key, value in verification.items() if key.startswith("all_") or key == "source_snapshots_match"):
        raise ValueError("Source independent verification is incomplete")
    if sorted(row["outer_fold"] for row in previous["folds"]) != list(range(5)):
        raise ValueError("Expected all five source folds")
    for outer in range(5):
        # Reuse the strict existing identity checks, but do NOT reuse this head
        # for an outer fold other than its own or for a changed inner split.
        load_bundle(SimpleNamespace(model_dir=args.source / f"fold{outer}" / BASELINE,
                                    run_report=args.source / "comparison.json", method=BASELINE,
                                    threads=args.threads, batch=64, backbone_weights=None))
        report = previous["folds"][outer]["methods"][BASELINE]
        for name, digest in report["artifacts"].items():
            if sha256_file(args.source / f"fold{outer}" / BASELINE / name) != digest:
                raise ValueError("Baseline artifact changed")
    meta = read_json_unique(args.competition / "metadata.json")
    for name in ("base_predictions.json", "ground_truth_raw.json", "gt_crops.npz", "candidate_crops.npz", "excluded_crops.json"):
        if sha256_file(args.competition / name) != meta["outputs"][name]["sha256"]:
            raise ValueError(f"Competition artifact changed: {name}")
    gt, gm = load_thermal(args.features, "gt", meta, args.competition)
    candidate, cm = load_thermal(args.features, "candidates", meta, args.competition)
    recipe = validate_recipes(gm, cm, args.competition)
    source_features = previous["config"]["source_config"]
    if recipe != source_features["feature_recipe"] or gm["fingerprint"] != source_features["feature_fingerprint"]:
        raise ValueError("Feature recipe/provenance differs from the source v4 run")
    for name, metadata in (("gt", gm), ("candidates", cm)):
        if metadata["output_sha256"] != source_features["features"][name] or sha256_file(args.features / f"{name}.meta.json") != source_features["feature_metadata"][name]:
            raise ValueError("Feature cache/metadata differs from the source v4 run")
    if not np.array_equal(candidate["feature_names"], gt["feature_names"]):
        raise ValueError("Candidate and GT feature column order differs")
    if gt["feature_names"].tolist() != previous["config"]["source_config"]["feature_names"]:
        raise ValueError("Feature schema differs from v4")
    raw = read_json_unique(args.competition / "base_predictions.json")
    truth = read_json_unique(args.competition / "ground_truth_raw.json")
    base, remap = {}, {}
    for key, objects in raw.items():
        base[key] = []
        for index, obj in enumerate(objects):
            if float(obj.get("score", 1.)) >= .25:
                remap[(key, index)] = len(base[key])
                base[key].append(obj)
    preservation = assert_preserved(base, base)
    for key in ("geometry_sha256", "eo_sha256", "total_objects"):
        if preservation[key] != previous["preservation"][key]:
            raise ValueError("Baseline geometry/EO differs")
    retained = np.asarray([(key, int(index)) in remap for key, index in zip(candidate["keys"], candidate["object_indices"])])
    selected = retained & candidate["valid"]
    indices = np.asarray([remap[(key, int(index))] for key, index in zip(candidate["keys"][selected], candidate["object_indices"][selected])])
    excluded = {(row["key"], row["object_index"]) for row in read_json_unique(args.competition / "excluded_crops.json") if row["kind"] == "candidate"}
    excluded.update((key, int(index)) for key, index in zip(candidate["keys"][retained & ~candidate["valid"]], candidate["object_indices"][retained & ~candidate["valid"]]))
    protected = [(key, remap[(key, index)]) for key, index in sorted(excluded) if (key, index) in remap]
    return previous, gt, candidate, gm, cm, base, truth, selected, indices, protected, preservation


def partition(gt, outer, calibration):
    if outer == calibration:
        raise ValueError("Calibration cannot be outer")
    masks = {"training": gt["valid"] & (gt["folds"] != outer) & (gt["folds"] != calibration),
             "calibration": gt["valid"] & (gt["folds"] == calibration),
             "validation": gt["valid"] & (gt["folds"] == outer)}
    ids, groups, frames = [], [], []
    for mask in masks.values():
        ids.append(set(gt["ids"][mask].tolist()))
        groups.append(set(gt["groups"][mask].tolist()))
        frames.append(set(gt["stems"][mask].tolist()))
    if any(sets[i] & sets[j] for sets in (ids, groups, frames) for i in range(3) for j in range(i)):
        raise ValueError("Train/cal/outer IDs, sources or frames overlap")
    if any(set(gt["labels"][masks[name]].tolist()) != {0, 1} for name in ("training", "calibration")):
        raise ValueError("Training and calibration require both classes")
    info = {"outer_fold": outer, "calibration_fold": calibration,
            **{f"{name}_ids": gt["ids"][mask].tolist() for name, mask in masks.items()},
            **{f"{name}_groups": sorted(set(gt["groups"][mask].tolist())) for name, mask in masks.items()},
            "ids_groups_frames_disjoint": True}
    return masks, info


def fit_head(directory, gt, cand, candidate_mask, columns, masks, split, weights, weight_info, parameters, seed):
    directory.mkdir(parents=True, exist_ok=False)
    train, cal, val = (masks[name] for name in ("training", "calibration", "validation"))
    write_json(directory / "split.json", split)
    write_json(directory / "weights.json", weight_info)
    np.savez_compressed(directory / "training_weights.npz", ids=gt["ids"][train], weights=weights)
    model = HistGradientBoostingClassifier(**parameters, random_state=seed)
    model.fit(gt["features"][train][:, columns], gt["labels"][train], sample_weight=weights)
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected binary classes")
    scores = {
        "calibration": model.predict_proba(gt["features"][cal][:, columns])[:, 1],
        "candidate": model.predict_proba(cand["features"][candidate_mask][:, columns])[:, 1],
        "validation_gt": model.predict_proba(gt["features"][val][:, columns])[:, 1],
    }
    joblib.dump(model, directory / "model.joblib", compress=3)
    for name, values in scores.items():
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Model emitted invalid probabilities")
        ids = cand["ids"][candidate_mask] if name == "candidate" else gt["ids"][cal if name == "calibration" else val]
        np.savez_compressed(directory / f"{name}_scores.npz", ids=ids, scores=values)
    info = {"seed": seed, "parameters": parameters, "feature_indices": columns.tolist(),
            "feature_names": gt["feature_names"][columns].tolist(), "split": split,
            "artifacts": {name: sha256_file(directory / name) for name in ("model.joblib", "split.json", "weights.json", "training_weights.npz",
                                                                          "calibration_scores.npz", "candidate_scores.npz", "validation_gt_scores.npz")}}
    write_json(directory / "fit.json", info)
    return scores, info


def calibrate_and_decide(directory, scores, gt, masks, base, keys, indices, protected):
    train, cal = masks["training"], masks["calibration"]
    threshold, calibration = calibrate_prior_weighted_f1(gt["labels"][cal], scores["calibration"], gt["labels"][train],
                                                       training_ids=gt["ids"][train], calibration_ids=gt["ids"][cal])
    mapping = score_map(base, keys, indices, scores["candidate"], protected)
    decisions, dedup = deduplicate_decisions(base, mapping, threshold, protected=protected)
    info = {"threshold": threshold, "calibration": calibration, "deduplication": dedup}
    write_json(directory / "calibration.json", info)
    write_json(directory / "decisions.json", decisions)
    return decisions, info


def run(args):
    if args.threads < 1:
        raise ValueError("Threads must be positive")
    if args.out.exists():
        raise FileExistsError("Use a new output directory; no mixed-version resume")
    context = load_context(args)
    previous, gt, cand, gm, cm, base, truth, selected, indices, protected_all, preservation = context
    if args.seed != previous["config"]["seed"]:
        raise ValueError("Use the original v4 seed for exact baseline reproduction")
    names = gt["feature_names"].tolist()
    relative = np.asarray(relative_feature_indices(names), dtype=np.int64)
    all_columns = np.arange(len(names))
    # Fix every candidate method and every nested calibration membership before
    # any v5 outer predictions, thresholds or results are produced.
    schedule = {}
    for outer in range(5):
        schedule[str(outer)] = [cal for cal in range(5) if cal != outer
                               and set(gt["labels"][gt["valid"] & (gt["folds"] == cal)].tolist()) == {0, 1}]
        if len(schedule[str(outer)]) < 2:
            raise ValueError("At least two legal source-calibration heads are required")
    code_paths = sorted(set(previous["config"]["code"]) | {
        "scripts/ir_hotspot/compare_source_ensemble.py", "aicup/ir_source_ensemble.py",
        "scripts/ir_hotspot/apply_reclassification.py", "scripts/ir_hotspot/apply_classifier.py"})
    config = {"schema": 1, "seed": args.seed, "threads": args.threads, "protocol": PROTOCOL,
              "source_run_fingerprint": previous["run_fingerprint"], "source_comparison_sha256": sha256_file(args.source / "comparison.json"),
              "source_verification_sha256": sha256_file(args.verification), "feature_names": names,
              "relative_feature_indices": relative.tolist(), "relative_feature_names": gt["feature_names"][relative].tolist(),
              "nested_calibration_folds": schedule, "bagging_heads": 5,
              "parameters": previous["config"]["secondary_model_parameters"],
              "weights": {"power": .5, "bagging_draw": "np.default_rng(seed).exponential(1) per sorted unique training stem",
                          "bagging_normalization": "each group/class cell restored to original sqrt-group/class mass",
                          "nested_seed": "base_seed+outer", "bagging_seed": "base_seed+10000+100*outer+member"},
              "features": {"gt": gm["output_sha256"], "candidates": cm["output_sha256"]},
              "competition_manifest_sha256": sha256_file(args.competition / "metadata.json"),
              "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
              "code": {name: sha256_file(ROOT / name) for name in code_paths}}
    identity = fingerprint(config)
    args.out.mkdir(parents=True)
    write_json(args.out / "config.json", {"run_fingerprint": identity, "config": config})
    for name in code_paths:
        target = args.out / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    report = {"schema": 1, "run_fingerprint": identity, "config": config, "preservation": preservation,
              "reference": previous["pooled"][BASELINE], "folds": []}
    for prior in previous["folds"]:
        outer = prior["outer_fold"]
        started = time.perf_counter()
        directory = args.out / f"fold{outer}"
        directory.mkdir()
        baseline_preds = read_json_unique(args.source / f"fold{outer}" / BASELINE / "predictions.json")
        base_fold = {key: objects for key, objects in base.items() if key in baseline_preds}
        truth_fold = {key: truth[key] for key in base_fold}
        candidate_mask = selected & (cand["folds"] == outer)
        outer_selected = cand["folds"][selected] == outer
        keys, local_indices = cand["keys"][candidate_mask], indices[outer_selected]
        protected = [(key, index) for key, index in protected_all if key in base_fold]
        original_masks, original_split = partition(gt, outer, prior["calibration_fold"])
        for name in ("training", "calibration", "validation"):
            if original_split[f"{name}_groups"] != prior[f"{name}_groups"]:
                raise ValueError("Original inner split changed")
        assert_preserved(base_fold, baseline_preds)
        eo = {key: objects for key, objects in base_fold.items() if modality_of(key) == "EO"}
        eo_metrics = localisation_metrics(eo, {key: truth_fold[key] for key in eo})
        row = {"outer_fold": outer, "original_calibration_fold": prior["calibration_fold"],
               "validation_groups": prior["validation_groups"], "validation_ids": gt["ids"][original_masks["validation"]].tolist(),
               "candidate_ids": cand["ids"][candidate_mask].tolist(), "protected_objects": protected,
               "baseline": prior["methods"][BASELINE]["metrics"], "methods": {}}
        with threadpool_limits(limits=args.threads):
            # Primary ensemble: each constituent excludes the outer fold from
            # BOTH fitting and calibration; no pre-existing other-outer head.
            primary_dir = directory / PRIMARY
            primary_dir.mkdir()
            decisions, head_reports = [], []
            for calibration_fold in schedule[str(outer)]:
                masks, split = partition(gt, outer, calibration_fold)
                train = masks["training"]
                weights, weight_info = group_class_weights(gt["labels"][train], gt["groups"][train], power=.5)
                head_dir = primary_dir / f"cal{calibration_fold}"
                print(f"outer{outer} nested cal{calibration_fold}: train={int(train.sum())}", flush=True)
                scores, fit_info = fit_head(head_dir, gt, cand, candidate_mask, all_columns, masks, split,
                                            weights, weight_info, config["parameters"], args.seed+outer)
                decision, calibration_info = calibrate_and_decide(head_dir, scores, gt, masks, base_fold, keys, local_indices, protected)
                # The original v4 head must reproduce exactly when its original
                # training/calibration split is encountered in this ensemble.
                if calibration_fold == prior["calibration_fold"]:
                    old_dir = args.source / f"fold{outer}" / BASELINE
                    for name in ("calibration", "candidate"):
                        with np.load(old_dir / f"{name}_scores.npz", allow_pickle=False) as old:
                            expected_ids = gt["ids"][masks["calibration"]] if name == "calibration" else cand["ids"][candidate_mask]
                            if not np.array_equal(old["ids"], expected_ids):
                                raise ValueError("Original tempered score IDs/order differ")
                            if name == "calibration" and not np.array_equal(old["labels"], gt["labels"][masks["calibration"]]):
                                raise ValueError("Original tempered calibration labels differ")
                            if not np.allclose(scores[name], old["scores"], rtol=1e-12, atol=1e-12):
                                raise ValueError("Original tempered model did not reproduce under its original split")
                    if calibration_info["threshold"] != prior["methods"][BASELINE]["threshold"]:
                        raise ValueError("Original tempered threshold differs")
                decisions.append(decision)
                head_reports.append({"directory": f"cal{calibration_fold}", "fit": fit_info, **calibration_info})
            primary_predictions, vote_counts, vote_info = strict_majority_maps(base_fold, decisions)
            write_json(primary_dir / "votes.json", vote_counts)
            row["methods"][PRIMARY] = {"heads": head_reports, "aggregation": vote_info}

            secondary_predictions = {}
            train = original_masks["training"]
            for method in (BAGGING, RELATIVE):
                method_dir = directory / method
                method_dir.mkdir()
                head_scores, fits = [], []
                for member in range(5 if method == BAGGING else 1):
                    seed = args.seed+10000+100*outer+member if method == BAGGING else args.seed+outer
                    if method == BAGGING:
                        weights, weight_info = image_cluster_weights(gt["labels"][train], gt["groups"][train],
                                                                     gt["stems"][train], gt["ids"][train], seed=seed, power=.5)
                    else:
                        weights, weight_info = group_class_weights(gt["labels"][train], gt["groups"][train], power=.5)
                    print(f"outer{outer} {method} member{member}", flush=True)
                    scores, fit_info = fit_head(method_dir / f"head{member}", gt, cand, candidate_mask,
                                                all_columns if method == BAGGING else relative, original_masks, original_split,
                                                weights, weight_info, config["parameters"], seed)
                    head_scores.append(scores)
                    fits.append(fit_info)
                mean_scores = {name: np.mean(np.stack([scores[name] for scores in head_scores]), axis=0) for name in head_scores[0]}
                for name, values in mean_scores.items():
                    ids = cand["ids"][candidate_mask] if name == "candidate" else gt["ids"][original_masks["calibration" if name == "calibration" else "validation"]]
                    np.savez_compressed(method_dir / f"{name}_scores.npz", ids=ids, scores=values)
                decision, calibration_info = calibrate_and_decide(method_dir, mean_scores, gt, original_masks, base_fold, keys, local_indices, protected)
                secondary_predictions[method] = apply_scores(base_fold, decision, .5)
                row["methods"][method] = {"heads": fits, "aggregation": "arithmetic mean of same-split HGB probabilities before calibration" if method == BAGGING else "single HGB on fixed relative feature subset", **calibration_info}
        predictions = {PRIMARY: primary_predictions, **secondary_predictions}
        for method in METHODS:
            pred = predictions[method]
            if any(pred[key][index] != base_fold[key][index] for key, index in protected):
                raise ValueError("Protected object changed")
            method_dir = directory / method
            write_json(method_dir / "predictions.json", pred)
            row["methods"][method].update({"method": method, "outer_fold": outer, "run_fingerprint": identity,
                                          "preservation": assert_preserved(base_fold, pred),
                                          "metrics": metrics_with_fixed_eo(pred, truth_fold, eo_metrics)})
            write_json(method_dir / "report.json", row["methods"][method])
        row["seconds"] = time.perf_counter()-started
        row["artifacts"] = {str(path.relative_to(directory)).replace("\\", "/"): sha256_file(path)
                            for path in sorted(directory.rglob("*")) if path.is_file()}
        write_json(directory / "report.json", row)
        report["folds"].append(row)
        write_json(args.out / "comparison.partial.json", report)
        print(f"outer{outer} complete: " + ", ".join(f"{method}={row['methods'][method]['metrics']['TIoU_hotspot']:.6f}" for method in METHODS), flush=True)
    report["pooled"] = {BASELINE: pool_metrics([row["baseline"] for row in report["folds"]]),
                        **{method: pool_metrics([row["methods"][method]["metrics"] for row in report["folds"]]) for method in METHODS}}
    for key in ("TIoU_hotspot", "TIoU_crack", "TIoU_solar_panel", "F1_TIoU"):
        if not np.isclose(report["pooled"][BASELINE][key], report["reference"][key], rtol=1e-12, atol=1e-12):
            raise ValueError("Baseline pooled reference differs")
    for values in report["pooled"].values():
        if values["TIoU_crack"] != report["reference"]["TIoU_crack"]:
            raise ValueError("EO crack metric changed")
    primary, reference = report["pooled"][PRIMARY], report["reference"]
    report["gate"] = {"method": PRIMARY, "passed": bool(primary["TIoU_hotspot"] > reference["TIoU_hotspot"] and primary["F1_TIoU"] >= reference["F1_TIoU"]),
                      "rule": PROTOCOL["gate"], "automatic_deployment": False}
    if any(sha256_file(ROOT / name) != digest for name, digest in config["code"].items()):
        raise ValueError("Experiment code changed during execution")
    write_json(args.out / "comparison.json", report)
    print(json.dumps({"pooled": report["pooled"], "gate": report["gate"]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4_audit/v4_independent_verification.json")
    parser.add_argument("--features", type=Path, default=ROOT / "datasets/ir_hotspot_thermal/v1")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5")
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
