"""Predeclared v4 full IR reclassification on the unchanged five development folds.

Primary reuses v3 HGB scores with training-prior-weighted inner GT calibration
and fixed label-only duplicate suppression. The ablation omits suppression;
the secondary fits square-root-tempered group/class weights. No outer result
selects the primary, threshold, prior, model parameters or suppression rule.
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
from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_dedup import deduplicate_decisions, IOU_THRESHOLD
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of
from aicup.ir_reclassification import calibrate_prior_weighted_f1, group_class_weights
from scripts.ir_hotspot.compare_pretrained import fingerprint, metrics_with_fixed_eo, pool_metrics, score_map, write_json
from scripts.ir_hotspot.compare_thermal import MODEL_CONFIG, SECONDARY as V3_FULL, load_thermal, validate_recipes

PRIMARY = "v3_prior_dedup"
ABLATION = "v3_prior_only"
SECONDARY = "tempered_prior_dedup"
SIMPLESHOT = "simpleshot_prior_dedup"
EPISODIC = "episodic_proto_prior_dedup"
FEWSHOT_METHODS = {SIMPLESHOT: "simpleshot", EPISODIC: "episodic_proto"}
METHODS = (PRIMARY, ABLATION, SECONDARY, SIMPLESHOT, EPISODIC)
PROTOCOL = {
    "primary": PRIMARY, "ablation": ABLATION, "secondary": SECONDARY,
    "hypothesis": "Transport inner GT TPR/FPR to raw training prevalence, then suppress overlapping hotspot decisions while preserving every polygon",
    "prior": "(unique raw training GT positives+1)/(unique raw training GT count+2), before weighting or augmentation",
    "threshold": "all distinct inner GT scores; maximize prior-weighted F1, weighted precision, then higher threshold",
    "dedup": "GT-free label-only greedy suppression for polygon IoU>.5; classifier score, detector score, index tie order",
    "secondary_weights": "Each class has N/2 mass; group/class cell mass proportional to sqrt(n_gc); class_weight=None",
    "fewshot": "Predeclared SimpleShot and episodic prototype heads; train-only normalization/projection/support on the same three folds, same prior and label-only suppression",
    "fewshot_claim": "All legal training panels define final prototypes; this is few-shot-inspired training, not a strict five-shot outer evaluation",
    "candidate_use": "Outer candidates only for evaluation; no global OOF candidates from other folds used for fitting/calibration",
    "evaluation": "same five development folds including the zero-hotspot fold; fixed confidence .25 geometry and EO",
    "gate": "primary hotspot TIoU strictly exceeds v3 full replacement and F1_TIoU does not decrease; never choose the best outer method",
    "limitations": ["Prior transport assumes class-conditional score behavior transfers; site and anomaly subtype shift remain",
                    "GT calibration is not candidate-TIoU calibration",
                    "Existing detector best.pt selection used its validation fold; this is a reused development benchmark",
                    "No text score, leaderboard total, automatic deployment or submission"],
}


def train_fewshot(*args, **kwargs):
    from aicup.ir_fewshot import fit_fewshot
    return fit_fewshot(*args, **kwargs)


def load_mobile_features(root, name, thermal, thermal_meta, original_checksum):
    path, meta_path = root / f"{name}.npz", root / f"{name}.meta.json"
    metadata = read_json_unique(meta_path)
    if not metadata.get("complete") or sha256_file(path) != metadata["output_sha256"]:
        raise ValueError("Incomplete or modified few-shot Mobile feature artifact")
    recipe = metadata["recipe"]
    if recipe["thermal_source_sha256"] != thermal_meta["output_sha256"] or recipe["source_sha256"] != original_checksum:
        raise ValueError("Few-shot Mobile features came from different thermal/source rows")
    common = {key: value for key, value in recipe.items() if key not in ("thermal_source_sha256", "source_sha256")}
    if metadata["fingerprint"] != fingerprint(common):
        raise ValueError("Invalid few-shot Mobile recipe fingerprint")
    tr = thermal_meta["recipe"]
    if (recipe["source_manifest_sha256"] != tr["source_manifest_sha256"]
            or recipe["source_image_hashes_sha256"] != tr["image_hashes_sha256"]
            or recipe["thermal_recipe_fingerprint"] != thermal_meta["fingerprint"]
            or recipe["crop_recipe"] != tr["feature_recipe"]):
        raise ValueError("Few-shot Mobile source image/crop recipe differs from thermal features")
    with np.load(path, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    matrix = arrays["features"]
    if matrix.shape != (len(thermal["ids"]), 576) or not np.isfinite(matrix).all():
        raise ValueError("Few-shot Mobile features require aligned finite 576D rows")
    for field, expected in thermal.items():
        if field not in ("features", "feature_names") and (field not in arrays or not np.array_equal(arrays[field], expected)):
            raise ValueError(f"Few-shot Mobile row alignment differs: {name}/{field}")
    if not isinstance(recipe.get("encoder"), dict) or recipe["encoder"].get("feature_dim") != 576:
        raise ValueError("Few-shot Mobile encoder identity is missing or incompatible")
    required_code = {"scripts/ir_hotspot/extract_fewshot_embeddings.py", "aicup/ir_pretrained.py", "aicup/ir_thermal_features.py", "aicup/ir_hotspot_crops.py", "aicup/modules.py"}
    if set(recipe.get("code", {})) != required_code:
        raise ValueError("Few-shot Mobile recipe must bind all extraction dependencies")
    for filename, checksum in recipe["code"].items():
        if sha256_file(ROOT / filename) != checksum:
            raise ValueError("Few-shot Mobile extraction code changed")
    return matrix, metadata


def load_scores(path, expected_ids, *, expected_labels=None):
    with np.load(path, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    ids, scores = arrays["ids"], arrays["scores"]
    if not np.array_equal(ids, expected_ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Saved score IDs differ from the exact original row order")
    if scores.shape != (len(ids),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Saved scores must be aligned finite probabilities")
    if expected_labels is not None and not np.array_equal(arrays.get("labels"), expected_labels):
        raise ValueError("Saved calibration labels differ from original GT rows")
    return scores


def apply_method(base, scores, threshold, *, dedup, protected):
    if dedup:
        decisions, audit = deduplicate_decisions(base, scores, threshold, protected=protected)
        changed = apply_scores(base, decisions, .5)
    else:
        changed = apply_scores(base, scores, threshold)
        audit = {"enabled": False, "suppressed_count": 0, "policy": "predeclared no-dedup ablation"}
    for key, index in protected:
        changed[key][index] = deepcopy(base[key][index])
    assert_preserved(base, changed)
    return changed, audit


def verify_source_run(args):
    report = read_json_unique(args.source / "comparison.json")
    saved = read_json_unique(args.source / "config.json")
    identity = fingerprint(saved["config"])
    if saved["run_fingerprint"] != identity or report["run_fingerprint"] != identity or report["config"] != saved["config"]:
        raise ValueError("Source v3 configuration/fingerprint mismatch")
    if sorted(row["outer_fold"] for row in report["folds"]) != list(range(5)):
        raise ValueError("Exactly the same five source outer folds are required")
    config = saved["config"]
    if config["detector_confidence"] != .25 or config["model_parameters"] != MODEL_CONFIG or config["seed"] != args.seed:
        raise ValueError("Source v3 training protocol differs")
    if config["sklearn_version"] != sklearn.__version__:
        raise ValueError("Source and current sklearn versions differ")
    for filename, checksum in config["code"].items():
        if sha256_file(ROOT / filename) != checksum or sha256_file(args.source / "source_snapshot" / filename) != checksum:
            raise ValueError(f"Source v3 code changed: {filename}")
    for row in report["folds"]:
        directory = args.source / f"fold{row['outer_fold']}"
        if read_json_unique(directory / "report.json") != row or row["run_fingerprint"] != identity:
            raise ValueError("Source fold report is not bound to its comparison")
        for filename, checksum in row["artifacts"].items():
            if sha256_file(directory / filename) != checksum:
                raise ValueError(f"Source fold artifact changed: {directory.name}/{filename}")
    return report


def run(args):
    if args.threads < 1 or args.seed != 20261111 or IOU_THRESHOLD != .5:
        raise ValueError("Use the predeclared seed, suppression threshold and positive CPU thread count")
    previous = verify_source_run(args)
    source_config = previous["config"]
    meta = read_json_unique(args.competition / "metadata.json")
    if sha256_file(args.competition / "metadata.json") != source_config["feature_recipe"]["source_manifest_sha256"]:
        raise ValueError("Competition manifest differs from v3")
    for name in ("gt_crops.npz", "candidate_crops.npz", "base_predictions.json", "ground_truth_raw.json", "excluded_crops.json", "source_image_hashes.json"):
        if sha256_file(args.competition / name) != meta["outputs"][name]["sha256"]:
            raise ValueError(f"Competition source changed: {name}")
    gt, gm = load_thermal(args.features, "gt", meta, args.competition)
    candidate, cm = load_thermal(args.features, "candidates", meta, args.competition)
    recipe = validate_recipes(gm, cm, args.competition)
    if recipe != source_config["feature_recipe"] or gm["fingerprint"] != source_config["feature_fingerprint"]:
        raise ValueError("Feature recipe differs from v3")
    for name, metadata in (("gt", gm), ("candidates", cm)):
        if metadata["output_sha256"] != source_config["features"][name] or sha256_file(args.features / f"{name}.meta.json") != source_config["feature_metadata"][name]:
            raise ValueError("Feature artifacts differ from v3")
    if gt["feature_names"].tolist() != source_config["feature_names"] or not np.array_equal(gt["feature_names"], candidate["feature_names"]):
        raise ValueError("Feature column order differs from v3")
    mobile_gt, mobile_gm = load_mobile_features(args.mobile_features, "gt", gt, gm, meta["outputs"]["gt_crops.npz"]["sha256"])
    mobile_candidate, mobile_cm = load_mobile_features(args.mobile_features, "candidates", candidate, cm, meta["outputs"]["candidate_crops.npz"]["sha256"])
    shared_mobile_recipes = [{k: v for k, v in m["recipe"].items() if k not in ("thermal_source_sha256", "source_sha256")}
                            for m in (mobile_gm, mobile_cm)]
    if shared_mobile_recipes[0] != shared_mobile_recipes[1]:
        raise ValueError("GT/candidate few-shot Mobile encoder/extraction recipes differ")
    raw, truth = read_json_unique(args.competition / "base_predictions.json"), read_json_unique(args.competition / "ground_truth_raw.json")
    base, remap = {}, {}
    for key, objects in raw.items():
        base[key] = []
        for index, obj in enumerate(objects):
            if float(obj.get("score", 1.)) >= .25:
                remap[(key, index)] = len(base[key])
                base[key].append(obj)
    invariant = assert_preserved(base, base)
    if any(invariant[k] != previous["preservation"][k] for k in ("geometry_sha256", "eo_sha256", "total_objects")):
        raise ValueError("Fixed geometry/EO differs from v3")
    retained = np.array([(key, int(index)) in remap for key, index in zip(candidate["keys"], candidate["object_indices"])])
    selected = retained & candidate["valid"]
    indices = np.array([remap[(key, int(index))] for key, index in zip(candidate["keys"][selected], candidate["object_indices"][selected])])
    excluded = {(row["key"], row["object_index"]) for row in read_json_unique(args.competition / "excluded_crops.json") if row["kind"] == "candidate"}
    excluded.update((key, int(index)) for key, index in zip(candidate["keys"][retained & ~candidate["valid"]], candidate["object_indices"][retained & ~candidate["valid"]]))
    protected_all = [(key, remap[(key, index)]) for key, index in sorted(excluded) if (key, index) in remap]
    code_paths = sorted(set(source_config["code"]) | set(mobile_gm["recipe"].get("code", {})) | {"scripts/ir_hotspot/compare_reclassification.py", "aicup/ir_reclassification.py", "aicup/ir_fewshot.py", "aicup/ir_hotspot_dedup.py", "aicup/ir_hotspot_eval.py", "aicup/official_eval.py"})
    config = {"schema": 1, "seed": args.seed, "threads": args.threads, "protocol": PROTOCOL,
              "source_run_fingerprint": previous["run_fingerprint"], "source_comparison_sha256": sha256_file(args.source / "comparison.json"),
              "source_config_sha256": sha256_file(args.source / "config.json"), "source_config": source_config,
              "source_folds": {str(row["outer_fold"]): row["artifacts"] for row in previous["folds"]},
              "secondary_model_parameters": {**MODEL_CONFIG, "class_weight": None}, "group_weight_power": .5,
              "fewshot": {"methods": FEWSHOT_METHODS, "steps": 400, "temperature": .1, "shot": 5,
                          "projection_dim": 64, "mobile_dim": 576, "thermal_dim": gt["features"].shape[1],
                          "projection_bias": False, "threads": 4,
                          "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .01},
                          "normalization": {"mobile": "training mean then row L2", "thermal": "training mean/std then clip [-10,10] and row L2", "block_scale": "1/sqrt(2)", "epsilon": 1e-12},
                          "episode": {"support": "5 rows per class from one eligible group", "query": "up to8 positives and8 normals from a different positive group, plus up to8 normals from a uniformly sampled normal group", "disjoint": "support/query IDs and frames; positive support/query groups", "loss": "equal mean loss per class"},
                          "final_prototypes": "all legal training supports, arithmetic mean per class",
                          "training": "three training folds only; train-only normalization, episode sampling, projection and final supports"},
              "mobile_features": {name: {"output_sha256": m["output_sha256"], "meta_sha256": sha256_file(args.mobile_features / f"{name}.meta.json"), "recipe": m["recipe"]}
                                  for name, m in (("gt", mobile_gm), ("candidates", mobile_cm))},
              "sklearn_version": sklearn.__version__, "numpy_version": np.__version__, "joblib_version": joblib.__version__,
              "code": {filename: sha256_file(ROOT / filename) for filename in code_paths}}
    identity = fingerprint(config)
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if config_path.exists() and read_json_unique(config_path)["run_fingerprint"] != identity:
        raise ValueError("Data/code/protocol changed; choose a new v4 output directory")
    write_json(config_path, {"run_fingerprint": identity, "config": config})
    for filename, checksum in config["code"].items():
        destination = args.out / "source_snapshot" / filename
        if destination.exists() and sha256_file(destination) != checksum:
            raise ValueError("Archived v4 source changed")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, destination)
    report = {"schema": 1, "run_fingerprint": identity, "config": config, "preservation": invariant,
              "protocol": PROTOCOL, "reference": {"fixed_detector": previous["pooled"]["fixed_detector"], "v3_full_replacement": previous["pooled"][V3_FULL]}, "folds": []}
    for prior in previous["folds"]:
        outer, calibration_fold = prior["outer_fold"], prior["calibration_fold"]
        if outer == calibration_fold:
            raise ValueError("Outer fold cannot be its own calibration fold")
        raw_masks = {"training": (gt["folds"] != outer) & (gt["folds"] != calibration_fold),
                     "calibration": gt["folds"] == calibration_fold, "validation": gt["folds"] == outer}
        group_sets = []
        for name, mask in raw_masks.items():
            groups = sorted(set(gt["groups"][mask].tolist()))
            if groups != prior[f"{name}_groups"]:
                raise ValueError("Training/calibration/outer groups differ from v3")
            group_sets.append(set(groups))
        if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i)):
            raise ValueError("Group leakage among partitions")
        train, calibration, validation = [mask & gt["valid"] for mask in raw_masks.values()]
        candidate_mask = candidate["folds"][selected] == outer
        candidate_ids = candidate["ids"][selected][candidate_mask]
        selected_keys = candidate["keys"][selected][candidate_mask]
        source_directory = args.source / f"fold{outer}"
        old_cal = load_scores(source_directory / "calibration_scores.npz", gt["ids"][calibration], expected_labels=gt["labels"][calibration])
        old_candidate = load_scores(source_directory / "candidate_scores.npz", candidate_ids)
        stems = set(next(row["val_stems"] for row in meta["fold_metadata"] if row["modality"] == "IR" and row["fold"] == outer))
        base_fold = {key: value for key, value in base.items() if Path(key).stem in stems}
        truth_fold = {key: truth[key] for key in base_fold}
        protected = [(key, index) for key, index in protected_all if key in base_fold]
        directory = args.out / f"fold{outer}"
        done = directory / "report.json"
        if done.exists():
            row = read_json_unique(done)
            if row["run_fingerprint"] != identity:
                raise ValueError("Completed fold belongs to another v4 run")
            for filename, checksum in row["artifacts"].items():
                if sha256_file(directory / filename) != checksum:
                    raise ValueError("Completed v4 fold artifact changed")
            for method in METHODS:
                assert_preserved(base_fold, read_json_unique(directory / method / "predictions.json"))
            report["folds"].append(row)
            print(f"Verified completed fold{outer}", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        split = {"outer_fold": outer, "calibration_fold": calibration_fold,
                 **{f"{name}_ids": gt["ids"][mask & gt["valid"]].tolist() for name, mask in raw_masks.items()},
                 "candidate_ids": candidate_ids.tolist(), "feature_source": "GT rows for fit/calibration; outer candidates only for inference",
                 "protected_objects": [[key, index] for key, index in protected]}
        write_json(directory / "splits.json", split)  # All membership is frozen before fitting.
        weights, weight_info = group_class_weights(gt["labels"][train], gt["groups"][train], power=.5)
        old_model = joblib.load(source_directory / "model.joblib")  # Hash verified in verify_source_run.
        expected_parameters = {**MODEL_CONFIG, "random_state": args.seed + outer}
        if not isinstance(old_model, HistGradientBoostingClassifier) or old_model.classes_.tolist() != [0, 1] or old_model.n_features_in_ != gt["features"].shape[1] or any(old_model.get_params().get(k) != v for k, v in expected_parameters.items()):
            raise ValueError("Source HGB parameters/feature schema differ")
        eo = {key: objects for key, objects in base_fold.items() if modality_of(key) == "EO"}
        eo_metrics = localisation_metrics(eo, {key: truth_fold[key] for key in eo})
        row = {**{key: prior[key] for key in ("outer_fold", "calibration_fold", "training_groups", "calibration_groups", "validation_groups")},
               "run_fingerprint": identity, "baseline": prior["baseline"], "v3_full_replacement": prior["policies"][V3_FULL]["metrics"],
               "train_n": int(train.sum()), "calibration_n": int(calibration.sum()), "validation_n": int(validation.sum()),
               "validation_positives": int(gt["labels"][validation].sum()), "methods": {}}
        started = time.perf_counter()
        print(f"fold{outer}: fixed v3 reuse + tempered/few-shot fits, train={train.sum()} cal={calibration.sum()}", flush=True)
        with threadpool_limits(limits=args.threads):
            old_validation = old_model.predict_proba(gt["features"][validation])[:, 1] if validation.any() else np.empty(0)
            new_model = HistGradientBoostingClassifier(**config["secondary_model_parameters"], random_state=args.seed+outer)
            new_model.fit(gt["features"][train], gt["labels"][train], sample_weight=weights)
            if new_model.classes_.tolist() != [0, 1]:
                raise ValueError("Unexpected secondary classifier class order")
            new_cal = new_model.predict_proba(gt["features"][calibration])[:, 1]
            new_candidate = new_model.predict_proba(candidate["features"][selected][candidate_mask])[:, 1] if candidate_mask.any() else np.empty(0)
            new_validation = new_model.predict_proba(gt["features"][validation])[:, 1] if validation.any() else np.empty(0)
        fewshot = {}
        stems = np.asarray([Path(key).stem for key in gt["keys"]])
        with threadpool_limits(limits=args.threads):
            for method, kind in FEWSHOT_METHODS.items():
                print(f"fold{outer}: fitting {kind} on training GT only", flush=True)
                head, fit_info = train_fewshot(mobile_gt[train], gt["features"][train], gt["labels"][train],
                    gt["groups"][train], stems[train], gt["ids"][train], method=kind, seed=args.seed+outer, steps=400)
                fewshot[method] = (head, fit_info, head.predict_proba(mobile_gt[calibration], gt["features"][calibration]),
                                  head.predict_proba(mobile_candidate[selected][candidate_mask], candidate["features"][selected][candidate_mask]),
                                  head.predict_proba(mobile_gt[validation], gt["features"][validation]) if validation.any() else np.empty(0))
        for method in METHODS:
            reuse = method in (PRIMARY, ABLATION)
            is_fewshot = method in FEWSHOT_METHODS
            if is_fewshot:
                head, fit_info, cal_scores, probabilities, val_scores = fewshot[method]
            else:
                cal_scores, probabilities, val_scores = (old_cal, old_candidate, old_validation) if reuse else (new_cal, new_candidate, new_validation)
            threshold, calibration_info = calibrate_prior_weighted_f1(gt["labels"][calibration], cal_scores, gt["labels"][train],
                training_ids=gt["ids"][train], calibration_ids=gt["ids"][calibration])
            mapping = score_map(base_fold, selected_keys, indices[candidate_mask], probabilities, protected)
            predictions, dedup_info = apply_method(base_fold, mapping, threshold, dedup=method != ABLATION, protected=protected)
            method_directory = directory / method
            method_directory.mkdir(parents=True, exist_ok=True)
            model_filename = "head.npz" if is_fewshot else "model.joblib"
            model_path = method_directory / model_filename
            if reuse:
                shutil.copyfile(source_directory / "model.joblib", model_path)
                shutil.copyfile(source_directory / "calibration_scores.npz", method_directory / "calibration_scores.npz")
                shutil.copyfile(source_directory / "candidate_scores.npz", method_directory / "candidate_scores.npz")
            else:
                if is_fewshot:
                    head.save(model_path)
                else:
                    joblib.dump(new_model, model_path, compress=3)
                np.savez_compressed(method_directory / "calibration_scores.npz", ids=gt["ids"][calibration], labels=gt["labels"][calibration], scores=cal_scores)
                np.savez_compressed(method_directory / "candidate_scores.npz", ids=candidate_ids, scores=probabilities)
            write_json(method_directory / "predictions.json", predictions)
            result = {"method": method, "outer_fold": outer, "run_fingerprint": identity, "reuses_v3_model": reuse,
                      "threshold": threshold, "calibration": calibration_info, "deduplication": dedup_info,
                      "training_weights": {"policy": "original v3 class_weight=balanced model reused"} if reuse else ({"policy": "few-shot head's train-only support/episode policy"} if is_fewshot else weight_info),
                      "fewshot_fit": fit_info if is_fewshot else None,
                      "metrics": metrics_with_fixed_eo(predictions, truth_fold, eo_metrics), "preservation": assert_preserved(base_fold, predictions),
                      "gt_classification_diagnostic": binary_metrics(gt["labels"][validation], val_scores, threshold) if validation.any() else None,
                      "artifacts": {name: sha256_file(method_directory / name) for name in (model_filename, "calibration_scores.npz", "candidate_scores.npz", "predictions.json")}}
            write_json(method_directory / "report.json", result)
            row["methods"][method] = result
        row["seconds"] = time.perf_counter()-started
        artifacts = ["splits.json"] + [f"{method}/{name}" for method in METHODS for name in (*row["methods"][method]["artifacts"], "report.json")]
        row["artifacts"] = {filename: sha256_file(directory / filename) for filename in artifacts}
        write_json(done, row)
        report["folds"].append(row)
        write_json(args.out / "comparison.partial.json", report)
        print(f"fold{outer} primary hotspot={row['methods'][PRIMARY]['metrics']['TIoU_hotspot']:.6f}", flush=True)
    report["pooled"] = {"fixed_detector": pool_metrics([row["baseline"] for row in report["folds"]]),
                         "v3_full_replacement": pool_metrics([row["v3_full_replacement"] for row in report["folds"]]),
                         **{method: pool_metrics([row["methods"][method]["metrics"] for row in report["folds"]]) for method in METHODS}}
    for reference in ("fixed_detector", "v3_full_replacement"):
        for metric in ("TIoU_hotspot", "TIoU_solar_panel", "TIoU_crack", "F1_TIoU"):
            if not np.isclose(report["pooled"][reference][metric], report["reference"][reference][metric], rtol=1e-12, atol=1e-12):
                raise ValueError("Reference pooled metrics failed independent reconstruction")
    primary, reference = report["pooled"][PRIMARY], report["pooled"]["v3_full_replacement"]
    report["primary_delta_vs_v3_full"] = {metric: primary[metric]-reference[metric] for metric in ("TIoU_hotspot", "F1_TIoU")}
    report["gate"] = {"method": PRIMARY, "passed": bool(primary["TIoU_hotspot"] > reference["TIoU_hotspot"] and primary["F1_TIoU"] >= reference["F1_TIoU"]),
                      "rule": PROTOCOL["gate"], "deployment": "No automatic replacement or submission"}
    report["recommendation"] = "development_primary_improvement" if report["gate"]["passed"] else "no_primary_improvement"
    if any(abs(metrics["TIoU_crack"]-reference["TIoU_crack"]) > 1e-12 for metrics in report["pooled"].values()):
        raise ValueError("Fixed EO crack metric changed")
    write_json(args.out / "comparison.json", report)
    print(json.dumps({"pooled": report["pooled"], "gate": report["gate"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/ir_hotspot/thermal_v3")
    parser.add_argument("--features", type=Path, default=ROOT / "datasets/ir_hotspot_thermal/v1")
    parser.add_argument("--mobile-features", type=Path, default=ROOT / "datasets/ir_hotspot_fewshot/mobilenet_thermal_v1")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4")
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
