"""Evaluate the complete guarded voting algorithm on five source-held-out folds.

For outer O, every head in bundle b fits only folds outside {O,b,c} and
calibrates on c. Five complete bundles then vote on O. No existing other-outer
model is reused. This runner produces localization artifacts only: coverage,
text-proxy evaluation and the final deployment gate remain explicitly pending.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from aicup.ir_guarded_vote import guarded_additions
from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of
from aicup.ir_reclassification import group_class_weights
from aicup.ir_source_ensemble import strict_majority_maps
from scripts.ir_hotspot.compare_pretrained import fingerprint, metrics_with_fixed_eo, pool_metrics, write_json
from scripts.ir_hotspot.compare_source_ensemble import BASELINE, calibrate_and_decide, fit_head, load_context


SEED = 20261111
ORIGINAL_CALIBRATION = {0: 1, 1: 2, 2: 3, 3: 0, 4: 0}
FULL_REFERENCE = "full_v4_reference"
HISTORICAL = "historical_v4_single"
NESTED = "full_nested_vote_diagnostic"
CANDIDATES = ("guarded_add_5", "guarded_add_4", "guarded_add_3")
METHODS = (HISTORICAL, FULL_REFERENCE, NESTED, *CANDIDATES)
PROTOCOL = {
    "outer": "All five original source folds; every member of every evaluated ensemble excludes its outer fold from fitting and calibration",
    "head": "Bundle b, calibration c: train folds outside union{outer,b,c}; calibrate only c, which differs from outer,b and has both labels",
    "source_integrity": "Never split source groups or frames across train/calibration/outer; all-normal sources remain legal training and outer data",
    "seed": "20261111 + bundle b, identical to the original deployment bundle seed",
    "weights": "Unchanged v4 sqrt group/class weights; equal class mass and raw unique training-label Laplace prior",
    "threshold": "Unchanged prior-weighted inner GT F1; no outer labels, candidate GT matches or outer score selection",
    "head_postprocess": "Original per-head threshold followed by unchanged label-only NMS",
    "bundle_vote": "Strict majority of all eligible calibration heads; two-head validation bundles require both votes, no synthetic duplicate heads",
    "full_vote": "Five complete bundle decisions, strict 3/5 majority",
    "full_v4_reference": "One head from every bundle, original calibration map 0:1,1:2,2:3,3:0,4:0; if excluded by outer, choose next legal calibration cyclically; vote 3/5",
    "historical_anchor": "Original v4 own-outer single-head predictions, reported separately; not the full-voting baseline",
    "candidate_order": list(CANDIDATES),
    "candidate": "Retain every full-v4-reference hotspot object; add only candidates supported by at least n of five nested bundles, using fixed geometry conflict guard",
    "geometry_eo": "Original fixed-confidence .25 candidate objects, points, ordering and entire EO branch preserved; protected objects retain original labels and fields",
    "final_application": "Final decisions applied against original base, preserving original reasons when original hotspot labels are restored",
    "localization_requirements": "Pooled hotspot TIoU strictly above both full reference and historical v4; pooled F1_TIoU and hotspot weighted recall no lower than both full reference and historical v4",
    "pending_gate_requirements": "After all five folds: every full-reference matched GT retained; every fold and pooled per-proxy-cause matched count no lower; every fold and pooled proxy F1_TEXT and raw harmonic no lower than full reference within1e-12; no newly zero proxy category and no zero proxy cause anywhere in pooled results; all geometry/EO preserved; select first fully passing candidate in frozen5/4/3 order",
    "deployment_requirements": "Independent artifact/score/threshold/vote audit and exact original v4 full-reference reconstruction with outer=None before deployment",
    "per_fold_reporting": "Report every fold hotspot F1, precision and recall; individual-fold hotspot F1 non-decrease is not a gate, including the all-normal fold",
    "final_gate": "Not computed by this runner. Localization alone never authorizes a test submission",
    "limits": [
        "Existing detector best.pt selection used its outer validation fold; repeated development evaluation, not an untouched benchmark",
        "Some nested heads train on only two original folds and one positive source; record support counts without dropping difficult heads",
        "Eligible inner head counts differ between validation and full-data deployment under the same source eligibility algorithm",
        "Local cause proxies cannot guarantee a nonzero official hidden-category F1_TEXT",
        "No test_set inference, automatic submission, parameter search or outer-dependent threshold selection",
    ],
}


def partition(gt, outer, bundle, calibration):
    """Build and audit one head without permitting any use of its outer fold."""
    if (outer is not None and outer not in range(5)) or bundle not in range(5) or calibration not in range(5):
        raise ValueError("Expected original fold IDs 0 through 4")
    if calibration in (outer, bundle):
        raise ValueError("Calibration must differ from outer and bundle")
    folds = gt["folds"]
    excluded = sorted({fold for fold in (outer, bundle, calibration) if fold is not None})
    masks = {
        "training": gt["valid"] & ~np.isin(folds, excluded),
        "calibration": gt["valid"] & (folds == calibration),
        "validation": gt["valid"] & (folds == outer) if outer is not None else np.zeros(len(folds), dtype=bool),
    }
    partitions = {name: {field: set(gt[field][mask].tolist()) for field in ("ids", "groups", "stems")}
                  for name, mask in masks.items()}
    for field in ("ids", "groups", "stems"):
        sets = [partitions[name][field] for name in masks]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError(f"Training/calibration/outer {field} overlap")
    if any(set(gt["labels"][masks[name]].tolist()) != {0, 1} for name in ("training", "calibration")):
        raise ValueError("Every head requires two-class training and calibration data")
    if np.any(masks["training"] & np.isin(folds, excluded)) or (outer is not None and np.any(masks["calibration"] & (folds == outer))):
        raise ValueError("Outer or other excluded fold entered a head")
    counts = {}
    for name, mask in masks.items():
        labels = gt["labels"][mask]
        ids = gt["ids"][mask].tolist()
        if len(ids) != len(set(ids)):
            raise ValueError("Original GT IDs must be unique")
        counts[name] = {
            "n": int(mask.sum()), "positive": int(labels.sum()), "negative": int((labels == 0).sum()),
            "groups": sorted(partitions[name]["groups"]), "frames": len(partitions[name]["stems"]),
            "positive_groups": sorted(set(gt["groups"][mask & (gt["labels"] == 1)].tolist())),
            "ids_sha256": fingerprint(ids),
        }
    info = {
        "outer_fold": outer, "bundle_fold": bundle, "calibration_fold": calibration,
        "training_folds": [fold for fold in range(5) if fold not in excluded], "excluded_training_folds": excluded,
        **{f"{name}_ids": gt["ids"][mask].tolist() for name, mask in masks.items()},
        **{f"{name}_groups": sorted(partitions[name]["groups"]) for name in masks},
        **{f"{name}_stems": sorted(partitions[name]["stems"]) for name in masks},
        "counts": counts, "ids_groups_frames_disjoint": True, "outer_excluded_from_fitting_and_calibration": True,
    }
    return masks, info


def build_schedule(gt, *, deployment=False):
    """Freeze memberships; deployment=True uses outer=None for exact v4 checks."""
    if set(gt["folds"].tolist()) != set(range(5)):
        raise ValueError("The original five folds are required")
    eligible = [fold for fold in range(5)
                if set(gt["labels"][gt["valid"] & (gt["folds"] == fold)].tolist()) == {0, 1}]
    schedule = {}
    for outer in ([None] if deployment else range(5)):
        bundles = []
        for bundle in range(5):
            calibrations = [fold for fold in eligible if fold not in (outer, bundle)]
            if len(calibrations) < 2:
                raise ValueError("At least two legal calibration heads are required per bundle")
            original = ORIGINAL_CALIBRATION[bundle]
            selected = original if original in calibrations else next(
                ((original + offset) % 5 for offset in range(1, 6)
                 if (original + offset) % 5 in calibrations), None)
            if selected is None:
                raise ValueError("No legal cyclic fallback calibration")
            if selected != original and original != outer:
                raise ValueError("The only allowed original reference exclusion is the outer fold")
            heads = []
            for calibration in calibrations:
                _, split = partition(gt, outer, bundle, calibration)
                heads.append({"calibration_fold": calibration, "training_folds": split["training_folds"],
                              "excluded_training_folds": split["excluded_training_folds"], "counts": split["counts"]})
            bundles.append({"bundle_fold": bundle, "seed": SEED + bundle, "calibration_folds": calibrations,
                            "head_count": len(calibrations), "required_votes": len(calibrations)//2+1,
                            "original_reference_calibration": original, "reference_calibration": selected,
                            "reference_fallback": selected != original,
                            "fallback_rule": "Next eligible calibration in cyclic ascending original fold order",
                            "heads": heads})
        schedule["deployment" if outer is None else str(outer)] = bundles
    return schedule


def verify_historical_head(args, outer, base, decisions, scores, gt, cand, masks, candidate_mask, threshold, expected):
    """The b=outer original-calibration head must exactly reproduce own-fold v4."""
    directory = args.source / f"fold{outer}" / BASELINE
    for name in ("calibration", "candidate"):
        ids = gt["ids"][masks["calibration"]] if name == "calibration" else cand["ids"][candidate_mask]
        with np.load(directory / f"{name}_scores.npz", allow_pickle=False) as old:
            if not np.array_equal(old["ids"], ids) or not np.allclose(old["scores"], scores[name], rtol=1e-12, atol=1e-12):
                raise ValueError("The own-outer historical v4 head did not reproduce")
            if name == "calibration" and not np.array_equal(old["labels"], gt["labels"][masks["calibration"]]):
                raise ValueError("Historical calibration labels differ")
    if threshold != expected["threshold"]:
        raise ValueError("Historical v4 calibration threshold differs")
    predictions = apply_scores(base, decisions, .5)
    if predictions != read_json_unique(directory / "predictions.json"):
        raise ValueError("Historical v4 predictions did not reproduce exactly")
    return {"scores_reproduced": True, "threshold_reproduced": True, "predictions_reproduced_exactly": True}


def compact_metrics(metrics):
    return {key: metrics[key] for key in ("TIoU_hotspot", "F1_TIoU")} | {"hotspot_R": metrics["per_class"]["hotspot"]["R"]}


def run(args):
    if args.threads < 1 or args.seed != SEED:
        raise ValueError("Positive thread count and the frozen seed 20261111 are required")
    if args.out.exists():
        raise FileExistsError("Use a new output directory; no mixed-version resume")
    context = load_context(args)
    previous, gt, cand, gm, cm, base, truth, selected, indices, protected_all, preservation = context
    if previous["config"]["seed"] != SEED or {row["outer_fold"]: row["calibration_fold"] for row in previous["folds"]} != ORIGINAL_CALIBRATION:
        raise ValueError("Historical v4 seed/calibration membership differs")
    schedule = build_schedule(gt)
    code_paths = sorted(set(previous["config"]["code"]) | {
        "scripts/ir_hotspot/compare_guarded_vote.py", "scripts/ir_hotspot/compare_source_ensemble.py",
        "scripts/ir_hotspot/compare_pretrained.py", "scripts/ir_hotspot/compare_thermal.py",
        "scripts/ir_hotspot/apply_reclassification.py", "scripts/ir_hotspot/apply_classifier.py",
        "aicup/ir_guarded_vote.py", "aicup/ir_source_ensemble.py", "aicup/ir_hotspot_dedup.py",
        "aicup/ir_hotspot_eval.py", "aicup/ir_reclassification.py", "aicup/ir_thermal_features.py",
        "aicup/ir_hotspot_crops.py", "aicup/official_eval.py",
    })
    config = {
        "schema": 1, "seed": SEED, "threads": args.threads, "protocol": PROTOCOL,
        "source_run_fingerprint": previous["run_fingerprint"],
        "source_comparison_sha256": sha256_file(args.source / "comparison.json"),
        "source_verification_sha256": sha256_file(args.verification),
        "source_paths": {"run": str(args.source.resolve()), "verification": str(args.verification.resolve()),
                         "features": str(args.features.resolve()), "competition": str(args.competition.resolve())},
        "schedule": schedule, "deployment_schedule": build_schedule(gt, deployment=True),
        "candidate_order": list(CANDIDATES), "reference": FULL_REFERENCE,
        "historical_anchor": HISTORICAL, "parameters": previous["config"]["secondary_model_parameters"],
        "group_weight_power": .5, "feature_names": gt["feature_names"].tolist(),
        "features": {"gt": gm["output_sha256"], "candidates": cm["output_sha256"]},
        "competition_manifest_sha256": sha256_file(args.competition / "metadata.json"),
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "code": {name: sha256_file(ROOT / name) for name in code_paths},
    }
    identity = fingerprint(config)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {"run_fingerprint": identity, "config": config})
    for name in code_paths:
        target = args.out / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write_json(args.out / "manifest.json", {
        "schema": 1, "run_fingerprint": identity, "config_sha256": sha256_file(args.out / "config.json"),
        "total_heads": sum(bundle["head_count"] for bundles in schedule.values() for bundle in bundles),
        "candidate_order": list(CANDIDATES), "source_comparison_sha256": config["source_comparison_sha256"],
        "code": config["code"], "final_gate_pending": True, "test_inference_authorized_by_this_file": False,
    })
    report = {"schema": 1, "run_fingerprint": identity, "config": config, "preservation": preservation,
              "historical_reference": previous["pooled"][BASELINE], "folds": [],
              "gate": {"status": "pending_coverage_text_and_independent_verification", "passed": None,
                       "automatic_deployment": False, "candidate_priority": list(CANDIDATES)}}
    columns = np.arange(len(gt["feature_names"]))
    for prior in previous["folds"]:
        outer = prior["outer_fold"]
        started = time.perf_counter()
        directory = args.out / f"fold{outer}"
        directory.mkdir()
        historical = read_json_unique(args.source / f"fold{outer}" / BASELINE / "predictions.json")
        base_fold = {key: objects for key, objects in base.items() if key in historical}
        if list(base_fold) != list(historical):
            raise ValueError("Historical fold key order differs from fixed candidate base")
        truth_fold = {key: truth[key] for key in base_fold}
        candidate_mask = selected & (cand["folds"] == outer)
        keys = cand["keys"][candidate_mask]
        local_indices = indices[cand["folds"][selected] == outer]
        if any(key not in base_fold for key in keys):
            raise ValueError("Non-outer candidates entered outer inference")
        protected = [(key, index) for key, index in protected_all if key in base_fold]
        assert_preserved(base_fold, historical)
        eo = {key: objects for key, objects in base_fold.items() if modality_of(key) == "EO"}
        eo_metrics = localisation_metrics(eo, {key: truth_fold[key] for key in eo})
        write_json(directory / "base_predictions.json", base_fold)
        write_json(directory / "ground_truth.json", truth_fold)
        row = {"outer_fold": outer, "validation_groups": prior["validation_groups"],
               "validation_ids": gt["ids"][gt["valid"] & (gt["folds"] == outer)].tolist(),
               "candidate_ids": cand["ids"][candidate_mask].tolist(), "protected_objects": protected,
               "bundles": [], "methods": {}}
        bundle_maps, reference_maps, reference_members = [], [], []
        with threadpool_limits(limits=args.threads):
            for spec in schedule[str(outer)]:
                bundle = spec["bundle_fold"]
                bundle_directory = directory / f"bundle{bundle}"
                head_maps, head_reports = {}, []
                for calibration in spec["calibration_folds"]:
                    masks, split = partition(gt, outer, bundle, calibration)
                    frozen = next(head for head in spec["heads"] if head["calibration_fold"] == calibration)
                    if split["counts"] != frozen["counts"] or split["training_folds"] != frozen["training_folds"]:
                        raise ValueError("Head partition changed after schedule freeze")
                    train = masks["training"]
                    weights, weight_info = group_class_weights(gt["labels"][train], gt["groups"][train], power=.5)
                    head_directory = bundle_directory / f"cal{calibration}"
                    print(f"outer{outer} bundle{bundle} cal{calibration}: train={int(train.sum())}, positive={int(gt['labels'][train].sum())}", flush=True)
                    scores, fit_info = fit_head(head_directory, gt, cand, candidate_mask, columns, masks, split,
                                               weights, weight_info, config["parameters"], SEED + bundle)
                    decisions, calibration_info = calibrate_and_decide(head_directory, scores, gt, masks, base_fold,
                                                                       keys, local_indices, protected)
                    if any(decisions[key][index] != int(base_fold[key][index]["label"] == "hotspot") for key, index in protected):
                        raise ValueError("Protected object changed in a head")
                    historical_reproduction = None
                    if bundle == outer and calibration == ORIGINAL_CALIBRATION[outer]:
                        historical_reproduction = verify_historical_head(args, outer, base_fold, decisions, scores, gt,
                                                                        cand, masks, candidate_mask, calibration_info["threshold"],
                                                                        prior["methods"][BASELINE])
                    head_maps[calibration] = decisions
                    head_report = {"directory": f"cal{calibration}", "outer_fold": outer, "bundle_fold": bundle,
                                   "calibration_fold": calibration, "seed": SEED + bundle, "counts": split["counts"],
                                   "fit_sha256": sha256_file(head_directory / "fit.json"),
                                   "model_sha256": fit_info["artifacts"]["model.joblib"], **calibration_info,
                                   "historical_reproduction": historical_reproduction}
                    write_json(head_directory / "report.json", head_report)
                    head_reports.append(head_report)
                bundle_prediction, votes, aggregation = strict_majority_maps(base_fold, [head_maps[c] for c in spec["calibration_folds"]])
                decision = {key: [int(obj["label"] == "hotspot") for obj in objects]
                            for key, objects in bundle_prediction.items() if modality_of(key) == "IR"}
                bundle_maps.append(decision)
                reference_maps.append(head_maps[spec["reference_calibration"]])
                reference_members.append({"bundle_fold": bundle, "calibration_fold": spec["reference_calibration"],
                                          "original_calibration_fold": spec["original_reference_calibration"],
                                          "fallback": spec["reference_fallback"]})
                bundle_report = {"bundle_fold": bundle, "heads": head_reports, "aggregation": aggregation,
                                 "reference_calibration": spec["reference_calibration"], "reference_fallback": spec["reference_fallback"]}
                write_json(bundle_directory / "decisions.json", decision)
                write_json(bundle_directory / "votes.json", votes)
                write_json(bundle_directory / "report.json", bundle_report)
                row["bundles"].append(bundle_report)
        reference_predictions, reference_votes, reference_aggregation = strict_majority_maps(base_fold, reference_maps)
        nested_predictions, nested_votes, nested_aggregation = strict_majority_maps(base_fold, bundle_maps)
        predictions = {HISTORICAL: historical, FULL_REFERENCE: reference_predictions, NESTED: nested_predictions}
        details = {
            HISTORICAL: {"status": "historical own-outer single head, not the full-voting baseline", "source_method": BASELINE},
            FULL_REFERENCE: {"aggregation": reference_aggregation, "heads": reference_members},
            NESTED: {"aggregation": nested_aggregation, "status": "diagnostic only; not a deployment candidate"},
        }
        write_json(directory / FULL_REFERENCE / "votes.json", reference_votes)
        write_json(directory / NESTED / "votes.json", nested_votes)
        for method in CANDIDATES:
            required_votes = int(method.rsplit("_", 1)[1])
            predictions[method], guard = guarded_additions(base_fold, reference_predictions, bundle_maps,
                                                           required_votes=required_votes, protected=protected)
            details[method] = {"required_votes": required_votes, "guard": guard, "baseline": FULL_REFERENCE}
            for key, objects in reference_predictions.items():
                if modality_of(key) == "IR" and any(obj != predictions[method][key][index]
                                                    for index, obj in enumerate(objects) if obj["label"] == "hotspot"):
                    raise ValueError("Guarded addition changed a reference hotspot dictionary")
        for method in METHODS:
            pred = predictions[method]
            if any(pred[key][index] != base_fold[key][index] for key, index in protected):
                raise ValueError("Protected object changed in final predictions")
            metrics = metrics_with_fixed_eo(pred, truth_fold, eo_metrics)
            if method == HISTORICAL and metrics != prior["methods"][BASELINE]["metrics"]:
                raise ValueError("Historical own-fold metrics differ")
            method_report = {"method": method, "outer_fold": outer, "run_fingerprint": identity,
                             **details[method], "preservation": assert_preserved(base_fold, pred), "metrics": metrics}
            write_json(directory / method / "predictions.json", pred)
            write_json(directory / method / "report.json", method_report)
            row["methods"][method] = method_report
        if sum(head["historical_reproduction"] is not None for bundle in row["bundles"] for head in bundle["heads"]) != 1:
            raise ValueError("Exactly one own-fold historical reproduction is required")
        row["seconds"] = time.perf_counter() - started
        row["artifacts"] = {str(path.relative_to(directory)).replace("\\", "/"): sha256_file(path)
                            for path in sorted(directory.rglob("*")) if path.is_file()}
        write_json(directory / "report.json", row)
        report["folds"].append(row)
        write_json(args.out / "comparison.partial.json", report)
        print(json.dumps({"outer_fold": outer, "seconds": row["seconds"],
                          "metrics": {name: compact_metrics(row["methods"][name]["metrics"]) for name in METHODS}}, ensure_ascii=False), flush=True)
    report["pooled"] = {method: pool_metrics([row["methods"][method]["metrics"] for row in report["folds"]]) for method in METHODS}
    if report["pooled"][HISTORICAL] != report["historical_reference"]:
        raise ValueError("Historical pooled v4 reference differs")
    if any(metrics["TIoU_crack"] != report["historical_reference"]["TIoU_crack"] for metrics in report["pooled"].values()):
        raise ValueError("Fixed EO crack score changed")
    report["localization_checks_only"] = {}
    for method in CANDIDATES:
        metrics = report["pooled"][method]
        checks = {}
        for reference in (FULL_REFERENCE, HISTORICAL):
            before = report["pooled"][reference]
            checks[reference] = {
                "hotspot_tiou_strictly_better": metrics["TIoU_hotspot"] > before["TIoU_hotspot"],
                "f1_tiou_not_lower": metrics["F1_TIoU"] >= before["F1_TIoU"],
                "hotspot_recall_not_lower": metrics["per_class"]["hotspot"]["R"] >= before["per_class"]["hotspot"]["R"],
            }
        report["localization_checks_only"][method] = checks
    if any(sha256_file(ROOT / name) != digest or sha256_file(args.out / "source_snapshot" / name) != digest
           for name, digest in config["code"].items()):
        raise ValueError("Experiment code changed during execution")
    report["complete"] = True
    report["complete_scope"] = "Full five-fold localization experiment only; final gate remains pending"
    write_json(args.out / "comparison.json", report)
    artifacts = {str(path.relative_to(args.out)).replace("\\", "/"): sha256_file(path)
                 for path in sorted(args.out.rglob("*")) if path.is_file()}
    write_json(args.out / "artifacts.json", {"run_fingerprint": identity, "artifacts": artifacts})
    print(json.dumps({"run": str(args.out.resolve()), "pooled": {name: compact_metrics(report["pooled"][name]) for name in METHODS},
                      "gate": report["gate"]}, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4_audit/v4_independent_verification.json")
    parser.add_argument("--features", type=Path, default=ROOT / "datasets/ir_hotspot_thermal/v1")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
