"""Post-diagnosis v7 development experiment using verified v6 head decisions.

After observing the first three v6 folds, replace hard bundle decisions with
equal-bundle fractional support. Fixed80/70/60% candidates retain the exact full
v4 reference. No model fitting, new calibration, or test inference occurs here.
This reuses development data and makes no untouched/unbiased benchmark claim.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from numbers import Integral, Real
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from aicup.ir_guarded_fraction import THRESHOLDS, equal_bundle_support, guarded_fraction_additions
from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_eval import assert_preserved, localisation_metrics, modality_of
from aicup.ir_source_ensemble import strict_majority_maps
from scripts.ir_hotspot.compare_pretrained import fingerprint, metrics_with_fixed_eo, pool_metrics, write_json


REFERENCE = "full_v4_reference"
HISTORICAL = "historical_v4_single"
DIAGNOSTIC = "full_nested_vote_diagnostic"
CANDIDATES = ("guarded_fraction_80", "guarded_fraction_70", "guarded_fraction_60")
FIXED_METHODS = (HISTORICAL, REFERENCE, DIAGNOSTIC)
METHODS = (*FIXED_METHODS, *CANDIDATES)
MODEL_AUDIT_FLAGS = (
    "source_snapshots_match", "all_five_folds", "all_partitions_outer_safe",
    "all_training_weights_independently_rebuilt", "all_model_scores_reproduced",
    "all_calibrations_independently_recomputed", "all_head_nms_reproduced",
    "all_bundle_votes_reproduced", "all_full_reference_votes_reproduced",
    "all_guarded_predictions_replayed_exactly", "all_reference_hotspot_objects_retained",
    "all_geometry_eo_protected_preserved", "all_full_hotspot_rescores_match",
    "all_changed_normal_statistics_match", "all_pooled_statistics_match",
    "original_five_tempered_heads_reproduced",
)


def load_source(source, verification):
    """Require the complete64-head model audit, independently of v6 gate outcome."""
    saved = read_json_unique(source / "config.json")
    report = read_json_unique(source / "comparison.json")
    config, identity = saved["config"], saved["run_fingerprint"]
    if report.get("complete") is not True or report["config"] != config or report["run_fingerprint"] != identity or fingerprint(config) != identity:
        raise ValueError("A complete fingerprinted v6 source experiment is required")
    if [row["outer_fold"] for row in report["folds"]] != list(range(5)):
        raise ValueError("All five ordered v6 outer folds are required")
    if config["candidate_order"] != ["guarded_add_5", "guarded_add_4", "guarded_add_3"] or config["reference"] != REFERENCE or config["historical_anchor"] != HISTORICAL:
        raise ValueError("Unexpected v6 source protocol")
    audit = read_json_unique(verification)
    if audit.get("complete") is not True or audit.get("verified_heads") != 64 or audit.get("run_fingerprint") != identity or audit.get("comparison_sha256") != sha256_file(source / "comparison.json"):
        raise ValueError("Complete independent64-head v6 model verification required")
    if any(audit.get(flag) is not True for flag in MODEL_AUDIT_FLAGS):
        raise ValueError("V6 model/partition/prediction audit did not pass")
    # scientific_gate_passed/decision_bound concern the old v6 candidates.
    # They do not establish or invalidate the verified, outer-safe head inputs.
    manifest = read_json_unique(source / "artifacts.json")
    if manifest["run_fingerprint"] != identity or not manifest["artifacts"]:
        raise ValueError("V6 source artifact manifest differs")
    for name, digest in manifest["artifacts"].items():
        if sha256_file(source / name) != digest:
            raise ValueError(f"Verified v6 artifact changed: {name}")
    for name, digest in config["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(source / "source_snapshot" / name) != digest:
            raise ValueError(f"Frozen v6 source changed: {name}")
    for name, digest in audit.get("verifier_sources", {}).items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"V6 audit verifier source changed: {name}")
    return report, config, audit, manifest


def read_head(source, outer, spec, head_spec, config):
    """Validate one immutable fit/split/decision identity; never load its model."""
    bundle, calibration = spec["bundle_fold"], head_spec["calibration_fold"]
    directory = source / f"fold{outer}" / f"bundle{bundle}" / f"cal{calibration}"
    split = read_json_unique(directory / "split.json")
    fit = read_json_unique(directory / "fit.json")
    if fit["split"] != split or fit["parameters"] != config["parameters"] or fit["seed"] != 20261111+bundle or fit["feature_names"] != config["feature_names"] or fit["feature_indices"] != list(range(124)):
        raise ValueError("Immutable source fit recipe differs")
    if (split["outer_fold"], split["bundle_fold"], split["calibration_fold"]) != (outer, bundle, calibration) or calibration in (outer, bundle):
        raise ValueError("Source head is not assigned to this held-out outer fold")
    excluded = sorted({outer, bundle, calibration})
    if split["excluded_training_folds"] != excluded or split["training_folds"] != [fold for fold in range(5) if fold not in excluded]:
        raise ValueError("Source training folds do not exclude outer/bundle/calibration")
    if split["ids_groups_frames_disjoint"] is not True or split["outer_excluded_from_fitting_and_calibration"] is not True or split["counts"] != head_spec["counts"]:
        raise ValueError("Source partition audit or counts differ")
    for field in ("ids", "groups", "stems"):
        values = [split[f"{part}_{field}"] for part in ("training", "calibration", "validation")]
        if any(len(value) != len(set(value)) for value in values) or any(set(values[i]) & set(values[j]) for i in range(3) for j in range(i)):
            raise ValueError("Source training/calibration/outer identities overlap")
    for part in ("training", "calibration", "validation"):
        if fingerprint(split[f"{part}_ids"]) != head_spec["counts"][part]["ids_sha256"]:
            raise ValueError("Source partition ID order differs")
    for name, digest in fit["artifacts"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError("Source fitted-head artifact changed")
    calibration_info = read_json_unique(directory / "calibration.json")
    source_head_report = read_json_unique(directory / "report.json")
    if any(source_head_report[name] != calibration_info[name] for name in ("threshold", "calibration", "deduplication")):
        raise ValueError("Source calibration/NMS report changed")
    decisions = read_json_unique(directory / "decisions.json")
    return decisions, {
        "outer_fold": outer, "bundle_fold": bundle, "calibration_fold": calibration, "seed": fit["seed"],
        "source_directory": str(directory.resolve()), "source_threshold": calibration_info["threshold"],
        "training_folds": split["training_folds"], "counts": split["counts"],
        "hashes": {name: sha256_file(directory / name) for name in
                   ("model.joblib", "fit.json", "split.json", "calibration.json", "decisions.json", "report.json")},
        "model_loaded": False, "refitted": False, "recalibrated": False,
    }


def compact(metrics):
    return {"TIoU_hotspot": metrics["TIoU_hotspot"], "F1_TIoU": metrics["F1_TIoU"],
            "hotspot_R": metrics["per_class"]["hotspot"]["R"], "hotspot_P": metrics["per_class"]["hotspot"]["P"]}


def assert_metrics_close(actual, expected, path="metrics"):
    """Counts remain exact; floating aggregation roundtrips allow1e-12 only."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Metric schema differs: {path}")
        for key in expected:
            assert_metrics_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, Integral):
        if not isinstance(actual, Integral) or actual != expected:
            raise ValueError(f"Metric count differs: {path}")
    elif isinstance(expected, Real):
        if not isinstance(actual, Real) or not math.isfinite(actual) or not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Floating metric differs: {path}")
    elif actual != expected:
        raise ValueError(f"Metric value differs: {path}")


def run(args):
    if args.out.exists():
        raise FileExistsError("Use a new v7 output directory")
    source, source_config, source_audit, source_manifest = load_source(args.source, args.verification)
    protocol = deepcopy(source_config["protocol"])
    protocol.update({
        "development_stage": "Post-diagnosis hypothesis fixed after inspecting the first three v6 folds; repeated development data, not an unbiased test estimate",
        "candidate_order": list(CANDIDATES),
        "candidate": "Keep every full-v4-reference hotspot; use equal mean of five bundle post-NMS positive-head fractions, then unchanged geometry conflict guard",
        "fraction": "support_units=sum_b((12//n_b)*positive_head_votes_b), n_b in{2,3,4}; five equal bundles, maximum60units",
        "fixed_candidate_units": dict(THRESHOLDS),
        "bundle_vote": "No per-bundle hard decision for new candidates; count every actual post-NMS head with12/n_b units",
        "full_vote": "Original two-level hard vote retained only as full_nested_vote_diagnostic",
        "head_training": "No fitting or threshold calibration; replay only the complete independently verified v6 own-outer heads",
        "candidate_sort": "support units descending, detector score descending, original object index ascending",
        "pending_gate_requirements": "All five folds complete; pooled hotspot TIoU above full and historical v4; pooled F1_TIoU/weighted recall no lower than both; every fold and pooled baseline-matched GT and per-cause counts retained; every fold and pooled TEXT/raw no lower within1e-12; no new zero cause and no pooled zero-coverage cause; geometry/EO preserved; select first fully passing80/70/60 candidate",
        "deployment_requirements": "New v7 independent replay and text/gate audit, plus exact full-data v4 reconstruction before any test submission",
        "source_v6_scientific_gate": "Not a prerequisite: prior-candidate gate failure does not invalidate audited outer-safe model decisions",
    })
    config = deepcopy(source_config)
    config.update({
        "schema": 1, "experiment": "guarded_fraction_v7", "protocol": protocol,
        "candidate_order": list(CANDIDATES), "candidate_threshold_units": dict(THRESHOLDS), "support_denominator": 60,
        "source_v6_run_fingerprint": source["run_fingerprint"],
        "source_v6_comparison_sha256": sha256_file(args.source / "comparison.json"),
        "source_v6_config_sha256": sha256_file(args.source / "config.json"),
        "source_v6_artifact_manifest_sha256": sha256_file(args.source / "artifacts.json"),
        "source_v6_verification_sha256": sha256_file(args.verification),
        "source_v6_paths": {"run": str(args.source.resolve()), "verification": str(args.verification.resolve())},
        "source_v6_verification_snapshot": "source_v6_verification.json", "refitted_heads": 0,
    })
    code = sorted(set(source_config["code"]) | {"scripts/ir_hotspot/compare_guarded_fraction.py", "aicup/ir_guarded_fraction.py"})
    config["code"] = {name: sha256_file(ROOT / name) for name in code}
    identity = fingerprint(config)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {"config": config, "run_fingerprint": identity})
    shutil.copyfile(args.verification, args.out / "source_v6_verification.json")
    if sha256_file(args.out / "source_v6_verification.json") != config["source_v6_verification_sha256"]:
        raise ValueError("Model audit changed before its immutable snapshot was saved")
    shutil.copyfile(args.source / "artifacts.json", args.out / "source_v6_artifacts.json")
    for name in code:
        dest = args.out / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for name in source_audit.get("verifier_sources", {}):
        dest = args.out / "source_verifier_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write_json(args.out / "manifest.json", {"schema": 1, "run_fingerprint": identity,
                                           "source_v6_run_fingerprint": source["run_fingerprint"],
                                           "source_v6_artifact_manifest_sha256": config["source_v6_artifact_manifest_sha256"],
                                           "replayed_heads": 64, "refitted_heads": 0, "candidate_order": list(CANDIDATES),
                                           "candidate_threshold_units": dict(THRESHOLDS), "code": config["code"],
                                           "final_gate_pending": True, "test_inference_authorized_by_this_file": False})
    result = {"schema": 1, "run_fingerprint": identity, "config": config, "preservation": source["preservation"],
              "historical_reference": source["pooled"][HISTORICAL], "full_reference": source["pooled"][REFERENCE],
              "folds": [], "gate": {"status": "pending_v7_coverage_text_and_independent_verification", "passed": None,
                                     "candidate_priority": list(CANDIDATES), "automatic_deployment": False}}
    total_heads = 0
    for prior in source["folds"]:
        outer = prior["outer_fold"]
        started = time.perf_counter()
        source_folder, folder = args.source / f"fold{outer}", args.out / f"fold{outer}"
        if read_json_unique(source_folder / "report.json") != prior:
            raise ValueError("Source fold report differs from complete comparison")
        folder.mkdir()
        for name in ("base_predictions.json", "ground_truth.json"):
            shutil.copyfile(source_folder / name, folder / name)
        base = read_json_unique(folder / "base_predictions.json")
        truth = read_json_unique(folder / "ground_truth.json")
        if list(base) != list(truth):
            raise ValueError("Source base/GT key order differs")
        protected = prior["protected_objects"]
        row = {"outer_fold": outer, "validation_groups": prior["validation_groups"],
               "validation_ids": prior["validation_ids"], "candidate_ids": prior["candidate_ids"],
               "protected_objects": protected, "source_v6_fold_report_sha256": sha256_file(source_folder / "report.json"),
               "bundles": [], "methods": {}}
        predictions = {}
        for method in FIXED_METHODS:
            dest = folder / method
            dest.mkdir()
            shutil.copyfile(source_folder / method / "predictions.json", dest / "predictions.json")
            predictions[method] = read_json_unique(dest / "predictions.json")
            assert_preserved(base, predictions[method])
        actual_head_maps, reference_maps, hard_bundle_maps = [], [], []
        for spec in source_config["schedule"][str(outer)]:
            b = spec["bundle_fold"]
            if spec["head_count"] not in (2, 3, 4) or [head["calibration_fold"] for head in spec["heads"]] != spec["calibration_folds"]:
                raise ValueError("Source bundle contains unsupported head membership")
            maps, references = [], []
            for head_spec in spec["heads"]:
                decision, reference = read_head(args.source, outer, spec, head_spec, source_config)
                maps.append(decision)
                references.append(reference)
                total_heads += 1
                if any(decision[key][index] != int(base[key][index]["label"] == "hotspot") for key, index in protected):
                    raise ValueError("Source head changed a protected object")
            actual_head_maps.append(maps)
            reference_maps.append(maps[spec["calibration_folds"].index(spec["reference_calibration"])])
            hard_bundle_maps.append(read_json_unique(source_folder / f"bundle{b}" / "decisions.json"))
            row["bundles"].append({"bundle_fold": b, "head_count": len(maps), "units_per_positive_head": 12//len(maps),
                                   "reference_calibration": spec["reference_calibration"], "heads": references})
        support, support_audit = equal_bundle_support(base, actual_head_maps)
        for b, votes in enumerate(support_audit["bundle_vote_counts"]):
            if votes != read_json_unique(source_folder / f"bundle{b}" / "votes.json"):
                raise ValueError("Source bundle integer vote counts did not reproduce")
            reconstructed_hard = {key: [int(count >= len(actual_head_maps[b])//2+1) for count in values] for key, values in votes.items()}
            if reconstructed_hard != hard_bundle_maps[b]:
                raise ValueError("Source hard bundle decisions did not reproduce")
        if strict_majority_maps(base, reference_maps)[0] != predictions[REFERENCE] or strict_majority_maps(base, hard_bundle_maps)[0] != predictions[DIAGNOSTIC]:
            raise ValueError("Exact source full-reference/diagnostic voting did not reproduce")
        write_json(folder / "support_units.json", support)
        write_json(folder / "fraction_support_audit.json", support_audit)
        write_json(folder / "reused_heads.json", row["bundles"])
        eo = {key: objects for key, objects in base.items() if modality_of(key) == "EO"}
        eo_metrics = localisation_metrics(eo, {key: truth[key] for key in eo})
        for method in METHODS:
            if method in CANDIDATES:
                predictions[method], guard = guarded_fraction_additions(base, predictions[REFERENCE], support,
                                                                         required_units=THRESHOLDS[method], protected=protected)
                # Identical predictions must not acquire a spurious improvement
                # merely from numpy/Python floating aggregation roundtrips.
                metrics = deepcopy(prior["methods"][REFERENCE]["metrics"]) if predictions[method] == predictions[REFERENCE] else metrics_with_fixed_eo(predictions[method], truth, eo_metrics)
                report = {"method": method, "outer_fold": outer, "run_fingerprint": identity,
                          "required_units": THRESHOLDS[method], "support_denominator": 60, "guard": guard,
                          "baseline": REFERENCE, "metrics": metrics,
                          "preservation": assert_preserved(base, predictions[method])}
                write_json(folder / method / "predictions.json", predictions[method])
            else:
                report = deepcopy(prior["methods"][method])
                report.update({"run_fingerprint": identity, "source_v6_run_fingerprint": source["run_fingerprint"],
                               "source_prediction_sha256": sha256_file(source_folder / method / "predictions.json")})
            if any(predictions[method][key][index] != base[key][index] for key, index in protected):
                raise ValueError("A protected object changed in final predictions")
            write_json(folder / method / "report.json", report)
            row["methods"][method] = report
        row["seconds"] = time.perf_counter()-started
        row["artifacts"] = {str(path.relative_to(folder)).replace("\\", "/"): sha256_file(path)
                            for path in sorted(folder.rglob("*")) if path.is_file()}
        write_json(folder / "report.json", row)
        result["folds"].append(row)
        write_json(args.out / "comparison.partial.json", result)
        print(json.dumps({"outer_fold": outer, "seconds": row["seconds"],
                          "metrics": {method: compact(row["methods"][method]["metrics"]) for method in METHODS}}, ensure_ascii=False), flush=True)
    if total_heads != 64:
        raise ValueError("Expected exactly64 verified source heads")
    result["pooled"] = {method: pool_metrics([row["methods"][method]["metrics"] for row in result["folds"]]) for method in METHODS}
    for method in FIXED_METHODS:
        assert_metrics_close(result["pooled"][method], source["pooled"][method], path=f"pooled.{method}")
    if any(values["TIoU_crack"] != result["pooled"][REFERENCE]["TIoU_crack"] for values in result["pooled"].values()):
        raise ValueError("EO crack score changed")
    result["localization_checks_only"] = {}
    for method in CANDIDATES:
        metric = result["pooled"][method]
        result["localization_checks_only"][method] = {}
        for reference in (REFERENCE, HISTORICAL):
            before = result["pooled"][reference]
            result["localization_checks_only"][method][reference] = {
                "hotspot_tiou_strictly_better": bool(metric["TIoU_hotspot"] > before["TIoU_hotspot"]),
                "f1_tiou_not_lower": bool(metric["F1_TIoU"] >= before["F1_TIoU"]),
                "hotspot_recall_not_lower": bool(metric["per_class"]["hotspot"]["R"] >= before["per_class"]["hotspot"]["R"]),
            }
    if any(sha256_file(ROOT / name) != digest or sha256_file(args.out / "source_snapshot" / name) != digest for name, digest in config["code"].items()):
        raise ValueError("Experiment source changed during replay")
    if sha256_file(args.source / "comparison.json") != config["source_v6_comparison_sha256"] or sha256_file(args.source / "artifacts.json") != config["source_v6_artifact_manifest_sha256"]:
        raise ValueError("Source v6 comparison/manifest changed during replay")
    result.update({"complete": True, "complete_scope": "Five-fold fractional-vote localization only; v7 text/gate and independent verification pending",
                   "replayed_heads": total_heads, "refitted_heads": 0})
    write_json(args.out / "comparison.json", result)
    artifacts = {str(path.relative_to(args.out)).replace("\\", "/"): sha256_file(path) for path in sorted(args.out.rglob("*")) if path.is_file()}
    write_json(args.out / "artifacts.json", {"run_fingerprint": identity, "artifacts": artifacts})
    print(json.dumps({"run": str(args.out.resolve()), "pooled": {method: compact(result["pooled"][method]) for method in METHODS},
                      "gate": result["gate"]}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6_audit/v6_independent_verification.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_fraction_v7")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
