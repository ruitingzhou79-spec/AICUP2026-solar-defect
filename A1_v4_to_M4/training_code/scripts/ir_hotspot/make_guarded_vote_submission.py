"""Build a guarded v6 submission only after all scientific and audit gates pass.

Reuse verified v5 heads and the audited v4 feature cache, reproduce the exact
submitted v4 output, then add only the selected guarded consensus positives.
Never fit models, tune thresholds, upload, or overwrite an output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits

from aicup.data import TEST_ROOT
from aicup.ir_guarded_vote import guarded_additions
from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import IR_LABELS, assert_preserved, modality_of
from aicup.ir_source_ensemble import strict_majority_maps
from scripts.ir_hotspot.compare_pretrained import fingerprint, write_json
from scripts.ir_hotspot.make_source_vote_submission import load_cached_test, load_verified_heads
from scripts.ir_hotspot.make_test_submission import BASE_MEMBER, BASE_SHA256, class_counts


CANDIDATES = ("guarded_add_5", "guarded_add_4", "guarded_add_3")
ORIGINAL_CALIBRATION = (1, 2, 3, 0, 0)
V4_FILENAME = "submission_ir_hotspot_tempered_5fold.json"
V4_SHA256 = "1c0fa8a99ef9d94954802fcc1fb346f58c3641b119916d8b443c502c9788e665"
SUBMISSION_NAME = "submission_ir_hotspot_guarded_vote_v6.json"
AUDIT_FLAGS = (
    "source_snapshots_match", "all_five_folds", "all_partitions_outer_safe",
    "all_training_weights_independently_rebuilt", "all_model_scores_reproduced",
    "all_calibrations_independently_recomputed", "all_head_nms_reproduced",
    "all_bundle_votes_reproduced", "all_full_reference_votes_reproduced",
    "all_guarded_predictions_replayed_exactly", "all_reference_hotspot_objects_retained",
    "all_geometry_eo_protected_preserved", "all_full_hotspot_rescores_match",
    "all_changed_normal_statistics_match", "all_pooled_statistics_match",
    "original_five_tempered_heads_reproduced",
    "all_scientific_gate_checks_independently_verified",
)
DECISION_AUDIT_FLAGS = ("all_matching_records_recomputed", "all_text_aggregations_recomputed",
                        "all_dominance_checks_recomputed", "all_gates_recomputed", "selected_method_matches")
POLICY = {
    "scientific_gate": "Frozen candidate priority5/4/3; every selected localization/coverage/TEXT check must pass",
    "independent_audit": "Complete64-head verification bound to both comparison and decision hashes is mandatory",
    "reference": "Recompute five original v4 heads and3/5 vote; require exact object-for-object equality to the submitted v4 JSON",
    "candidate": "Guarded additions to exact v4; every original711 v4 hotspot dictionary and reason retained",
    "heads": "Verified16 v5 heads under v6 outer=None deployment schedule; per-head fixed threshold and NMS before bundle voting",
    "features": "Audited original124-dimensional v4 test thermal features, immutable rows and source image hashes",
    "geometry_eo": "Exact teammate1392 image keys,63417 object geometries/order, and entire EO output including39 cracks",
    "refit": False, "threshold_tuning": False, "test_labels_used": False, "uploaded": False,
    "limits": "Local cause/TEXT gates are proxies on reused development folds; they do not guarantee official hidden-category TEXT or test gains",
}


def required_gate_checks():
    checks = {f"{metric}_{reference}" for reference in ("full_v4_reference", "historical_v4_single")
              for metric in ("hotspot_tiou_strictly_better_than", "f1_tiou_not_lower_than", "hotspot_recall_not_lower_than")}
    checks.update(f"{subset}_{metric}" for subset in ("pooled", "fold0", "fold1", "fold2", "fold3", "fold4")
                  for metric in ("no_lost_gt", "family_match_counts_not_lower", "no_new_zero_coverage",
                                 "proxy_text_not_lower", "raw_text_not_lower"))
    checks.update(("pooled_no_zero_coverage_family", "geometry_and_eo_preserved_all_folds",
                   "all_reference_hotspot_objects_retained"))
    return checks


def load_gate(run_root, decision_path, audit_path):
    """Fail closed before loading test inputs, models, or creating any output."""
    decision = read_json_unique(decision_path)
    if decision.get("scientific_gate_passed") is not True or decision.get("selected_method") not in CANDIDATES:
        raise ValueError("Scientific gate failed or selected method is absent; no test submission is permitted")
    if decision.get("candidate_priority") != list(CANDIDATES):
        raise ValueError("Scientific candidate priority differs")
    expected_checks = required_gate_checks()
    gates = decision.get("gates", {})
    for candidate in CANDIDATES:
        gate = gates.get(candidate, {})
        checks = gate.get("checks", {})
        if not expected_checks.issubset(checks) or any(type(value) is not bool for value in checks.values()):
            raise ValueError("Scientific gate lacks complete boolean checks")
        passed = all(value is True for value in checks.values())
        if gate.get("passed") is not passed or gate.get("failed_checks") != [name for name, value in checks.items() if not value]:
            raise ValueError("Scientific check summary is inconsistent")
    selected = next((name for name in CANDIDATES if gates[name]["passed"] is True), None)
    if selected != decision["selected_method"] or not all(value is True for value in gates[selected]["checks"].values()):
        raise ValueError("Selected method is not the first fully passing candidate")
    saved = read_json_unique(run_root / "config.json")
    report = read_json_unique(run_root / "comparison.json")
    config, identity = saved["config"], saved["run_fingerprint"]
    if fingerprint(config) != identity or report["run_fingerprint"] != identity or report["config"] != config or report.get("complete") is not True:
        raise ValueError("Complete fingerprinted v6 training run required")
    if [row["outer_fold"] for row in report["folds"]] != list(range(5)):
        raise ValueError("All five ordered outer folds are required")
    if config["candidate_order"] != list(CANDIDATES) or config["reference"] != "full_v4_reference" or config["historical_anchor"] != "historical_v4_single":
        raise ValueError("V6 experiment recipe differs")
    if decision["run_fingerprint"] != identity or decision["comparison_sha256"] != sha256_file(run_root / "comparison.json"):
        raise ValueError("Decision does not bind this v6 comparison")
    if decision["artifact_manifest_sha256"] != sha256_file(run_root / "artifacts.json"):
        raise ValueError("Decision artifact manifest differs")
    audit = read_json_unique(audit_path)
    if audit.get("complete") is not True or audit.get("decision_bound") is not True or audit.get("verified_heads") != 64:
        raise ValueError("Completed decision-bound64-head independent audit required")
    if audit.get("run_fingerprint") != identity or audit.get("comparison_sha256") != decision["comparison_sha256"] or audit.get("decision_sha256") != sha256_file(decision_path):
        raise ValueError("Independent audit does not bind comparison and decision")
    if any(audit.get(flag) is not True for flag in AUDIT_FLAGS):
        raise ValueError("Required independent verification flags did not all pass")
    if any(value is not True for name, value in audit.items() if name.startswith("all_")):
        raise ValueError("An additional independent verification check failed")
    decision_check_path = audit_path.parent / "decision_independent_verification.json"
    verifier_path = audit_path.parent / "verify_decision.py"
    if not isinstance(audit.get("decision_independent_verification_path"), str) or Path(audit["decision_independent_verification_path"]).resolve() != decision_check_path.resolve():
        raise ValueError("Independent decision audit must use the fixed sibling report path")
    if audit.get("decision_independent_verification_sha256") != sha256_file(decision_check_path):
        raise ValueError("Independent decision audit report hash differs")
    if audit.get("decision_verifier_code_sha256") != sha256_file(verifier_path):
        raise ValueError("Independent decision verifier code changed")
    decision_check = read_json_unique(decision_check_path)
    if decision_check.get("complete") is not True or any(decision_check.get(flag) is not True for flag in DECISION_AUDIT_FLAGS):
        raise ValueError("Independent scientific decision checks did not all pass")
    if any(value is not True for name, value in decision_check.items() if name.startswith("all_")):
        raise ValueError("An additional scientific decision audit check failed")
    if decision_check.get("run_fingerprint") != identity or decision_check.get("comparison_sha256") != decision["comparison_sha256"] or decision_check.get("decision_sha256") != sha256_file(decision_path):
        raise ValueError("Independent decision report does not bind this run/comparison/decision")
    if decision_check.get("scientific_gate_passed") is not True or decision_check.get("selected_method") != selected or decision_check.get("verifier_code_sha256") != audit["decision_verifier_code_sha256"]:
        raise ValueError("Independent decision selection or verifier identity differs")
    if audit.get("scientific_gate_passed") is not True or audit.get("selected_method") != selected:
        raise ValueError("Final independent audit disagrees with the scientific selection")
    evaluation_artifacts = decision.get("artifacts", {})
    required_artifacts = {f"{method}.text_risk.json" for method in
                          ("historical_v4_single", "full_v4_reference", "full_nested_vote_diagnostic", *CANDIDATES)}
    required_artifacts.add("bert_pair_cache.json")
    if not isinstance(evaluation_artifacts, dict) or not required_artifacts.issubset(evaluation_artifacts):
        raise ValueError("Decision lacks complete hashed text-risk/scorer artifacts")
    for name, digest in evaluation_artifacts.items():
        if sha256_file(decision_path.parent / name) != digest:
            raise ValueError(f"Text evaluation artifact changed: {name}")
    artifacts = read_json_unique(run_root / "artifacts.json")
    if artifacts["run_fingerprint"] != identity:
        raise ValueError("Training artifact identity differs")
    for name, digest in artifacts["artifacts"].items():
        if sha256_file(run_root / name) != digest:
            raise ValueError(f"V6 training artifact changed: {name}")
    for name, digest in config["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(run_root / "source_snapshot" / name) != digest:
            raise ValueError(f"V6 training source changed: {name}")
    for name, digest in decision["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(decision_path.parent / "source_snapshot" / name) != digest:
            raise ValueError(f"V6 evaluation source changed: {name}")
    return decision, audit, config, identity


def verify_deployment_schedule(config, v5_config, bundles):
    """Bind each reused fitted model to the exact outer=None IDs and recipe."""
    if config["seed"] != 20261111 or config["group_weight_power"] != .5 or v5_config["weights"]["power"] != .5:
        raise ValueError("Original seed/group weighting recipe differs")
    for name in ("parameters", "feature_names", "features", "source_run_fingerprint", "source_comparison_sha256"):
        if config[name] != v5_config[name]:
            raise ValueError(f"V5/v6 provenance differs: {name}")
    schedule = config["deployment_schedule"]["deployment"]
    if len(schedule) != 5 or len(bundles) != 5 or [row["bundle_fold"] for row in schedule] != list(range(5)):
        raise ValueError("Five original deployment bundles required")
    audit = []
    for b, (spec, heads) in enumerate(zip(schedule, bundles)):
        expected_calibrations = [c for c in range(4) if c != b]
        if spec["calibration_folds"] != expected_calibrations or spec["head_count"] != len(expected_calibrations) or spec["required_votes"] != len(expected_calibrations)//2+1:
            raise ValueError("Deployment bundle vote membership differs")
        if spec["reference_calibration"] != ORIGINAL_CALIBRATION[b] or spec["original_reference_calibration"] != ORIGINAL_CALIBRATION[b] or spec["reference_fallback"] is not False or spec["seed"] != 20261111+b:
            raise ValueError("Deployment does not reconstruct original v4 reference members")
        if [head["audit"]["calibration_fold"] for head in heads] != expected_calibrations:
            raise ValueError("Verified model membership/order differs")
        for head_spec, head in zip(spec["heads"], heads):
            c = head["audit"]["calibration_fold"]
            fit = read_json_unique(Path(head["audit"]["fit_path"]))
            split = fit["split"]
            if head_spec["calibration_fold"] != c or head_spec["training_folds"] != [fold for fold in range(5) if fold not in (b, c)] or head_spec["excluded_training_folds"] != sorted((b, c)):
                raise ValueError("Deployment train/calibration exclusions differ")
            if fit["seed"] != spec["seed"] or split["outer_fold"] != b or split["calibration_fold"] != c:
                raise ValueError("Reused head seed/source partition differs")
            for part in ("training", "calibration"):
                expected = head_spec["counts"][part]
                ids = split[f"{part}_ids"]
                if len(ids) != expected["n"] or fingerprint(ids) != expected["ids_sha256"] or split[f"{part}_groups"] != expected["groups"]:
                    raise ValueError("Reused head IDs/order/source groups differ from frozen v6 deployment schedule")
            audit.append({"bundle": b, "calibration": c, "model_sha256": head["audit"]["model_sha256"],
                          "training_ids_sha256": head_spec["counts"]["training"]["ids_sha256"],
                          "calibration_ids_sha256": head_spec["counts"]["calibration"]["ids_sha256"]})
    return audit


def run(args):
    if args.threads < 1 or args.out.exists():
        raise ValueError("Positive thread count and a new output directory are required")
    # This must remain the first substantive operation. A failed scientific gate
    # cannot trigger model loading, test inference, or output directory creation.
    decision, independent, config, identity = load_gate(args.run, args.decision, args.verification)
    selected = decision["selected_method"]
    required_votes = int(selected.rsplit("_", 1)[1])
    bundles, v5_config, v5_identity, bundle_audits = load_verified_heads(args.models, args.model_verification)
    deployment_audit = verify_deployment_schedule(config, v5_config, bundles)
    with zipfile.ZipFile(args.base_zip) as archive:
        if archive.namelist().count(BASE_MEMBER) != 1:
            raise ValueError("Exact teammate base member must occur once")
        raw = archive.read(BASE_MEMBER)
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Base differs from exact teammate0.6324079 bytes")
    base_path = args.feature_cache / "base_teammate_0.6324079.json"
    if sha256_file(base_path) != BASE_SHA256:
        raise ValueError("Cached base bytes differ from exact teammate base")
    base = read_json_unique(base_path)
    assert_preserved(base, base)
    with args.test_images.open(encoding="utf-8-sig", newline="") as handle:
        official_keys = [row["filename"] for row in csv.DictReader(handle)]
    if len(official_keys) != 1392 or len(set(official_keys)) != 1392 or list(base) != official_keys:
        raise ValueError("Exact1392 official keys/order required")
    for key in official_keys:
        parts = key.split("/")
        if len(parts) != 4 or parts[0] != "test" or parts[1] not in ("EO", "IR") or parts[2] != "image" or Path(parts[3]).name != parts[3]:
            raise ValueError("Unexpected image key")
        if not (args.test_root / parts[1] / "image" / parts[3]).is_file():
            raise FileNotFoundError(key)
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if sum(map(len, base.values())) != 63417 or any(obj["label"] not in IR_LABELS or "score" in obj or "confidence" in obj for key in ir_keys for obj in base[key]):
        raise ValueError("Expected original63417 objects and score-free IR candidates")
    data, images, cache_summary, locations = load_cached_test(args, base, v5_config)
    v4_path = args.feature_cache / V4_FILENAME
    if sha256_file(v4_path) != V4_SHA256 or cache_summary["artifacts"][V4_FILENAME] != V4_SHA256:
        raise ValueError("Exact previously submitted v4 artifact required")
    v4 = read_json_unique(v4_path)
    assert_preserved(base, v4)
    if sum(obj["label"] == "hotspot" for key in ir_keys for obj in v4[key]) != 711:
        raise ValueError("Expected all711 original v4 hotspots")
    if sum(obj["label"] == "crack" for key in base if modality_of(key) == "EO" for obj in base[key]) != 39:
        raise ValueError("Expected all39 original EO cracks")
    code_names = sorted(set(config["code"]) | set(decision["code"]) | {
        "scripts/ir_hotspot/make_guarded_vote_submission.py", "scripts/ir_hotspot/make_source_vote_submission.py",
        "scripts/ir_hotspot/make_test_submission.py", "aicup/ir_guarded_vote.py", "aicup/ir_source_ensemble.py",
    })
    manifest = {
        "schema": 1, "policy": POLICY, "run_fingerprint": identity, "selected_method": selected,
        "required_votes": required_votes, "run": str(args.run.resolve()),
        "comparison_sha256": sha256_file(args.run / "comparison.json"),
        "decision": {"path": str(args.decision.resolve()), "sha256": sha256_file(args.decision)},
        "verification": {"path": str(args.verification.resolve()), "sha256": sha256_file(args.verification),
                         "decision_report_path": str((args.verification.parent / "decision_independent_verification.json").resolve()),
                         "decision_report_sha256": independent["decision_independent_verification_sha256"],
                         "decision_verifier_path": str((args.verification.parent / "verify_decision.py").resolve()),
                         "decision_verifier_sha256": independent["decision_verifier_code_sha256"]},
        "models": {"path": str(args.models.resolve()), "run_fingerprint": v5_identity,
                   "comparison_sha256": sha256_file(args.models / "comparison.json"),
                   "verification_path": str(args.model_verification.resolve()), "verification_sha256": sha256_file(args.model_verification)},
        "base": {"zip": str(args.base_zip.resolve()), "zip_sha256": sha256_file(args.base_zip), "member": BASE_MEMBER, "sha256": BASE_SHA256},
        "reference_v4": {"path": str(v4_path.resolve()), "sha256": V4_SHA256},
        "feature_cache": {"path": str(args.feature_cache.resolve()), "summary_sha256": sha256_file(args.feature_cache / "summary.json"),
                          "verification_path": str(args.cache_verification.resolve()), "verification_sha256": sha256_file(args.cache_verification),
                          "features_sha256": sha256_file(args.feature_cache / "test_features.npz"),
                          "source_images_sha256": sha256_file(args.feature_cache / "source_images.json")},
        "test_images": {"path": str(args.test_images.resolve()), "sha256": sha256_file(args.test_images)},
        "deployment_schedule": config["deployment_schedule"], "deployment_model_identity": deployment_audit,
        "bundles": bundle_audits, "code": {name: sha256_file(ROOT / name) for name in code_names},
        "manifest_fixed_in_memory_before_prediction": True,
    }
    valid, features = data["valid"], data["features"]
    protected = [loc for loc, keep in zip(locations, valid) if not keep]
    rows = {loc: index for index, loc in enumerate(locations)}
    baseline_binary = np.asarray([int(base[key][index]["label"] == "hotspot") for key, index in locations], np.uint8)
    flatten = lambda mapping: np.asarray([mapping[key][index] for key, index in locations], np.uint8)
    bundle_maps, bundle_votes, reference_maps, head_scores, head_decisions = [], [], [], [], []
    head_ids, head_bundles, thresholds, head_reports = [], [], [], []
    bundle_reports, reference_members = [], []
    with threadpool_limits(limits=args.threads):
        for b, members in enumerate(bundles):
            maps = {}
            for head in members:
                audit = head["audit"]
                values = baseline_binary.astype(np.float64)
                if valid.any():
                    values[valid] = head["model"].predict_proba(features[valid])[:, 1]
                if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                    raise ValueError("Invalid classifier probabilities")
                mapping = {key: [float(values[rows[(key, index)]]) for index in range(len(base[key]))] for key in ir_keys}
                head_map, nms = deduplicate_decisions(base, mapping, head["threshold"], protected=protected)
                if any(head_map[key][index] != int(base[key][index]["label"] == "hotspot") for key, index in protected):
                    raise ValueError("Protected object changed in a head")
                maps[audit["calibration_fold"]] = head_map
                head_scores.append(values)
                head_decisions.append(flatten(head_map))
                head_ids.append(audit["id"])
                head_bundles.append(b)
                thresholds.append(head["threshold"])
                head_reports.append({**audit, "nms": nms, "hotspots": int(head_decisions[-1].sum())})
                print(f"bundle{b} cal{audit['calibration_fold']}: hotspots={int(head_decisions[-1].sum())}", flush=True)
            prediction, votes, aggregate = strict_majority_maps(base, list(maps.values()))
            bundle_maps.append({key: [int(obj["label"] == "hotspot") for obj in prediction[key]] for key in ir_keys})
            bundle_votes.append(votes)
            bundle_reports.append(aggregate)
            reference_maps.append(maps[ORIGINAL_CALIBRATION[b]])
            reference_members.append({"bundle": b, "calibration": ORIGINAL_CALIBRATION[b], "seed": 20261111+b})
    reconstructed, reference_votes, reference_aggregation = strict_majority_maps(base, reference_maps)
    if reconstructed != v4:
        raise ValueError("Recomputed full v4 reference differs from previously submitted JSON; no output created")
    output, guard = guarded_additions(base, v4, bundle_maps, required_votes=required_votes, protected=protected)
    preservation = assert_preserved(base, output)
    if list(output) != official_keys or sum(map(len, output.values())) != 63417:
        raise ValueError("Final image/object counts or order changed")
    retained = 0
    for key, objects in v4.items():
        if modality_of(key) == "EO":
            if output[key] != objects or objects != base[key]:
                raise ValueError("EO objects changed")
        else:
            for index, obj in enumerate(objects):
                if obj["label"] == "hotspot":
                    if output[key][index] != obj:
                        raise ValueError("An original v4 hotspot dictionary or reason changed")
                    retained += 1
    if retained != 711 or any(output[key][index] != base[key][index] for key, index in protected):
        raise ValueError("V4 hotspot/protected preservation failed")
    final_maps = {key: [int(obj["label"] == "hotspot") for obj in output[key]] for key in ir_keys}
    final_vote_counts = np.sum(np.stack([flatten(mapping) for mapping in bundle_maps]), axis=0, dtype=np.uint8)
    changes = [{"key": key, "object_index": index, "before": v4[key][index]["label"], "after": output[key][index]["label"],
                "bundle_votes": int(final_vote_counts[row])}
               for row, (key, index) in enumerate(locations) if v4[key][index] != output[key][index]]
    if any(row["before"] != "solar_panel" or row["after"] != "hotspot" for row in changes):
        raise ValueError("Final result contains a non-additive change relative to v4")
    if any(sha256_file(ROOT / name) != digest for name, digest in manifest["code"].items()):
        raise ValueError("Producer/source code changed during prediction")
    if sha256_file(args.decision) != manifest["decision"]["sha256"] or sha256_file(args.verification) != manifest["verification"]["sha256"]:
        raise ValueError("Decision or independent audit changed during prediction")
    if sha256_file(Path(manifest["verification"]["decision_report_path"])) != manifest["verification"]["decision_report_sha256"] or sha256_file(Path(manifest["verification"]["decision_verifier_path"])) != manifest["verification"]["decision_verifier_sha256"]:
        raise ValueError("Independent decision evidence changed during prediction")
    # Do not create an output directory until every gate and exact reconstruction
    # has succeeded. All inference artifacts below are new, separate files.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    (out / "base_teammate_0.6324079.json").write_bytes(raw)
    shutil.copyfile(v4_path, out / "reference_v4_submission.json")
    shutil.copyfile(args.decision, out / "scientific_decision.json")
    shutil.copyfile(args.verification, out / "v6_independent_verification.json")
    shutil.copyfile(manifest["verification"]["decision_report_path"], out / "decision_independent_verification.json")
    shutil.copyfile(manifest["verification"]["decision_verifier_path"], out / "decision_verifier.py")
    for name in ("test_features.npz", "source_images.json"):
        shutil.copyfile(args.feature_cache / name, out / name)
    for name in code_names:
        dest = out / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for head in head_reports:
        write_json(out / "heads" / head["id"] / "nms.json", head["nms"])
    for b in range(5):
        write_json(out / "bundles" / f"bundle{b}" / "decisions.json", bundle_maps[b])
        write_json(out / "bundles" / f"bundle{b}" / "votes.json", bundle_votes[b])
    np.savez_compressed(out / "test_scores_votes.npz", object_keys=data["object_keys"], object_indices=data["object_indices"],
                        head_ids=np.asarray(head_ids), head_bundles=np.asarray(head_bundles, np.int8), thresholds=np.asarray(thresholds),
                        raw_scores=np.stack(head_scores), post_nms_decisions=np.stack(head_decisions),
                        bundle_vote_counts=np.stack([flatten(mapping) for mapping in bundle_votes]),
                        bundle_decisions=np.stack([flatten(mapping) for mapping in bundle_maps]),
                        bundle_required_votes=np.asarray([2, 2, 2, 2, 3], np.uint8),
                        reference_votes=flatten(reference_votes), reference_decisions=flatten({key: [int(o["label"] == "hotspot") for o in v4[key]] for key in ir_keys}),
                        final_vote_counts=final_vote_counts, final_decisions=flatten(final_maps), protected=~valid)
    write_json(out / "guard.json", guard)
    write_json(out / "label_changes_vs_v4.json", changes)
    submission = out / SUBMISSION_NAME
    submission.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    checker = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"
    command = [sys.executable, "-X", "utf8", str(checker), "--check", str(submission), "--test-images", str(args.test_images)]
    checked = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=False)
    (out / "official_format_check.log").write_text(checked.stdout+checked.stderr, encoding="utf-8")
    if checked.returncode:
        raise ValueError("Official submission format check failed")
    if any(sha256_file(ROOT / name) != digest or sha256_file(out / "source_snapshot" / name) != digest for name, digest in manifest["code"].items()):
        raise ValueError("Producer source snapshot changed during output")
    by_color = {}
    for name, color in (("grayscale", False), ("color", True)):
        keys = {row["key"] for row in images if row["is_color"] == color}
        by_color[name] = {"images": len(keys), "v4_hotspots": sum(o["label"] == "hotspot" for key in keys for o in v4[key]),
                          "final_hotspots": sum(o["label"] == "hotspot" for key in keys for o in output[key]),
                          "added": sum(row["key"] in keys for row in changes)}
    artifacts = {str(path.relative_to(out)).replace("\\", "/"): sha256_file(path) for path in sorted(out.rglob("*")) if path.is_file()}
    summary = {"schema": 1, "complete": True, "uploaded": False, "policy": POLICY, "run_fingerprint": identity,
               "selected_method": selected, "required_votes": required_votes, "submission": str(submission),
               "test_image_count": len(base), "valid_ir_objects": int(valid.sum()), "unscorable_objects": [list(loc) for loc in protected],
               "before_teammate": class_counts(base), "reference_v4": class_counts(v4), "after": class_counts(output),
               "exact_v4_reconstructed": True, "reference_members": reference_members, "reference_aggregation": reference_aggregation,
               "v4_hotspot_dictionaries_retained": retained, "added": len(changes), "preservation": preservation,
               "bundle_aggregation": bundle_reports, "heads": [{k: v for k, v in h.items() if k != "nms"} for h in head_reports],
               "by_color": by_color, "scientific_gate_passed": True, "independent_audit_decision_bound": True,
               "official_check": {"exit_code": checked.returncode, "checker_sha256": sha256_file(checker), "command": command},
               "artifacts": artifacts}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {**artifacts, "summary.json": sha256_file(out / "summary.json")})
    print(json.dumps({"submission": str(submission), "selected_method": selected, "added": len(changes),
                      "v4_hotspots_retained": retained, "after": summary["after"], "preservation": preservation}, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6")
    parser.add_argument("--decision", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6_evaluation/decision.json")
    parser.add_argument("--verification", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6_audit/v6_independent_verification.json")
    parser.add_argument("--models", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5")
    parser.add_argument("--model-verification", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5_audit/v5_independent_verification.json")
    parser.add_argument("--base-zip", type=Path, default=ROOT / "others/AI_CUP_best_submission_0.6324079.zip")
    parser.add_argument("--feature-cache", type=Path, default=ROOT / "outputs/ir_hotspot/test_tempered_v4_20261111")
    parser.add_argument("--cache-verification", type=Path, default=ROOT / "outputs/ir_hotspot/test_submission_audit_20261111/scores_votes_independent_verification.json")
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    parser.add_argument("--test-images", type=Path, default=ROOT / "external/evaluation_kit/author-kit_1012/test_images.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/test_guarded_vote_v6_20261111")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
