"""Evaluate frozen guarded-vote candidates with held-out cause/text-risk checks."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_text_risk import CachedBertScorer, build_proxy_references, evaluate_text_risk
from scripts.ir_hotspot.compare_pretrained import fingerprint, write_json


def run(args):
    if args.out.exists():
        raise FileExistsError("Use a new evaluation output directory")
    report = read_json_unique(args.run / "comparison.json")
    saved = read_json_unique(args.run / "config.json")
    config = saved["config"]
    if not report.get("complete") or report["run_fingerprint"] != saved["run_fingerprint"] or fingerprint(config) != saved["run_fingerprint"]:
        raise ValueError("Complete, fingerprinted five-fold experiment required")
    if report["config"] != config or sorted(row["outer_fold"] for row in report["folds"]) != list(range(5)):
        raise ValueError("Experiment configuration/folds differ")
    for name, digest in config["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(args.run / "source_snapshot" / name) != digest:
            raise ValueError(f"Training source changed: {name}")
    artifacts = read_json_unique(args.run / "artifacts.json")
    if artifacts["run_fingerprint"] != saved["run_fingerprint"]:
        raise ValueError("Artifact identity differs")
    for name, digest in artifacts["artifacts"].items():
        if sha256_file(args.run / name) != digest:
            raise ValueError(f"Training artifact changed: {name}")
    reference = config["reference"]
    historical = config["historical_anchor"]
    candidates = config["candidate_order"]
    if candidates not in (["guarded_add_5", "guarded_add_4", "guarded_add_3"],
                           ["guarded_fraction_80", "guarded_fraction_70", "guarded_fraction_60"]):
        raise ValueError("Candidate priority changed")
    methods = list(report["pooled"])
    required_artifacts = {"config.json", "comparison.json", "manifest.json"}
    for outer in range(5):
        required_artifacts.update({f"fold{outer}/{name}" for name in ("ground_truth.json", "base_predictions.json", "report.json")})
        required_artifacts.update({f"fold{outer}/{method}/{name}" for method in methods for name in ("predictions.json", "report.json")})
    if required_artifacts - artifacts["artifacts"].keys():
        raise ValueError("Artifact manifest omits required fold/evaluation inputs")
    competition = Path(config["source_paths"]["competition"])
    if sha256_file(competition / "metadata.json") != config["competition_manifest_sha256"]:
        raise ValueError("Competition manifest identity changed")
    competition_meta = read_json_unique(competition / "metadata.json")
    if sha256_file(competition / "ground_truth_raw.json") != competition_meta["outputs"]["ground_truth_raw.json"]["sha256"]:
        raise ValueError("Original ground truth identity changed")
    original_truth = read_json_unique(competition / "ground_truth_raw.json")
    predictions = {method: {} for method in methods}
    truth, fold_by_key = {}, {}
    for row in report["folds"]:
        outer = row["outer_fold"]
        folder = args.run / f"fold{outer}"
        gt = read_json_unique(folder / "ground_truth.json")
        if set(truth) & set(gt):
            raise ValueError("Outer folds overlap")
        truth.update(gt)
        fold_by_key.update({key: outer for key in gt})
        for method in methods:
            pred = read_json_unique(folder / method / "predictions.json")
            if list(pred) != list(gt):
                raise ValueError("Method prediction keys/order differ from fixed fold")
            predictions[method].update(pred)
    if truth != original_truth:
        raise ValueError("Combined five-fold GT is not exactly the complete original GT")
    features_path = Path(config["source_paths"]["features"])
    stem_groups, stem_folds = {}, {}
    for name in ("gt", "candidates"):
        if sha256_file(features_path / f"{name}.npz") != config["features"][name]:
            raise ValueError("Feature identity changed")
        with np.load(features_path / f"{name}.npz", allow_pickle=False) as data:
            for stem, group, fold in zip(data["stems"].tolist(), data["groups"].tolist(), data["folds"].tolist()):
                if stem in stem_groups and stem_groups[stem] != group:
                    raise ValueError("A training frame has inconsistent source groups")
                if stem in stem_folds and stem_folds[stem] != fold:
                    raise ValueError("A training frame has inconsistent folds")
                stem_groups[stem] = group
                stem_folds[stem] = fold
    group_by_key = {key: stem_groups[Path(key).stem] for key in truth}
    if any(fold_by_key[key] != stem_folds[Path(key).stem] for key in truth):
        raise ValueError("Ground-truth key was assigned to the wrong outer fold")
    refs = build_proxy_references(truth)
    args.out.mkdir(parents=True)
    sources = ("scripts/ir_hotspot/evaluate_guarded_vote.py", "aicup/ir_text_risk.py", "aicup/reasons.py", "aicup/official_eval.py")
    code = {name: sha256_file(ROOT / name) for name in sources}
    for name in sources:
        target = args.out / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    scorer = CachedBertScorer(cache_path=args.out / "bert_pair_cache.json", threads=args.threads)
    risks, compact = {}, {}
    for method in methods:
        print(f"Evaluating source coverage and offline text proxy: {method}", flush=True)
        risk = evaluate_text_risk(predictions[method], truth,
                                  reference_predictions=predictions[reference], references=refs, scorer=scorer,
                                  fold_by_key=fold_by_key, group_by_key=group_by_key)
        write_json(args.out / f"{method}.text_risk.json", risk)
        risks[method] = risk
        pooled = risk["pooled"]
        compact[method] = {"TIoU_hotspot": report["pooled"][method]["TIoU_hotspot"],
                           "F1_TIoU": report["pooled"][method]["F1_TIoU"],
                           "hotspot_R": report["pooled"][method]["per_class"]["hotspot"]["R"],
                           "proxy_F1_TEXT": pooled["proxy_F1_TEXT"], "proxy_raw_text": pooled["raw_text"],
                           "local_cause_matches": {family: {key: value[key] for key in ("n_gt", "n_matched", "n_missed", "lost", "gained", "mean_s")}
                                                    for family, value in pooled["families"].items()},
                           "zero_coverage_families": pooled["zero_coverage_families"],
                           "lost_baseline_matched_gt": len(pooled["lost_gt_ids"]),
                           "pooled_dominance": pooled["dominance_vs_reference"]}
    gates = {}
    for method in candidates:
        metric = report["pooled"][method]
        checks = {}
        for baseline in (reference, historical):
            before = report["pooled"][baseline]
            checks[f"hotspot_tiou_strictly_better_than_{baseline}"] = metric["TIoU_hotspot"] > before["TIoU_hotspot"]
            checks[f"f1_tiou_not_lower_than_{baseline}"] = metric["F1_TIoU"] >= before["F1_TIoU"] - 1e-12
            checks[f"hotspot_recall_not_lower_than_{baseline}"] = metric["per_class"]["hotspot"]["R"] >= before["per_class"]["hotspot"]["R"] - 1e-12
        for subset, risk in [("pooled", risks[method]["pooled"]), *[(f"fold{fold}", value) for fold, value in risks[method]["per_fold"].items()]]:
            checks.update({f"{subset}_{name}": value is True for name, value in risk["dominance_vs_reference"].items()})
        checks["pooled_no_zero_coverage_family"] = not risks[method]["pooled"]["zero_coverage_families"]
        checks["geometry_and_eo_preserved_all_folds"] = all(
            row["methods"][method]["preservation"]["geometry_preserved"] and row["methods"][method]["preservation"]["eo_preserved"]
            for row in report["folds"])
        checks["all_reference_hotspot_objects_retained"] = all(
            row["methods"][method]["guard"]["baseline_hotspots_retained"] == row["methods"][reference]["metrics"]["per_class"]["hotspot"]["n_pred"]
            for row in report["folds"])
        gates[method] = {"passed": all(checks.values()), "checks": checks,
                         "failed_checks": [name for name, passed in checks.items() if not passed]}
    selected = next((method for method in candidates if gates[method]["passed"]), None)
    result = {"schema": 1, "run_fingerprint": saved["run_fingerprint"],
              "comparison_sha256": sha256_file(args.run / "comparison.json"),
              "artifact_manifest_sha256": sha256_file(args.run / "artifacts.json"),
              "code": code, "reference": reference, "historical_anchor": historical,
              "candidate_priority": candidates, "metrics": compact, "gates": gates,
              "selected_method": selected, "scientific_gate_passed": selected is not None,
              "test_submission_ready": False,
              "artifacts": {str(path.relative_to(args.out)).replace("\\", "/"): sha256_file(path)
                            for path in sorted(args.out.rglob("*")) if path.is_file()},
              "remaining_requirement_if_passed": "Independent verification plus exact reconstruction of full-data v4 and voting heads before generating a test submission",
              "scorer": scorer.metadata,
              "limits": ["Repeated development folds; selected candidate is not an unbiased estimate of future test gains.",
                         "All nested head training/calibration excludes the outer fold; existing detector best.pt selection remains a prior limitation.",
                         "Keyword-family coverage and local reference-bank TEXT are proxies, not official hidden-category scores.",
                         "Training/validation are gray; colored test-domain generalization is unverified.",
                         "No test-set prediction, threshold tuning, or upload performed by this evaluation."]}
    if any(sha256_file(ROOT / name) != digest for name, digest in code.items()):
        raise ValueError("Text evaluation code changed during execution")
    write_json(args.out / "decision.json", result)
    print({"selected": selected, "pooled": {name: {k: v for k, v in values.items() if k in ("TIoU_hotspot", "F1_TIoU", "proxy_F1_TEXT", "proxy_raw_text")}
                                           for name, values in compact.items()},
           "failed_checks": {name: values["failed_checks"] for name, values in gates.items()}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/guarded_vote_v6_evaluation")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
