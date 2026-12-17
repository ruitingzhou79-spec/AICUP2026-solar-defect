"""Recover final v6 reporting after its NumPy-bool JSON serialization failure.

All training/fold outputs and the original frozen runner remain untouched.
This verifies completed fold artifacts and pools their saved numeric statistics.
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from scripts.ir_hotspot.compare_pretrained import fingerprint, pool_metrics, write_json


def numerically_equal(first, second):
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(numerically_equal(first[key], second[key]) for key in first)
    if isinstance(first, float) or isinstance(second, float):
        return abs(first - second) <= 1e-12
    return first == second


def run(root):
    if (root / "comparison.json").exists() or (root / "artifacts.json").exists():
        raise FileExistsError("Final output already exists; recovery must not overwrite it")
    saved = read_json_unique(root / "config.json")
    report = read_json_unique(root / "comparison.partial.json")
    config, identity = saved["config"], saved["run_fingerprint"]
    if fingerprint(config) != identity or report["run_fingerprint"] != identity or report["config"] != config:
        raise ValueError("Frozen experiment identity differs")
    if [row["outer_fold"] for row in report["folds"]] != list(range(5)):
        raise ValueError("All five finished fold reports are required")
    for name, digest in config["code"].items():
        if sha256_file(ROOT / name) != digest or sha256_file(root / "source_snapshot" / name) != digest:
            raise ValueError("Original frozen code changed")
    verified = 0
    for row in report["folds"]:
        directory = root / f"fold{row['outer_fold']}"
        if read_json_unique(directory / "report.json") != row:
            raise ValueError("Saved fold report differs from completed partial comparison")
        for name, digest in row["artifacts"].items():
            if sha256_file(directory / name) != digest:
                raise ValueError(f"Fold artifact changed: {directory / name}")
            verified += 1
    methods = list(report["folds"][0]["methods"])
    report["pooled"] = {method: pool_metrics([row["methods"][method]["metrics"] for row in report["folds"]]) for method in methods}
    reference, historical = config["reference"], config["historical_anchor"]
    if not numerically_equal(report["pooled"][historical], report["historical_reference"]):
        raise ValueError("Historical pooled reference differs")
    if any(value["TIoU_crack"] != report["historical_reference"]["TIoU_crack"] for value in report["pooled"].values()):
        raise ValueError("EO crack score changed")
    report["localization_checks_only"] = {}
    for method in config["candidate_order"]:
        metrics = report["pooled"][method]
        checks = {}
        for baseline in (reference, historical):
            before = report["pooled"][baseline]
            checks[baseline] = {
                "hotspot_tiou_strictly_better": bool(metrics["TIoU_hotspot"] > before["TIoU_hotspot"]),
                "f1_tiou_not_lower": bool(metrics["F1_TIoU"] >= before["F1_TIoU"]),
                "hotspot_recall_not_lower": bool(metrics["per_class"]["hotspot"]["R"] >= before["per_class"]["hotspot"]["R"]),
            }
        report["localization_checks_only"][method] = checks
    recovery = root / "recovery"
    recovery.mkdir(exist_ok=False)
    source = Path(__file__).resolve()
    shutil.copyfile(source, recovery / source.name)
    log = ROOT / ".runtime/guarded_vote_v6.log"
    shutil.copyfile(log, recovery / "training_failure.log")
    report["recovery"] = {"reason": "Original final reporting could not serialize NumPy boolean comparison results",
                          "operation": "Verify saved five-fold artifacts, pool unchanged saved metrics, cast check booleans to Python bool",
                          "finalizer_sha256": sha256_file(source),
                          "partial_comparison_sha256": sha256_file(root / "comparison.partial.json"),
                          "original_failure_log_sha256": sha256_file(log), "verified_fold_artifacts": verified,
                          "roundtrip_numeric_comparison_tolerance": 1e-12,
                          "models_thresholds_predictions_and_frozen_code_unchanged": True}
    report["complete"] = True
    report["complete_scope"] = "Full five-fold localization experiment; reporting recovered; final coverage/text gate remains pending"
    write_json(root / "comparison.json", report)
    artifacts = {str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
                 for path in sorted(root.rglob("*")) if path.is_file()}
    write_json(root / "artifacts.json", {"run_fingerprint": identity, "artifacts": artifacts})
    print({"recovered": True, "folds": 5, "verified_fold_artifacts": verified,
           "pooled_hotspot": {name: values["TIoU_hotspot"] for name, values in report["pooled"].items()}}, flush=True)


if __name__ == "__main__":
    run(ROOT / "outputs/ir_hotspot/guarded_vote_v6")
