"""Compare frozen pretrained IR features on the exact v1 outer/calibration folds.

Primary policy keeps the legacy inner-calibration grid for a direct pipeline comparison.
Exact inner calibration and fixed0.5 are predeclared secondary policies; outer labels
are never used to choose a threshold or train a classifier. Geometry and EO stay fixed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits

from aicup.ir_hotspot_classifier import binary_metrics, calibration_threshold
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of
from aicup.ir_pretrained import sha256_file
from aicup.ir_pretrained_head import fit_head, calibrate_threshold_exact


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_features(root, name):
    path, meta_path = root / f"{name}.npz", root / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("complete") or sha256_file(path) != meta["output_sha256"]:
        raise ValueError(f"Missing/incomplete/modified feature artifact: {name}")
    with np.load(path, allow_pickle=False) as handle:
        data = {k: handle[k] for k in handle.files}
    if len(set(data["ids"].tolist())) != len(data["ids"]) or not np.isfinite(data["features"]).all():
        raise ValueError("Invalid feature IDs or nonfinite embeddings")
    return data, meta


def encoder_identity(meta):
    e = meta["recipe"]["encoder"]
    return {k: e.get(k) for k in ("encoder", "feature", "feature_dim", "model_sha256", "config_sha256", "resize", "interpolation", "mean", "std")}


def pool_metrics(rows):
    per_class = {}
    for label in ("solar_panel", "hotspot", "crack"):
        components = [r["per_class"][label] for r in rows]
        ng, npred = sum(c["n_gt"] for c in components), sum(c["n_pred"] for c in components)
        recall = sum(c["R"] * c["n_gt"] for c in components) / ng if ng else 0.
        precision = sum(c["P"] * c["n_pred"] for c in components) / npred if npred else 0.
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.
        per_class[label] = {"F1": f1, "R": recall, "P": precision, "n_gt": ng, "n_pred": npred}
    present = [v["F1"] for v in per_class.values() if v["n_gt"] or v["n_pred"]]
    return {"F1_TIoU": float(np.mean(present)) if present else 0.,
            **{f"TIoU_{k}": v["F1"] for k, v in per_class.items()}, "per_class": per_class}


def score_map(base, keys, indices, probabilities, unscorable):
    if len(keys) != len(indices) or len(keys) != len(probabilities):
        raise ValueError("Score and candidate row lengths differ")
    scores = {k: [None] * len(v) for k, v in base.items() if modality_of(k) == "IR"}
    for key, index in unscorable:
        if key not in scores:
            continue
        if not 0 <= index < len(scores[key]) or scores[key][index] is not None:
            raise ValueError("Invalid duplicate/unscorable index")
        scores[key][index] = 1. if base[key][index]["label"] == "hotspot" else 0.
    for key, index, value in zip(keys, indices, probabilities):
        if key not in scores or not 0 <= index < len(scores[key]) or scores[key][index] is not None:
            raise ValueError("Invalid/duplicate candidate index")
        scores[key][index] = float(value)
    if any(v is None for row in scores.values() for v in row):
        raise ValueError("Not every fixed IR object has a score or explicit exclusion")
    return scores


def metrics_with_fixed_eo(predictions, truth, eo_metrics):
    """EO is immutable: reuse its exact statistics and score only changing IR objects."""
    ir_predictions = {k: v for k, v in predictions.items() if modality_of(k) == "IR"}
    ir_truth = {k: truth[k] for k in ir_predictions}
    return pool_metrics([eo_metrics, localisation_metrics(ir_predictions, ir_truth)])


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    previous = json.loads(args.reference.read_text(encoding="utf-8"))
    if sorted(f["outer_fold"] for f in previous["folds"]) != list(range(5)):
        raise ValueError("Reference must contain exactly the original five outer folds")
    competition = args.competition
    meta = json.loads((competition / "metadata.json").read_text(encoding="utf-8"))
    if sha256_file(competition / "metadata.json") != previous["competition_manifest_sha256"]:
        raise ValueError("Competition data differ from v1 comparison")
    for name in ("base_predictions.json", "ground_truth_raw.json", "gt_crops.npz", "candidate_crops.npz", "excluded_crops.json"):
        if sha256_file(competition / name) != meta["outputs"][name]["sha256"]:
            raise ValueError(f"Modified competition source: {name}")
    palettes = args.train_palettes.split(",")
    if "original" not in palettes or len(set(palettes)) != len(palettes):
        raise ValueError("Training palettes must be unique and include original")
    features, feature_meta = {}, {}
    required = [f"gt_{p}" for p in palettes] + [f"candidates_{p}" for p in ("original", "inferno", "magma")] + ["external_original"]
    for name in required:
        features[name], feature_meta[name] = load_features(args.features, name)
    identity = encoder_identity(feature_meta["gt_original"])
    if any(encoder_identity(m) != identity for m in feature_meta.values()):
        raise ValueError("Cannot mix encoder versions or normalisation recipes")
    gt, cand, ext = features["gt_original"], features["candidates_original"], features["external_original"]
    for palette in palettes:
        name = f"gt_{palette}"
        if any(not np.array_equal(features[name][k], gt[k]) for k in gt if k != "features"):
            raise ValueError("GT palette features lost source alignment")
        if feature_meta[name]["recipe"]["source_sha256"] != meta["outputs"]["gt_crops.npz"]["sha256"]:
            raise ValueError("GT palette features came from different crop data")
    for palette in ("original", "inferno", "magma"):
        name = f"candidates_{palette}"
        if any(not np.array_equal(features[name][k], cand[k]) for k in cand if k != "features"):
            raise ValueError("Candidate palette features lost source alignment")
        if feature_meta[name]["recipe"]["source_sha256"] != meta["outputs"]["candidate_crops.npz"]["sha256"]:
            raise ValueError("Candidate palette features came from different crop data")
    if feature_meta["gt_original"]["recipe"]["source_sha256"] != meta["outputs"]["gt_crops.npz"]["sha256"]:
        raise ValueError("GT features came from different crops")
    if feature_meta["candidates_original"]["recipe"]["source_sha256"] != meta["outputs"]["candidate_crops.npz"]["sha256"]:
        raise ValueError("Candidate features came from different crops")
    if feature_meta["external_original"]["recipe"]["source_sha256"] != previous["external_manifest_sha256"]:
        raise ValueError("External selection changed from v1")
    train_external = ext["split"] == "train"
    if set(ext["groups"][train_external]) & set(ext["groups"][~train_external]):
        raise ValueError("External train/validation group leakage")
    base_raw = json.loads((competition / "base_predictions.json").read_text(encoding="utf-8"))
    truth = json.loads((competition / "ground_truth_raw.json").read_text(encoding="utf-8"))
    confidence = previous["protocol"]["detector_confidence"]
    base, remap = {}, {}
    for key, objects in base_raw.items():
        base[key] = []
        for index, obj in enumerate(objects):
            if float(obj.get("score", 1.)) >= confidence:
                remap[(key, index)] = len(base[key])
                base[key].append(obj)
    keep = np.array([(k, int(i)) in remap for k, i in zip(cand["keys"], cand["object_indices"])])
    keys = cand["keys"][keep]
    indices = np.array([remap[(k, int(i))] for k, i in zip(keys, cand["object_indices"][keep])])
    folds = cand["folds"][keep]
    excluded = json.loads((competition / "excluded_crops.json").read_text(encoding="utf-8"))
    unscorable = [(r["key"], remap[(r["key"], r["object_index"])]) for r in excluded
                 if r["kind"] == "candidate" and (r["key"], r["object_index"]) in remap]
    invariant = assert_preserved(base, base)
    expected = previous["pooled"]["official_only"]["preservation"]
    if any(invariant[k] != expected[k] for k in ("geometry_sha256", "eo_sha256", "total_objects")):
        raise ValueError("Fixed geometry or EO differs from v1")
    config = {"encoder": identity, "C": args.C, "external_weight": args.external_weight,
              "seed": args.seed, "train_palettes": palettes, "reference_sha256": sha256_file(args.reference),
              "features": {k: v["output_sha256"] for k, v in feature_meta.items()},
              "code": {p: sha256_file(ROOT / p) for p in
                       ("aicup/ir_pretrained_head.py", "scripts/ir_hotspot/compare_pretrained.py")}}
    run_id = fingerprint(config)
    report = {"schema": 1, "run_fingerprint": run_id, "config": config, "preservation": invariant,
        "protocol": {"primary_threshold": "legacy_grid", "secondary_thresholds": ["fixed_0.5", "exact_calibration"],
            "folds": "Identical outer, calibration and training groups to v1; no outer model or threshold selection",
            "pretraining": f"Frozen {identity['encoder']}; only regularized linear classification head fitted",
            "external": f"Secondary experiment jointly fits head with {args.external_weight:.1%} external weight; external val never trained",
            "augmentation": "Original plus fixed INFERNO/MAGMA train crops; unlike v1 no stochastic flips/brightness",
            "crop": "Same64x32 crop pixels as v1, resized to encoder input; no geometry or crop-policy repair",
            "limitation": "Existing OOF detector used its validation to select best.pt; exact teammate OOF unavailable",
            "post_diagnosis": "Same development folds reused after v1 diagnosis; not a new untouched test",
            "text_evaluated": False}, "reference": previous["pooled"], "folds": []}
    methods = ("pretrained_official", "pretrained_external_joint")
    for previous_fold in previous["folds"]:
        outer, cal = previous_fold["outer_fold"], previous_fold["calibration_fold"]
        train = (gt["folds"] != outer) & (gt["folds"] != cal)
        calibration, validation = gt["folds"] == cal, gt["folds"] == outer
        for mask, field in ((train, "training_groups"), (calibration, "calibration_groups"), (validation, "validation_groups")):
            if sorted(set(gt["groups"][mask].tolist())) != previous_fold[field]:
                raise ValueError("Training/calibration/validation split differs from v1")
        stems = set(next(f["val_stems"] for f in meta["fold_metadata"] if f["modality"] == "IR" and f["fold"] == outer))
        base_fold = {k: v for k, v in base.items() if Path(k).stem in stems}
        truth_fold = {k: truth[k] for k in base_fold}
        eo_predictions = {k: v for k, v in base_fold.items() if modality_of(k) == "EO"}
        eo_metrics = localisation_metrics(eo_predictions, {k: truth_fold[k] for k in eo_predictions})
        candidate_mask = folds == outer
        row = {k: previous_fold[k] for k in ("outer_fold", "calibration_fold", "training_groups", "calibration_groups", "validation_groups")}
        row["methods"] = {}
        train_X = np.concatenate([features[f"gt_{p}"]["features"][train] for p in palettes])
        train_y = np.tile(gt["labels"][train], len(palettes))
        for method in methods:
            directory = args.out / f"fold{outer}" / method
            done = directory / "report.json"
            if done.exists():
                result = json.loads(done.read_text(encoding="utf-8"))
                if result["run_fingerprint"] != run_id:
                    raise ValueError("Resume config/data/code changed; use a new output directory")
                if sha256_file(directory / "head.npz") != result["head_sha256"]:
                    raise ValueError("Saved head changed")
                row["methods"][method] = result
                print(f"Verified completed fold{outer} {method}", flush=True)
                continue
            print(f"Training fold{outer} {method}, panels={train.sum()}, copies={len(train_X)}, cal={cal}", flush=True)
            started = time.perf_counter()
            kwargs = {} if method == "pretrained_official" else {
                "external_X": ext["features"][train_external], "external_y": ext["labels"][train_external],
                "external_sources": ext["dataset"][train_external], "external_weight": args.external_weight}
            with threadpool_limits(limits=args.threads):
                head, fitting = fit_head(train_X, train_y, C=args.C, seed=args.seed + outer, **kwargs)
                cal_scores = head.predict_proba(gt["features"][calibration])
                legacy, grid = calibration_threshold(gt["labels"][calibration], cal_scores)
                exact, exact_info = calibrate_threshold_exact(gt["labels"][calibration], cal_scores)
                thresholds = {"legacy_grid": legacy, "fixed_0.5": .5, "exact_calibration": exact}
                val_scores = head.predict_proba(gt["features"][validation])
                train_scores = head.predict_proba(gt["features"][train])
            directory.mkdir(parents=True, exist_ok=True)
            head.save(directory / "head.npz")
            result = {"run_fingerprint": run_id, "head_sha256": sha256_file(directory / "head.npz"),
                "fit": fitting, "thresholds": thresholds, "legacy_grid": grid, "exact_calibration": exact_info,
                "train_classification": binary_metrics(gt["labels"][train], train_scores, legacy),
                "cal_classification": binary_metrics(gt["labels"][calibration], cal_scores, legacy),
                "validation_classification": {p: binary_metrics(gt["labels"][validation], val_scores, t) for p, t in thresholds.items()},
                "policies": {}, "synthetic_palettes": {}}
            for palette in ("original", "inferno", "magma"):
                with threadpool_limits(limits=args.threads):
                    probabilities = head.predict_proba(features[f"candidates_{palette}"]["features"][keep][candidate_mask])
                np.savez_compressed(directory / f"scores_{palette}.npz", ids=cand["ids"][keep][candidate_mask], scores=probabilities)
                scores = score_map(base_fold, keys[candidate_mask], indices[candidate_mask], probabilities, unscorable)
                policies = thresholds if palette == "original" else {"legacy_grid": legacy}
                by_threshold = {}
                for policy, threshold in policies.items():
                    if threshold not in by_threshold:
                        changed = apply_scores(base_fold, scores, threshold)
                        for key, index in unscorable:
                            if key in changed:
                                changed[key][index] = deepcopy(base_fold[key][index])
                        by_threshold[threshold] = {"metrics": metrics_with_fixed_eo(changed, truth_fold, eo_metrics),
                                                   "preservation": assert_preserved(base_fold, changed)}
                        if palette == "original" and policy == "legacy_grid":
                            write_json(directory / "predictions.json", changed)
                    target = result["policies"] if palette == "original" else result["synthetic_palettes"]
                    target[policy if palette == "original" else palette] = by_threshold[threshold]
            result["seconds"] = time.perf_counter() - started
            write_json(done, result)
            row["methods"][method] = result
            print(f"fold{outer} {method} hotspot={result['policies']['legacy_grid']['metrics']['TIoU_hotspot']:.6f}", flush=True)
        report["folds"].append(row)
        write_json(args.out / "comparison.partial.json", report)
    report["pooled"] = {method: {policy: pool_metrics([f["methods"][method]["policies"][policy]["metrics"] for f in report["folds"]])
                         for policy in ("legacy_grid", "fixed_0.5", "exact_calibration")} for method in methods}
    report["pooled_synthetic"] = {method: {palette: pool_metrics([f["methods"][method]["synthetic_palettes"][palette]["metrics"] for f in report["folds"]])
                                 for palette in ("inferno", "magma")} for method in methods}
    reference_crack = previous["pooled"]["fixed_detector"]["TIoU_crack"]
    if any(abs(m["TIoU_crack"] - reference_crack) > 1e-12 for values in report["pooled"].values() for m in values.values()):
        raise ValueError("Protected EO crack metric changed")
    write_json(args.out / "comparison.json", report)
    print(json.dumps(report["pooled"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "datasets/ir_hotspot_pretrained/mobilenet_s128")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1/comparison.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/pretrained_v2")
    parser.add_argument("--train-palettes", default="original,inferno,magma")
    parser.add_argument("--C", type=float, default=.01)
    parser.add_argument("--external-weight", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.C <= 0 or not 0 < args.external_weight < 1:
        raise ValueError("Invalid classifier hyperparameters")
    run(args)


if __name__ == "__main__":
    main()
