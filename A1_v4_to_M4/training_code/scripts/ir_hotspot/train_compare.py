"""Train external IR pretraining and compare official-only versus external+official.

All classifier thresholds are selected on an inner held-out official fold. The outer
fold is never used for classifier training, early stopping or threshold selection.
The fixed detector OOF artifacts have their own checkpoint-selection caveat.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from aicup.ir_hotspot_classifier import (binary_metrics, calibration_threshold, cpu_state,
    predict, read_external, train_model)
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, localisation_metrics, modality_of


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def pretrain(args):
    out = args.out / "external"
    checkpoint = out / "model.pt"
    manifest_hash = digest(args.external_manifest)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved["manifest_sha256"] != manifest_hash or saved["seed"] != args.seed
                or saved["epochs"] != args.pretrain_epochs or saved["draws_per_epoch"] != args.pretrain_draws):
            raise ValueError("Existing pretraining used different inputs/settings; choose a new output directory")
        print("Using completed external pretraining", flush=True)
        return saved
    images, labels, rows = read_external(args.external_manifest)
    tr = np.array([r["split"] == "train" for r in rows])
    va = ~tr
    start = time.time()
    print(f"External pretraining: train={tr.sum()} val={va.sum()}", flush=True)
    model, history = train_model(images[tr], labels[tr],
        strata=np.array([r["dataset"] for r in rows])[tr], epochs=args.pretrain_epochs,
        draws=args.pretrain_draws, batch=args.batch, seed=args.seed, device=args.device)
    scores = predict(model, images[va], device=args.device)
    saved = {"state_dict": cpu_state(model), "manifest_sha256": manifest_hash,
             "architecture": "ModuleClassifier_v1_64x32", "seed": args.seed,
             "epochs": args.pretrain_epochs, "draws_per_epoch": args.pretrain_draws}
    out.mkdir(parents=True, exist_ok=True)
    torch.save(saved, checkpoint)
    write_json(out / "report.json", {"train_n": int(tr.sum()), "val_n": int(va.sum()),
        "history": history, "val_metrics_fixed_0.5": binary_metrics(labels[va], scores, .5),
        "seconds": time.time() - start, "selection": "fixed epochs; external val not used for checkpoint selection",
        "manifest_sha256": manifest_hash})
    return saved


def palette_images(images, name):
    if name == "original":
        return images
    cmap = {"inferno": cv2.COLORMAP_INFERNO, "magma": cv2.COLORMAP_MAGMA}[name]
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cmap)[:, 0, ::-1]
    # Official IR is grayscale; conversion is only a synthetic validation stress test.
    gray = np.rint(images.astype(np.float32).mean(3)).astype(np.uint8)
    colored = lut[gray].copy()
    colored[images.max(3) <= 5] = 0
    return colored


def score_map(base, keys, object_indices, probabilities, exclusions=()):
    scores = {key: [None] * len(objects) for key, objects in base.items() if modality_of(key) == "IR"}
    for key, index in exclusions:
        if key in scores:
            # Explicitly audited unscorable geometry retains its detector label.
            scores[key][index] = 1.0 if base[key][index]["label"] == "hotspot" else 0.0
    for key, index, value in zip(keys.tolist(), object_indices.tolist(), probabilities.tolist()):
        if key not in scores or not 0 <= index < len(scores[key]) or scores[key][index] is not None:
            raise ValueError("Candidate row/index is duplicated or incompatible with fixed predictions")
        scores[key][index] = float(value)
    if any(value is None for values in scores.values() for value in values):
        raise ValueError("Missing candidate score; no default classification allowed")
    return scores


def compare(args, pretrained):
    data_dir = args.competition
    gt = np.load(data_dir / "gt_crops.npz", allow_pickle=False)
    candidates = np.load(data_dir / "candidate_crops.npz", allow_pickle=False)
    base = json.loads((data_dir / "base_predictions.json").read_text(encoding="utf-8"))
    truth = json.loads((data_dir / "ground_truth_raw.json").read_text(encoding="utf-8"))
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    excluded = json.loads((data_dir / "excluded_crops.json").read_text(encoding="utf-8"))
    for name, info in metadata["outputs"].items():
        if digest(data_dir / name) != info["sha256"]:
            raise ValueError(f"Competition artifact changed: {name}")
    gimages, labels, folds = gt["images"], gt["labels"], gt["folds"]
    cimages, cfolds = candidates["images"], candidates["folds"]
    keys, indices = candidates["keys"], candidates["object_indices"]
    # Fix the detector operating point before any classifier fitting/evaluation. This
    # applies only to the raw OOF export (.001), never to a supplied teammate submission.
    index_map, fixed_base = {}, {}
    for key, objects in base.items():
        kept = []
        for old_index, obj in enumerate(objects):
            if float(obj.get("score", 1.0)) >= args.detector_confidence:
                index_map[(key, old_index)] = len(kept)
                kept.append(obj)
        fixed_base[key] = kept
    base = fixed_base
    retain = np.array([(key, int(index)) in index_map for key, index in zip(keys, indices)])
    original_candidate_ids = candidates["ids"][retain]
    cimages, cfolds, keys = cimages[retain], cfolds[retain], keys[retain]
    indices = np.array([index_map[(key, int(index))] for key, index in zip(keys, indices[retain])])
    unscorable = [(r["key"], index_map[(r["key"], r["object_index"])]) for r in excluded
                 if r["kind"] == "candidate" and (r["key"], r["object_index"]) in index_map]
    folds_to_run = sorted(set(folds.tolist()))
    report = {"architecture": "ModuleClassifier_v1_64x32", "scope": "IR classifier incremental validation",
        "external_manifest_sha256": digest(args.external_manifest),
        "competition_manifest_sha256": digest(data_dir / "metadata.json"),
        "base_predictions_sha256": digest(data_dir / "base_predictions.json"),
        "protocol": {"outer": "5 official-group folds", "inner": "one other official fold for threshold calibration",
            "model_selection": "fixed epochs, no outer validation early stopping",
            "training_crops": "official training-side GT module crops only",
            "threshold_objective": "inner GT module F1; ties by precision then higher threshold",
            "detector": "fixed existing group-heldout OOF; detector best.pt was selected using its validation set",
            "teammate": "Exact best-submission teammate OOF unavailable. This is a classifier increment on existing OOF, not its leaderboard reproduction.",
            "color": "inferno/magma results are synthetic stress tests, not independent real pseudocolor validation",
            "text": "not evaluated; no total competition score claimed"},
        "hyperparameters": {k: getattr(args, k) for k in ("seed", "epochs", "draws", "batch", "pretrain_epochs", "pretrain_draws")},
        "folds": []}
    report["protocol"]["detector_confidence"] = args.detector_confidence
    report["protocol"]["unscorable_candidates_kept_as_baseline"] = len(unscorable)
    fingerprint_data = {"external": report["external_manifest_sha256"],
        "competition": report["competition_manifest_sha256"], "base": report["base_predictions_sha256"],
        "hyperparameters": report["hyperparameters"], "detector_confidence": args.detector_confidence,
        "model_code": digest(ROOT / "aicup/ir_hotspot_classifier.py"),
        "runner_code": digest(Path(__file__)), "external_checkpoint": digest(args.out / "external/model.pt")}
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
    report["run_fingerprint"] = fingerprint
    pooled = {method: {} for method in ("official_only", "external_then_official")}
    for outer in folds_to_run:
        possibles = [k for k in folds_to_run if k != outer and len(np.unique(labels[folds == k])) == 2]
        if not possibles:
            raise ValueError("No independent calibration fold with both classes")
        inner = next((k for k in sorted(possibles) if k > outer), possibles[0])
        train_mask, cal_mask, test_mask = (folds != outer) & (folds != inner), folds == inner, folds == outer
        candidate_mask = cfolds == outer
        # Include unchanged EO for these same frames in full per-class localisation metrics.
        stems = set(next(r["val_stems"] for r in metadata["fold_metadata"] if r["fold"] == outer and r["modality"] == "IR"))
        base_fold = {k: v for k, v in base.items() if Path(k).stem in stems}
        truth_fold = {k: truth[k] for k in base_fold}
        train_groups, cal_groups, test_groups = (set(gt["groups"][mask].tolist()) for mask in (train_mask, cal_mask, test_mask))
        if train_groups & cal_groups or train_groups & test_groups or cal_groups & test_groups:
            raise ValueError("Official group leakage")
        fold_report = {"outer_fold": outer, "calibration_fold": inner,
            "training_groups": sorted(train_groups), "calibration_groups": sorted(cal_groups),
            "validation_groups": sorted(test_groups), "train_n": int(train_mask.sum()),
            "calibration_n": int(cal_mask.sum()), "validation_n": int(test_mask.sum()),
            "baseline": localisation_metrics(base_fold, truth_fold), "methods": {}}
        for method in pooled:
            folder = args.out / f"fold{outer}" / method
            done = folder / "report.json"
            prediction_file = folder / "predictions.json"
            if done.exists() and prediction_file.exists():
                result = json.loads(done.read_text(encoding="utf-8"))
                if result.get("run_fingerprint") != fingerprint:
                    raise ValueError("Cannot resume with different data, code or settings; choose a new output directory")
                predictions = json.loads(prediction_file.read_text(encoding="utf-8"))
                assert_preserved(base_fold, predictions)
                fold_report["methods"][method] = result
                pooled[method].update(predictions)
                print(f"Resumed fold{outer} {method}", flush=True)
                continue
            print(f"Fold {outer} cal={inner} {method}: training={train_mask.sum()}", flush=True)
            start = time.time()
            initial = pretrained["state_dict"] if method == "external_then_official" else None
            model, history = train_model(gimages[train_mask], labels[train_mask], initial=initial,
                epochs=args.epochs, draws=args.draws, batch=args.batch,
                seed=args.seed + 100 + outer, device=args.device)
            cal_scores = predict(model, gimages[cal_mask], device=args.device)
            threshold, threshold_grid = calibration_threshold(labels[cal_mask], cal_scores)
            result = {"external_manifest_sha256": report["external_manifest_sha256"], "run_fingerprint": fingerprint,
                "threshold": threshold, "history": history, "calibration_grid": threshold_grid,
                "classification": binary_metrics(labels[test_mask], predict(model, gimages[test_mask], device=args.device), threshold),
                "variants": {}, "seconds": 0.0}
            folder.mkdir(parents=True, exist_ok=True)
            for palette in ("original", "inferno", "magma"):
                probabilities = predict(model, palette_images(cimages[candidate_mask], palette), device=args.device)
                scores = score_map(base_fold, keys[candidate_mask], indices[candidate_mask], probabilities, unscorable)
                predictions = apply_scores(base_fold, scores, threshold)
                result["variants"][palette] = {"metrics": localisation_metrics(predictions, truth_fold),
                    "preservation": assert_preserved(base_fold, predictions)}
                np.savez_compressed(folder / f"scores_{palette}.npz", ids=original_candidate_ids[candidate_mask], scores=probabilities)
                if palette == "original":
                    pooled[method].update(predictions)
                    write_json(prediction_file, predictions)
            torch.save({"state_dict": cpu_state(model), "threshold": threshold, "architecture": "ModuleClassifier_v1_64x32",
                "training_groups": sorted(train_groups), "calibration_groups": sorted(cal_groups),
                "validation_groups": sorted(test_groups), "method": method}, folder / "model.pt")
            result["seconds"] = time.time() - start
            write_json(done, result)
            fold_report["methods"][method] = result
            print(f"Fold {outer} {method} hotspot={result['variants']['original']['metrics']['TIoU_hotspot']:.5f}", flush=True)
        report["folds"].append(fold_report)
        write_json(args.out / "comparison.partial.json", report)
    report["pooled"] = {"fixed_detector": localisation_metrics(base, truth)}
    for method, predictions in pooled.items():
        # Restore original key order before strict preservation check.
        predictions = {key: predictions[key] for key in base}
        report["pooled"][method] = {"metrics": localisation_metrics(predictions, truth),
                                  "preservation": assert_preserved(base, predictions)}
    a = report["pooled"]["official_only"]["metrics"]["TIoU_hotspot"]
    b = report["pooled"]["external_then_official"]["metrics"]["TIoU_hotspot"]
    report["external_delta_hotspot_tiou"] = b - a
    report["recommendation"] = "external candidate improved this validation" if b > a else "do not replace production; external candidate did not improve this validation"
    write_json(args.out / "comparison.json", report)
    print(json.dumps({"pooled": report["pooled"], "external_delta_hotspot_tiou": b-a}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("pretrain", "compare", "all"), default="all")
    ap.add_argument("--external-manifest", type=Path, default=ROOT / "train_add/records.jsonl")
    ap.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1")
    ap.add_argument("--pretrain-epochs", type=int, default=12)
    ap.add_argument("--pretrain-draws", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--draws", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--detector-confidence", type=float, default=.25,
                    help="Fixed OOF detector operating point, chosen before classifier comparison")
    args = ap.parse_args()
    if min(args.pretrain_epochs, args.pretrain_draws, args.epochs, args.draws, args.batch, args.threads) <= 0:
        raise ValueError("Training counts must be positive")
    if not np.isfinite(args.detector_confidence) or not 0 <= args.detector_confidence <= 1:
        raise ValueError("Invalid fixed detector confidence")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    pretrained = pretrain(args)
    if args.stage != "pretrain":
        compare(args, pretrained)


if __name__ == "__main__":
    main()
