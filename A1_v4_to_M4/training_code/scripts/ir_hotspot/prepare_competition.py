"""Prepare raw-GT training crops and fixed official-group OOF evaluation crops.

Never trains on predicted candidate labels. Raw GT and full base predictions
remain separate from classification arrays, so geometry and the EO branch can
be held fixed across experiments. Original images/annotations are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aicup.data import REPO, TRAIN_ROOT, load_annotation
from aicup.ir_hotspot_crops import load_rgb, polygon_problem, read_json_unique, rgb_module_crop, sha256_file
from aicup.separate_seg import CONFIG_DIR, GROUP_FILE, official_assignment

DEFAULT_PREDICTIONS = REPO / "server_results/separate_seg_export_fix_2026-11-06/outputs/separate_seg/seg_a100x4_export_fix_v1_single"


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def append_dictionary(stream, values, first):
    for key, value in values.items():
        if not first:
            stream.write(",")
        stream.write(json.dumps(key, ensure_ascii=False) + ":")
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        first = False
    return first


def save_crops(path, images, rows, labelled, size):
    arrays = {
        "images": np.stack(images) if images else np.empty((0, size[1], size[0], 3), np.uint8),
        "folds": np.asarray([r["fold"] for r in rows], np.int8),
        "groups": np.asarray([r["group"] for r in rows], dtype=str),
        "ids": np.asarray([r["id"] for r in rows], dtype=str),
        "keys": np.asarray([r["key"] for r in rows], dtype=str),
        "stems": np.asarray([r["stem"] for r in rows], dtype=str),
        "object_indices": np.asarray([r["object_index"] for r in rows], np.int32),
    }
    if labelled:
        arrays["labels"] = np.asarray([r["label"] for r in rows], np.uint8)
    else:
        arrays["baseline_labels"] = np.asarray([r["baseline_label"] for r in rows], dtype=str)
        arrays["scores"] = np.asarray([r["score"] for r in rows], np.float32)
    if len(set(arrays["ids"].tolist())) != len(rows):
        raise ValueError("Non-unique crop IDs")
    np.savez_compressed(path, **arrays)
    return {"count": len(rows), "shape": list(arrays["images"].shape), "fields": list(arrays)}


def prepare(args):
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    assignment = official_assignment(args.groups, args.folds, args.train_root)
    size = (args.width, args.height)
    if args.width < 2 or args.height < args.width:
        raise ValueError("Expected portrait width >= 2, height >= width")
    out.mkdir(parents=True, exist_ok=True)
    sources = [{"kind": "official_groups", "path": str(args.groups.resolve()), "sha256": sha256_file(args.groups)},
               {"kind": "fold_assignment", "path": str(args.folds.resolve()), "sha256": sha256_file(args.folds)}]
    exclusions = []
    gt_images, gt_rows = [], []
    raw_gts = {}
    image_hashes = {}
    label_hashes = {}
    for n, stem in enumerate(sorted(assignment), 1):
        info = assignment[stem]
        image_path = args.train_root / "IR/image" / f"{stem}.jpg"
        image = load_rgb(image_path)
        image_hashes[stem] = sha256_file(image_path)
        for modality in ("EO", "IR"):
            ann = load_annotation(stem, modality, args.train_root)
            label_path = args.train_root / modality / "label" / f"{stem}.json"
            label_hashes[f"{modality}/{stem}"] = sha256_file(label_path)
            expected = {"solar_panel", "hotspot"} if modality == "IR" else {"solar_panel", "crack"}
            unknown = {s.label for s in ann.shapes} - expected
            if unknown:
                raise ValueError(f"Unknown labels in {label_path}: {unknown}")
            key = f"train/{modality}/image/{stem}.jpg"
            raw_gts[key] = [{"label": s.label, "points": s.points.tolist(), "reason": s.reason} for s in ann.shapes]
            if modality != "IR":
                continue
            if image.shape[:2] != (ann.height, ann.width):
                raise ValueError(f"IR dimensions differ from annotation: {stem}")
            for index, shape in enumerate(ann.shapes):
                crop_id = f"gt:{stem}:{index}"
                problem = polygon_problem(shape.points, ann.width, ann.height)
                if problem:
                    exclusions.append({"kind": "gt", "id": crop_id, "key": key, "object_index": index, "reason": problem})
                    continue
                gt_images.append(rgb_module_crop(image, shape.points, size))
                gt_rows.append({"id": crop_id, "key": key, "stem": stem, **info, "object_index": index,
                                "label": int(shape.label == "hotspot"), "raw_label": shape.label, "points": shape.points.tolist()})
        if n % 200 == 0:
            print(f"GT images {n}/{len(assignment)}; crops {len(gt_rows)}", flush=True)
    dump_json(out / "ground_truth_raw.json", raw_gts)
    del raw_gts
    with (out / "gt_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in gt_rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    gt_summary = save_crops(out / "gt_crops.npz", gt_images, gt_rows, True, size)
    gt_summary["label_counts"] = dict(Counter(r["raw_label"] for r in gt_rows))
    gt_summary["fold_counts"] = dict(Counter(r["fold"] for r in gt_rows))
    del gt_images, gt_rows

    candidate_images, candidate_rows = [], []
    all_keys = set()
    fold_metadata = []
    with (out / "base_predictions.json").open("w", encoding="utf-8") as stream:
        stream.write("{")
        first = True
        for fold in range(5):
            expected_val = {stem for stem, info in assignment.items() if info["fold"] == fold}
            expected_train = set(assignment) - expected_val
            for modality in ("EO", "IR"):
                path = args.predictions / f"{modality}_fold{fold}.json"
                meta_path = path.with_suffix(".meta.json")
                meta = read_json_unique(meta_path)
                if meta.get("modality") != modality or meta.get("fold") != fold or meta.get("smoke"):
                    raise ValueError(f"Wrong prediction identity: {meta_path}")
                if set(meta["val_stems"]) != expected_val or len(meta["val_stems"]) != len(expected_val):
                    raise ValueError(f"Validation stems differ from official assignment: {meta_path}")
                if set(meta["train_stems"]) != expected_train or len(meta["train_stems"]) != len(expected_train):
                    raise ValueError(f"Training stems differ from official assignment: {meta_path}")
                expected_groups = {assignment[s]["group"] for s in expected_val}
                if set(meta["val_groups"]) != expected_groups:
                    raise ValueError(f"Validation groups differ from official assignment: {meta_path}")
                if set(meta["train_groups"]) & expected_groups:
                    raise ValueError(f"Training group leakage: {meta_path}")
                if meta.get("domain") != "original":
                    raise ValueError(f"Expected original image predictions: {meta_path}")
                digest = sha256_file(path)
                if digest != meta["predictions_sha256"]:
                    raise ValueError(f"Prediction hash does not match provenance: {path}")
                predictions = read_json_unique(path)
                expected_keys = {f"train/{modality}/image/{s}.jpg" for s in expected_val}
                if set(predictions) != expected_keys or all_keys & set(predictions):
                    raise ValueError(f"Missing, extra, or duplicate prediction image keys: {path}")
                all_keys.update(predictions)
                first = append_dictionary(stream, predictions, first)
                sources.extend([{"kind": "predictions", "path": str(path.resolve()), "sha256": digest},
                                {"kind": "prediction_metadata", "path": str(meta_path.resolve()), "sha256": sha256_file(meta_path)}])
                fold_metadata.append({"modality": modality, "fold": fold, "val_stems": sorted(expected_val),
                                      "val_groups": sorted(expected_groups), "weights": meta["weights"],
                                      "weights_sha256": meta["weights_sha256"], "class_selection": meta.get("class_selection"),
                                      "confidence_floor": meta.get("confidence_floor"), "train_val_intersection": 0})
                if modality == "IR":
                    for key, objects in predictions.items():
                        stem = Path(key).stem
                        image = load_rgb(args.train_root / "IR/image" / f"{stem}.jpg")
                        for index, obj in enumerate(objects):
                            if obj["label"] not in {"solar_panel", "hotspot"}:
                                raise ValueError(f"Unknown IR candidate label: {key}/{index}")
                            crop_id = f"oof:IR:fold{fold}:{stem}:{index}"
                            problem = polygon_problem(obj["points"], image.shape[1], image.shape[0])
                            if problem:
                                exclusions.append({"kind": "candidate", "id": crop_id, "key": key, "object_index": index, "reason": problem})
                                continue
                            candidate_images.append(rgb_module_crop(image, obj["points"], size))
                            candidate_rows.append({"id": crop_id, "key": key, "stem": stem, **assignment[stem],
                                                   "object_index": index, "baseline_label": obj["label"], "score": obj.get("score", 1.0)})
                    print(f"OOF fold {fold}: cumulative IR crops {len(candidate_rows)}", flush=True)
        stream.write("}")
    if len(all_keys) != 2 * len(assignment):
        raise ValueError("Incomplete EO/IR OOF coverage")
    candidate_summary = save_crops(out / "candidate_crops.npz", candidate_images, candidate_rows, False, size)
    candidate_summary["fold_counts"] = dict(Counter(r["fold"] for r in candidate_rows))
    dump_json(out / "excluded_crops.json", exclusions)
    dump_json(out / "source_image_hashes.json", image_hashes)
    dump_json(out / "source_label_hashes.json", label_hashes)
    metadata = {
        "schema": 1, "layout": "NHWC", "color_order": "RGB", "dtype": "uint8", "crop_width": size[0], "crop_height": size[1],
        "label_mapping": {"solar_panel": 0, "hotspot": 1}, "train_root": str(args.train_root.resolve()),
        "crop_policy": "Raw polygon, portrait perspective/minimum-area rectangle, outside-polygon pixels black; invalid crop polygons excluded without changing evaluation inputs",
        "training_policy": "Only official training GT crops; candidate arrays contain no GT labels and are reserved for fixed-geometry evaluation",
        "gt_policy": "raw, no deduplication or repair; invalid polygons excluded only from classification crops",
        "gt": gt_summary, "candidates": candidate_summary, "base_image_count": len(all_keys),
        "excluded": dict(Counter(f'{r["kind"]}:{r["reason"]}' for r in exclusions)),
        "sources": sources, "fold_metadata": fold_metadata,
        "limitations": ["Detector best.pt was selected using each validation fold; this is group-held-out comparison, not an untouched test estimate.",
                        "These OOF detector predictions are from the existing separate-segmentation experiment, not exact teammate best-submission OOF.",
                        "OOF base geometry and all EO outputs are preserved; candidates skipped for invalid crop geometry remain in the base unchanged."],
        "outputs": {name: {"path": str((out / name).resolve()), "sha256": sha256_file(out / name)} for name in
                    ("gt_crops.npz", "candidate_crops.npz", "gt_records.jsonl", "ground_truth_raw.json", "base_predictions.json",
                     "excluded_crops.json", "source_image_hashes.json", "source_label_hashes.json")},
        "code": [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in (Path(__file__), REPO / "aicup/ir_hotspot_crops.py")],
    }
    dump_json(out / "metadata.json", metadata)
    print(json.dumps({"output": str(out), "gt": gt_summary, "candidates": candidate_summary, "excluded": metadata["excluded"]}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    ap.add_argument("--groups", type=Path, default=GROUP_FILE)
    ap.add_argument("--folds", type=Path, default=CONFIG_DIR / "folds.json")
    ap.add_argument("--out", type=Path, default=REPO / "datasets/ir_hotspot_competition")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--height", type=int, default=64)
    prepare(ap.parse_args())


if __name__ == "__main__":
    main()
