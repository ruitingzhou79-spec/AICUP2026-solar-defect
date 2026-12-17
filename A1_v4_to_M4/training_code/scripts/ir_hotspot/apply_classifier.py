"""Apply an IR module classifier to an existing prediction JSON, preserving geometry.

This opt-in adapter only writes local artifacts. It does not submit to a competition
or assume that the supplied base JSON comes from the OOF validation experiment.
There is no detector-confidence filtering: every original object remains present.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from aicup.data import TRAIN_ROOT, TEST_ROOT
from aicup.ir_hotspot_classifier import ModuleClassifier, predict
from aicup.ir_hotspot_crops import load_rgb, polygon_problem, read_json_unique, rgb_module_crop, sha256_file
from aicup.ir_hotspot_eval import IR_LABELS, apply_scores, assert_preserved, modality_of

ARCHITECTURE = "ModuleClassifier_v1_64x32"


def load_checkpoint(path):
    """Load only the supported tensor-state checkpoint, never arbitrary pickles."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Unsupported checkpoint architecture; expected {ARCHITECTURE}")
    if "state_dict" not in saved or not isinstance(saved["state_dict"], dict):
        raise ValueError("Checkpoint must contain a ModuleClassifier state_dict")
    threshold = saved.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Checkpoint must contain a finite calibrated threshold in [0, 1]; external pretraining alone is not supported")
    state = saved["state_dict"]
    if not state or any(not isinstance(name, str) or not isinstance(value, torch.Tensor) for name, value in state.items()):
        raise ValueError("Invalid tensor state_dict")
    if any(not torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError("Checkpoint contains nonfinite weights")
    model = ModuleClassifier()
    model.load_state_dict(state, strict=True)
    return model.eval(), float(threshold), saved


def resolve_ir_image(key, *, image_root=None, train_root=TRAIN_ROOT, test_root=TEST_ROOT):
    """Resolve an IR image leaf under an explicitly selected dataset root.

The optional image_root is the directory containing IR/image, and overrides the
train/test defaults. Parent traversal and absolute image keys are rejected.
    """
    normalized = key.replace("\\", "/")
    parts = normalized.split("/")
    if normalized.startswith("/") or ":" in normalized or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsupported or unsafe prediction image key: {key}")
    if parts.count("IR") != 1:
        raise ValueError(f"Expected one IR path segment: {key}")
    ir = parts.index("IR")
    if parts[ir + 1:ir + 2] != ["image"] or len(parts) != ir + 3:
        raise ValueError(f"Expected .../IR/image/<filename> key: {key}")
    filename = parts[-1]
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        raise ValueError(f"Unsupported image extension: {key}")
    if image_root is not None:
        root = Path(image_root).resolve()
    else:
        split = parts[ir - 1] if ir else None
        if split not in {"train", "test"}:
            raise ValueError(f"Cannot infer train/test root for {key}; provide --image-root containing IR/image")
        root = Path(train_root if split == "train" else test_root).resolve()
    image = (root / "IR" / "image" / filename).resolve()
    if not image.is_relative_to(root):
        raise ValueError(f"Resolved image escaped dataset root: {key}")
    if not image.is_file():
        raise FileNotFoundError(f"No image for {key}: {image}")
    return image


def run(args):
    if args.batch < 1 or args.threads < 1:
        raise ValueError("Batch size and CPU threads must be positive")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Output must be a new directory: {out}")
    if not args.base.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError("Both --base and --checkpoint must be existing files")
    torch.set_num_threads(args.threads)
    model, threshold, checkpoint = load_checkpoint(args.checkpoint)
    base = read_json_unique(args.base)
    assert_preserved(base, base)  # Validate finite JSON structure before image processing.
    ir_keys = [key for key in base if modality_of(key) == "IR"]
    if not ir_keys:
        raise ValueError("The base artifact contains no IR image keys")
    # Preflight every path before inference. EO images are never opened.
    image_paths = {key: resolve_ir_image(key, image_root=args.image_root,
                                        train_root=args.train_root, test_root=args.test_root) for key in ir_keys}
    scores = {key: [None] * len(base[key]) for key in ir_keys}
    exclusions, image_sources = [], []
    pending_images, pending_locations = [], []
    scored = 0

    def flush():
        nonlocal scored
        if not pending_images:
            return
        values = predict(model, np.stack(pending_images), batch=args.batch, device="cpu")
        if len(values) != len(pending_locations) or not np.isfinite(values).all():
            raise ValueError("Classifier returned invalid probabilities")
        for (key, index), value in zip(pending_locations, values):
            scores[key][index] = float(value)
        scored += len(values)
        pending_images.clear()
        pending_locations.clear()

    for n, key in enumerate(ir_keys, 1):
        path = image_paths[key]
        image = load_rgb(path)
        image_sources.append({"key": key, "path": str(path), "sha256": sha256_file(path)})
        for index, obj in enumerate(base[key]):
            problem = "unsupported_ir_label" if obj["label"] not in IR_LABELS else polygon_problem(obj["points"], image.shape[1], image.shape[0])
            if problem:
                exclusions.append({"key": key, "object_index": index, "baseline_label": obj["label"], "reason": problem})
                # The entire baseline object is explicitly restored after apply_scores,
                # including when threshold==0 makes a normal 0.0 placeholder positive.
                scores[key][index] = 1.0 if obj["label"] == "hotspot" else 0.0
                continue
            pending_images.append(rgb_module_crop(image, obj["points"], size=(32, 64)))
            pending_locations.append((key, index))
            if len(pending_images) >= args.batch:
                flush()
        if n % 100 == 0:
            print(f"IR images {n}/{len(ir_keys)}; scored objects {scored}", flush=True)
    flush()
    if any(value is None for values in scores.values() for value in values):
        raise ValueError("Missing classifier score")
    changed = apply_scores(base, scores, threshold)
    for row in exclusions:
        key, index = row["key"], row["object_index"]
        changed[key][index] = deepcopy(base[key][index])
    preservation = assert_preserved(base, changed)
    if any(changed[r["key"]][r["object_index"]] != base[r["key"]][r["object_index"]] for r in exclusions):
        raise ValueError("Unscorable baseline object changed")
    out.mkdir(parents=True, exist_ok=False)
    prediction_path = out / "predictions.json"
    prediction_path.write_text(json.dumps(changed, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    audit = {
        "schema": 1, "architecture": ARCHITECTURE, "device": "cpu", "threshold": threshold,
        "input_base": {"path": str(args.base.resolve()), "sha256": sha256_file(args.base)},
        "checkpoint": {"path": str(args.checkpoint.resolve()), "sha256": sha256_file(args.checkpoint),
                       "method": checkpoint.get("method"), "training_groups": checkpoint.get("training_groups"),
                       "calibration_groups": checkpoint.get("calibration_groups"), "validation_groups": checkpoint.get("validation_groups")},
        "output": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "crop": {"width": 32, "height": 64, "layout": "NHWC", "color": "RGB", "mask": "black outside polygon"},
        "ir_images": len(ir_keys), "scored_objects": scored, "unscorable_count": len(exclusions),
        "unscorable_reasons": dict(Counter(row["reason"] for row in exclusions)), "unscorable_objects": exclusions,
        "unscorable_policy": "Keep each complete baseline object unchanged; excluded objects are not assigned a new classifier decision",
        "preservation": preservation, "image_sources": image_sources,
        "policy": "No detector score filtering. No objects added or removed. EO and polygon geometry preserved. Local artifact only; no platform submission.",
        "validation_claim": "None. Applying a checkpoint to this base does not establish a leaderboard improvement or independent validation.",
        "code": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))},
    }
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(prediction_path), "scored": scored, "unscorable": len(exclusions), "changes": preservation}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Existing full prediction/submission JSON")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Supported trained checkpoint containing state_dict and calibrated threshold")
    parser.add_argument("--out", type=Path, required=True, help="New directory for predictions.json and audit.json")
    parser.add_argument("--image-root", type=Path, help="Override both dataset roots; directory containing IR/image")
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT, help="Training dataset directory containing IR/image")
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT, help="Test dataset directory containing IR/image")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
