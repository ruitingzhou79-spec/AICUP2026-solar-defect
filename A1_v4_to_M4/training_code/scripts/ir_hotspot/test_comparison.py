"""Test fixed-geometry scoring and grouped comparison with tiny synthetic artifacts."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("ir_train_compare_test_target", Path(__file__).with_name("train_compare.py"))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def object_(label="solar_panel", score=.9, offset=0):
    return {"label": label, "points": [[offset, 0], [offset + 8, 0], [offset + 8, 12], [offset, 12]],
            "score": score, "reason": "original reason" if label == "hotspot" else None}


def setup_artifacts(root):
    data = root / "data"
    out = root / "output"
    data.mkdir()
    (out / "external").mkdir(parents=True)
    (out / "external/model.pt").write_bytes(b"test pretraining artifact")
    external = root / "external.jsonl"
    external.write_text("{}\n", encoding="utf-8")
    gt_images, gt_labels, gt_folds, gt_groups, gt_keys = [], [], [], [], []
    c_images, c_folds, c_keys, c_indices, c_ids = [], [], [], [], []
    base, truth, fold_metadata = {}, {}, []
    for fold in range(5):
        stem = f"train_{fold:04d}"
        eo, ir = f"train/EO/image/{stem}.jpg", f"train/IR/image/{stem}.jpg"
        base[eo] = [object_("crack")]
        # Leading low-confidence candidate forces the retained indices to be remapped.
        base[ir] = [object_(score=.1), object_("hotspot", offset=12), object_(offset=24)]
        truth[eo], truth[ir] = deepcopy(base[eo]), deepcopy(base[ir])
        for label in range(2):
            gt_images.append(np.full((64, 32, 3), 10 + 20 * fold + label, np.uint8))
            gt_labels.append(label if fold != 4 else 0)
            gt_folds.append(fold)
            gt_groups.append(f"G{fold}")
            gt_keys.append(ir)
        for index in range(3):
            c_images.append(np.full((64, 32, 3), 120 + 20 * fold + index, np.uint8))
            c_folds.append(fold)
            c_keys.append(ir)
            c_indices.append(index)
            c_ids.append(f"candidate:{fold}:{index}")
        stems = [stem]
        if fold == 0:
            # This image has no valid GT crop rows, but must remain in validation.
            stems.append("empty_frame")
            for modality in ("EO", "IR"):
                key = f"train/{modality}/image/empty_frame.jpg"
                base[key], truth[key] = [], []
        for modality in ("EO", "IR"):
            fold_metadata.append({"fold": fold, "modality": modality, "val_stems": stems})
    np.savez_compressed(data / "gt_crops.npz", images=np.array(gt_images), labels=np.array(gt_labels),
                        folds=np.array(gt_folds), groups=np.array(gt_groups), keys=np.array(gt_keys))
    np.savez_compressed(data / "candidate_crops.npz", images=np.array(c_images), folds=np.array(c_folds),
                        keys=np.array(c_keys), object_indices=np.array(c_indices), ids=np.array(c_ids))
    for filename, content in (("base_predictions.json", base), ("ground_truth_raw.json", truth),
                              ("excluded_crops.json", [])):
        (data / filename).write_text(json.dumps(content), encoding="utf-8")
    names = ("gt_crops.npz", "candidate_crops.npz", "base_predictions.json",
             "ground_truth_raw.json", "excluded_crops.json")
    outputs = {name: {"sha256": runner.digest(data / name)} for name in names}
    (data / "metadata.json").write_text(json.dumps({"outputs": outputs, "fold_metadata": fold_metadata}), encoding="utf-8")
    args = SimpleNamespace(competition=data, out=out, external_manifest=external,
                           detector_confidence=.25, seed=123, epochs=1, draws=8, batch=4,
                           pretrain_epochs=1, pretrain_draws=8, device="cpu")
    return args, base


class ComparisonTests(unittest.TestCase):
    def test_score_map_uses_object_indices_not_row_order(self):
        key = "train/IR/image/a.jpg"
        base = {"train/EO/image/a.jpg": [object_("crack")], key: [object_(), object_("hotspot")],
                "train/IR/image/empty.jpg": []}
        result = runner.score_map(base, np.array([key, key]), np.array([1, 0]), np.array([.8, .2]))
        self.assertEqual(result, {key: [.2, .8], "train/IR/image/empty.jpg": []})

    def test_explicit_unscorable_objects_preserve_baseline_labels(self):
        key = "train/IR/image/a.jpg"
        base = {key: [object_("hotspot"), object_(), object_()]}
        scores = runner.score_map(base, np.array([key]), np.array([2]), np.array([.9]),
                                  exclusions=[(key, 0), (key, 1), ("train/IR/image/other_fold.jpg", 0)])
        out = runner.apply_scores(base, scores, .5)
        self.assertEqual(out[key][:2], base[key][:2])
        self.assertEqual(out[key][2]["label"], "hotspot")

    def test_score_map_rejects_missing_duplicate_and_incompatible_rows(self):
        key = "train/IR/image/a.jpg"
        base = {key: [object_(), object_()]}
        cases = [(np.array([key]), np.array([0]), np.array([.2]), []),
                 (np.array([key, key]), np.array([0, 0]), np.array([.2, .3]), []),
                 (np.array([key, key]), np.array([0, 2]), np.array([.2, .3]), []),
                 (np.array(["train/EO/image/a.jpg", key]), np.array([0, 1]), np.array([.2, .3]), []),
                 (np.array([key, key]), np.array([0, 1]), np.array([.2, .3]), [(key, 0)])]
        for keys, indices, probabilities, exclusions in cases:
            with self.subTest(indices=indices.tolist()), self.assertRaises(ValueError):
                runner.score_map(base, keys, indices, probabilities, exclusions)

    def test_grouped_comparison_preserves_images_and_rejects_stale_resume(self):
        scratch = ROOT / ".runtime" / "ir_comparison_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            root = Path(temp)
            self.assertTrue(root.resolve().is_relative_to(scratch.resolve()))
            args, raw_base = setup_artifacts(root)
            calls = []

            def training(images, labels, **kwargs):
                model = torch.nn.Linear(1, 1)
                model.training_codes = set(images[:, 0, 0, 0].tolist())
                model.prediction_calls = 0
                calls.append({"train_codes": model.training_codes, "cal_codes": None, "test_codes": None})
                model.call_record = calls[-1]
                return model, [{"epoch": 1, "loss": .5}]

            def prediction(model, images, **kwargs):
                model.prediction_calls += 1
                codes = images[:, 0, 0, 0].astype(int)
                if model.prediction_calls <= 2:
                    seen = set(codes.tolist())
                    self.assertFalse(seen & model.training_codes)
                    name = "cal_codes" if model.prediction_calls == 1 else "test_codes"
                    model.call_record[name] = seen
                return np.where(codes % 2, .8, .2)

            with patch.object(runner, "train_model", side_effect=training), \
                    patch.object(runner, "predict", side_effect=prediction), redirect_stdout(io.StringIO()):
                runner.compare(args, {"state_dict": {}})
            self.assertEqual(len(calls), 10)
            for call in calls:
                self.assertFalse(call["cal_codes"] & call["test_codes"])
            report = json.loads((args.out / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["folds"]), 5)
            for fold in report["folds"]:
                tr, ca, te = (set(fold[name]) for name in ("training_groups", "calibration_groups", "validation_groups"))
                self.assertFalse(tr & ca or tr & te or ca & te)
                self.assertNotEqual(fold["calibration_fold"], 4)
            for method in ("official_only", "external_then_official"):
                predictions = json.loads((args.out / "fold0" / method / "predictions.json").read_text(encoding="utf-8"))
                self.assertIn("train/IR/image/empty_frame.jpg", predictions)
                self.assertIn("train/EO/image/empty_frame.jpg", predictions)
                self.assertEqual(predictions["train/EO/image/train_0000.jpg"], raw_base["train/EO/image/train_0000.jpg"])
                ir = predictions["train/IR/image/train_0000.jpg"]
                self.assertEqual(len(ir), 2)
                self.assertEqual([o["points"] for o in ir],
                                 [o["points"] for o in raw_base["train/IR/image/train_0000.jpg"][1:]])
                self.assertTrue(report["pooled"][method]["preservation"]["eo_preserved"])
            # Same fingerprint should resume without a single training call.
            with patch.object(runner, "train_model", side_effect=AssertionError("stale resume trained")), \
                    redirect_stdout(io.StringIO()):
                runner.compare(args, {"state_dict": {}})
            args.epochs = 2
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Cannot resume"):
                runner.compare(args, {"state_dict": {}})
            args.epochs = 1
            # Editing one persisted input must be rejected before any fitting.
            with (args.competition / "ground_truth_raw.json").open("a", encoding="utf-8") as handle:
                handle.write(" ")
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "artifact changed"):
                runner.compare(args, {"state_dict": {}})


if __name__ == "__main__":
    unittest.main()
