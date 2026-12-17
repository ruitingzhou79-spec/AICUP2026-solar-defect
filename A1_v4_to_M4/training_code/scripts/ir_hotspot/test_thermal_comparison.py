"""Leakage, calibration and immutability checks for the thermal comparison."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ir_hotspot import compare_thermal as runner


def object_(label="solar_panel", score=.9, offset=0):
    return {"label": label, "points": [[offset, 0], [offset+8, 0], [offset+8, 12], [offset, 12]],
            "score": score, "reason": "original hotspot reason" if label == "hotspot" else None}


class RecordingModel:
    calls = []

    def __init__(self, **kwargs):
        self.record = {"parameters": kwargs, "predicted": []}
        self.calls.append(self.record)

    def fit(self, x, y):
        self.record["trained"] = x.copy()
        self.record["labels"] = y.copy()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        self.record["predicted"].append(x.copy())
        scores = np.where(x[:, 1] == 1, .9, .1)
        return np.column_stack([1-scores, scores])


def setup_artifacts(root):
    data, features, out = root / "data", root / "features", root / "output"
    data.mkdir()
    features.mkdir()
    base, truth, folds_meta = {}, {}, []
    arrays = {name: {"ids": [], "folds": [], "groups": [], "keys": [], "object_indices": []}
              for name in ("gt", "candidates")}
    arrays["gt"]["labels"] = []
    arrays["candidates"]["baseline_labels"] = []
    arrays["candidates"]["scores"] = []
    matrix, validity = {"gt": [], "candidates": []}, {"gt": [], "candidates": []}
    for fold in range(5):
        stem = f"train_{fold:04d}"
        ir, eo = f"train/IR/image/{stem}.jpg", f"train/EO/image/{stem}.jpg"
        base[eo] = [object_("crack")]
        base[ir] = [object_(score=.1), object_("hotspot", offset=12), object_(offset=24), object_(offset=36)]
        truth[eo] = deepcopy(base[eo])
        truth[ir] = [object_("hotspot" if label == 1 and fold != 4 else "solar_panel", offset=12+12*index)
                     for index, label in enumerate([0, 1, 0])]
        for name in arrays:
            for index in range(3 if name == "gt" else 4):
                values = {"ids": f"{name}:{fold}:{index}", "folds": fold, "groups": f"G{fold}",
                          "keys": ir, "object_indices": index}
                label = int(index == 1 and fold != 4) if name == "gt" else int(index == 2)
                if name == "gt":
                    values["labels"] = label
                else:
                    values.update(baseline_labels=int(index == 1), scores=base[ir][index]["score"])
                for field, value in values.items():
                    arrays[name][field].append(value)
                matrix[name].append([fold, label, (1000 if name == "gt" else 2000)+10*fold+index])
                validity[name].append(name == "gt" or index in (1, 2))
        stems = [stem]
        if fold == 0:
            stems.append("empty_frame")
            for modality in ("EO", "IR"):
                key = f"train/{modality}/image/empty_frame.jpg"
                base[key], truth[key] = [], []
        folds_meta.extend({"fold": fold, "modality": modality, "val_stems": stems} for modality in ("EO", "IR"))
    for name in arrays:
        arrays[name] = {key: np.asarray(values) for key, values in arrays[name].items()}
        filename = "gt_crops.npz" if name == "gt" else "candidate_crops.npz"
        np.savez_compressed(data / filename, images=np.zeros((len(matrix[name]), 2, 2, 3), np.uint8), **arrays[name])
        np.savez_compressed(features / f"{name}.npz", **arrays[name], features=np.asarray(matrix[name], np.float32),
                            valid=np.asarray(validity[name], bool), feature_names=np.array(["fold_code", "signal", "source_code"]))
    for filename, content in (("base_predictions.json", base), ("ground_truth_raw.json", truth),
                              ("excluded_crops.json", []), ("source_image_hashes.json", {})):
        runner.write_json(data / filename, content)
    filenames = ("gt_crops.npz", "candidate_crops.npz", "base_predictions.json", "ground_truth_raw.json", "excluded_crops.json", "source_image_hashes.json")
    meta = {"outputs": {name: {"sha256": runner.sha256_file(data / name)} for name in filenames}, "fold_metadata": folds_meta}
    runner.write_json(data / "metadata.json", meta)
    recipe = {"feature_recipe": {"fixture": True}, "confidence": .25, "context": "label-free fixture",
              "source_manifest_sha256": runner.sha256_file(data / "metadata.json"),
              "image_hashes_sha256": runner.sha256_file(data / "source_image_hashes.json"),
              "object_sources": {name: runner.sha256_file(data / name) for name in ("base_predictions.json", "ground_truth_raw.json")},
              "code": {name: runner.sha256_file(ROOT / name) for name in ("aicup/ir_thermal_features.py", "scripts/ir_hotspot/extract_thermal.py")}}
    for name in arrays:
        source = "gt_crops.npz" if name == "gt" else "candidate_crops.npz"
        runner.write_json(features / f"{name}.meta.json", {"complete": True, "fingerprint": runner.fingerprint(recipe),
            "recipe": {**recipe, "source_sha256": runner.sha256_file(data / source)},
            "output_sha256": runner.sha256_file(features / f"{name}.npz")})
    reference_folds = []
    for outer, cal in enumerate([1, 2, 3, 0, 0]):
        reference_folds.append({"outer_fold": outer, "calibration_fold": cal, "training_groups": sorted(f"G{i}" for i in range(5) if i not in (outer, cal)),
                                "calibration_groups": [f"G{cal}"], "validation_groups": [f"G{outer}"]})
    filtered = {key: [obj for obj in objs if obj["score"] >= .25] for key, objs in base.items()}
    reference = root / "reference.json"
    runner.write_json(reference, {"folds": reference_folds, "competition_manifest_sha256": runner.sha256_file(data / "metadata.json"),
        "protocol": {"detector_confidence": .25}, "pooled": {"official_only": {"preservation": runner.assert_preserved(filtered, filtered)}}})
    return SimpleNamespace(competition=data, features=features, out=out, reference=reference, seed=20261111, threads=4, max_fpr=.001), base


class ThermalComparisonTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".runtime" / "ir_thermal_comparison_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temporary.name)
        self.assertTrue(self.root.resolve().is_relative_to(scratch.resolve()))
        self.addCleanup(self.temporary.cleanup)

    def test_promotion_calibration_maximizes_recall_with_integer_fp_budget(self):
        labels = np.r_[1, 1, np.zeros(1000, int)]
        scores = np.r_[.95, .6, .9, np.full(999, .1)]
        result = runner.calibrate_promotions(labels, scores)
        self.assertEqual((result["enabled"], result["threshold"], result["tp"], result["fp"]), (True, .6, 2, 1))
        self.assertEqual(result["fpr"], .001)
        # Same recall prefers precision and keeps tied scores indivisible.
        result = runner.calibrate_promotions([1, 1, 0, 0], [.9, .9, .8, .1], max_fpr=.5)
        self.assertEqual(result["threshold"], .9)
        self.assertEqual(result["fp"], 0)

    def test_promotion_calibration_explicitly_disables_when_unsupported(self):
        for labels, scores in (([1, 0], [.8, .9]), ([1, 0], [.9, .9]), ([0, 0], [.8, .1]), ([], []), ([1], [.9])):
            with self.subTest(labels=labels):
                policy = runner.calibrate_promotions(labels, scores)
                self.assertFalse(policy["enabled"])
                self.assertIsNone(policy["threshold"])
        for labels, scores in (([1], [float("nan")]), ([1], [1.1]), ([2], [.5]), ([0, 1], [.2])):
            with self.assertRaises(ValueError):
                runner.calibrate_promotions(labels, scores)

    def test_primary_preserves_hotspots_eo_and_unscorable_objects(self):
        ir, eo = "train/IR/image/x.jpg", "train/EO/image/x.jpg"
        base = {ir: [object_("hotspot"), object_(offset=12), object_(offset=24)], eo: [object_("crack")]}
        copy = deepcopy(base)
        out = runner.apply_policy(base, {ir: [0., .9, 1.]}, {"enabled": True, "threshold": .8},
                                  preserve_hotspots=True, unscorable=[(ir, 2)])
        self.assertEqual(out[ir][0], base[ir][0])
        self.assertEqual(out[ir][1]["label"], "hotspot")
        self.assertEqual(out[ir][2], base[ir][2])
        self.assertEqual(out[eo], base[eo])
        self.assertEqual(base, copy)
        self.assertEqual(runner.assert_preserved(base, out)["demoted"], 0)
        disabled = runner.apply_policy(base, {}, {"enabled": False, "threshold": None}, preserve_hotspots=True)
        self.assertEqual(disabled, base)
        self.assertIsNot(disabled, base)

    def test_secondary_threshold_zero_keeps_explicit_exclusions(self):
        ir = "train/IR/image/x.jpg"
        base = {ir: [object_(), object_(offset=12)]}
        out = runner.apply_policy(base, {ir: [0., 0.]}, {"enabled": True, "threshold": 0.},
                                  preserve_hotspots=False, unscorable=[(ir, 0)])
        self.assertEqual(out[ir][0], base[ir][0])
        self.assertEqual(out[ir][1]["label"], "hotspot")

    def test_cache_alignment_rejects_reordered_ids_even_with_updated_checksum(self):
        args, _ = setup_artifacts(self.root)
        path = args.features / "gt.npz"
        with np.load(path) as source:
            arrays = {key: source[key] for key in source.files}
        arrays["ids"] = arrays["ids"][::-1]
        np.savez_compressed(path, **arrays)
        meta = runner.read_json_unique(args.features / "gt.meta.json")
        meta["output_sha256"] = runner.sha256_file(path)
        runner.write_json(args.features / "gt.meta.json", meta)
        with self.assertRaisesRegex(ValueError, "alignment"):
            runner.load_thermal(args.features, "gt", runner.read_json_unique(args.competition / "metadata.json"), args.competition)

    def test_cache_recipe_pair_and_current_feature_code_are_bound(self):
        args, _ = setup_artifacts(self.root)
        gm = runner.read_json_unique(args.features / "gt.meta.json")
        cm = runner.read_json_unique(args.features / "candidates.meta.json")
        runner.validate_recipes(gm, cm, args.competition)
        cm["recipe"]["context"] = "different_context"
        with self.assertRaisesRegex(ValueError, "recipes"):
            runner.validate_recipes(gm, cm, args.competition)
        cm = deepcopy(gm)
        for meta in (gm, cm):
            meta["recipe"]["code"]["aicup/ir_thermal_features.py"] = "0" * 64
            meta["fingerprint"] = runner.fingerprint({key: value for key, value in meta["recipe"].items() if key != "source_sha256"})
        with self.assertRaisesRegex(ValueError, "code changed"):
            runner.validate_recipes(gm, cm, args.competition)

    def test_modified_source_image_manifest_fails_before_fit(self):
        args, _ = setup_artifacts(self.root)
        runner.write_json(args.competition / "source_image_hashes.json", {"tampered.jpg": "0" * 64})
        with patch.object(runner, "HistGradientBoostingClassifier", side_effect=AssertionError("must not fit")), \
                self.assertRaisesRegex(ValueError, "Competition source changed: source_image_hashes.json"):
            runner.run(args)

    def test_fivefold_runner_never_trains_or_calibrates_on_candidates_and_resumes_safely(self):
        args, raw_base = setup_artifacts(self.root)
        RecordingModel.calls = []
        with patch.object(runner, "HistGradientBoostingClassifier", RecordingModel), redirect_stdout(io.StringIO()):
            runner.run(args)
        self.assertEqual(len(RecordingModel.calls), 5)
        report = runner.read_json_unique(args.out / "comparison.json")
        self.assertEqual([row["outer_fold"] for row in report["folds"]], list(range(5)))
        self.assertEqual(report["folds"][4]["validation_positives"], 0)
        self.assertEqual(report["folds"][4]["policies"][runner.PRIMARY]["metrics"]["per_class"]["hotspot"]["n_pred"], 2)
        for record, fold in zip(RecordingModel.calls, report["folds"]):
            outer, cal = fold["outer_fold"], fold["calibration_fold"]
            train, predictions = record["trained"], record["predicted"]
            self.assertTrue((train[:, 2] < 2000).all())
            self.assertNotIn(outer, train[:, 0])
            self.assertNotIn(cal, train[:, 0])
            self.assertEqual(set(predictions[0][:, 0]), {cal})
            self.assertTrue((predictions[0][:, 2] < 2000).all())
            self.assertEqual(set(predictions[1][:, 0]), {outer})
            self.assertEqual(set(predictions[2][:, 0]), {outer})
            self.assertTrue((predictions[2][:, 2] >= 2000).all())
            self.assertEqual(record["parameters"], {**runner.MODEL_CONFIG, "random_state": args.seed+outer})
            self.assertEqual(fold["policies"][runner.PRIMARY]["preservation"]["demoted"], 0)
        output = runner.read_json_unique(args.out / "fold0/predictions_primary.json")
        self.assertIn("train/IR/image/empty_frame.jpg", output)
        self.assertIn("train/EO/image/empty_frame.jpg", output)
        key = "train/IR/image/train_0000.jpg"
        self.assertEqual(len(output[key]), 3)
        self.assertEqual(output[key][0], raw_base[key][1])
        self.assertEqual(output[key][2], raw_base[key][3])
        self.assertTrue((args.out / "source_snapshot/aicup/ir_thermal_features.py").exists())
        with patch.object(runner, "HistGradientBoostingClassifier", side_effect=AssertionError("resume fitted")), redirect_stdout(io.StringIO()):
            runner.run(args)
        args.seed += 1
        with self.assertRaisesRegex(ValueError, "Data/code/protocol changed"), redirect_stdout(io.StringIO()):
            runner.run(args)
        args.seed -= 1
        with (args.out / "fold0/candidate_scores.npz").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact changed"), redirect_stdout(io.StringIO()):
            runner.run(args)


if __name__ == "__main__":
    unittest.main()
