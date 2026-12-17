"""Pretrained pipeline controls, identity preservation and opt-in adapter tests."""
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ir_hotspot import compare_pretrained as runner
from scripts.ir_hotspot import apply_pretrained_classifier as adapter
from aicup.ir_pretrained import FrozenEncoder, MOBILENET_WEIGHTS, sha256_file
from aicup.ir_pretrained_head import FrozenFeatureHead


def workspace_temp():
    scratch = ROOT / ".runtime/pretrained_comparison_tests"
    scratch.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=scratch)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture_bundle(root):
    recipe = {"backbone": "mobilenet_v3_small", "encoder": "torchvision/mobilenet_v3_small/IMAGENET1K_V1",
              "feature": "adaptive_average_pool(final_features)", "feature_dim": 576,
              "model_sha256": "fixture", "resize": [128, 128], "interpolation": "opencv.INTER_AREA",
              "mean": [.485, .456, .406], "std": [.229, .224, .225]}
    run_root = root / "run"
    model_dir = run_root / "fold0/pretrained_official"
    model_dir.mkdir(parents=True)
    head = FrozenFeatureHead(np.zeros(576), np.ones(576), np.zeros(576), 0.)
    head.save(model_dir / "head.npz")
    report = {"run_fingerprint": "fixture", "head_sha256": sha256_file(model_dir / "head.npz"),
              "fit": {"feature_dim": 576}, "thresholds": {"legacy_grid": .75, "exact_calibration": 0., "fixed_0.5": .5}}
    write_json(model_dir / "report.json", report)
    feature_meta = root / "features.meta.json"
    write_json(feature_meta, {"complete": True, "recipe": {"encoder": recipe}})
    write_json(run_root / "comparison.json", {"run_fingerprint": "fixture",
        "config": {"encoder": runner.encoder_identity({"recipe": {"encoder": recipe}})},
        "folds": [{"outer_fold": 0, "training_groups": ["G1"], "calibration_groups": ["G2"],
                   "validation_groups": ["G0"], "methods": {"pretrained_official": report}}]})
    image_root = root / "images"
    (image_root / "IR/image").mkdir(parents=True)
    Image.fromarray(np.full((64, 64, 3), 150, np.uint8)).save(image_root / "IR/image/one.png")
    valid = [[2, 2], [30, 2], [30, 40], [2, 40]]
    invalid = [[4, 4], [4, 4], [4, 4]]
    base = {"train/EO/image/one.png": [{"label": "crack", "points": valid, "reason": "EO original"}],
            "train/IR/image/one.png": [
                {"label": "solar_panel", "points": valid, "reason": None, "score": .001},
                {"label": "solar_panel", "points": invalid, "reason": None, "score": .9},
                {"label": "hotspot", "points": invalid, "reason": "unscorable original", "score": .9}]}
    base_path = root / "base.json"
    write_json(base_path, base)
    args = SimpleNamespace(base=base_path, model_dir=model_dir, run_report=None, feature_meta=feature_meta,
                           policy="legacy_grid", backbone_weights=MOBILENET_WEIGHTS, backbone_model_dir=None,
                           out=root / "applied", image_root=image_root, train_root=root / "never_open_train",
                           test_root=root / "never_open_test", batch=2, threads=1, device="cpu")
    fake = SimpleNamespace(metadata=recipe, encode=lambda images: np.zeros((len(images), 576), np.float32))
    return args, base, fake


class PretrainedComparisonTests(unittest.TestCase):
    def test_fixed_eo_metric_cache_equals_full_evaluation(self):
        def shape(label, x):
            return {"label": label, "points": [[x, 0], [x + 8, 0], [x + 8, 12], [x, 12]], "reason": None}
        truth = {"train/EO/image/a.jpg": [shape("crack", 0), shape("solar_panel", 15)],
                 "train/IR/image/a.jpg": [shape("hotspot", 0), shape("solar_panel", 15)]}
        predictions = {"train/EO/image/a.jpg": [shape("crack", 1), shape("solar_panel", 15)],
                       "train/IR/image/a.jpg": [shape("hotspot", 2), shape("solar_panel", 16), shape("hotspot", 40)]}
        eo_predictions = {k: v for k, v in predictions.items() if "/EO/" in k}
        eo_truth = {k: truth[k] for k in eo_predictions}
        cached = runner.metrics_with_fixed_eo(predictions, truth, runner.localisation_metrics(eo_predictions, eo_truth))
        full = runner.localisation_metrics(predictions, truth)
        for name in ("TIoU_hotspot", "TIoU_solar_panel", "TIoU_crack", "F1_TIoU"):
            self.assertAlmostEqual(cached[name], full[name], places=14)
        for label in ("hotspot", "solar_panel", "crack"):
            for name in ("F1", "P", "R", "n_gt", "n_pred"):
                self.assertAlmostEqual(cached["per_class"][label][name], full["per_class"][label][name], places=14)

    def test_score_mapping_is_indexed_and_strict(self):
        key = "train/IR/image/one.jpg"
        base = {key: [{"label": "solar_panel"}, {"label": "hotspot"}]}
        self.assertEqual(runner.score_map(base, [key, key], [1, 0], [.8, .2], []), {key: [.2, .8]})
        for keys, indices, scores, excluded in (([key], [0], [.2, .3], []),
                ([key, key], [0, 0], [.2, .3], []), ([], [], [], [(key, -1)]),
                ([key], [0], [.2], [(key, 1), (key, 1)])):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                runner.score_map(base, keys, indices, scores, excluded)

    def test_pooling_matches_previous_full_geometry_evaluation(self):
        path = ROOT / "outputs/ir_hotspot/external_v1/comparison.json"
        if not path.exists():
            self.skipTest("Completed v1 reference unavailable")
        previous = json.loads(path.read_text(encoding="utf-8"))
        for method in ("fixed_detector", "official_only", "external_then_official"):
            rows = [fold["baseline"] if method == "fixed_detector" else fold["methods"][method]["variants"]["original"]["metrics"]
                    for fold in previous["folds"]]
            pooled = runner.pool_metrics(rows)
            expected = previous["pooled"][method] if method == "fixed_detector" else previous["pooled"][method]["metrics"]
            for metric in ("TIoU_hotspot", "TIoU_solar_panel", "TIoU_crack", "F1_TIoU"):
                self.assertAlmostEqual(pooled[metric], expected[metric], places=12)

    def test_runner_rejects_missing_or_duplicate_outer_folds_before_training(self):
        with workspace_temp() as temp:
            root = Path(temp)
            reference = root / "reference.json"
            for folds in ([0, 1, 2, 3], [0, 1, 2, 3, 3]):
                write_json(reference, {"folds": [{"outer_fold": n} for n in folds]})
                with self.subTest(folds=folds), self.assertRaisesRegex(ValueError, "exactly.*five"):
                    runner.run(SimpleNamespace(out=root / "out", reference=reference))

    def test_feature_hash_id_and_recipe_controls(self):
        with workspace_temp() as temp:
            root = Path(temp)
            path = root / "gt_original.npz"
            np.savez_compressed(path, ids=np.array(["a", "a"]), features=np.zeros((2, 576), np.float32))
            write_json(root / "gt_original.meta.json", {"complete": True, "output_sha256": sha256_file(path)})
            with self.assertRaisesRegex(ValueError, "IDs"):
                runner.load_features(root, "gt_original")
            np.savez_compressed(path, ids=np.array(["a", "b"]), features=np.zeros((2, 576), np.float32))
            with self.assertRaisesRegex(ValueError, "modified"):
                runner.load_features(root, "gt_original")
            first = {"recipe": {"encoder": {"interpolation": "opencv.INTER_AREA"}}}
            second = deepcopy(first)
            second["recipe"]["encoder"]["interpolation"] = "different"
            self.assertNotEqual(runner.encoder_identity(first), runner.encoder_identity(second))

    def test_adapter_preserves_eo_geometry_low_confidence_and_unscorable_at_zero(self):
        with workspace_temp() as temp:
            args, base, fake = fixture_bundle(Path(temp))
            with patch.object(adapter, "FrozenEncoder", return_value=fake), redirect_stdout(io.StringIO()):
                audit = adapter.run(args)
            unchanged = json.loads((args.out / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual(unchanged, base)
            self.assertEqual(audit["scored_objects"], 1)
            self.assertEqual(audit["unscorable_count"], 2)
            args.policy, args.out = "exact", Path(temp) / "exact_applied"
            with patch.object(adapter, "FrozenEncoder", return_value=fake), redirect_stdout(io.StringIO()):
                audit = adapter.run(args)
            changed = json.loads((args.out / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual(changed["train/EO/image/one.png"], base["train/EO/image/one.png"])
            self.assertEqual(changed["train/IR/image/one.png"][0]["label"], "hotspot")
            self.assertEqual(changed["train/IR/image/one.png"][1:], base["train/IR/image/one.png"][1:])
            self.assertTrue(audit["preservation"]["geometry_preserved"])
            self.assertEqual(audit["threshold"], 0.)

    def test_adapter_rejects_changed_head_and_mismatched_encoder(self):
        with workspace_temp() as temp:
            args, _, fake = fixture_bundle(Path(temp))
            bad = deepcopy(fake.metadata)
            bad["model_sha256"] = "different"
            with patch.object(adapter, "FrozenEncoder", return_value=SimpleNamespace(metadata=bad)), \
                    self.assertRaisesRegex(ValueError, "recipe differs"):
                adapter.load_bundle(args)
            with (args.model_dir / "head.npz").open("ab") as handle:
                handle.write(b"modified")
            with self.assertRaisesRegex(ValueError, "head hash"):
                adapter.load_bundle(args)

    def test_real_pretrained_head_inference_smoke(self):
        if not MOBILENET_WEIGHTS.exists():
            self.skipTest("Official local pretrained weights unavailable")
        model = FrozenEncoder(MOBILENET_WEIGHTS, backbone="mobilenet_v3_small", size=128, batch=2, threads=1)
        images = np.stack([np.full((64, 32, 3), n, np.uint8) for n in (64, 192)])
        features = model.encode(images)
        self.assertEqual(features.shape, (2, 576))
        self.assertTrue(np.isfinite(features).all())
        head = FrozenFeatureHead(np.zeros(576), np.ones(576), np.zeros(576), 0.)
        self.assertTrue(np.array_equal(head.predict_proba(features), [.5, .5]))
        self.assertTrue(model.metadata["model_sha256"].startswith("047dcff4"))


if __name__ == "__main__":
    unittest.main()
