"""Synthetic-only integration tests for v4 controls and immutable provenance."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ir_hotspot import compare_reclassification as runner
from scripts.ir_hotspot import compare_thermal as v3
from scripts.ir_hotspot.test_thermal_comparison import object_, setup_artifacts


class SyntheticFewShotHead:
    def predict_proba(self, mobile, thermal):
        return np.where(thermal[:, 1] == 1, .9, .1)

    def save(self, path):
        np.savez_compressed(path, kind=np.asarray("synthetic_test_head"))


class ReclassificationComparisonTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".runtime/ir_reclassification_comparison_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(scratch.resolve()))
        self.addCleanup(self.temp.cleanup)

    def source(self):
        args, raw = setup_artifacts(self.root)
        args.threads = 1
        with redirect_stdout(io.StringIO()):
            v3.run(args)
        mobile = self.root / "mobile"
        mobile.mkdir()
        for name in ("gt", "candidates"):
            with np.load(args.features / f"{name}.npz") as z:
                arrays = {key: z[key] for key in z.files if key not in ("features", "feature_names")}
                arrays["features"] = np.repeat(z["features"][:, 2:3], 576, axis=1)
            path = mobile / f"{name}.npz"
            np.savez_compressed(path, **arrays)
            original = "gt_crops.npz" if name == "gt" else "candidate_crops.npz"
            tm = runner.read_json_unique(args.features / f"{name}.meta.json")
            common = {"encoder": {"feature_dim": 576, "backbone": "synthetic_test_encoder"},
                      "source_manifest_sha256": tm["recipe"]["source_manifest_sha256"],
                      "source_image_hashes_sha256": tm["recipe"]["image_hashes_sha256"],
                      "thermal_recipe_fingerprint": tm["fingerprint"], "crop_recipe": tm["recipe"]["feature_recipe"],
                      "code": {file: runner.sha256_file(ROOT / file) for file in ("scripts/ir_hotspot/extract_fewshot_embeddings.py", "aicup/ir_pretrained.py", "aicup/ir_thermal_features.py", "aicup/ir_hotspot_crops.py", "aicup/modules.py")}}
            runner.write_json(mobile / f"{name}.meta.json", {"complete": True, "output_sha256": runner.sha256_file(path), "fingerprint": runner.fingerprint(common),
                "recipe": {**common, "thermal_source_sha256": runner.sha256_file(args.features / f"{name}.npz"),
                           "source_sha256": runner.sha256_file(args.competition / original)}})
        return SimpleNamespace(source=args.out, features=args.features, competition=args.competition,
                               mobile_features=mobile, out=self.root / "v4", threads=1, seed=20261111), raw

    def test_score_loader_requires_exact_order_labels_and_probabilities(self):
        path = self.root / "scores.npz"
        np.savez_compressed(path, ids=["a", "b"], scores=[.1, .9], labels=[0, 1])
        np.testing.assert_array_equal(runner.load_scores(path, np.array(["a", "b"]), expected_labels=[0, 1]), [.1, .9])
        with self.assertRaisesRegex(ValueError, "row order"):
            runner.load_scores(path, np.array(["b", "a"]))
        with self.assertRaisesRegex(ValueError, "labels differ"):
            runner.load_scores(path, np.array(["a", "b"]), expected_labels=[1, 0])
        np.savez_compressed(path, ids=["a", "b"], scores=[.1, float("nan")])
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            runner.load_scores(path, np.array(["a", "b"]))

    def test_dedup_decisions_and_threshold_zero_preserve_geometry_and_protected_objects(self):
        ir, eo = "train/IR/image/x.jpg", "train/EO/image/x.jpg"
        base = {ir: [object_(), object_(), object_("hotspot", offset=20), object_(offset=40)], eo: [object_("crack")]}
        scores = {ir: [.9, .8, 0., 0.]}
        before = deepcopy(base)
        changed, audit = runner.apply_method(base, scores, .5, dedup=True, protected=[(ir, 2), (ir, 3)])
        self.assertEqual(audit["suppressed_count"], 1)
        self.assertEqual([obj["label"] for obj in changed[ir]], ["hotspot", "solar_panel", "hotspot", "solar_panel"])
        self.assertEqual(base, before)
        runner.assert_preserved(base, changed)
        zero, _ = runner.apply_method(base, scores, 0., dedup=False, protected=[(ir, 3)])
        self.assertEqual(zero[ir][3], base[ir][3])
        self.assertEqual(zero[eo], base[eo])

    def test_synthetic_fivefold_reuses_primary_scores_fits_only_train_rows_and_resumes(self):
        args, raw = self.source()
        calls, calibrations, fewshot_calls = [], [], []
        original_fit = HistGradientBoostingClassifier.fit
        original_calibrate = runner.calibrate_prior_weighted_f1

        def fit(model, x, y, sample_weight=None, **kwargs):
            self.assertTrue((args.out / "config.json").is_file())
            outer = model.random_state-args.seed
            self.assertTrue((args.out / f"fold{outer}/splits.json").is_file())
            calls.append({"outer": outer, "x": x.copy(), "y": y.copy(), "weights": sample_weight.copy(), "class_weight": model.class_weight})
            return original_fit(model, x, y, sample_weight=sample_weight, **kwargs)

        def calibrate(labels, scores, training_labels, **kwargs):
            calibrations.append({"calibration_ids": kwargs["calibration_ids"].tolist(),
                                 "training_ids": kwargs["training_ids"].tolist(), "train_labels": training_labels.tolist()})
            return original_calibrate(labels, scores, training_labels, **kwargs)

        def fewshot(mobile, thermal, labels, groups, stems, ids, **kwargs):
            fewshot_calls.append({"mobile": mobile.copy(), "thermal": thermal.copy(), "ids": ids.copy(), **kwargs})
            return SyntheticFewShotHead(), {"method": kwargs["method"], "n": len(labels), "synthetic_fixture": True}

        with patch.object(HistGradientBoostingClassifier, "fit", fit), patch.object(runner, "calibrate_prior_weighted_f1", side_effect=calibrate), \
                patch.object(runner, "train_fewshot", side_effect=fewshot), redirect_stdout(io.StringIO()):
            runner.run(args)
        report = runner.read_json_unique(args.out / "comparison.json")
        self.assertEqual(len(calls), 5)  # Only one secondary fit per fold; primary and ablation reuse v3.
        self.assertEqual(len(calibrations), 25)
        self.assertEqual(len(fewshot_calls), 10)
        self.assertEqual([row["outer_fold"] for row in report["folds"]], list(range(5)))
        self.assertEqual(report["folds"][4]["validation_positives"], 0)
        for call, fold in zip(calls, report["folds"]):
            outer, cal = fold["outer_fold"], fold["calibration_fold"]
            self.assertEqual(call["outer"], outer)
            self.assertTrue((call["x"][:, 2] < 2000).all())
            self.assertFalse(set(call["x"][:, 0]) & {outer, cal})
            self.assertIsNone(call["class_weight"])
            self.assertAlmostEqual(call["weights"].sum(), len(call["weights"]))
            for label in (0, 1):
                self.assertAlmostEqual(call["weights"][call["y"] == label].sum(), len(call["weights"])/2)
            for method in runner.METHODS:
                row = fold["methods"][method]
                self.assertTrue(row["calibration"]["ids_checked_unique_and_disjoint"])
                self.assertAlmostEqual(row["calibration"]["training_prior"], (call["y"].sum()+1)/(len(call["y"])+2))
                self.assertTrue(row["preservation"]["eo_preserved"])
                if method in (runner.PRIMARY, runner.ABLATION):
                    for filename in ("model.joblib", "candidate_scores.npz", "calibration_scores.npz"):
                        self.assertEqual(runner.sha256_file(args.source / f"fold{outer}" / filename),
                                         runner.sha256_file(args.out / f"fold{outer}" / method / filename))
            for call_fsl in fewshot_calls[2*outer:2*outer+2]:
                self.assertEqual(call_fsl["seed"], args.seed+outer)
                self.assertEqual(call_fsl["steps"], 400)
                self.assertTrue((call_fsl["mobile"] < 2000).all())
                self.assertFalse(set(call_fsl["thermal"][:, 0]) & {outer, cal})
        for item in calibrations:
            self.assertFalse(set(item["training_ids"]) & set(item["calibration_ids"]))
        prediction = runner.read_json_unique(args.out / "fold0" / runner.PRIMARY / "predictions.json")
        self.assertIn("train/IR/image/empty_frame.jpg", prediction)
        self.assertIn("train/EO/image/empty_frame.jpg", prediction)
        ir = "train/IR/image/train_0000.jpg"
        self.assertEqual(len(prediction[ir]), 3)
        self.assertEqual(prediction[ir][2], raw[ir][3])
        self.assertEqual(report["gate"]["method"], runner.PRIMARY)
        with patch.object(HistGradientBoostingClassifier, "fit", side_effect=AssertionError("resume fitted")), \
                patch.object(runner, "train_fewshot", side_effect=AssertionError("resume fitted fewshot")), redirect_stdout(io.StringIO()):
            runner.run(args)
        with (args.out / "fold0" / runner.PRIMARY / "candidate_scores.npz").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "v4 fold artifact changed"), redirect_stdout(io.StringIO()):
            runner.run(args)

    def test_mobile_features_require_identical_thermal_rows_validity_and_source(self):
        args, _ = self.source()
        meta = runner.read_json_unique(args.competition / "metadata.json")
        thermal, tm = runner.load_thermal(args.features, "gt", meta, args.competition)
        checksum = meta["outputs"]["gt_crops.npz"]["sha256"]
        matrix, _ = runner.load_mobile_features(args.mobile_features, "gt", thermal, tm, checksum)
        self.assertEqual(matrix.shape, (len(thermal["ids"]), 576))
        path = args.mobile_features / "gt.npz"
        with np.load(path) as z:
            arrays = {key: z[key] for key in z.files}
        arrays["valid"][0] = ~arrays["valid"][0]
        np.savez_compressed(path, **arrays)
        metadata = runner.read_json_unique(args.mobile_features / "gt.meta.json")
        metadata["output_sha256"] = runner.sha256_file(path)
        runner.write_json(args.mobile_features / "gt.meta.json", metadata)
        with self.assertRaisesRegex(ValueError, "alignment differs: gt/valid"):
            runner.load_mobile_features(args.mobile_features, "gt", thermal, tm, checksum)

    def test_modified_v3_checkpoint_is_rejected_before_deserialization_or_fit(self):
        args, _ = self.source()
        with (args.source / "fold0/model.joblib").open("ab") as handle:
            handle.write(b"changed")
        with patch.object(runner.joblib, "load", side_effect=AssertionError("must not deserialize")), \
                self.assertRaisesRegex(ValueError, "Source fold artifact changed"):
            runner.run(args)


if __name__ == "__main__":
    unittest.main()
