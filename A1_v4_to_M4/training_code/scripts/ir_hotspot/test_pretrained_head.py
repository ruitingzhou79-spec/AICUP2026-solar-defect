"""Small regression tests for frozen-feature training isolation and calibration."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from aicup.ir_pretrained_head import (FrozenFeatureHead, build_training_weights,
                                    calibrate_threshold_exact, fit_head, load_head, save_head)


class FrozenHeadTests(unittest.TestCase):
    def setUp(self):
        self.X = np.asarray([[-2., 1.], [-1., 1.], [-.5, 1.], [.5, 1.], [1., 1.], [2., 1.]])
        self.y = np.asarray([0, 0, 0, 1, 1, 1])

    def test_source_and_class_weights_keep_constant_total(self):
        oy = [0, 0, 0, 1]
        ey = [0, 0, 0, 1, 0, 1, 1, 1]
        sources = ["A"] * 4 + ["B"] * 4
        ow, ew, info = build_training_weights(oy, ey, sources, .25)
        self.assertAlmostEqual(ow.sum(), 3.)
        self.assertAlmostEqual(ew.sum(), 1.)
        self.assertAlmostEqual(ow[:3].sum(), 1.5)
        self.assertAlmostEqual(ow[3], 1.5)
        for cell in info["external_source_classes"]:
            self.assertAlmostEqual(cell["weight_sum"], .25)
        ow_only, empty, meta = build_training_weights(oy)
        self.assertAlmostEqual(ow_only.sum(), ow.sum() + ew.sum())
        self.assertEqual(len(empty), 0)
        self.assertEqual(meta["external_fraction"], 0.)

    def test_scaler_does_not_use_external_distribution(self):
        external = np.array([[99., 70.], [101., 80.], [102., 90.], [104., 100.]])
        head, meta = fit_head(self.X, self.y, external, [0, 0, 1, 1], ["other"] * 4)
        np.testing.assert_allclose(head.mean, self.X.mean(0))
        np.testing.assert_allclose(head.scale, [self.X[:, 0].std(), 1.])
        self.assertEqual(meta["scaler_fit_n"], len(self.X))

    def test_prediction_shape_range_and_empty(self):
        head, info = fit_head(self.X, self.y)
        probabilities = head.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (6,))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertGreater(probabilities[-1], probabilities[0])
        self.assertEqual(head.predict_proba(np.empty((0, 2))).shape, (0,))
        self.assertTrue(info["converged"])

    def test_safe_serialization_is_identical(self):
        head, _ = fit_head(self.X, self.y)
        repo = Path(__file__).resolve().parents[2]
        temporary_root = (repo / ".runtime/ir_hotspot_head_tests").resolve()
        self.assertTrue(temporary_root.is_relative_to(repo))
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(temporary_root))
            path = Path(temp) / "model.safe"
            save_head(head, path)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertNotIn("O", [v.dtype.kind for v in arrays.values()])
            restored = load_head(path)
            np.testing.assert_array_equal(head.predict_proba(self.X), restored.predict_proba(self.X))
            self.assertFalse(path.with_suffix(".safe.npz").exists())

    def test_exact_threshold_below_old_grid(self):
        threshold, info = calibrate_threshold_exact([0, 0, 1, 1], [.0001, .0002, .001, .003])
        self.assertEqual(threshold, .001)
        self.assertEqual(info["f1"], 1.)
        self.assertLess(threshold, .02)

    def test_all_scores_one_tie(self):
        threshold, info = calibrate_threshold_exact([0, 1, 0, 1], [1., 1., 1., 1.])
        self.assertEqual(threshold, 1.)
        self.assertEqual(info["candidate_thresholds"], 1)
        self.assertEqual(info["tp"], 2)
        self.assertEqual(info["fp"], 2)
        self.assertAlmostEqual(info["f1"], 2 / 3)

    def test_f1_tie_prefers_precision(self):
        # Top two: TP=1, FP=1 -> F1=.5. All five: TP=2, FP=3 -> F1=4/7.
        # Threshold .9 gives one TP -> F1=2/3; .4 gives TP=2, FP=2 -> F1=2/3.
        threshold, info = calibrate_threshold_exact([1, 0, 0, 1, 0], [.9, .8, .7, .4, .1])
        self.assertEqual(threshold, .9)
        self.assertEqual(info["precision"], 1.)

    def test_single_class_calibration_is_refused(self):
        with self.assertRaisesRegex(ValueError, "both classes"):
            calibrate_threshold_exact([0, 0], [.1, .2])

    def test_nonfinite_and_shape_inputs_rejected(self):
        with self.assertRaises(ValueError):
            fit_head(np.array([[np.nan, 0], [1, 0]]), [0, 1])
        with self.assertRaises(ValueError):
            fit_head(self.X, self.y[:-1])
        with self.assertRaises(ValueError):
            fit_head(self.X, self.y, self.X, self.y, ["x"])
        with self.assertRaises(ValueError):
            calibrate_threshold_exact([0, 1], [.1, np.inf])
        head, _ = fit_head(self.X, self.y)
        with self.assertRaises(ValueError):
            head.predict_proba([[np.nan, 0]])
        with self.assertRaises(ValueError):
            head.predict_proba([[1., 2., 3.]])

    def test_convergence_warning_is_not_silenced(self):
        def warn(*args, **kwargs):
            warnings.warn("synthetic nonconvergence", ConvergenceWarning)
        with patch("aicup.ir_pretrained_head.LogisticRegression.fit", side_effect=warn):
            with self.assertRaisesRegex(RuntimeError, "failed to converge"):
                fit_head(self.X, self.y)


if __name__ == "__main__":
    unittest.main()
