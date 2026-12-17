"""Tests for train-only prior transport and observed-group balancing."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aicup.ir_reclassification import calibrate_prior_weighted_f1, group_class_weights


class ReclassificationTests(unittest.TestCase):
    def test_weighted_threshold_matches_bruteforce_on_ties_and_endpoints(self):
        rng = np.random.default_rng(321)
        for positives in (1, 5, 19):
            train = np.r_[np.ones(positives, int), np.zeros(20-positives, int)]
            labels = np.r_[np.ones(11, int), np.zeros(27, int)]
            scores = rng.choice([0., .01, .1, .4, .9, 1.], len(labels))
            threshold, info = calibrate_prior_weighted_f1(labels, scores, train)
            prior = (positives+1)/22
            brute = []
            for t in np.unique(scores):
                prediction = scores >= t
                recall = ((labels == 1) & prediction).sum()/(labels == 1).sum()
                fpr = ((labels == 0) & prediction).sum()/(labels == 0).sum()
                p = prior*recall/(prior*recall+(1-prior)*fpr) if recall or fpr else 0.
                f1 = 2*prior*recall/(prior+prior*recall+(1-prior)*fpr)
                brute.append((f1, p, t))
            expected = max(brute)
            self.assertEqual(threshold, expected[2])
            self.assertAlmostEqual(info["weighted_f1"], expected[0])
            self.assertAlmostEqual(info["weighted_precision"], expected[1])

    def test_raw_training_prior_changes_operating_point_without_outer_input(self):
        labels, scores = [1, 1, 0, 0], [.9, .3, .4, .2]
        rare, rare_info = calibrate_prior_weighted_f1(labels, scores, [1]+[0]*99)
        balanced, balanced_info = calibrate_prior_weighted_f1(labels, scores, [1, 0])
        self.assertEqual(rare, .9)
        self.assertEqual(balanced, .3)
        self.assertAlmostEqual(rare_info["training_prior"], 2/102)
        self.assertEqual(rare_info["calibration_positive_fraction"], .5)
        self.assertEqual(balanced_info["training_prior"], .5)
        self.assertEqual((rare_info["tp"], rare_info["fp"]), (1, 0))

    def test_id_provenance_rejects_duplicates_and_overlap(self):
        args = ([1, 0], [.8, .2], [0, 1])
        _, info = calibrate_prior_weighted_f1(*args, training_ids=["t0", "t1"], calibration_ids=["c0", "c1"])
        self.assertTrue(info["ids_checked_unique_and_disjoint"])
        cases = [(None, ["c0", "c1"]), (["t0", "t0"], ["c0", "c1"]),
                 (["t0", "t1"], ["t1", "c1"]), (["t0"], ["c0", "c1"])]
        for train, cal in cases:
            with self.subTest(train=train, cal=cal), self.assertRaises(ValueError):
                calibrate_prior_weighted_f1(*args, training_ids=train, calibration_ids=cal)

    def test_calibrator_rejects_invalid_single_class_or_nonfinite_inputs(self):
        cases = [([], [], [0, 1]), ([0, 0], [.2, .3], [0, 1]), ([0, 1], [.2, .3], [0, 0]),
                 ([0, 1], [.2, float("nan")], [0, 1]), ([0, 1], [.2, 1.01], [0, 1]),
                 ([0, 1], [.2], [0, 1]), ([0, 2], [.2, .3], [0, 1]), ([0, 1], [True, False], [0, 1])]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                calibrate_prior_weighted_f1(*args)

    def test_threshold_is_row_order_invariant(self):
        labels, scores = np.array([1, 0, 1, 0, 0]), np.array([.5, .5, .8, .1, .2])
        order = [4, 2, 0, 3, 1]
        left = calibrate_prior_weighted_f1(labels, scores, [1, 0, 0])
        right = calibrate_prior_weighted_f1(labels[order], scores[order], [0, 1, 0])
        self.assertEqual(left, right)

    def test_group_weights_balance_observed_cells_and_keep_mass(self):
        labels, groups = [0, 0, 0, 1, 1, 1, 1], ["A", "A", "B", "A", "C", "C", "C"]
        weights, info = group_class_weights(labels, groups)
        self.assertAlmostEqual(weights.sum(), 7.)
        for label in (0, 1):
            self.assertAlmostEqual(weights[np.array(labels) == label].sum(), 3.5)
        self.assertEqual(info["power"], .5)
        for cell in info["cells"]:
            same_class = [c for c in info["cells"] if c["label"] == cell["label"]]
            expected_mass = 3.5 * np.sqrt(cell["n"]) / sum(np.sqrt(c["n"]) for c in same_class)
            self.assertAlmostEqual(cell["weight_sum"], expected_mass)
            self.assertAlmostEqual(cell["weight_per_row"], expected_mass / cell["n"])
        self.assertEqual({(c["group"], c["label"]) for c in info["cells"]}, {("A", 0), ("B", 0), ("A", 1), ("C", 1)})
        self.assertIsNone(info["model_class_weight"])
        order = [6, 5, 3, 1, 2, 4, 0]
        again, _ = group_class_weights(np.array(labels)[order], np.array(groups)[order])
        np.testing.assert_allclose(again, weights[order])

    def test_tempered_groups_do_not_give_tiny_group_half_the_positive_mass(self):
        labels = [0]*20 + [1]*7 + [1]*216
        groups = ["normal"]*20 + ["tiny"]*7 + ["large"]*216
        weights, info = group_class_weights(labels, groups)
        positive_mass = weights[np.array(labels) == 1].sum()
        tiny_fraction = weights[np.array(groups) == "tiny"].sum()/positive_mass
        self.assertAlmostEqual(tiny_fraction, np.sqrt(7)/(np.sqrt(7)+np.sqrt(216)))
        self.assertGreater(tiny_fraction, 7/223)
        self.assertLess(tiny_fraction, .5)
        uniform, _ = group_class_weights(labels, groups, power=0.)
        self.assertAlmostEqual(uniform[np.array(groups) == "tiny"].sum()/positive_mass, .5)

    def test_group_weights_reject_invalid_groups_and_class_support(self):
        for labels, groups in (([0, 0], ["A", "B"]), ([0, 1], ["A"]), ([0, 1], ["", "A"]), ([0, 1], [0, 1])):
            with self.subTest(labels=labels, groups=groups), self.assertRaises(ValueError):
                group_class_weights(labels, groups)
        for power in (float("nan"), -.1, 1.1, True):
            with self.assertRaises(ValueError):
                group_class_weights([0, 1], ["A", "B"], power=power)


if __name__ == "__main__":
    unittest.main()
