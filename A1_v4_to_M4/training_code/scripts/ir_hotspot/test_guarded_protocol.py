"""Synthetic partition/schedule checks; no production training or test data."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from scripts.ir_hotspot.compare_guarded_vote import ORIGINAL_CALIBRATION, SEED, build_schedule, partition


def synthetic_gt():
    rows = [(fold, label, index) for fold in range(5)
            for label in ((0, 1) if fold < 4 else (0,)) for index in range(2)]
    return {
        "folds": np.asarray([row[0] for row in rows], dtype=np.int64),
        "labels": np.asarray([row[1] for row in rows], dtype=np.int64),
        "groups": np.asarray([f"source{row[0]}" for row in rows]),
        "stems": np.asarray([f"frame{fold}_{label}_{index}" for fold, label, index in rows]),
        "ids": np.asarray([f"gt:{fold}:{label}:{index}" for fold, label, index in rows]),
        "valid": np.ones(len(rows), dtype=bool),
    }


class GuardedProtocolTests(unittest.TestCase):
    def test_all_sixty_four_heads_exclude_outer_and_preserve_source_integrity(self):
        gt = synthetic_gt()
        schedule = build_schedule(gt)
        self.assertEqual(list(schedule), ["0", "1", "2", "3", "4"])
        self.assertEqual([sum(b["head_count"] for b in schedule[str(o)]) for o in range(5)], [12, 12, 12, 12, 16])
        count = 0
        for outer in range(5):
            self.assertEqual([b["bundle_fold"] for b in schedule[str(outer)]], list(range(5)))
            for bundle in schedule[str(outer)]:
                b = bundle["bundle_fold"]
                self.assertEqual(bundle["seed"], SEED+b)
                for head in bundle["heads"]:
                    cal = head["calibration_fold"]
                    masks, split = partition(gt, outer, b, cal)
                    self.assertEqual(set(gt["folds"][masks["training"]]), set(range(5))-{outer, b, cal})
                    self.assertEqual(set(gt["folds"][masks["calibration"]]), {cal})
                    self.assertEqual(set(gt["folds"][masks["validation"]]), {outer})
                    for field in ("ids", "groups", "stems"):
                        sets = [set(gt[field][mask]) for mask in masks.values()]
                        self.assertTrue(all(not sets[i] & sets[j] for i in range(3) for j in range(i)))
                    self.assertEqual(split["counts"], head["counts"])
                    count += 1
        self.assertEqual(count, 64)

    def test_outer_none_reconstructs_original_deployment_reference(self):
        gt = synthetic_gt()
        bundles = build_schedule(gt, deployment=True)["deployment"]
        self.assertEqual([b["head_count"] for b in bundles], [3, 3, 3, 3, 4])
        self.assertEqual([b["required_votes"] for b in bundles], [2, 2, 2, 2, 3])
        self.assertEqual(sum(b["head_count"] for b in bundles), 16)
        for b, bundle in enumerate(bundles):
            self.assertEqual(bundle["reference_calibration"], ORIGINAL_CALIBRATION[b])
            self.assertEqual(bundle["seed"], SEED+b)
            self.assertFalse(bundle["reference_fallback"])
            masks, split = partition(gt, None, b, bundle["reference_calibration"])
            self.assertEqual(set(gt["folds"][masks["training"]]), set(range(5))-{b, ORIGINAL_CALIBRATION[b]})
            self.assertFalse(masks["validation"].any())
            self.assertEqual(split["validation_ids"], [])

    def test_cyclic_fallback_is_fixed_and_only_when_original_cal_equals_outer(self):
        gt = synthetic_gt()
        expected = {0: [1, 2, 3, 1, 1], 1: [2, 2, 3, 0, 0],
                    2: [1, 3, 3, 0, 0], 3: [1, 2, 0, 0, 0], 4: [1, 2, 3, 0, 0]}
        for outer, bundles in ((int(o), b) for o, b in build_schedule(gt).items()):
            self.assertEqual([b["reference_calibration"] for b in bundles], expected[outer])
            for b, bundle in enumerate(bundles):
                self.assertEqual(bundle["reference_fallback"], ORIGINAL_CALIBRATION[b] == outer)

    def test_single_class_fold_is_not_calibration_but_remains_training_and_outer(self):
        gt = synthetic_gt()
        schedule = build_schedule(gt)
        self.assertTrue(all(4 not in b["calibration_folds"] for bundles in schedule.values() for b in bundles))
        masks, _ = partition(gt, 0, 1, 2)
        self.assertTrue(np.all(masks["training"][gt["folds"] == 4]))
        masks, _ = partition(gt, 4, 0, 1)
        self.assertTrue(np.all(masks["validation"][gt["folds"] == 4]))
        with self.assertRaisesRegex(ValueError, "two-class"):
            partition(gt, 0, 1, 4)

    def test_rejects_cross_partition_ids_groups_and_frames(self):
        for field in ("ids", "groups", "stems"):
            gt = synthetic_gt()
            train_index = np.flatnonzero(gt["folds"] == 3)[0]
            outer_index = np.flatnonzero(gt["folds"] == 0)[0]
            gt[field][train_index] = gt[field][outer_index]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "overlap"):
                partition(gt, 0, 1, 2)
        for calibration in (0, 1):
            with self.assertRaisesRegex(ValueError, "differ"):
                partition(synthetic_gt(), 0, 1, calibration)

    def test_invalid_rows_excluded_and_inputs_unchanged(self):
        gt = synthetic_gt()
        gt["valid"][0] = False
        before = deepcopy(gt)
        schedule = build_schedule(gt)
        for outer, bundles in schedule.items():
            for bundle in bundles:
                for calibration in bundle["calibration_folds"]:
                    masks, _ = partition(gt, int(outer), bundle["bundle_fold"], calibration)
                    self.assertTrue(all(not mask[0] for mask in masks.values()))
        for field in gt:
            np.testing.assert_array_equal(gt[field], before[field])


if __name__ == "__main__":
    unittest.main()
