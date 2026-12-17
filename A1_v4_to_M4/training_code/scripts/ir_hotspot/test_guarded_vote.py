"""Tests of the safety-relevant v4 retention and overlap inference contracts."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicup.ir_guarded_vote import guarded_additions
from aicup.ir_hotspot_eval import apply_scores, PROMOTION_REASON


def panel(x, label="solar_panel", reason=None):
    result = {"label": label, "points": [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]}
    if reason is not None:
        result["reason"] = reason
    return result


class GuardedVoting(unittest.TestCase):
    def setUp(self):
        self.base = {"EO/a.png": [panel(0, "crack", "unchanged EO")],
                     "IR/a.png": [panel(0, "hotspot", "original cause"), panel(20), panel(40), panel(60)]}

    def test_vote_threshold_and_baseline_retention(self):
        maps = [{"IR/a.png": [0, 1, int(i < 3), int(i < 4)]} for i in range(5)]
        before = copy.deepcopy(self.base)
        out, report = guarded_additions(self.base, self.base, maps, 4)
        self.assertEqual([o["label"] for o in out["IR/a.png"]], ["hotspot", "hotspot", "solar_panel", "hotspot"])
        self.assertEqual(out["IR/a.png"][0], self.base["IR/a.png"][0])
        self.assertEqual(out["EO/a.png"], self.base["EO/a.png"])
        self.assertEqual(self.base, before)
        self.assertEqual(report["added_count"], 2)

    def test_restore_original_reason_instead_of_cascading(self):
        baseline = apply_scores(self.base, {"IR/a.png": [0, 1, 0, 0]}, .5)
        maps = [{"IR/a.png": [1, 0, 0, 0]} for _ in range(5)]
        out, _ = guarded_additions(self.base, baseline, maps, 5)
        self.assertEqual(out["IR/a.png"][0]["reason"], "original cause")
        self.assertEqual(out["IR/a.png"][1]["reason"], PROMOTION_REASON)
        self.assertEqual(out["IR/a.png"][1], baseline["IR/a.png"][1])

    def test_block_overlap_without_removing_baseline(self):
        self.base["IR/a.png"][1] = panel(1)
        self.base["IR/a.png"][2] = panel(40)
        self.base["IR/a.png"][3] = panel(41)
        maps = [{"IR/a.png": [0, 1, 1, 1]} for _ in range(5)]
        out, report = guarded_additions(self.base, self.base, maps, 3)
        self.assertEqual([o["label"] for o in out["IR/a.png"]], ["hotspot", "solar_panel", "hotspot", "solar_panel"])
        self.assertEqual(report["rejected_overlap_count"], 2)

    def test_protected_object_cannot_be_promoted(self):
        maps = [{"IR/a.png": [0, 1, 0, 0]} for _ in range(5)]
        out, report = guarded_additions(self.base, self.base, maps, 5, protected=[("IR/a.png", 1)])
        self.assertEqual(out, self.base)
        self.assertEqual(report["added_count"], 0)

    def test_incomplete_nonbinary_and_wrong_bundle_count_fail(self):
        maps = [{"IR/a.png": [0, 1, 0, 0]} for _ in range(5)]
        for bad in (maps[:4], maps[:4] + [{"IR/a.png": [0, .5, 0, 0]}], maps[:4] + [{}]):
            with self.assertRaises(ValueError):
                guarded_additions(self.base, self.base, bad, 3)

    def test_thresholds_are_predeclared(self):
        maps = [{"IR/a.png": [0, 1, 0, 0]} for _ in range(5)]
        for threshold in (2, 3.5, True, 6):
            with self.assertRaises(ValueError):
                guarded_additions(self.base, self.base, maps, threshold)


if __name__ == "__main__":
    unittest.main()
