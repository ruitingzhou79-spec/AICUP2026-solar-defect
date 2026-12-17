"""Synthetic fraction/guard checks; no fitting, GT, or test images."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_guarded_fraction import equal_bundle_support, guarded_fraction_additions
from aicup.ir_hotspot_eval import PROMOTION_REASON, apply_scores, assert_preserved

IR, EO = "train/IR/image/a.jpg", "train/EO/image/a.jpg"


def panel(x=0, label="solar_panel", reason=None, score=.5):
    obj = {"label": label, "points": [[x, 0], [x+10, 0], [x+10, 20], [x, 20]], "score": score}
    if reason is not None:
        obj["reason"] = reason
    return obj


class GuardedFractionTests(unittest.TestCase):
    def test_equal_bundle_units_exact_boundary_and_no_flattening(self):
        base = {IR: [panel()]}
        sizes, yes = (2, 3, 3, 3, 4), (1, 2, 2, 2, 4)
        heads = [[{IR: [int(i < count)]} for i in range(size)] for size, count in zip(sizes, yes)]
        original = deepcopy(heads)
        support, info = equal_bundle_support(base, heads)
        self.assertEqual(support, {IR: [42]})
        self.assertEqual([b["units_per_positive_head"] for b in info["bundles"]], [6, 4, 4, 4, 3])
        self.assertEqual([b[IR][0] for b in info["bundle_vote_counts"]], list(yes))
        self.assertNotEqual(support[IR][0]/60, sum(yes)/sum(sizes))
        self.assertEqual(heads, original)

    def test_every_bundle_has_same_maximum_and_half_support(self):
        base = {IR: [panel(), panel(30)]}
        for sizes in ((2, 3, 4, 2, 3), (3, 3, 3, 3, 4)):
            maps = [[{IR: [1, 0]} for _ in range(n)] for n in sizes]
            self.assertEqual(equal_bundle_support(base, maps)[0], {IR: [60, 0]})
        maps = [[{IR: [int(i < n//2), 0]} for i in range(n)] for n in (2, 4, 2, 4, 2)]
        self.assertEqual(equal_bundle_support(base, maps)[0], {IR: [30, 0]})

    def test_fixed_thresholds_inclusive_without_float_rounding(self):
        base = {IR: [panel(i*20) for i in range(6)]}
        support = {IR: [35, 36, 41, 42, 47, 48]}
        for threshold, expected in ((36, [0, 1, 1, 1, 1, 1]), (42, [0, 0, 0, 1, 1, 1]), (48, [0, 0, 0, 0, 0, 1])):
            pred, _ = guarded_fraction_additions(base, base, support, threshold)
            self.assertEqual([int(o["label"] == "hotspot") for o in pred[IR]], expected)

    def test_preserves_reference_reason_eo_and_restores_original_reason(self):
        base = {IR: [panel(label="hotspot", reason="original kept reason"),
                     panel(30, "hotspot", "restored original reason"), panel(60)],
                EO: [panel(label="crack", reason="EO reason untouched")]}
        base[EO][0]["confidence"] = .739823
        baseline = apply_scores(base, {IR: [1., 0., 0.]}, .5)
        before, before_baseline = deepcopy(base), deepcopy(baseline)
        support = {IR: [0, 60, 60]}
        pred, meta = guarded_fraction_additions(base, baseline, support, 48)
        self.assertEqual(pred[IR][0], baseline[IR][0])
        self.assertEqual(pred[IR][1], base[IR][1])
        self.assertEqual(pred[IR][2]["reason"], PROMOTION_REASON)
        self.assertEqual(pred[EO], base[EO])
        self.assertEqual(meta["baseline_hotspots_retained"], 1)
        self.assertEqual(base, before)
        self.assertEqual(baseline, before_baseline)
        self.assertEqual(support, {IR: [0, 60, 60]})
        assert_preserved(base, pred)

    def test_geometry_guard_baseline_and_new_candidates_with_deterministic_order(self):
        base = {IR: [panel(label="hotspot", reason="retain"), panel(),
                     panel(30, score=.9), panel(30, score=.8), panel(60)]}
        pred, meta = guarded_fraction_additions(base, base, {IR: [0, 60, 48, 60, 48]}, 48)
        self.assertEqual([o["label"] for o in pred[IR]], ["hotspot", "solar_panel", "solar_panel", "hotspot", "hotspot"])
        self.assertEqual(meta["added_count"], 2)
        self.assertEqual(meta["rejected_overlap_count"], 2)
        base = {IR: [panel(score=.8), panel(score=.9), panel(30), panel(30)]}
        pred, _ = guarded_fraction_additions(base, base, {IR: [48]*4}, 48)
        self.assertEqual([o["label"] for o in pred[IR]], ["solar_panel", "hotspot", "hotspot", "solar_panel"])

    def test_protected_invalid_and_unknown_labels_remain_unchanged(self):
        base = {IR: [panel(label="hotspot", reason="protected"), panel(30), panel(60), panel(90, "crack", "unknown")], EO: []}
        base[IR][0]["points"] = []
        base[IR][2]["points"] = [[0, 0]]
        pred, meta = guarded_fraction_additions(base, base, {IR: [0, 60, 60, 60]}, 36, [(IR, 0), (IR, 1)])
        self.assertEqual(pred, base)
        self.assertEqual(len(meta["invalid_geometry"]), 1)

    def test_bad_support_maps_thresholds_and_head_counts_rejected(self):
        base = {IR: [panel()]}
        for bad in ({}, {IR: []}, {IR: [60, 60]}, {IR: [60], EO: []}, {IR: [True]},
                    {IR: [48.]}, {IR: [-1]}, {IR: [61]}, {IR: [float("nan")]}, {IR: ["48"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                guarded_fraction_additions(base, base, bad, 48)
        for threshold in (True, 48., 47, 60, None):
            with self.assertRaises(ValueError):
                guarded_fraction_additions(base, base, {IR: [60]}, threshold)
        good = [[{IR: [1]}]*3 for _ in range(5)]
        for bad in (good[:4], good+[good[0]], [[{IR: [1]}]]+good[1:], [[{IR: [1]}]*5]+good[1:]):
            with self.assertRaises(ValueError):
                equal_bundle_support(base, bad)
        good[0][0] = {IR: [.5]}
        with self.assertRaises(ValueError):
            equal_bundle_support(base, good)

    def test_empty_ir_and_eo_only_supported(self):
        for base, mapping in (({IR: []}, {IR: []}), ({EO: [panel()]}, {})):
            support, _ = equal_bundle_support(base, [[mapping]*3 for _ in range(5)])
            pred, _ = guarded_fraction_additions(base, base, support, 48)
            self.assertEqual(pred, base)


if __name__ == "__main__":
    unittest.main()
