"""Synthetic two-level voting checks; no images, labels, or trained models read."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import PROMOTION_REASON, assert_preserved
from aicup.ir_source_ensemble import strict_majority_maps
from scripts.ir_hotspot.make_source_vote_submission import hierarchical_votes


IR = "test/IR/image/test_001.jpg"
EO = "test/EO/image/test_001.jpg"
EMPTY = "test/IR/image/test_002.jpg"
HEAD_COUNTS = (3, 3, 3, 3, 4)


def panel(x=0, label="solar_panel", reason=None):
    obj = {"label": label, "points": [[x, 0], [x+10, 0], [x+10, 20], [x, 20]],
           "private_metadata": {"preserve": [1, 2]}}
    if reason is not None:
        obj["reason"] = reason
    return obj


def constant_bundles(values):
    """Repeat each complete per-image decision map across its whole bundle."""
    return [[deepcopy(value) for _ in range(count)]
            for value, count in zip(values, HEAD_COUNTS)]


class SourceVoteSubmissionTests(unittest.TestCase):
    def test_nested_positive_flat_negative(self):
        base = {IR: [panel()]}
        maps = [[{IR: [int(i < yes)]} for i in range(count)]
                for yes, count in zip((2, 2, 2, 0, 0), HEAD_COUNTS)]
        changed, decisions, inner, final, meta = hierarchical_votes(base, maps)
        flat, flat_votes, _ = strict_majority_maps(base, [head for bundle in maps for head in bundle])
        self.assertEqual([m[IR][0] for m in inner], [2, 2, 2, 0, 0])
        self.assertEqual([m[IR][0] for m in decisions], [1, 1, 1, 0, 0])
        self.assertEqual(final[IR], [3])
        self.assertEqual(flat_votes[IR], [6])
        self.assertEqual(changed[IR][0]["label"], "hotspot")
        self.assertEqual(flat[IR][0]["label"], "solar_panel")
        self.assertEqual([item["required_votes"] for item in meta["bundles"]], [2, 2, 2, 2, 3])
        self.assertEqual(meta["final"]["required_votes"], 3)

    def test_nested_negative_flat_positive(self):
        base = {IR: [panel()]}
        maps = [[{IR: [int(i < yes)]} for i in range(count)]
                for yes, count in zip((3, 3, 1, 1, 2), HEAD_COUNTS)]
        changed, decisions, _, final, _ = hierarchical_votes(base, maps)
        flat, flat_votes, _ = strict_majority_maps(base, [head for bundle in maps for head in bundle])
        self.assertEqual([m[IR][0] for m in decisions], [1, 1, 0, 0, 0])
        self.assertEqual(final[IR], [2])
        self.assertEqual(flat_votes[IR], [10])
        self.assertEqual(changed, base)
        self.assertEqual(flat[IR][0]["label"], "hotspot")

    def test_all_inner_two_of_three_and_three_of_four_boundaries(self):
        base = {IR: [panel(20*i) for i in range(5)]}
        maps = [[{IR: [int(head < yes) for yes in range(5)]} for head in range(count)]
                for count in HEAD_COUNTS]
        _, bundle_decisions, bundle_votes, final, _ = hierarchical_votes(base, maps)
        for bundle in range(4):
            self.assertEqual(bundle_votes[bundle][IR], [0, 1, 2, 3, 3])
            self.assertEqual(bundle_decisions[bundle][IR], [0, 0, 1, 1, 1])
        self.assertEqual(bundle_votes[4][IR], [0, 1, 2, 3, 4])
        self.assertEqual(bundle_decisions[4][IR], [0, 0, 0, 1, 1])
        self.assertEqual(final[IR], [0, 0, 4, 5, 5])

    def test_all_outer_three_of_five_boundaries_and_original_fields(self):
        objects = [panel(0), panel(20, "hotspot", "demote this reason"),
                   panel(40, reason="retained normal reason"),
                   panel(60, "hotspot", "retained exact original hotspot reason"),
                   panel(80), panel(100, "hotspot", "all heads agree")]
        eo = panel(label="crack", reason="EO confidence and reason untouched")
        eo["confidence"] = .7735342979431152
        base = {EO: [eo], IR: objects, EMPTY: []}
        # The retained original hotspot is first demoted by two bundles.
        # Applying the final result to an intermediate result would lose its reason.
        values = [{IR: [int(bundle >= 5-count) for count in range(6)], EMPTY: []}
                  for bundle in range(5)]
        maps = constant_bundles(values)
        original, original_maps = deepcopy(base), deepcopy(maps)
        changed, _, _, final, _ = hierarchical_votes(base, maps)
        self.assertEqual(final, {IR: list(range(6)), EMPTY: []})
        self.assertEqual([obj["label"] for obj in changed[IR]], ["solar_panel"]*3+["hotspot"]*3)
        self.assertNotIn("reason", changed[IR][0])
        self.assertIsNone(changed[IR][1]["reason"])
        self.assertEqual(changed[IR][2], base[IR][2])
        self.assertEqual(changed[IR][3], base[IR][3])
        self.assertEqual(changed[IR][4]["reason"], PROMOTION_REASON)
        self.assertEqual(changed[IR][5], base[IR][5])
        self.assertEqual(changed[EO], base[EO])
        self.assertEqual(list(changed), list(base))
        self.assertEqual(base, original)
        self.assertEqual(maps, original_maps)
        self.assertEqual(assert_preserved(base, changed)["promoted"], 1)

    def test_protected_baseline_decisions_survive_all_sixteen_heads(self):
        base = {IR: [panel(label="hotspot", reason="unscorable original reason"), panel(), panel(30)],
                EO: [panel(label="crack", reason="EO original")], EMPTY: []}
        base[IR][0]["points"] = []
        base[IR][1]["points"] = [[1, 1]]
        protected = [(IR, 0), (IR, 1)]
        original = deepcopy(base)
        maps = [[deduplicate_decisions(base, {IR: [0., 1., float(outer >= 2)], EMPTY: []},
                                       .5, protected)[0] for _ in range(count)]
                for outer, count in enumerate(HEAD_COUNTS)]
        changed, _, _, final, _ = hierarchical_votes(base, maps)
        self.assertEqual(final[IR], [5, 0, 3])
        self.assertEqual(changed[IR][:2], base[IR][:2])
        self.assertEqual(changed[EO], base[EO])
        self.assertEqual(base, original)
        assert_preserved(base, changed)

    def test_head_nms_conflict_cannot_be_restored_by_hierarchy(self):
        base = {IR: [panel(), panel()]}
        probabilities = ([.9, .8], [.8, .9], [.1, .1])
        choices = [deduplicate_decisions(base, {IR: list(scores)}, .5)[0]
                   for scores in probabilities]
        # Exhaust every possible conflict-free head result for both bundle sizes.
        # This proves each bundle itself can only choose A, B, or neither.
        for count in (3, 4):
            for indices in product(range(3), repeat=count):
                pred, _, _ = strict_majority_maps(base, [choices[i] for i in indices])
                self.assertLessEqual(sum(o["label"] == "hotspot" for o in pred[IR]), 1)
        # Exhaust all possible resulting bundle outcomes, including abstentions.
        for indices in product(range(3), repeat=5):
            pred, _, _, final, _ = hierarchical_votes(base, constant_bundles([choices[i] for i in indices]))
            self.assertLessEqual(sum(o["label"] == "hotspot" for o in pred[IR]), 1)
            self.assertLessEqual(sum(final[IR]), 5)
        pred, _, _, final, _ = hierarchical_votes(base, constant_bundles([choices[i] for i in (0, 0, 0, 1, 1)]))
        self.assertEqual(final[IR], [3, 2])
        self.assertEqual([obj["label"] for obj in pred[IR]], ["hotspot", "solar_panel"])

    def test_unknown_ir_class_eo_and_empty_images_unchanged(self):
        for base, mapping in (({IR: [panel(label="crack", reason="unknown IR class")],
                               EO: [panel(label="crack", reason="original EO")], EMPTY: []}, {IR: [1], EMPTY: []}),
                              ({IR: []}, {IR: []}), ({EO: [panel()]}, {})):
            pred, _, _, _, _ = hierarchical_votes(base, constant_bundles([mapping]*5))
            self.assertEqual(pred, base)
            self.assertIsNot(pred, base)

    def test_wrong_bundle_schedule_is_refused(self):
        base = {IR: [panel()]}
        valid = constant_bundles([{IR: [1]}]*5)
        for bad in (valid[:4], valid+[valid[0]], valid[:4]+[valid[4][:3]],
                    [valid[4], *valid[1:4], valid[0]], [head for bundle in valid for head in bundle]):
            with self.assertRaisesRegex(ValueError, "five original bundles"):
                hierarchical_votes(base, bad)

    def test_misaligned_or_nonbinary_head_maps_are_refused(self):
        base = {IR: [panel()]}
        for bad in ({}, {IR: [1], EO: []}, {IR: []}, {IR: [0, 1]},
                    {IR: [.2]}, {IR: [2]}, {IR: [-1]}, {IR: [float("nan")]},
                    {IR: [float("inf")]}, {IR: [[1]]}, {IR: [None]}, {IR: ["1"]}, {IR: [True]}):
            maps = constant_bundles([{IR: [1]}]*5)
            maps[4][3] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hierarchical_votes(base, maps)


if __name__ == "__main__":
    unittest.main()
