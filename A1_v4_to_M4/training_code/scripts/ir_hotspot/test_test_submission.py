"""Synthetic checks for test-ensemble voting; no images, GT, or models are read."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import PROMOTION_REASON, assert_preserved
from scripts.ir_hotspot.make_test_submission import combine_votes


IR, EO, EMPTY = "test/IR/image/test_001.jpg", "test/EO/image/test_001.jpg", "test/IR/image/test_002.jpg"


def panel(x=0, label="solar_panel", reason=None):
    result = {"label": label, "points": [[x, 0], [x+10, 0], [x+10, 20], [x, 20]],
              "private_metadata": {"retain": [1, 2]}}
    if reason is not None:
        result["reason"] = reason
    return result


class TestSubmissionVotingTests(unittest.TestCase):
    def test_exact_three_vote_boundary_and_reason_preservation(self):
        objects = [panel(0), panel(20, "hotspot", "old demoted reason"),
                   panel(40, reason="unchanged normal field"),
                   panel(60, "hotspot", "original retained anomaly reason"),
                   panel(80), panel(100, "hotspot", "five vote original reason")]
        eo = panel(label="crack", reason="original EO reason")
        eo["confidence"] = .7735342979431152
        base = {EO: [eo], IR: objects, EMPTY: []}
        maps = [{IR: [int(fold < count) for count in range(6)], EMPTY: []} for fold in range(5)]
        original, original_maps = deepcopy(base), deepcopy(maps)
        changed, counts = combine_votes(base, maps)
        self.assertEqual(counts, {IR: [0, 1, 2, 3, 4, 5], EMPTY: []})
        self.assertEqual([o["label"] for o in changed[IR]], ["solar_panel"]*3+["hotspot"]*3)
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

    def test_two_mutually_exclusive_nms_candidates_vote_three_to_two(self):
        base = {IR: [panel(), panel()]}
        maps = [deduplicate_decisions(base, {IR: scores}, .5)[0]
                for scores in ([.9, .8], [.9, .8], [.9, .8], [.8, .9], [.8, .9])]
        self.assertTrue(all(sum(row[IR]) == 1 for row in maps))
        changed, counts = combine_votes(base, maps)
        self.assertEqual(counts[IR], [3, 2])
        self.assertEqual([o["label"] for o in changed[IR]], ["hotspot", "solar_panel"])
        self.assertEqual(changed[IR][1], base[IR][1])
        assert_preserved(base, changed)

    def test_majority_cannot_restore_both_conflicting_nms_candidates(self):
        base = {IR: [panel(), panel()]}
        choices = [deduplicate_decisions(base, {IR: scores}, .5)[0]
                   for scores in ([.9, .8], [.8, .9], [.1, .1])]
        # Exhaust all 3**5 possible per-fold A/B/neither decisions. Because
        # each fold contributes at most one vote to this pair, both candidates
        # cannot each obtain the three votes required for a final hotspot.
        for indices in product(range(3), repeat=5):
            changed, counts = combine_votes(base, [choices[i] for i in indices])
            self.assertLessEqual(sum(o["label"] == "hotspot" for o in changed[IR]), 1)
            self.assertLessEqual(sum(counts[IR]), 5)

    def test_all_protected_baseline_labels_and_reasons_survive_every_fold(self):
        base = {IR: [panel(label="hotspot", reason="unscorable original reason"), panel(), panel(30)]}
        base[IR][0]["points"] = []
        base[IR][1]["points"] = [[1, 1]]
        protected = [(IR, 0), (IR, 1)]
        maps = [deduplicate_decisions(base, {IR: [0., 1., probability]}, .5, protected)[0]
                for probability in (0., 1., .9, .8, .1)]
        changed, counts = combine_votes(base, maps)
        self.assertEqual(counts[IR], [5, 0, 3])
        self.assertEqual(changed[IR][:2], base[IR][:2])
        assert_preserved(base, changed)

    def test_unknown_ir_class_and_entire_eo_branch_are_untouched(self):
        base = {IR: [panel(label="crack", reason="unexpected IR class remains")],
                EO: [panel(label="crack", reason="EO never classified")], EMPTY: []}
        changed, _ = combine_votes(base, [{IR: [1], EMPTY: []} for _ in range(5)])
        self.assertEqual(changed, base)
        self.assertIsNot(changed, base)
        self.assertIsNot(changed[EO], base[EO])

    def test_all_empty_ir_and_eo_only_are_supported(self):
        for base, maps in (({IR: []}, [{IR: []} for _ in range(5)]),
                           ({EO: [panel()]}, [{} for _ in range(5)])):
            changed, counts = combine_votes(base, maps)
            self.assertEqual(changed, base)
            self.assertEqual(counts, {IR: []} if IR in base else {})

    def test_incomplete_nonbinary_or_misaligned_votes_are_refused(self):
        base = {IR: [panel()]}
        valid = {IR: [1]}
        for maps in ([valid]*4, [valid]*6):
            with self.assertRaisesRegex(ValueError, "Exactly five"):
                combine_votes(base, maps)
        for bad in ({}, {IR: [1], EO: []}, {IR: []}, {IR: [0, 1]},
                    {IR: [.2]}, {IR: [2]}, {IR: [-1]}, {IR: [float("nan")]},
                    {IR: [float("inf")]}, {IR: [[1]]}, {IR: [None]}, {IR: ["1"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                combine_votes(base, [valid]*4+[bad])


if __name__ == "__main__":
    unittest.main()
