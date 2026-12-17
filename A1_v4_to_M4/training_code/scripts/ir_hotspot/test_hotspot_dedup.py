"""Check fixed-IoU, GT-free label NMS and its preservation/validation contract."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import apply_scores, assert_preserved


IR, EO = "train/IR/image/a.jpg", "train/EO/image/a.jpg"


def obj(x=0, width=4, *, label="solar_panel", score=.8, reason="original"):
    return {"label": label, "points": [[x, 0], [x+width, 0], [x+width, 2], [x, 2]],
            "score": score, "reason": reason, "extra": {"unchanged": [1, 2]}}


class HotspotDedupTests(unittest.TestCase):
    def test_duplicate_promotions_keep_one_and_preserve_original_fields(self):
        base = {IR: [obj(), obj(label="hotspot")], EO: [obj(label="crack")]}
        scores = {IR: [.9, .8]}
        before, score_before = deepcopy(base), deepcopy(scores)
        decisions, audit = deduplicate_decisions(base, scores, .5)
        self.assertEqual(decisions, {IR: [1, 0]})
        self.assertEqual(audit["suppressed_count"], 1)
        self.assertEqual(audit["suppressed"][0]["retained_object_index"], 0)
        changed = apply_scores(base, decisions, .5)
        self.assertEqual([o["label"] for o in changed[IR]], ["hotspot", "solar_panel"])
        self.assertIsNone(changed[IR][1]["reason"])
        self.assertEqual(changed[EO], base[EO])
        assert_preserved(base, changed)
        self.assertEqual(base, before)
        self.assertEqual(scores, score_before)

    def test_suppressed_normal_keeps_reason_without_intermediate_promotion(self):
        base = {IR: [obj(), obj(reason="normal's original reason")]}
        decisions, _ = deduplicate_decisions(base, {IR: [.9, .8]}, .5)
        changed = apply_scores(base, decisions, .5)
        self.assertEqual(changed[IR][1], base[IR][1])

    def test_adjacent_and_exact_half_iou_are_not_suppressed(self):
        for objects in ([obj(), obj(x=4)], [obj(width=3), obj(x=1, width=3)]):
            with self.subTest(objects=objects):
                decisions, audit = deduplicate_decisions({IR: objects}, {IR: [.8, .9]}, .5)
                self.assertEqual(decisions[IR], [1, 1])
                self.assertEqual(audit["suppressed_count"], 0)

    def test_nms_is_greedy_not_connected_component_merging(self):
        decisions, audit = deduplicate_decisions({IR: [obj(x=0), obj(x=1), obj(x=2)]},
                                                {IR: [.9, .8, .7]}, .5)
        self.assertEqual(decisions[IR], [1, 0, 1])
        self.assertEqual(audit["suppressed_count"], 1)

    def test_sort_order_and_deterministic_ties(self):
        cases = [([.7, .9], [.99, .1], [0, 1]),
                 ([.9, .9], [.7, .8], [0, 1]),
                 ([.9, .9], [.8, .8], [1, 0])]
        for probabilities, detectors, expected in cases:
            base = {IR: [obj(score=s) for s in detectors]}
            first = deduplicate_decisions(base, {IR: probabilities}, .5)
            self.assertEqual(first[0][IR], expected)
            self.assertEqual(first, deduplicate_decisions(base, {IR: probabilities}, .5))

    def test_protected_objects_retain_baseline_and_do_not_participate(self):
        base = {IR: [obj(label="hotspot"), obj(), obj(), obj(label="crack")]}
        protected = [(IR, 0), (IR, 1)]
        before = deepcopy(protected)
        decisions, audit = deduplicate_decisions(base, {IR: [0., 1., .9, 1.]}, .5, protected)
        self.assertEqual(decisions[IR], [1, 0, 1, 0])
        self.assertEqual(audit["nms_eligible_count"], 1)
        changed = apply_scores(base, decisions, .5)
        for index in (0, 1, 3):
            self.assertEqual(changed[IR][index], base[IR][index])
        self.assertEqual(protected, before)
        assert_preserved(base, changed)

    def test_invalid_geometry_is_automatically_protected(self):
        objects = [obj(label="hotspot"), obj(), obj()]
        objects[0]["points"], objects[1]["points"] = [], [[1, 1]]
        base = {IR: objects}
        decisions, audit = deduplicate_decisions(base, {IR: [0., 1., .9]}, .5)
        self.assertEqual(decisions[IR], [1, 0, 1])
        self.assertEqual(audit["invalid_geometry_count"], 2)
        changed = apply_scores(base, decisions, .5)
        self.assertEqual(changed[IR][:2], base[IR][:2])

    def test_threshold_is_inclusive_and_empty_ir_keys_are_preserved(self):
        empty = "train/IR/image/empty.jpg"
        base = {IR: [obj(), obj(x=10)], empty: [], EO: [obj(label="crack")]}
        decisions, _ = deduplicate_decisions(base, {IR: [.5, .49], empty: []}, .5)
        self.assertEqual(decisions, {IR: [1, 0], empty: []})
        assert_preserved(base, apply_scores(base, decisions, .5))

    def test_missing_detector_score_defaults_to_zero(self):
        objects = [obj(), obj(score=.1)]
        del objects[0]["score"]
        decisions, audit = deduplicate_decisions({IR: objects}, {IR: [.9, .9]}, .5)
        self.assertEqual(decisions[IR], [0, 1])
        self.assertEqual(audit["missing_detector_scores"], 1)

    def test_all_score_mapping_entries_are_validated(self):
        base = {IR: [obj(), obj(label="crack")], EO: [obj(label="crack")]}
        bad = [{}, {IR: [.9]}, {IR: [.9, .8], EO: [.1]}, {IR: "09"},
               {IR: [.9, float("nan")]}, {IR: [.9, float("inf")]},
               {IR: [.9, 1.1]}, {IR: [.9, -1.]}, {IR: [.9, True]},
               {IR: [.9, None]}, {IR: [.9, "0.1"]}, {IR: [.9, [.1]]}]
        for scores in bad:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                deduplicate_decisions(base, scores, .5)
        for threshold in (float("nan"), -.1, 1.1, True, "0.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                deduplicate_decisions(base, {IR: [.9, .8]}, threshold)

    def test_bad_protected_references_and_detector_scores_are_rejected(self):
        base = {IR: [obj()], EO: [obj(label="crack")]}
        for protected in ([(EO, 0)], [(IR, -1)], [(IR, 1)], [(IR, True)],
                          [(IR, 0), (IR, 0)], [IR], {IR: [0]}, None):
            with self.subTest(protected=protected), self.assertRaises(ValueError):
                deduplicate_decisions(base, {IR: [.9]}, .5, protected)
        for detector in (float("nan"), 1.1, "0.9", True):
            invalid = {IR: [obj(score=detector)]}
            with self.subTest(detector=detector), self.assertRaises(ValueError):
                deduplicate_decisions(invalid, {IR: [.9]}, .5)


if __name__ == "__main__":
    unittest.main()
