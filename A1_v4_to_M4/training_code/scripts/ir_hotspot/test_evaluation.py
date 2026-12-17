"""Regression tests for preserving the teammate locator and EO branch."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_hotspot_eval import (PROMOTION_REASON, apply_scores, assert_preserved,
                                 evaluate_variants, modality_of)


def sample():
    quad = [[0, 0], [10, 0], [10, 10], [0, 10]]
    shifted = [[20, 0], [30, 0], [30, 10], [20, 10]]
    return {
        "train/EO/image/one.jpg": [
            {"label": "crack", "points": quad, "reason": "EO original", "confidence": 0.71}],
        "train/IR/image/one.jpg": [
            {"label": "solar_panel", "points": quad, "reason": None, "confidence": 0.8},
            {"label": "hotspot", "points": shifted, "reason": "IR original", "confidence": 0.4}],
        "train/IR/image/empty.jpg": [],
    }


class EvaluationTests(unittest.TestCase):
    def scores(self, values):
        return {"train/IR/image/one.jpg": values, "train/IR/image/empty.jpg": []}

    def test_promotion_demotion_keeps_geometry_eo_and_input(self):
        base = sample()
        original = deepcopy(base)
        changed = apply_scores(base, self.scores([0.9, 0.1]), 0.5)
        self.assertEqual(base, original)
        self.assertEqual(json.dumps(base["train/EO/image/one.jpg"]),
                         json.dumps(changed["train/EO/image/one.jpg"]))
        ir = changed["train/IR/image/one.jpg"]
        self.assertEqual([o["label"] for o in ir], ["hotspot", "solar_panel"])
        self.assertEqual([o["points"] for o in ir],
                         [o["points"] for o in base["train/IR/image/one.jpg"]])
        self.assertEqual(ir[0]["reason"], PROMOTION_REASON)
        self.assertIsNone(ir[1]["reason"])
        self.assertEqual(ir[0]["confidence"], 0.8)
        audit = assert_preserved(base, changed)
        self.assertEqual((audit["promoted"], audit["demoted"]), (1, 1))

    def test_retained_labels_are_byte_identical_and_deep_copied(self):
        base = sample()
        changed = apply_scores(base, self.scores([0.1, 0.9]), 0.5)
        self.assertEqual(json.dumps(base), json.dumps(changed))
        changed["train/IR/image/one.jpg"][0]["points"][0][0] = 999
        self.assertEqual(base["train/IR/image/one.jpg"][0]["points"][0][0], 0)

    def test_absent_normal_reason_stays_absent_if_label_retained(self):
        base = sample()
        del base["train/IR/image/one.jpg"][0]["reason"]
        changed = apply_scores(base, self.scores([0.1, 0.9]), 0.5)
        self.assertNotIn("reason", changed["train/IR/image/one.jpg"][0])

    def test_scores_must_cover_all_ir_images_and_no_eo(self):
        base = sample()
        for scores in ({}, {"train/IR/image/one.jpg": [0.1, 0.9]},
                       {**self.scores([0.1, 0.9]), "train/EO/image/one.jpg": [0.1]}):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                apply_scores(base, scores, 0.5)

    def test_no_missing_score_or_nonfinite_fallback(self):
        base = sample()
        for values in ([0.1], [0.1, 0.9, 0.2], [None, 0.9], [float("nan"), 0.9],
                       [float("inf"), 0.9], [True, 0.9], [-0.1, 0.9], [1.1, 0.9]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                apply_scores(base, self.scores(values), 0.5)

    def test_invalid_threshold_and_inclusive_boundary(self):
        base = sample()
        for threshold in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                apply_scores(base, self.scores([0.5, 0.5]), threshold)
        changed = apply_scores(base, self.scores([0.5, 0.5]), 0.5)
        self.assertTrue(all(o["label"] == "hotspot" for o in changed["train/IR/image/one.jpg"]))

    def test_preservation_rejects_structural_or_eo_changes(self):
        for kind in ("point", "order", "count", "eo_reason", "metadata", "keys"):
            base = sample()
            changed = deepcopy(base)
            ir = changed["train/IR/image/one.jpg"]
            if kind == "point":
                ir[0]["points"][0][0] = 0.1
            elif kind == "order":
                ir.reverse()
            elif kind == "count":
                ir.pop()
            elif kind == "eo_reason":
                changed["train/EO/image/one.jpg"][0]["reason"] = "new"
            elif kind == "metadata":
                ir[0]["confidence"] = 1.0
            else:
                changed["train/IR/image/new.jpg"] = []
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                assert_preserved(base, changed)

    def test_modality_is_path_segment_and_unknown_branches_protected(self):
        self.assertIsNone(modality_of("folder/IR_panel.jpg"))
        self.assertEqual(modality_of("C:\\data\\IR\\image\\one.jpg"), "IR")
        with self.assertRaises(ValueError):
            modality_of("data/IR/EO/one.jpg")
        base = sample()
        base["folder/IR_panel.jpg"] = deepcopy(base["train/EO/image/one.jpg"])
        out = apply_scores(base, self.scores([0.9, 0.1]), 0.5)
        self.assertEqual(base["folder/IR_panel.jpg"], out["folder/IR_panel.jpg"])

    def test_unexpected_ir_class_is_retained(self):
        base = sample()
        base["train/IR/image/one.jpg"][1]["label"] = "crack"
        out = apply_scores(base, self.scores([0.9, 0.9]), 0.5)
        self.assertEqual(base["train/IR/image/one.jpg"][1], out["train/IR/image/one.jpg"][1])

    def test_evaluation_reports_localisation_not_fake_total_or_text(self):
        base = sample()
        gt = deepcopy(base)
        # A classifier can improve the held-out hotspot label while EO stays fixed.
        gt["train/IR/image/one.jpg"][0]["label"] = "hotspot"
        report = evaluate_variants(base, gt, self.scores([0.9, 0.9]), [0.5])
        variant = report["variants"][0]
        self.assertGreater(variant["metrics"]["TIoU_hotspot"], report["baseline"]["TIoU_hotspot"])
        self.assertEqual(variant["metrics"]["TIoU_crack"], report["baseline"]["TIoU_crack"])
        self.assertFalse(report["text_evaluated"])
        for metrics in (report["baseline"], variant["metrics"]):
            self.assertNotIn("score", metrics)
            self.assertNotIn("F1_TEXT", metrics)
        with self.assertRaises(ValueError):
            evaluate_variants(base, {k: v for k, v in gt.items() if "/EO/" not in k},
                              self.scores([0.9, 0.9]), [0.5])


if __name__ == "__main__":
    unittest.main()
