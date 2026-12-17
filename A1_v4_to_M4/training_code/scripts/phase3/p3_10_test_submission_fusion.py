"""Regression: preserve anomaly scoring and prevent a missing text category.

Uses synthetic GT, NOT teammate predictions as GT. BERTScore alone is stubbed with
fixed values; official geometry, matching and category aggregation are exercised.
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aicup import official_eval
from aicup.detector_labels import detection_label
from aicup.submission_fusion import anomaly_projection, compose


def box(label, x, reason=None, category=None):
    o = {"label": label, "points": [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]}
    if reason is not None:
        o["reason"] = reason
    if category:
        o["category"] = category
    return o


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.e, self.i = "test/EO/image/test_001.jpg", "test/IR/image/test_001.jpg"
        self.ref = {self.e: [box("crack", 0, "crack sentence"), box("solar_panel", 40)],
                    self.i: [box("hotspot", 0, "hot sentence")]}
        self.base = {self.e: [box("solar_panel", 0), box("crack", 40, "wrong")],
                     self.i: [box("solar_panel", 0), box("hotspot", 60, "extra")]}
        self.gt = {self.e: [box("crack", 0, category="C"), box("solar_panel", 40)],
                   self.i: [box("hotspot", 0, category="H")]}

    def test_reference_immutable_and_no_duplicate_panel(self):
        before = deepcopy((self.base, self.ref))
        out, _ = compose(self.base, self.ref)
        self.assertEqual((self.base, self.ref), before)
        self.assertEqual(anomaly_projection(out), anomaly_projection(self.ref))
        self.assertEqual(out[self.e][0], box("solar_panel", 40))
        self.assertEqual(len(out[self.e]), 2)

    def test_exact_anomaly_scores_and_missing_category_zero(self):
        out, _ = compose(self.base, self.ref)
        # This test isolates selection/matching from sentence embedding quality.
        with patch.object(official_eval, "sentence_scores", side_effect=lambda reasons, refs: [0.6] * len(reasons)):
            r = official_eval.evaluate(self.ref, self.gt)
            f = official_eval.evaluate(out, self.gt)
            for k in ("TIoU_crack", "TIoU_hotspot", "F1_TEXT", "raw_text", "text_categories"):
                self.assertEqual(r[k], f[k], k)
            self.assertAlmostEqual(f["F1_TEXT"], .75)
            out[self.e] = [o for o in out[self.e] if o["label"] != "crack"]
            broken = official_eval.evaluate(out, self.gt)
            self.assertEqual(broken["TIoU_crack"], 0.)
            self.assertEqual(broken["F1_TEXT"], 0.)

    def test_union_explicitly_changes_only_hotspot_branch(self):
        out, _ = compose(self.base, self.ref, hotspot_mode="union")
        self.assertEqual(anomaly_projection(out, "crack"), anomaly_projection(self.ref, "crack"))
        self.assertEqual(len(anomaly_projection(out, "hotspot")[self.i]), 2)

    def test_reference_order_duplicates_and_reasons_preserved(self):
        self.ref[self.e].append(box("crack", 0, "second sentence"))
        out, _ = compose(self.base, self.ref)
        self.assertEqual(anomaly_projection(out), anomaly_projection(self.ref))

    def test_missing_keys_and_invalid_polygons_fail(self):
        with self.assertRaises(ValueError):
            compose(self.base, {self.e: self.ref[self.e]})
        self.ref[self.e][0]["points"] = [[0, 0], [1, 1], [2, 2]]
        with self.assertRaises(ValueError):
            compose(self.base, self.ref)

    def test_two_and_three_class_checkpoint_mappings(self):
        self.assertEqual(detection_label({0: "crack", 1: "solar_panel"}, 0, "EO"), "crack")
        self.assertEqual(detection_label({0: "hotspot", 1: "solar_panel"}, 0, "IR"), "hotspot")
        names = {0: "solar_panel", 1: "crack", 2: "hotspot"}
        self.assertEqual(detection_label(names, 0, "EO"), "solar_panel")
        self.assertEqual(detection_label(names, 1, "EO"), "crack")
        self.assertEqual(detection_label(names, 2, "IR"), "hotspot")
        self.assertIsNone(detection_label(names, 2, "EO"))
        self.assertIsNone(detection_label(names, 1, "IR"))
        with self.assertRaises(ValueError):
            detection_label({0: "unknown"}, 0, "EO")


if __name__ == "__main__":
    unittest.main()
