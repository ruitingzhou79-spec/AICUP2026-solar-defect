"""Regression checks for geometry-invariant, masked thermal-intensity features."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.ir_thermal_features import CONTEXT, image_features, panel_features, panel_patch


def dense_edges(points):
    """Identical polygon, deliberately unequal sampling density on its edges."""
    points = np.asarray(points, np.float32)
    return np.asarray([a + t * (b - a)
                       for i, (a, b) in enumerate(zip(points, np.roll(points, -1, axis=0)))
                       for t in np.linspace(0, 1, (17, 3, 8, 2)[i], endpoint=False)], np.float32)


class ThermalFeatureTests(unittest.TestCase):
    def assert_features_close(self, a, b, atol=1e-5):
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertAlmostEqual(a[key], b[key], delta=atol, msg=key)

    def test_quad_and_identical_densified_contour_are_equivalent(self):
        yy, xx = np.indices((180, 500))
        gray = np.clip(30 + xx * .3 + yy * .15 + ((xx // 10) % 2) * 15, 0, 255).astype(np.uint8)
        image = np.repeat(gray[..., None], 3, axis=2)
        objects = [{"points": [[15+70*i, 25], [55+70*i, 25], [55+70*i, 125], [15+70*i, 125]],
                    "label": "solar_panel"} for i in range(6)]
        changed = deepcopy(objects)
        changed[2]["points"] = dense_edges(objects[2]["points"]).tolist()
        # Unequal vertex density must not alter either the patch or neighbor selection.
        gray_a, mask_a, rgb_a = panel_patch(image, objects[2]["points"])
        gray_b, mask_b, rgb_b = panel_patch(image, changed[2]["points"])
        np.testing.assert_array_equal(mask_a, mask_b)
        np.testing.assert_array_equal(gray_a, gray_b)
        np.testing.assert_array_equal(rgb_a, rgb_b)
        for a, b in zip(image_features(image, objects), image_features(image, changed)):
            self.assert_features_close(a, b)

    def test_neighbor_context_excludes_self(self):
        image = np.zeros((160, 150, 3), np.uint8)
        objects = [{"points": [[10, 10], [50, 10], [50, 140], [10, 140]]},
                   {"points": [[90, 10], [130, 10], [130, 140], [90, 140]]}]
        cv2.fillPoly(image, [np.asarray(objects[0]["points"], np.int32)], (40, 40, 40))
        cv2.fillPoly(image, [np.asarray(objects[1]["points"], np.int32)], (140, 140, 140))
        rows = image_features(image, objects)
        # Global image median/MAD intentionally include both panels: median90, MAD50.
        # Each nearest-neighbor median uses the OTHER panel only, producing +/-2.
        self.assertAlmostEqual(rows[0]["neighbor_z_mean"], -2.)
        self.assertAlmostEqual(rows[1]["neighbor_z_mean"], 2.)
        self.assertAlmostEqual(rows[0]["image_z_mean"], -1.)
        self.assertAlmostEqual(rows[1]["image_z_mean"], 1.)
        one = image_features(image, objects[:1])[0]
        for field in CONTEXT:
            self.assertEqual(one[f"neighbor_z_{field}"], 0.)

    def test_external_padding_does_not_create_hotspot(self):
        points = np.array([[40, 20], [100, 30], [92, 150], [32, 140]], np.float32)
        features, patches = [], []
        for background in (0, 240):
            image = np.full((180, 140, 3), background, np.uint8)
            cv2.fillPoly(image, [points.astype(np.int32)], (100, 100, 100))
            gray, mask, _ = panel_patch(image, points)
            patches.append(gray)
            np.testing.assert_array_equal(gray[~mask], np.full((~mask).sum(), 100., np.float32))
            features.append(panel_features(image, points))
        np.testing.assert_array_equal(patches[0], patches[1])
        self.assert_features_close(features[0], features[1])
        for f in features:
            self.assertEqual(f["upper_tail"], 0.)
            self.assertEqual(f["bright_1.5_fraction"], 0.)
            self.assertEqual(f["tophat_25_q99"], 0.)

    def test_uniform_patch_has_zero_anomaly_response(self):
        image = np.full((180, 140, 3), 100, np.uint8)
        points = [[40, 20], [100, 30], [92, 150], [32, 140]]
        f = panel_features(image, points)
        for key, value in f.items():
            if key.startswith("residual_"):
                # OpenCV's normalized weighted blur can differ by ~1.5e-5.
                self.assertAlmostEqual(value, 0., delta=3e-5, msg=key)
            if key.startswith(("tophat_", "bright_", "dark_")) and key != "dark_fraction":
                self.assertEqual(value, 0., key)
        self.assertEqual(f["std"], 0.)
        self.assertEqual(f["upper_tail"], 0.)
        self.assertEqual(f["profile_larger"], 0.)

    def test_large_bright_block_and_small_spot_have_finite_features(self):
        image = np.full((180, 140, 3), 80, np.uint8)
        points = [[20, 15], [100, 15], [100, 160], [20, 160]]
        image[65:140, 55:90] = 200
        image[30:35, 30:35] = 250
        f = panel_features(image, points)
        self.assertTrue(np.isfinite(list(f.values())).all())
        self.assertGreater(f["bright_3.0_fraction"], 0.)
        self.assertGreater(f["bright_3.0_largest"], 0.)
        self.assertGreater(f["residual_2.0_maximum"], 0.)
        self.assertGreater(f["tophat_13_fraction"], 0.)
        self.assertGreater(f["profile_larger"], 0.)

    def test_inputs_and_metadata_are_not_mutated(self):
        rng = np.random.default_rng(61)
        image = rng.integers(0, 256, size=(160, 150, 3), dtype=np.uint8)
        before_image = image.copy()
        objects = [{"points": [[10, 10], [50, 10], [50, 140], [10, 140]],
                    "label": "hotspot", "score": .43, "reason": "unchanged"},
                   {"points": [[90, 10], [130, 10], [130, 140], [90, 140]], "label": "solar_panel"}]
        before = deepcopy(objects)
        result = image_features(image, objects)
        np.testing.assert_array_equal(image, before_image)
        self.assertEqual(objects, before)
        relabelled = deepcopy(objects)
        relabelled[0]["label"] = "solar_panel"
        relabelled[1]["label"] = "hotspot"
        for original, relabelled_row in zip(result, image_features(image, relabelled)):
            self.assert_features_close(original, relabelled_row)

    def test_invalid_object_keeps_order_and_does_not_enter_context(self):
        image = np.full((100, 100, 3), 90, np.uint8)
        good = {"points": [[10, 10], [40, 10], [40, 90], [10, 90]]}
        invalid = {"points": [[0, 0], [0, 0], [0, 0]]}
        result = image_features(image, [invalid, good, invalid])
        self.assertIsNone(result[0])
        self.assertIsNone(result[2])
        self.assertIsNotNone(result[1])
        self.assertEqual(result[1]["neighbor_z_mean"], 0.)


if __name__ == "__main__":
    unittest.main()
