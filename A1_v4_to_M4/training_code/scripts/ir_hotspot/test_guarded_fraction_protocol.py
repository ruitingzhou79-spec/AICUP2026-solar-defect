"""Metric replay checks for the immutable fractional-vote experiment."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ir_hotspot.compare_guarded_fraction import assert_metrics_close


class FractionReplayMetricTests(unittest.TestCase):
    def test_float_roundtrip_is_tolerated(self):
        assert_metrics_close({"per_class": {"solar_panel": {"R": .8760694353273054, "n_gt": 5000}}},
                             {"per_class": {"solar_panel": {"R": .8760694353273053, "n_gt": 5000}}})

    def test_counts_and_schema_are_exact(self):
        for actual in ({"n_gt": 5001}, {"n_gt": 5000.0}, {"n_pred": 5000}):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                assert_metrics_close(actual, {"n_gt": 5000})

    def test_real_metric_change_or_nonfinite_value_is_refused(self):
        for actual in (.8761, float("nan"), float("inf")):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                assert_metrics_close({"R": actual}, {"R": .8760694353273053})


if __name__ == "__main__":
    unittest.main()
