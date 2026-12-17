"""Checks for the opt-in thermal adapter; use no competition test images."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ir_hotspot import apply_thermal_classifier as adapter
from scripts.ir_hotspot.test_thermal_comparison import object_


class PositiveModel:
    def predict_proba(self, matrix):
        return np.tile([.1, .9], (len(matrix), 1))


class ThermalAdapterTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".runtime" / "ir_thermal_adapter_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(scratch.resolve()))
        self.addCleanup(self.temp.cleanup)
        images = self.root / "images/IR/image"
        images.mkdir(parents=True)
        rgb = np.repeat(np.arange(80, dtype=np.uint8)[None, :, None], 60, axis=0)
        rgb = np.repeat(rgb, 3, axis=2)
        Image.fromarray(rgb).save(images / "x.png")
        self.ir, self.eo = "train/IR/image/x.png", "train/EO/image/x.png"
        invalid = object_(offset=36)
        invalid["points"] = [[40, 0], [40, 0], [40, 0]]
        self.base = {self.ir: [object_(score=.1), object_("hotspot", offset=12), object_(offset=24), invalid],
                     self.eo: [object_("crack")]}
        path = self.root / "base.json"
        adapter.write_json(path, self.base)
        self.args = SimpleNamespace(base=path, model_dir=self.root / "run/fold0", run_report=None,
                                   out=self.root / "output", image_root=self.root / "images",
                                   train_root=self.root, test_root=self.root, threads=1)
        self.names = sorted(next(row for row in adapter.image_features(rgb, self.base[self.ir][1:]) if row is not None))

    def test_primary_only_promotes_valid_confident_normal_and_keeps_all_objects(self):
        policy = {"enabled": True, "threshold": .8}
        original = deepcopy(self.base)
        with patch.object(adapter, "load_bundle", return_value=(PositiveModel(), self.names, policy, {})), \
                patch.object(adapter, "image_features", wraps=adapter.image_features) as features, redirect_stdout(io.StringIO()):
            audit = adapter.run(self.args)
        self.assertEqual(features.call_count, 1)
        self.assertEqual(len(features.call_args.args[1]), 3)  # Lower-confidence object never becomes context.
        out = adapter.read_json_unique(self.args.out / "predictions.json")
        self.assertEqual(out[self.eo], self.base[self.eo])
        for index in (0, 1, 3):
            self.assertEqual(out[self.ir][index], self.base[self.ir][index])
        self.assertEqual(out[self.ir][2]["label"], "hotspot")
        self.assertEqual(audit["preservation"]["total_objects"], 5)
        self.assertEqual(audit["preservation"]["demoted"], 0)
        self.assertEqual(audit["unscorable_reasons"], {"below_confidence": 1, "invalid_patch": 1})
        self.assertEqual(self.base, original)

    def test_disabled_policy_is_exact_noop_with_finite_scoring_audit(self):
        with patch.object(adapter, "load_bundle", return_value=(PositiveModel(), self.names, {"enabled": False, "threshold": None}, {})), \
                redirect_stdout(io.StringIO()):
            audit = adapter.run(self.args)
        self.assertEqual(adapter.read_json_unique(self.args.out / "predictions.json"), self.base)
        self.assertEqual(audit["preservation"]["promoted"], 0)
        self.assertEqual(audit["scored_objects"], 2)

    def test_feature_schema_mismatch_fails_before_output(self):
        with patch.object(adapter, "load_bundle", return_value=(PositiveModel(), self.names+ ["unexpected"], {"enabled": True, "threshold": .8}, {})), \
                self.assertRaisesRegex(ValueError, "feature schema"):
            adapter.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_invalid_config_hash_is_rejected_before_pickle_load(self):
        self.args.model_dir.mkdir(parents=True)
        adapter.write_json(self.args.model_dir.parent / "config.json", {"config": {"changed": True}, "run_fingerprint": "0" * 64})
        with patch.object(adapter.joblib, "load", side_effect=AssertionError("must not deserialize")), \
                self.assertRaisesRegex(ValueError, "configuration fingerprint"):
            adapter.load_bundle(self.args)


if __name__ == "__main__":
    unittest.main()
