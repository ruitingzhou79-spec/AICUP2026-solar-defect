"""Synthetic adapter tests for full relabeling, prototype inference and provenance."""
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
from scripts.ir_hotspot import apply_reclassification as adapter
from scripts.ir_hotspot.test_thermal_comparison import object_


class FakeHGB:
    def predict_proba(self, thermal):
        values = np.array([.9, .8, .1])[:len(thermal)]
        return np.column_stack([1-values, values])


class FakeEncoder:
    def __init__(self):
        self.seen = None

    def encode(self, pixels):
        self.seen = pixels.copy()
        return np.zeros((len(pixels), 576), np.float32)


class FakePrototype:
    def predict_proba(self, mobile, thermal):
        if mobile.shape != (len(thermal), 576):
            raise AssertionError("Mobile and thermal feature rows differ")
        return np.array([.9, .8, .1])[:len(thermal)]


class ReclassificationAdapterTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".runtime/ir_reclassification_adapter_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(scratch.resolve()))
        self.addCleanup(self.temp.cleanup)
        image_dir = self.root / "images/IR/image"
        image_dir.mkdir(parents=True)
        rgb = np.repeat(np.arange(80, dtype=np.uint8)[None, :, None], 60, axis=0)
        rgb = np.repeat(rgb, 3, axis=2)
        Image.fromarray(rgb).save(image_dir / "x.png")
        self.ir, self.eo = "train/IR/image/x.png", "train/EO/image/x.png"
        invalid = object_(offset=40)
        invalid["points"] = [[40, 1], [40, 1], [40, 1]]
        self.base = {self.ir: [object_(score=.1), object_(), object_(), object_("hotspot", offset=20), invalid],
                     self.eo: [object_("crack")]}
        base_path = self.root / "base.json"
        adapter.write_json(base_path, self.base)
        self.args = SimpleNamespace(base=base_path, model_dir=self.root / "run/fold0/method", run_report=None, method=None,
                                   out=self.root / "output", image_root=self.root / "images", train_root=self.root,
                                   test_root=self.root, threads=1, batch=4, backbone_weights=None)
        self.names = sorted(next(row for row in adapter.image_features(rgb, self.base[self.ir][1:]) if row is not None))

    def bundle(self, *, fewshot=False, threshold=.5):
        return {"model": FakePrototype() if fewshot else FakeHGB(), "encoder": FakeEncoder() if fewshot else None,
                "names": self.names, "threshold": threshold, "method": "episodic_proto_prior_dedup" if fewshot else "v3_prior_dedup", "audit": {}}

    def test_hgb_full_reclassification_suppresses_duplicate_without_removing_objects(self):
        before = deepcopy(self.base)
        with patch.object(adapter, "load_bundle", return_value=self.bundle()), redirect_stdout(io.StringIO()):
            audit = adapter.run(self.args)
        output = adapter.read_json_unique(self.args.out / "predictions.json")
        self.assertEqual([obj["label"] for obj in output[self.ir]], ["solar_panel", "hotspot", "solar_panel", "solar_panel", "solar_panel"])
        self.assertEqual(output[self.eo], before[self.eo])
        self.assertEqual(output[self.ir][0], before[self.ir][0])
        self.assertEqual(output[self.ir][4], before[self.ir][4])
        self.assertEqual(audit["deduplication"]["suppressed_count"], 1)
        self.assertEqual(audit["preservation"]["demoted"], 1)
        self.assertEqual(audit["preservation"]["total_objects"], 6)
        self.assertEqual(self.base, before)

    def test_prototype_uses_original_pixel_crops_aligned_with_thermal_features(self):
        bundle = self.bundle(fewshot=True)
        with patch.object(adapter, "load_bundle", return_value=bundle), redirect_stdout(io.StringIO()):
            audit = adapter.run(self.args)
        self.assertEqual(bundle["encoder"].seen.shape, (3, 128, 64, 3))
        self.assertEqual(bundle["encoder"].seen.dtype, np.uint8)
        self.assertEqual(audit["scored_objects"], 3)
        self.assertEqual(audit["deduplication"]["suppressed_count"], 1)
        self.assertTrue(audit["preservation"]["eo_preserved"])

    def test_threshold_zero_protects_low_confidence_and_invalid_objects(self):
        with patch.object(adapter, "load_bundle", return_value=self.bundle(threshold=0.)), redirect_stdout(io.StringIO()):
            adapter.run(self.args)
        output = adapter.read_json_unique(self.args.out / "predictions.json")
        self.assertEqual(output[self.ir][0], self.base[self.ir][0])
        self.assertEqual(output[self.ir][4], self.base[self.ir][4])

    def test_invalid_run_fingerprint_rejected_before_loading_model(self):
        self.args.model_dir.mkdir(parents=True)
        adapter.write_json(self.args.model_dir.parents[1] / "config.json", {"config": {"changed": True}, "run_fingerprint": "0"*64})
        with patch.object(adapter.joblib, "load", side_effect=AssertionError("must not load pickle")), \
                patch.object(adapter.FewShotHead, "load", side_effect=AssertionError("must not load head")), \
                self.assertRaisesRegex(ValueError, "fingerprint"):
            adapter.load_bundle(self.args)


if __name__ == "__main__":
    unittest.main()
