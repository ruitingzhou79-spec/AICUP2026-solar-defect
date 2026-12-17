"""CPU regression tests for external pretraining and official crop classification."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.ir_hotspot_classifier import (ModuleClassifier, as_tensor, augment,
                                       binary_metrics, calibration_threshold,
                                       cpu_state, normalize_crop, predict,
                                       read_external, train_model)
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, modality_of


ROOT = Path(__file__).resolve().parents[2]


def small_images(n=12):
    rng = np.random.default_rng(9)
    return rng.integers(0, 256, size=(n, 64, 32, 3), dtype=np.uint8)


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_normalization_and_tensor_rgb_shape(self):
        portrait = np.zeros((40, 24, 3), np.uint8)
        portrait[..., 0] = 255
        landscape = np.rot90(portrait)
        for image in (portrait, landscape):
            crop = normalize_crop(image)
            self.assertEqual(crop.shape, (64, 32, 3))
            tensor = as_tensor(crop[None])
            self.assertEqual(tuple(tensor.shape), (1, 3, 64, 32))
            self.assertTrue(torch.all(tensor[:, 0] == 1))
            self.assertTrue(torch.all(tensor[:, 1:] == 0))
        for invalid in (np.zeros((4, 4)), np.zeros((4, 4, 4)), np.zeros((1, 4, 3))):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                normalize_crop(invalid)

    def test_augmentation_is_deterministic_finite_and_does_not_mutate(self):
        x = torch.linspace(0, 1, 64 * 32).reshape(1, 1, 64, 32).repeat(10, 3, 1, 1)
        x[:, :, :2] = 0
        original = x.clone()
        first = augment(x, torch.Generator().manual_seed(23))
        second = augment(x, torch.Generator().manual_seed(23))
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.shape, x.shape)
        self.assertTrue(torch.isfinite(first).all())
        self.assertGreaterEqual(float(first.min()), 0)
        self.assertLessEqual(float(first.max()), 1)
        self.assertTrue(((first[:, 0] - first[:, 1]).abs().sum((1, 2)) > 0).any())

    def test_existing_rgb_is_not_recolored(self):
        x = torch.tensor([.4, .2, .1]).view(1, 3, 1, 1).expand(20, 3, 64, 32).clone()
        out = augment(x, torch.Generator().manual_seed(4))
        self.assertTrue(torch.allclose(out[:, 0], out[:, 1] * 2))
        self.assertTrue(torch.allclose(out[:, 1], out[:, 2] * 2))

    def test_source_class_sampling_gives_each_bucket_equal_mass(self):
        images = small_images()
        labels = np.array([0] * 6 + [1] * 2 + [0] * 3 + [1])
        strata = np.array(["ism"] * 8 + ["pvf10"] * 4)
        captured = []
        real_rng = np.random.default_rng

        class RecordingRng:
            def __init__(self, seed):
                self.inner = real_rng(seed)

            def choice(self, *args, **kwargs):
                captured.append(kwargs["p"].copy())
                return self.inner.choice(*args, **kwargs)

        with patch("aicup.ir_hotspot_classifier.np.random.default_rng", RecordingRng):
            train_model(images, labels, strata=strata, epochs=1, draws=16,
                        batch=8, seed=123, verbose=False)
        self.assertEqual(len(captured), 1)
        weights = captured[0]
        for source in ("ism", "pvf10"):
            for label in (0, 1):
                self.assertAlmostEqual(float(weights[(strata == source) & (labels == label)].sum()), .25)

    def test_training_reproducible_and_initial_state_immutable(self):
        images = small_images(8)
        labels = np.array([0, 1] * 4)
        torch.manual_seed(91)
        initial = cpu_state(ModuleClassifier())
        snapshot = deepcopy(initial)
        first, history = train_model(images, labels, initial=initial, epochs=1, draws=16,
                                     batch=8, seed=77, verbose=False)
        second, history2 = train_model(images, labels, initial=initial, epochs=1, draws=16,
                                       batch=8, seed=77, verbose=False)
        self.assertEqual(history, history2)
        for key, value in cpu_state(first).items():
            self.assertTrue(torch.equal(value, cpu_state(second)[key]), key)
            self.assertTrue(torch.equal(initial[key], snapshot[key]), key)
        self.assertTrue(any(not torch.equal(cpu_state(first)[k], initial[k])
                            for k in initial if initial[k].is_floating_point()))

    def test_inference_needs_images_only_and_is_batch_invariant(self):
        torch.manual_seed(5)
        model = ModuleClassifier()
        images = small_images(7)
        before = cpu_state(model)
        scores = predict(model, images, batch=2)
        self.assertEqual(scores.shape, (7,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())
        self.assertTrue(np.allclose(scores, predict(model, images, batch=7), atol=1e-6))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, cpu_state(model)[key]), key)
        self.assertEqual(predict(model, images[:0]).shape, (0,))

    def test_calibration_uses_passed_data_with_deterministic_ties(self):
        # These are inner calibration labels; no outer/test labels enter the call.
        labels = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .8, .9])
        threshold, rows = calibration_threshold(labels, scores)
        threshold2, rows2 = calibration_threshold(labels.copy(), scores.copy())
        self.assertEqual(threshold, threshold2)
        self.assertEqual(rows, rows2)
        self.assertGreater(threshold, .2)
        self.assertLessEqual(threshold, .8)
        chosen = binary_metrics(labels, scores, threshold)
        self.assertEqual(chosen["f1"], 1)
        self.assertEqual(chosen["precision"], 1)
        tied = [r for r in rows if r["f1"] == 1 and r["precision"] == 1]
        self.assertEqual(threshold, max(r["threshold"] for r in tied))

    def test_training_rejects_fractional_labels_and_wrong_strata(self):
        images = small_images(2)
        for labels, kwargs in (([.2, 1.2], {}), ([0, 1], {"strata": ["ism"]}),
                                ([0, 1], {"draws": 0}), ([0, 1], {"epochs": 0})):
            options = {"epochs": 1, "draws": 2, "batch": 2, "verbose": False, **kwargs}
            with self.subTest(labels=labels, kwargs=kwargs), self.assertRaises(ValueError):
                train_model(images, np.array(labels), **options)

    def test_calibration_rejects_missing_invalid_or_misaligned_scores(self):
        for labels, scores in (([], []), ([0, 1], [.1]), ([0, 1], [.1, float("nan")]),
                               ([0, 1], [.1, float("inf")]), ([0, 1], [-.1, .5]),
                               ([0, 1], [.1, 1.1]), ([.2, 1], [.1, .8])):
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                calibration_threshold(np.array(labels), np.array(scores))

    def test_external_reader_rejects_split_leakage_duplicate_ids_and_escape(self):
        scratch = ROOT / ".runtime" / "ir_classifier_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(scratch.resolve()))
            root = Path(temp)
            Image.fromarray(small_images(1)[0]).save(root / "one.png")
            record = {"id": "a", "group": "frame_a", "split": "train", "label": 0, "path": "one.png"}
            manifest = root / "records.jsonl"

            def write(records):
                manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

            write([record])
            x, y, loaded = read_external(manifest)
            self.assertEqual(x.shape, (1, 64, 32, 3))
            self.assertEqual(y.tolist(), [0])
            for records in ([record, record],
                            [record, {**record, "id": "b", "split": "val"}],
                            [{**record, "path": "../not_allowed.png"}]):
                write(records)
                with self.subTest(records=records), self.assertRaises(ValueError):
                    read_external(manifest)

    def test_real_teammate_artifact_is_unchanged_by_identity_scores(self):
        archive = ROOT / "others" / "AI_CUP_best_submission_0.6324079.zip"
        if not archive.exists():
            self.skipTest("Local teammate ZIP is unavailable")
        with zipfile.ZipFile(archive) as zf:
            matches = [name for name in zf.namelist()
                       if name.endswith("submission_hotspot_union_conf_0.020.json")]
            self.assertEqual(len(matches), 1)
            base = json.loads(zf.read(matches[0]))
        scores = {key: [float(o["label"] == "hotspot") for o in objects]
                  for key, objects in base.items() if modality_of(key) == "IR"}
        changed = apply_scores(base, scores, .5)
        self.assertEqual(json.dumps(base, ensure_ascii=False), json.dumps(changed, ensure_ascii=False))
        audit = assert_preserved(base, changed)
        self.assertEqual((audit["promoted"], audit["demoted"]), (0, 0))
        self.assertEqual(len(base), 1392)
        self.assertEqual(audit["eo_objects"], 36267)
        self.assertEqual(audit["ir_objects"], 27150)


if __name__ == "__main__":
    unittest.main()
