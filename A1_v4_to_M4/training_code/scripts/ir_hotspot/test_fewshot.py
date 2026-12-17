"""Small few-shot checks: training isolation, episodic sampling, and safe state."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from aicup.ir_fewshot import (FewShotHead, _EpisodeSampler, _equal_class_query_loss,
                             fit_fewshot, MOBILE_DIM, THERMAL_DIM)


def training_data():
    rng = np.random.default_rng(17)
    groups = np.asarray(["A"]*25 + ["B"]*25 + ["C_normal_only"]*20)
    labels = np.asarray(([1]*7 + [0]*18)*2 + [0]*20)
    ids = np.asarray([f"object_{i}" for i in range(len(labels))])
    stems = np.asarray([f"{g}/frame_{i//3}" for i, g in enumerate(groups)])
    mobile = rng.normal(size=(len(labels), MOBILE_DIM))
    thermal = rng.normal(size=(len(labels), THERMAL_DIM))
    mobile[:, :6] += labels[:, None]*3
    thermal[:, :4] += labels[:, None]*2
    thermal[:, -1] = 11.
    return mobile, thermal, labels, groups, stems, ids


class FewShotTests(unittest.TestCase):
    def setUp(self):
        self.data = training_data()

    def fit(self, method="simpleshot", seed=20261111):
        return fit_fewshot(*self.data, method=method, seed=seed, steps=3)

    def test_train_only_statistics_and_no_input_mutation(self):
        originals = [x.copy() for x in self.data]
        head, meta = self.fit()
        np.testing.assert_allclose(head.mobile_mean, self.data[0].mean(axis=0))
        np.testing.assert_allclose(head.thermal_mean, self.data[1].mean(axis=0))
        np.testing.assert_allclose(head.thermal_scale[:-1], self.data[1][:, :-1].std(axis=0))
        self.assertEqual(head.thermal_scale[-1], 1.)
        before = [head.mobile_mean.copy(), head.thermal_mean.copy(), head.thermal_scale.copy()]
        head.predict_proba(np.full((2, MOBILE_DIM), 100.), np.full((2, THERMAL_DIM), -100.))
        for a, b in zip(before, (head.mobile_mean, head.thermal_mean, head.thermal_scale)):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(originals, self.data):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(meta["normalization_fit_n"], len(self.data[2]))
        self.assertFalse(meta["holdout_access"])

    def test_exact_block_transform_and_clipping(self):
        head, _ = self.fit()
        mobile = head.mobile_mean[None, :] + np.arange(MOBILE_DIM)[None, :]
        thermal = head.thermal_mean[None, :] + head.thermal_scale[None, :] * np.linspace(-100, 100, THERMAL_DIM)
        result = head.fused_features(mobile, thermal)
        m = mobile-head.mobile_mean
        t = np.clip((thermal-head.thermal_mean)/head.thermal_scale, -10, 10)
        expected = np.concatenate((m/np.linalg.norm(m, axis=1, keepdims=True),
                                   t/np.linalg.norm(t, axis=1, keepdims=True)), axis=1)/np.sqrt(2)
        np.testing.assert_allclose(result, expected, rtol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(result[:, :MOBILE_DIM], axis=1), 1/np.sqrt(2))
        np.testing.assert_allclose(np.linalg.norm(result[:, MOBILE_DIM:], axis=1), 1/np.sqrt(2))

    def test_prototypes_use_all_training_embeddings_and_distance_softmax(self):
        for method in ("simpleshot", "episodic_proto"):
            with self.subTest(method=method):
                head, meta = self.fit(method)
                embedding = head.embed(*self.data[:2])
                prototypes = np.stack([embedding[self.data[2] == c].mean(0) for c in (0, 1)])
                np.testing.assert_allclose(head.prototypes, prototypes, rtol=1e-13, atol=1e-13)
                distance = ((embedding[:, None, :] - prototypes[None, :, :])**2).sum(2)
                logits = -distance/.1
                p = np.exp(logits-logits.max(1, keepdims=True))
                expected = p[:, 1]/p.sum(1)
                np.testing.assert_allclose(head.predict_proba(*self.data[:2]), expected, atol=1e-13)
                self.assertEqual(head.method, method)
                self.assertEqual(head.predict_proba(np.empty((0, MOBILE_DIM)), np.empty((0, THERMAL_DIM))).shape, (0,))
                self.assertEqual(meta["optimization_steps"], 0 if method == "simpleshot" else 3)

    def test_episode_sampling_covers_normal_only_groups_and_avoids_shared_frames(self):
        _, _, labels, groups, stems, ids = self.data
        stems = stems.copy()
        # Deliberately introduce a frame name shared by source groups; the
        # support-frame exclusion must still win over nominal group separation.
        stems[[0, 1, 25, 26]] = "shared_frame"
        sampler = _EpisodeSampler(labels, groups, stems, ids)
        rng = np.random.default_rng(71)
        extra_groups, actual_normal_only_queries = set(), 0
        for _ in range(200):
            episode = sampler.sample(rng)
            support, query = episode["support"], episode["query"]
            self.assertEqual(np.bincount(labels[support], minlength=2).tolist(), [5, 5])
            self.assertEqual(len(set(support)), 10)
            self.assertEqual(len(set(query)), len(query))
            self.assertFalse(set(stems[support]) & set(stems[query]))
            self.assertFalse(set(ids[support]) & set(ids[query]))
            self.assertNotEqual(episode["support_group"], episode["query_positive_group"])
            self.assertLessEqual(int((labels[query] == 1).sum()), 8)
            self.assertLessEqual(int((labels[query] == 0).sum()), 16)
            extra_groups.add(episode["additional_normal_group"])
            actual_normal_only_queries += int(np.sum(groups[query] == "C_normal_only"))
        self.assertEqual(extra_groups, set(groups))
        self.assertGreater(actual_normal_only_queries, 0)

    def test_query_class_mass_does_not_grow_with_extra_normals(self):
        logits = torch.tensor([[2., 0.], [2., 0.]], requires_grad=True)
        labels = torch.tensor([0, 1])
        original = _equal_class_query_loss(logits, labels)
        duplicated = _equal_class_query_loss(torch.cat((logits[:1].repeat(16, 1), logits[1:])),
                                            torch.tensor([0]*16+[1]))
        self.assertAlmostEqual(float(original.detach()), float(duplicated.detach()), places=6)
        expected = .5*(torch.nn.functional.cross_entropy(logits[:1], labels[:1])
                       + torch.nn.functional.cross_entropy(logits[1:], labels[1:]))
        self.assertAlmostEqual(float(original.detach()), float(expected.detach()), places=7)
        duplicated.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_fixed_seed_reproduces_projection_probabilities_and_audit(self):
        old_threads = torch.get_num_threads()
        old_rng = torch.get_rng_state().clone()
        a, am = self.fit("episodic_proto")
        b, bm = self.fit("episodic_proto")
        np.testing.assert_array_equal(a.projection, b.projection)
        np.testing.assert_array_equal(a.predict_proba(*self.data[:2]), b.predict_proba(*self.data[:2]))
        self.assertEqual(am, bm)
        self.assertEqual(torch.get_num_threads(), old_threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), old_rng))
        audit = am["episode_audit"]
        self.assertEqual(audit["episode_count"], 3)
        self.assertTrue(audit["all_invariants_passed"])
        self.assertEqual(audit["normal_only_groups_available"], ["C_normal_only"])
        self.assertEqual(sum(audit["additional_normal_group_draw_counts"].values()), 3)
        for episode in am["episodes"]:
            self.assertEqual(len(episode["support_ids_sha256"]), 64)
            self.assertEqual(len(episode["query_ids_sha256"]), 64)
            self.assertTrue(episode["support_query_frames_disjoint"])
            self.assertTrue(episode["query_ids_unique"])

    def test_safe_checkpoint_roundtrip_for_both_methods(self):
        repo = Path(__file__).resolve().parents[2]
        temporary_root = repo / ".runtime/ir_fewshot_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            for method in ("simpleshot", "episodic_proto"):
                with self.subTest(method=method):
                    head, _ = self.fit(method)
                    path = Path(temp) / f"{method}.safe"
                    head.save(path)
                    with np.load(path, allow_pickle=False) as arrays:
                        self.assertTrue(all(value.dtype.kind != "O" for value in arrays.values()))
                    restored = FewShotHead.load(path)
                    np.testing.assert_array_equal(head.predict_proba(*self.data[:2]), restored.predict_proba(*self.data[:2]))
                    self.assertFalse(path.with_suffix(".safe.npz").exists())
            invalid = Path(temp) / "invalid.npz"
            np.savez(invalid, schema=2)
            with self.assertRaises(ValueError):
                FewShotHead.load(invalid)

    def test_zero_variance_features_remain_finite(self):
        mobile = np.ones_like(self.data[0])
        thermal = np.ones_like(self.data[1])
        head, _ = fit_fewshot(mobile, thermal, *self.data[2:], method="simpleshot", seed=1)
        np.testing.assert_array_equal(head.fused_features(mobile, thermal), np.zeros((len(mobile), 700)))
        np.testing.assert_array_equal(head.predict_proba(mobile, thermal), np.full(len(mobile), .5))

    def test_episode_requirements_fail_explicitly(self):
        single_group = self.data[3].copy()
        single_group[:] = "one"
        changed = list(self.data)
        changed[3] = single_group
        with self.assertRaisesRegex(ValueError, ">=2 positive groups"):
            fit_fewshot(*changed, method="episodic_proto", seed=1, steps=3)
        changed = list(self.data)
        changed[4] = np.asarray(["same_frame"]*len(changed[2]))
        with self.assertRaisesRegex(ValueError, "disjoint support/query frames"):
            fit_fewshot(*changed, method="episodic_proto", seed=1, steps=3)

    def test_validation_refuses_nonfinite_bad_shapes_and_duplicate_ids(self):
        for column, replacement in ((0, self.data[0][:, :-1]), (1, self.data[1][:-1]),
                                    (2, self.data[2][:-1]), (2, np.zeros_like(self.data[2])),
                                    (3, np.arange(len(self.data[2]))), (4, [""]*len(self.data[2])),
                                    (5, ["duplicate"]*len(self.data[2]))):
            data = list(self.data)
            data[column] = replacement
            with self.subTest(column=column), self.assertRaises(ValueError):
                fit_fewshot(*data, method="simpleshot", seed=1, steps=3)
        for column in (0, 1):
            data = [x.copy() for x in self.data]
            data[column][0, 0] = np.nan
            with self.assertRaises(ValueError):
                fit_fewshot(*data, method="simpleshot", seed=1, steps=3)
        for method, seed, steps in (("unknown", 1, 3), ("simpleshot", True, 3),
                                    ("episodic_proto", -1, 3), ("episodic_proto", 1, 0)):
            with self.assertRaises(ValueError):
                fit_fewshot(*self.data, method=method, seed=seed, steps=steps)
        head, _ = self.fit()
        with self.assertRaises(ValueError):
            head.predict_proba(self.data[0][:-1], self.data[1])


if __name__ == "__main__":
    unittest.main()
