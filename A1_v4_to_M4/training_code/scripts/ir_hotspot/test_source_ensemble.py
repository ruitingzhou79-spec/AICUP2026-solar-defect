"""Train-image clustering, fixed schema and strict-majority regression tests."""
from copy import deepcopy
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aicup import ir_source_ensemble as source
from aicup.ir_reclassification import group_class_weights


def panel(label="solar_panel", x=0):
    return {"label": label, "points": [[x, 0], [x+5, 0], [x+5, 9], [x, 9]],
            "reason": "original reason" if label == "hotspot" else None, "score": .7}


class SourceEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 0, 1, 1, 1])
        self.groups = np.array(["A"]*4+["B"]*4)
        self.stems = np.array(["a1", "a1", "a1", "a2", "b1", "b1", "b2", "b2"])
        self.ids = np.array([f"id{i}" for i in range(len(self.y))])

    def test_cluster_weights_deterministic_replay_and_cell_mass(self):
        weights, info = source.image_cluster_weights(self.y, self.groups, self.stems, self.ids, 19)
        again, again_info = source.image_cluster_weights(self.y, self.groups, self.stems, self.ids, 19)
        np.testing.assert_array_equal(weights, again)
        self.assertEqual(info, again_info)
        base, base_info = group_class_weights(self.y, self.groups)
        factors = {row["stem"]: row["factor"] for row in info["stem_factors"]}
        self.assertEqual(list(factors), sorted(set(self.stems)))
        np.testing.assert_array_equal(list(factors.values()), np.random.default_rng(19).exponential(1., len(factors)))
        replay = base*np.array([factors[stem] for stem in self.stems])
        for cell in info["cells"]:
            mask = (self.groups == cell["group"]) & (self.y == cell["label"])
            replay[mask] *= cell["normalization_multiplier"]
            self.assertAlmostEqual(weights[mask].sum(), base[mask].sum())
        np.testing.assert_allclose(replay, weights, rtol=1e-14)
        self.assertAlmostEqual(weights.sum(), len(self.y))
        self.assertEqual(weights[0], weights[1])  # Same image and class share the effective multiplier.
        self.assertEqual(weights[6], weights[7])
        # Shared raw multiplier also replays when an image contains both classes.
        for cell in info["cells"]:
            mask = (self.groups == cell["group"]) & (self.y == cell["label"])
            recovered = weights[mask]/base[mask]/cell["normalization_multiplier"]
            np.testing.assert_allclose(recovered, [factors[stem] for stem in self.stems[mask]])
        different, _ = source.image_cluster_weights(self.y, self.groups, self.stems, self.ids, 20)
        self.assertFalse(np.allclose(weights, different))

    def test_cluster_weights_row_order_invariance(self):
        order = np.array([7, 1, 5, 2, 0, 3, 6, 4])
        original, info = source.image_cluster_weights(self.y, self.groups, self.stems, self.ids, 44)
        changed, changed_info = source.image_cluster_weights(self.y[order], self.groups[order], self.stems[order], self.ids[order], 44)
        np.testing.assert_allclose(changed, original[order], rtol=1e-14)
        self.assertEqual(info["stem_factors"], changed_info["stem_factors"])

    def test_cluster_rejects_duplicate_ids_cross_group_images_and_bad_alignment(self):
        duplicate = self.ids.copy(); duplicate[1] = duplicate[0]
        bad_stems = self.stems.copy(); bad_stems[4] = "a1"
        for ids, stems in ((duplicate, self.stems), (self.ids, bad_stems), (self.ids[:-1], self.stems)):
            with self.assertRaises(ValueError):
                source.image_cluster_weights(self.y, self.groups, stems, ids, 4)
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                source.image_cluster_weights(self.y, self.groups, self.stems, self.ids, seed)

    def test_relative_features_drop_exact_fixed_columns_preserving_order(self):
        names = ["context_median"] + sorted(source.EXCLUDED_ABSOLUTE_FEATURES) + ["residual_2.0_q99", "image_z_mean"]
        chosen = source.relative_feature_indices(names)
        self.assertEqual(chosen.tolist(), [0, 12, 13])
        self.assertEqual([names[i] for i in chosen], ["context_median", "residual_2.0_q99", "image_z_mean"])
        for invalid in (names[:-2]+["mean"], names[2:], [["mean"]], [1, 2]):
            with self.assertRaises(ValueError):
                source.relative_feature_indices(invalid)

    def test_three_head_majority_keeps_eo_geometry_order_reasons_and_input(self):
        ir, eo, empty = "train/IR/image/a.jpg", "train/EO/image/a.jpg", "train/IR/image/empty.jpg"
        base = {eo: [panel("crack")], ir: [panel("hotspot"), panel(x=10), panel(x=20)], empty: []}
        before = deepcopy(base)
        heads = [{ir: [1, 1, 0], empty: []}, {empty: [], ir: [1, 0, 1]}, {ir: [0, 1, 0], empty: []}]
        with patch.object(source, "apply_scores", wraps=source.apply_scores) as apply:
            predictions, votes, meta = source.strict_majority_maps(base, heads)
        self.assertEqual(apply.call_count, 1)
        self.assertEqual(votes[ir], [2, 2, 1])
        self.assertEqual(meta["required_votes"], 2)
        self.assertEqual([o["label"] for o in predictions[ir]], ["hotspot", "hotspot", "solar_panel"])
        self.assertEqual(predictions[ir][0]["reason"], "original reason")
        self.assertEqual(predictions[eo], base[eo])
        self.assertEqual(list(predictions), list(base))
        self.assertEqual(base, before)
        self.assertTrue(meta["preservation"]["geometry_preserved"])

    def test_four_head_ties_require_three_votes_and_demote_with_null_reason(self):
        key = "train/IR/image/a.jpg"
        base = {key: [panel("hotspot"), panel(x=10)]}
        heads = [{key: row} for row in ([1, 1], [1, 1], [0, 1], [0, 0])]
        changed, votes, meta = source.strict_majority_maps(base, heads)
        self.assertEqual(votes[key], [2, 3])
        self.assertEqual(meta["required_votes"], 3)
        self.assertEqual(changed[key][0]["label"], "solar_panel")
        self.assertIsNone(changed[key][0]["reason"])
        self.assertEqual(changed[key][1]["label"], "hotspot")

    def test_majority_rejects_missing_keys_nonbinary_scores_and_short_ensembles(self):
        key, eo = "train/IR/image/a.jpg", "train/EO/image/a.jpg"
        base = {key: [panel()], eo: [panel("crack")]}
        valid = {key: [1]}
        for maps in ([valid], [valid, {}], [valid, {key: []}], [valid, {key: [.2]}],
                     [valid, {key: [float("nan")]}], [valid, {key: [True]}], [valid, {key: [1], eo: []}]):
            with self.assertRaises(ValueError):
                source.strict_majority_maps(base, maps)

    def test_strict_majority_cannot_revive_a_conflicting_pair_after_nms(self):
        key = "train/IR/image/a.jpg"
        base = {key: [panel(), panel()]}
        allowed = ([0, 0], [1, 0], [0, 1])
        for count in (3, 4):
            for rows in itertools.product(allowed, repeat=count):
                changed, _, _ = source.strict_majority_maps(base, [{key: list(row)} for row in rows])
                self.assertLessEqual(sum(obj["label"] == "hotspot" for obj in changed[key]), 1)


if __name__ == "__main__":
    unittest.main()
