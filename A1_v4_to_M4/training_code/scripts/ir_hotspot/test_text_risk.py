"""Regression checks for proxy matching, exact-GT retention and offline cache."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aicup.ir_text_risk import CachedBertScorer, build_proxy_references, evaluate_text_risk


def obj(label="hotspot", reason="模組內部隱裂造成電阻異常", x=0, right=None):
    return {"label": label, "reason": reason, "points": [[x, 0], [x + 10 if right is None else right, 0],
                                                         [x + 10 if right is None else right, 10], [x, 10]]}


class Scores:
    def score(self, reasons, refs):
        return [0. if not reason.strip() else {"good": .8, "fair": .4, "bad": -.1}.get(reason, 1.) for reason in reasons]


class TextRiskTests(unittest.TestCase):
    def test_missing_family_zeroes_proxy_and_preserves_input_and_reference(self):
        gt = {"ir0": [obj(reason="模組板破裂，導電路徑受損")], "ir1": [obj()],
              "eo0": [obj("crack", "破損影響內部導電結構")], "normal": [obj("solar_panel", None)]}
        before = {key: [dict(o, reason="good") for o in objects] for key, objects in gt.items()}
        new = deepcopy(before)
        new["ir0"][0]["label"] = "solar_panel"
        snapshot = deepcopy((gt, before, new))
        report = evaluate_text_risk(new, gt, reference_predictions=before, scorer=Scores(),
                                    fold_by_key={"ir0": 0, "ir1": 1, "eo0": 0, "normal": 4},
                                    group_by_key={"ir0": "a", "ir1": "b", "eo0": "a", "normal": "c"})
        self.assertEqual(snapshot, (gt, before, new))
        self.assertEqual(report["pooled"]["zero_coverage_families"], ["H1_module_crack"])
        self.assertEqual(report["pooled"]["proxy_F1_TEXT"], 0.)
        self.assertEqual(report["pooled"]["reference_proxy_F1_TEXT"], 1.)
        self.assertEqual(report["pooled"]["lost_gt_ids"], ["ir0#0"])
        self.assertAlmostEqual(report["pooled"]["retention"], 2 / 3)
        self.assertFalse(report["pooled"]["dominance_vs_reference"]["no_lost_gt"])
        self.assertTrue(report["per_fold"]["4"]["no_anomaly_gt"])
        self.assertEqual(report["per_fold"]["4"]["families"], {})
        self.assertTrue(report["source_support"]["H2_internal"]["single_source_support"])

    def test_same_family_count_can_hide_lost_original_gt(self):
        gt = {"i": [obj(x=0), obj(x=20)]}
        old = {"i": [obj(reason="good", x=0)]}
        new = {"i": [obj(reason="good", x=20)]}
        r = evaluate_text_risk(new, gt, reference_predictions=old, scorer=Scores())["pooled"]
        self.assertTrue(r["dominance_vs_reference"]["family_match_counts_not_lower"])
        self.assertFalse(r["dominance_vs_reference"]["no_lost_gt"])
        self.assertEqual(r["lost_gt_ids"], ["i#0"])
        self.assertEqual(r["families"]["H2_internal"]["gained"], 1)

    def test_iou_half_included_same_class_and_first_prediction_tie(self):
        gt = {"i": [obj()]}
        exact_half = {"i": [obj(reason="good", right=5)]}
        self.assertEqual(evaluate_text_risk(exact_half, gt)["pooled"]["n_matched"], 1)
        wrong = {"i": [obj("solar_panel", None)]}
        self.assertEqual(evaluate_text_risk(wrong, gt)["pooled"]["n_matched"], 0)
        tied = {"i": [obj(reason="   "), obj(reason="good")]}
        r = evaluate_text_risk(tied, gt, scorer=Scores())
        self.assertEqual(r["gt_records"][0]["pred_index"], 0)
        self.assertEqual(r["pooled"]["proxy_F1_TEXT"], 0.)
        self.assertEqual(r["pooled"]["families"]["H2_internal"]["n_blank_matched_reasons"], 1)

    def test_harmonic_aggregation_is_not_fold_average_and_raw_exposes_saturation(self):
        gt = {"a": [obj()], "b": [obj(reason="模組板破裂導致發熱")]}
        pred = {"a": [obj(reason="good")], "b": [obj(reason="fair")]}
        r = evaluate_text_risk(pred, gt, scorer=Scores(), fold_by_key={"a": 0, "b": 1})
        self.assertAlmostEqual(r["pooled"]["raw_text"], 2 / (1 / .8 + 1 / .4))
        self.assertNotAlmostEqual(r["pooled"]["proxy_F1_TEXT"], sum(f["proxy_F1_TEXT"] for f in r["per_fold"].values()) / 2)
        old = {"a": [obj(reason="identical")]}
        new = {"a": [obj(reason="good")]}
        r = evaluate_text_risk(new, {"a": gt["a"]}, reference_predictions=old, scorer=Scores())["pooled"]
        self.assertEqual(r["proxy_F1_TEXT"], r["reference_proxy_F1_TEXT"])
        self.assertTrue(r["dominance_vs_reference"]["proxy_text_not_lower"])
        self.assertFalse(r["dominance_vs_reference"]["raw_text_not_lower"])

    def test_no_backend_is_explicit_none_and_missing_references_fail(self):
        gt = {"i": [obj()]}
        r = evaluate_text_risk(gt, gt, reference_predictions=gt)["pooled"]
        self.assertIsNone(r["proxy_F1_TEXT"])
        self.assertIsNone(r["dominance_vs_reference"]["proxy_text_not_lower"])
        with self.assertRaises(ValueError):
            evaluate_text_risk(gt, gt, references={}, scorer=Scores())
        with self.assertRaises(ValueError):
            evaluate_text_risk(gt, gt, fold_by_key={})
        with self.assertRaises(ValueError):
            build_proxy_references({"i": [obj(reason=None)]})


class FakeTensor:
    def __init__(self, values): self.values = values
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.values


class Backend:
    def __init__(self): self.calls = []
    def score(self, reasons, refs, **kwargs):
        self.calls.append(list(zip(reasons, refs)))
        return None, None, FakeTensor([float("nan") if ref == "nan" else -.2 if ref == "negative" else .8 for ref in refs])


class CacheTests(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / ".runtime/ir_hotspot_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        for name in ("config.json", "vocab.txt", "model.safetensors"):
            (self.model / name).write_text("test-only-never-loaded", encoding="utf-8")

    def test_unique_pairs_negative_scores_cache_and_no_reload(self):
        path = self.root / "cache.json"
        scorer = CachedBertScorer(cache_path=path, model_path=self.model)
        backend = Backend()
        scorer._backend = backend
        values = scorer.score(["r", "r", "  "], [["negative", "positive"], ["negative"], ["positive"]])
        self.assertEqual(values, [.8, -.2, 0.])
        self.assertEqual(scorer.computed_pairs, 2)
        self.assertEqual(len(backend.calls), 1)
        again = CachedBertScorer(cache_path=path, model_path=self.model)
        self.assertEqual(again.score(["r"], [["negative", "positive"]]), [.8])
        self.assertIsNone(again._backend)
        self.assertEqual(again.computed_pairs, 0)
        altered = json.loads(path.read_text(encoding="utf-8"))
        altered["fingerprint"] = "bad"
        path.write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaises(ValueError):
            CachedBertScorer(cache_path=path, model_path=self.model)

    def test_nonfinite_fallback_after_reference_max_and_failure_not_hidden(self):
        scorer = CachedBertScorer(model_path=self.model)
        scorer._backend = Backend()
        self.assertEqual(scorer.score(["x"], [["nan", "positive"]]), [0.])
        self.assertEqual(scorer.nonfinite_pairs, 1)
        class Failed:
            def score(self, *args, **kwargs): raise RuntimeError("backend failed")
        scorer._backend = Failed()
        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            scorer.score(["new"], [["positive"]])

    def test_missing_model_is_rejected_without_backend(self):
        with self.assertRaises(FileNotFoundError):
            CachedBertScorer(model_path=self.root / "absent")


if __name__ == "__main__":
    unittest.main()
