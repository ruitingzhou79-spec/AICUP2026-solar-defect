"""Fail-closed gate tests, using synthetic metadata only; no test inference."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ir_hotspot import make_guarded_vote_submission as producer


def passing_metadata():
    config = {"candidate_order": list(producer.CANDIDATES), "reference": "full_v4_reference",
              "historical_anchor": "historical_v4_single", "code": {}}
    identity = producer.fingerprint(config)
    gates = {name: {"checks": {key: True for key in sorted(producer.required_gate_checks())},
                    "passed": True, "failed_checks": []} for name in producer.CANDIDATES}
    evaluation_artifacts = {f"{method}.text_risk.json": "sha" for method in
                            ("historical_v4_single", "full_v4_reference", "full_nested_vote_diagnostic", *producer.CANDIDATES)}
    evaluation_artifacts["bert_pair_cache.json"] = "sha"
    decision = {"scientific_gate_passed": True, "selected_method": producer.CANDIDATES[0],
                "candidate_priority": list(producer.CANDIDATES), "gates": gates,
                "run_fingerprint": identity, "comparison_sha256": "sha", "artifact_manifest_sha256": "sha",
                "artifacts": evaluation_artifacts, "code": {}}
    audit = {"complete": True, "decision_bound": True, "verified_heads": 64, "run_fingerprint": identity,
             "comparison_sha256": "sha", "decision_sha256": "sha", **dict.fromkeys(producer.AUDIT_FLAGS, True),
             "decision_independent_verification_path": str(Path("audit/decision_independent_verification.json").resolve()),
             "decision_independent_verification_sha256": "sha", "decision_verifier_code_sha256": "sha",
             "scientific_gate_passed": True, "selected_method": producer.CANDIDATES[0]}
    decision_check = {"complete": True, "run_fingerprint": identity, "comparison_sha256": "sha", "decision_sha256": "sha",
                      "scientific_gate_passed": True, "selected_method": producer.CANDIDATES[0], "verifier_code_sha256": "sha",
                      **dict.fromkeys(producer.DECISION_AUDIT_FLAGS, True)}
    return {"decision.json": decision, "audit.json": audit,
            "decision_independent_verification.json": decision_check,
            "config.json": {"config": config, "run_fingerprint": identity},
            "comparison.json": {"config": config, "run_fingerprint": identity, "complete": True,
                                "folds": [{"outer_fold": i} for i in range(5)]},
            "artifacts.json": {"run_fingerprint": identity, "artifacts": {}}}


class GuardedSubmissionGateTests(unittest.TestCase):
    def load(self, metadata, digest=None):
        with patch.object(producer, "read_json_unique", side_effect=lambda path: metadata[path.name]), \
                patch.object(producer, "sha256_file", side_effect=digest or (lambda path: "sha")):
            return producer.load_gate(Path("run"), Path("evaluation/decision.json"), Path("audit/audit.json"))

    def test_scientific_failure_refuses_before_models_and_output_creation(self):
        args = SimpleNamespace(threads=4, out=Path("must_not_exist"), run=Path("run"),
                               decision=Path("decision.json"), verification=Path("audit.json"))
        with patch.object(producer, "read_json_unique", return_value={"scientific_gate_passed": False}), \
                patch.object(producer, "load_verified_heads") as models, \
                patch.object(Path, "exists", return_value=False), patch.object(Path, "mkdir") as mkdir:
            with self.assertRaisesRegex(ValueError, "Scientific gate failed"):
                producer.run(args)
            models.assert_not_called()
            mkdir.assert_not_called()

    def test_complete_consistent_gate_can_be_read_without_inference(self):
        metadata = passing_metadata()
        before = deepcopy(metadata)
        decision, audit, _, identity = self.load(metadata)
        self.assertTrue(audit["decision_bound"])
        self.assertEqual(decision["run_fingerprint"], identity)
        self.assertEqual(metadata, before)

    def test_incomplete_checks_inconsistent_summary_and_priority_are_refused(self):
        metadata = passing_metadata()
        del metadata["decision.json"]["gates"][producer.CANDIDATES[0]]["checks"]["pooled_no_lost_gt"]
        with self.assertRaisesRegex(ValueError, "complete boolean"):
            self.load(metadata)
        metadata = passing_metadata()
        metadata["decision.json"]["gates"][producer.CANDIDATES[0]]["checks"]["pooled_no_lost_gt"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.load(metadata)
        metadata = passing_metadata()
        metadata["decision.json"]["selected_method"] = producer.CANDIDATES[1]
        with self.assertRaisesRegex(ValueError, "first fully passing"):
            self.load(metadata)

    def test_unbound_audit_missing_flag_and_wrong_decision_hash_are_refused(self):
        for edit, pattern in ((lambda audit: audit.update(decision_bound=False), "decision-bound"),
                              (lambda audit: audit.pop("all_guarded_predictions_replayed_exactly"), "verification flags"),
                              (lambda audit: audit.update(decision_sha256="wrong"), "does not bind")):
            metadata = passing_metadata()
            edit(metadata["audit.json"])
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.load(metadata)

    def test_missing_or_changed_text_artifact_is_refused(self):
        metadata = passing_metadata()
        metadata["decision.json"]["artifacts"].pop("bert_pair_cache.json")
        with self.assertRaisesRegex(ValueError, "complete hashed"):
            self.load(metadata)
        metadata = passing_metadata()
        with self.assertRaisesRegex(ValueError, "Text evaluation artifact changed"):
            self.load(metadata, lambda path: "wrong" if path.name == "guarded_add_5.text_risk.json" else "sha")

    def test_independent_decision_hash_code_identity_and_checks_are_mandatory(self):
        for filename, message in (("decision_independent_verification.json", "report hash differs"),
                                  ("verify_decision.py", "verifier code changed")):
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, message):
                self.load(passing_metadata(), lambda path: "wrong" if path.name == filename else "sha")
        for field, value, message in (("complete", False, "checks did not all pass"),
                                      ("all_gates_recomputed", False, "checks did not all pass"),
                                      ("decision_sha256", "other", "does not bind"),
                                      ("run_fingerprint", "other", "does not bind"),
                                      ("comparison_sha256", "other", "does not bind"),
                                      ("selected_method", "guarded_add_3", "selection or verifier"),
                                      ("scientific_gate_passed", False, "selection or verifier"),
                                      ("verifier_code_sha256", "other", "selection or verifier")):
            metadata = passing_metadata()
            metadata["decision_independent_verification.json"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.load(metadata)
        metadata = passing_metadata()
        del metadata["audit.json"]["all_scientific_gate_checks_independently_verified"]
        with self.assertRaisesRegex(ValueError, "verification flags"):
            self.load(metadata)


if __name__ == "__main__":
    unittest.main()
