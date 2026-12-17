"""Keyword-family text diagnostics, never the hidden official text score.

GT families use the existing training-reason keyword rules. Matching and text
aggregation follow author-kit_1012, but the family labels and reference bank are
only evaluation proxies. A shared bank of all training reasons is allowed for
this diagnostic and can be optimistic when exact GT templates occur in it.
No prediction, input annotation, model, or classification threshold is mutated.
"""
from __future__ import annotations

from collections import defaultdict
from importlib import metadata as package_metadata
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from aicup.official_eval import ANOMALY, match_image, text_from_category_scores
from aicup.reasons import family_of


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def build_proxy_references(ground_truth):
    """Distinct stripped original GT reasons per fixed keyword family; pure read."""
    references = defaultdict(set)
    for objects in ground_truth.values():
        for obj in objects:
            if obj["label"] not in ANOMALY:
                continue
            reason = obj.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Anomaly GT needs its original nonblank reason for keyword-family diagnostics")
            references[family_of(obj["label"], reason)].add(reason.strip())
    return {family: sorted(values) for family, values in sorted(references.items())}


def find_local_bert_model():
    """Find a complete cached bert-base-chinese snapshot without contacting HF."""
    if os.environ.get("HF_HUB_CACHE"):
        hub = Path(os.environ["HF_HUB_CACHE"])
    elif os.environ.get("HF_HOME"):
        hub = Path(os.environ["HF_HOME"]) / "hub"
    else:
        hub = Path.home() / ".cache/huggingface/hub"
    model = hub / "models--bert-base-chinese"
    candidates = []
    main = model / "refs/main"
    if main.is_file():
        revision = main.read_text(encoding="utf-8").strip()
        if revision and all(c in "0123456789abcdef" for c in revision):
            candidates.append(model / "snapshots" / revision)
    candidates.extend(sorted((model / "snapshots").glob("*")))
    for path in candidates:
        if ((path / "config.json").is_file() and (path / "vocab.txt").is_file()
                and any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))):
            return path.resolve()
    raise FileNotFoundError("No complete local bert-base-chinese snapshot; no download attempted")


class CachedBertScorer:
    """Offline CPU layer8 BERTScore; cache individual exact candidate/ref pairs.

    Construction fingerprints local weights, tokenizer files, baseline and package
    versions. Loading the neural model is lazy. Missing dependencies/models and
    inference errors raise; they are never silently converted into text=0.
    Nonfinite BERT values become zero only as specified by the official rule.
    Existing Phase0 matrices are not silently mixed across runtime versions.
    """

    def __init__(self, cache_path=None, model_path=None, threads=4, batch_size=64):
        if isinstance(threads, bool) or int(threads) != threads or threads < 1:
            raise ValueError("threads must be a positive integer")
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.model_path = Path(model_path).resolve() if model_path is not None else find_local_bert_model()
        if not self.model_path.is_dir():
            raise FileNotFoundError("BERT model_path must be an existing local directory")
        required = ["config.json", "vocab.txt"]
        weights = next((name for name in ("model.safetensors", "pytorch_model.bin") if (self.model_path / name).is_file()), None)
        if weights is None or any(not (self.model_path / name).is_file() for name in required):
            raise FileNotFoundError("Incomplete local BERT snapshot; no download attempted")
        distribution = package_metadata.distribution("bert-score")
        self.baseline_path = Path(distribution.locate_file("bert_score/rescale_baseline/zh/bert-base-chinese.tsv")).resolve()
        if not self.baseline_path.is_file():
            raise FileNotFoundError("Local Chinese BERTScore rescale baseline is missing")
        files = [weights, *required, *[name for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if (self.model_path / name).is_file()]]
        self.recipe = {"model": "bert-base-chinese", "model_path": str(self.model_path), "layers": 8,
                       "lang": "zh", "idf": False, "rescale_with_baseline": True, "device": "cpu",
                       "use_fast_tokenizer": False, "model_files": {name: _sha(self.model_path / name) for name in files},
                       "baseline_sha256": _sha(self.baseline_path),
                       "versions": {name: package_metadata.version(name) for name in ("torch", "transformers", "bert-score")}}
        self.fingerprint = _fingerprint(self.recipe)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.threads, self.batch_size = int(threads), int(batch_size)
        self._pairs, self._backend = {}, None
        self.computed_pairs = 0
        self.cache_hits = 0
        self.nonfinite_pairs = 0
        if self.cache_path is not None and self.cache_path.exists():
            saved = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if saved.get("schema") != 1 or saved.get("fingerprint") != self.fingerprint or saved.get("recipe") != self.recipe:
                raise ValueError("BERT pair cache recipe differs; use a separate cache")
            for reason, reference, score in saved["pairs"]:
                if not isinstance(reason, str) or not isinstance(reference, str) or (score is not None and not math.isfinite(score)):
                    raise ValueError("Malformed cached BERT pair")
                if (reason, reference) in self._pairs:
                    raise ValueError("Duplicate cached BERT pair")
                self._pairs[(reason, reference)] = float(score) if score is not None else None

    def _get_backend(self):
        if self._backend is None:
            # Explicit local model path plus offline flags prevents model fetches.
            previous = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                import torch
                from bert_score import BERTScorer
                torch.set_num_threads(self.threads)
                self._backend = BERTScorer(model_type=str(self.model_path), num_layers=8, lang="zh", idf=False,
                                           rescale_with_baseline=True, baseline_path=str(self.baseline_path),
                                           device="cpu", use_fast_tokenizer=False, batch_size=self.batch_size,
                                           nthreads=self.threads)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        return self._backend

    @property
    def metadata(self):
        return {"fingerprint": self.fingerprint, "recipe": self.recipe, "cached_pairs": len(self._pairs),
                "computed_pairs_this_process": self.computed_pairs, "cache_hits_this_process": self.cache_hits,
                "nonfinite_pairs_this_process": self.nonfinite_pairs, "offline_only": True}

    def save(self):
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            body = {"schema": 1, "fingerprint": self.fingerprint, "recipe": self.recipe,
                    "pairs": [[reason, ref, value] for (reason, ref), value in sorted(self._pairs.items())]}
            temporary = self.cache_path.with_name(self.cache_path.name + ".tmp")
            temporary.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
            temporary.replace(self.cache_path)

    def score(self, reasons, reference_lists):
        """Return max rescaled F1 per nonblank reason; preserve negative values."""
        if len(reasons) != len(reference_lists):
            raise ValueError("Reason and reference lists must align")
        normalized = []
        wanted = set()
        for reason, refs in zip(reasons, reference_lists):
            text = reason.strip() if isinstance(reason, str) else ""
            if not isinstance(refs, (list, tuple)) or not refs or any(not isinstance(ref, str) or not ref.strip() for ref in refs):
                raise ValueError("Every scored family requires nonblank reference sentences")
            references = sorted(set(ref.strip() for ref in refs))
            normalized.append((text, references))
            if text:
                wanted.update((text, ref) for ref in references)
        missing = sorted(wanted - self._pairs.keys())
        self.cache_hits += len(wanted) - len(missing)
        if missing:
            backend = self._get_backend()
            candidates, references = zip(*missing)
            _, _, values = backend.score(list(candidates), list(references), batch_size=self.batch_size)
            values = values.detach().cpu().tolist()
            if len(values) != len(missing):
                raise RuntimeError("BERTScore returned the wrong number of pairs")
            for pair, value in zip(missing, values):
                if not math.isfinite(value):
                    self.nonfinite_pairs += 1
                    value = None
                self._pairs[pair] = float(value) if value is not None else None
            self.computed_pairs += len(missing)
            self.save()
        output = []
        for text, refs in normalized:
            values = [self._pairs[(text, ref)] for ref in refs] if text else []
            # torch.max over multiple references propagates NaN. The official
            # nonfinite->0 fallback is AFTER that per-sentence reduction.
            output.append(max(values) if values and all(value is not None for value in values) else 0.)
        return output


def _summary(rows, has_reference, with_text):
    families = {}
    current_scores, reference_scores = defaultdict(list), defaultdict(list)
    for family in sorted({row["family"] for row in rows}):
        selected = [row for row in rows if row["family"] == family]
        matched = {row["gt_id"] for row in selected if row["matched"]}
        reference = {row["gt_id"] for row in selected if row["reference_matched"]} if has_reference else set()
        lost = sorted(reference - matched)
        entry = {"n_gt": len(selected), "n_matched": len(matched), "n_missed": len(selected) - len(matched),
                 "match_fraction": len(matched) / len(selected), "reference_matched": len(reference) if has_reference else None,
                 "retained": len(matched & reference) if has_reference else None, "lost": len(lost) if has_reference else None,
                 "gained": len(matched - reference) if has_reference else None,
                 "retention": len(matched & reference) / len(reference) if reference else None,
                 "lost_gt_ids": lost if has_reference else None,
                 "n_blank_matched_reasons": sum(row["matched"] and not (row["pred_reason"] or "").strip() for row in selected)}
        if with_text:
            current_scores[family] = [row["sentence_score"] for row in selected if row["matched"]]
            reference_scores[family] = [row["reference_sentence_score"] for row in selected if row["reference_matched"]] if has_reference else []
            entry["mean_sentence_score"] = float(np.mean(current_scores[family])) if current_scores[family] else None
            entry["reference_mean_sentence_score"] = float(np.mean(reference_scores[family])) if reference_scores[family] else None
            entry["mean_s"] = entry["mean_sentence_score"]
            entry["reference_mean_s"] = entry["reference_mean_sentence_score"]
        families[family] = entry
    matched = sorted(row["gt_id"] for row in rows if row["matched"])
    reference = sorted(row["gt_id"] for row in rows if row["reference_matched"]) if has_reference else []
    zero = [family for family, values in families.items() if not values["n_matched"]]
    ref_zero = [family for family, values in families.items() if not values["reference_matched"]] if has_reference else None
    raw, text = text_from_category_scores(current_scores, set(families)) if with_text else (None, None)
    ref_raw, ref_text = text_from_category_scores(reference_scores, set(families)) if with_text and has_reference else (None, None)
    lost = sorted(set(reference) - set(matched))
    result = {"families": families, "n_gt": len(rows), "n_matched": len(matched), "n_missed": len(rows) - len(matched),
              "matched_gt_ids": matched, "reference_matched_gt_ids": reference if has_reference else None,
              "lost_gt_ids": lost if has_reference else None, "retained_gt_ids": sorted(set(reference) & set(matched)) if has_reference else None,
              "retention": len(set(reference) & set(matched)) / len(reference) if reference else None,
              "zero_coverage_families": zero, "reference_zero_coverage_families": ref_zero,
              "new_zero_coverage_families": sorted(set(zero) - set(ref_zero)) if has_reference else None,
              "proxy_F1_TEXT": text, "raw_text": raw, "reference_proxy_F1_TEXT": ref_text, "reference_raw_text": ref_raw,
              "text_status": "computed_keyword_family_proxy" if with_text else "not_computed_no_scorer",
              "no_anomaly_gt": not bool(rows)}
    if has_reference:
        result["dominance_vs_reference"] = {
            "no_lost_gt": not lost,
            "family_match_counts_not_lower": all(v["n_matched"] >= v["reference_matched"] for v in families.values()),
            "no_new_zero_coverage": not result["new_zero_coverage_families"],
            "proxy_text_not_lower": bool(text >= ref_text - 1e-12) if with_text else None,
            "raw_text_not_lower": bool(raw >= ref_raw - 1e-12) if with_text else None,
        }
    return result


def evaluate_text_risk(predictions, ground_truth, *, reference_predictions=None, references=None,
                       scorer=None, fold_by_key=None, group_by_key=None, include_records=True):
    """Evaluate pooled/per-fold proxy text and exact-GT coverage retention.

    ``predictions`` and ``ground_truth`` use the competition dictionary format.
    ``reference_predictions`` is the fixed v4 baseline, evaluated on identical GT.
    ``scorer`` exposes ``score(reasons, reference_lists)``; use CachedBertScorer.
    ``fold_by_key``/``group_by_key`` map EVERY GT image key (EO and IR) to IDs.
    Missing prediction image keys mean no detections, as in the official metric.
    Extra prediction keys are outside this GT-defined evaluation subset.
    Source support counts are descriptive, not bootstrap confidence intervals.
    """
    has_reference = reference_predictions is not None
    references = build_proxy_references(ground_truth) if references is None else references
    for family, sentences in references.items():
        if not isinstance(family, str) or not isinstance(sentences, (list, tuple)) or not sentences or any(not isinstance(s, str) or not s.strip() for s in sentences):
            raise ValueError("Proxy references must map family names to nonblank sentence lists")
    for mapping, name in ((fold_by_key, "fold_by_key"), (group_by_key, "group_by_key")):
        if mapping is not None and any(key not in mapping for key in ground_truth):
            raise ValueError(f"{name} must cover all GT keys")
    rows = []
    for key, objects in ground_truth.items():
        for label in ANOMALY:
            indexed_gt = [(i, obj) for i, obj in enumerate(objects) if obj["label"] == label]
            if not indexed_gt:
                continue
            gt = [obj for i, obj in indexed_gt]
            pred = [(i, obj) for i, obj in enumerate(predictions.get(key, [])) if obj["label"] == label]
            current_matches = {i: j for i, j in match_image(gt, [obj for index, obj in pred])}
            old = [(i, obj) for i, obj in enumerate(reference_predictions.get(key, [])) if obj["label"] == label] if has_reference else []
            old_matches = {i: j for i, j in match_image(gt, [obj for index, obj in old])} if has_reference else {}
            for local_index, (original_index, obj) in enumerate(indexed_gt):
                reason = obj.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("Original anomaly GT reason is required; blank cannot define a proxy family")
                family = family_of(label, reason)
                matched, ref_matched = local_index in current_matches, local_index in old_matches
                def prediction_reason(values, matches):
                    value = values[matches[local_index]][1].get("reason")
                    return value if isinstance(value, str) else None
                rows.append({"gt_id": f"{key}#{original_index}", "key": key, "gt_index": original_index,
                             "label": label, "family": family, "fold": str(fold_by_key[key]) if fold_by_key is not None else None,
                             "group": str(group_by_key[key]) if group_by_key is not None else None,
                             "matched": matched, "pred_index": pred[current_matches[local_index]][0] if matched else None,
                             "pred_reason": prediction_reason(pred, current_matches) if matched else None,
                             "reference_matched": ref_matched,
                             "reference_pred_index": old[old_matches[local_index]][0] if ref_matched else None,
                             "reference_pred_reason": prediction_reason(old, old_matches) if ref_matched else None})
    if scorer is not None:
        needed_families = {row["family"] for row in rows if row["matched"] or row["reference_matched"]}
        if needed_families - references.keys():
            raise ValueError(f"Missing proxy reference families: {sorted(needed_families - references.keys())}")
        unique = sorted({((row[prefix + "pred_reason"] or "").strip(), row["family"])
                         for row in rows for prefix in ("", "reference_") if row[prefix + "matched"]})
        values = scorer.score([reason for reason, family in unique], [list(references[family]) for reason, family in unique]) if unique else []
        if len(values) != len(unique) or any(not math.isfinite(float(value)) for value in values):
            raise ValueError("Scorer must return one finite official-style score per unique reason/family")
        scores = dict(zip(unique, map(float, values)))
        for row in rows:
            for prefix in ("", "reference_"):
                row[prefix + "sentence_score"] = scores[((row[prefix + "pred_reason"] or "").strip(), row["family"])] if row[prefix + "matched"] else None
    result = {"schema": 1, "metric": "keyword_family_text_risk_proxy", "official_hidden_F1_TEXT": False,
              "matching": "same image and anomaly label; IoU >= .5; descending IoU, GT order, prediction order; greedy one-to-one",
              "reference_bank_sha256": _fingerprint(references), "reference_counts": {k: len(v) for k, v in sorted(references.items())},
              "pooled": _summary(rows, has_reference, scorer is not None), "per_fold": {}, "source_support": {},
              "limits": ["Keyword families and training references are proxies, not hidden official categories/references.",
                         "Dataset-wide reference banks can reuse exact GT templates and yield optimistic text similarity.",
                         "These diagnostics use GT only for evaluation; never feed them into model features or held-out threshold tuning.",
                         "Source support is descriptive; no independent-frame bootstrap or population confidence interval is claimed."]}
    if fold_by_key is not None:
        for fold in sorted({str(fold_by_key[key]) for key in ground_truth}):
            result["per_fold"][fold] = _summary([row for row in rows if row["fold"] == fold], has_reference, scorer is not None)
    if group_by_key is not None:
        for family in sorted({row["family"] for row in rows}):
            selected = [row for row in rows if row["family"] == family]
            groups = {}
            for group in sorted({row["group"] for row in selected}):
                subset = [row for row in selected if row["group"] == group]
                groups[group] = {"n_gt": len(subset), "n_matched": sum(row["matched"] for row in subset),
                                 "reference_matched": sum(row["reference_matched"] for row in subset) if has_reference else None}
            supporting = [group for group, values in groups.items() if values["n_matched"]]
            result["source_support"][family] = {"by_group": groups, "n_sources_with_gt": len(groups),
                                                 "n_sources_with_matches": len(supporting),
                                                 "matched_sources": supporting, "single_source_support": len(supporting) == 1,
                                                 "zero_coverage": not supporting}
    if include_records:
        result["gt_records"] = rows
    if scorer is not None and hasattr(scorer, "metadata"):
        result["scorer"] = scorer.metadata
    return result
