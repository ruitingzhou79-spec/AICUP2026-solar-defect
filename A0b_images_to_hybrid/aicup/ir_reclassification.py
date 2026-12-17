"""Training-only class-prior transport and group/class-balanced IR weights.

The transported F1 objective assumes class-conditional calibration TPR/FPR
transfer to the target distribution. It is not probability calibration and does
not correct site/subtype shift. No candidate predictions or outer-fold values
are accepted by these functions. Callers must enforce fold/group membership.
"""
from __future__ import annotations

import numpy as np


def _binary_labels(values, name):
    labels = np.asarray(values)
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{name} must be a nonempty binary label vector")
    labels = labels.astype(np.int64)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError(f"{name} requires both classes")
    return labels


def _strings(values, length, name, *, unique=False):
    values = np.asarray(values)
    if values.ndim != 1 or len(values) != length or values.dtype.kind not in "US":
        raise ValueError(f"{name} must be aligned nonempty string identifiers")
    values = values.astype(str)
    if any(not value.strip() for value in values):
        raise ValueError(f"{name} contains empty identifiers")
    if unique and len(set(values.tolist())) != len(values):
        raise ValueError(f"{name} must identify unique original rows")
    return values


def calibrate_prior_weighted_f1(calibration_labels, calibration_scores, training_labels,
                                *, training_ids=None, calibration_ids=None):
    """Choose a threshold using inner GT scores and raw training prevalence.

Prior = (number of original positive training GT rows + 1)/(training rows + 2).
Training labels must be supplied before class/group weights or augmentation.
Thresholds are all distinct calibration scores with >= semantics. Maximize
transported F1, then transported precision, then threshold. If IDs are supplied,
require unique original IDs, matching row counts and disjoint train/calibration.
No data-dependent fallback is used for single-class calibration.
    """
    train = _binary_labels(training_labels, "training_labels")
    labels = _binary_labels(calibration_labels, "calibration_labels")
    scores = np.asarray(calibration_scores)
    if scores.ndim != 1 or len(scores) != len(labels) or not np.issubdtype(scores.dtype, np.number) or np.issubdtype(scores.dtype, np.complexfloating):
        raise ValueError("Calibration scores must be an aligned numeric probability vector")
    scores = scores.astype(np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Calibration probabilities must be finite and in [0,1]")
    ids_checked = training_ids is not None or calibration_ids is not None
    if ids_checked:
        if training_ids is None or calibration_ids is None:
            raise ValueError("Provide both training and calibration IDs")
        tid = _strings(training_ids, len(train), "training_ids", unique=True)
        cid = _strings(calibration_ids, len(labels), "calibration_ids", unique=True)
        if set(tid.tolist()) & set(cid.tolist()):
            raise ValueError("Training and calibration IDs overlap")
    train_positives = int(train.sum())
    prior = (train_positives + 1.) / (len(train) + 2.)
    positives, negatives = int(labels.sum()), int((labels == 0).sum())
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    thresholds = ordered_scores[ends]
    tp = np.cumsum(ordered_labels, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    recall, fpr = tp / positives, fp / negatives
    positive_mass, negative_mass = prior * recall, (1-prior) * fpr
    precision = np.divide(positive_mass, positive_mass + negative_mass,
                          out=np.zeros(len(tp), np.float64), where=(positive_mass+negative_mass) > 0)
    f1 = 2 * positive_mass / (prior + positive_mass + negative_mass)
    chosen = int(np.lexsort((thresholds, precision, f1))[-1])
    raw_precision = float(tp[chosen] / (tp[chosen]+fp[chosen]))
    raw_f1 = float(2*tp[chosen] / (positives+tp[chosen]+fp[chosen]))
    report = {"threshold": float(thresholds[chosen]), "weighted_f1": float(f1[chosen]),
              "weighted_precision": float(precision[chosen]), "recall": float(recall[chosen]),
              "fpr": float(fpr[chosen]), "raw_f1": raw_f1, "raw_precision": raw_precision,
              "tp": int(tp[chosen]), "fp": int(fp[chosen]), "fn": int(positives-tp[chosen]),
              "tn": int(negatives-fp[chosen]), "n": len(labels), "positives": positives,
              "negatives": negatives, "calibration_positive_fraction": positives/len(labels),
              "training_prior": float(prior), "training_n": len(train), "training_positives": train_positives,
              "training_negatives": len(train)-train_positives, "training_raw_positive_fraction": train_positives/len(train),
              "prior_formula": "(unique original training positives+1)/(unique original training rows+2)",
              "prior_source": "Raw unweighted training GT labels before augmentation; never calibration or outer prevalence",
              "candidate_thresholds": len(thresholds), "score_min": float(scores.min()), "score_max": float(scores.max()),
              "ids_checked_unique_and_disjoint": ids_checked,
              "selection": "all distinct inner-calibration scores; maximize training-prior-weighted F1, then weighted precision, then threshold",
              "decision": "score >= threshold", "domain": "GT calibration only; not candidate TIoU",
              "limitation": "Prior transport assumes transferable class-conditional TPR/FPR; it does not solve site/subtype shift or calibrate probabilities"}
    return report["threshold"], report


def group_class_weights(training_labels, training_groups, *, power=.5):
    """Equal class mass; observed-group mass is proportional to cell count**power.

The fixed v4 default power=.5 tempers group imbalance without assigning tiny
groups the same total mass as large groups. Weights sum to the number of original
training rows. A group without examples
of a class receives no invented examples. Use class_weight=None in the model;
combining these sample weights with automatic class weights would double-count.
    """
    labels = _binary_labels(training_labels, "training_labels")
    groups = _strings(training_groups, len(labels), "training_groups")
    if isinstance(power, bool) or not np.isscalar(power) or not np.isfinite(power) or not 0 <= power <= 1:
        raise ValueError("Group mass power must be a finite value in [0,1]")
    weights = np.empty(len(labels), np.float64)
    cells, class_totals = [], {}
    for label in (0, 1):
        observed = sorted(set(groups[labels == label].tolist()))
        counts = {group: int(((labels == label) & (groups == group)).sum()) for group in observed}
        normalizer = sum(count ** power for count in counts.values())
        for group in observed:
            mask = (labels == label) & (groups == group)
            mass = len(labels) * counts[group] ** power / (2 * normalizer)
            weights[mask] = mass / int(mask.sum())
            cells.append({"label": label, "group": group, "n": int(mask.sum()),
                          "weight_per_row": float(weights[mask][0]), "weight_sum": float(weights[mask].sum())})
        class_totals[str(label)] = {"n": int((labels == label).sum()), "observed_groups": observed,
                                    "weight_sum": float(weights[labels == label].sum())}
    if not np.isfinite(weights).all() or not (weights > 0).all() or not np.isclose(weights.sum(), len(labels), rtol=1e-12, atol=1e-12):
        raise RuntimeError("Invalid group/class training weights")
    report = {"n": len(labels), "total_weight": float(weights.sum()), "classes": class_totals, "cells": cells,
              "power": float(power),
              "policy": "equal mass per class, observed-group mass proportional to cell count**power within class, uniform within each cell",
              "model_class_weight": None, "prior_policy": "Compute prevalence from unique raw labels, not these balanced sample weights"}
    return weights, report
