"""Regularized binary heads on frozen features, without holdout access.

The scaler sees official training rows only. Both training variants use total
sample weight equal to the official training count so that C has the same scale.
Checkpoints contain plain NumPy arrays and are always loaded without pickle.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _matrix(value, name, *, allow_empty=False):
    x = np.asarray(value)
    if x.ndim != 2 or x.shape[1] == 0 or (not allow_empty and x.shape[0] == 0):
        raise ValueError(f"{name} must be a nonempty two-dimensional feature matrix")
    if not np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain real numeric features")
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite features")
    return x


def _labels(value, name, *, require_both=True):
    y = np.asarray(value)
    if y.ndim != 1 or len(y) == 0 or not np.isin(y, (0, 1)).all():
        raise ValueError(f"{name} must be a nonempty vector of binary 0/1 labels")
    y = y.astype(np.int64)
    if require_both and set(y.tolist()) != {0, 1}:
        raise ValueError(f"{name} requires both classes; single-class calibration/training is unsupported")
    return y


def build_training_weights(official_y, external_y=None, external_sources=None, external_weight=.25):
    """Return official weights, external weights, and auditable weight metadata.

Official mass is split equally over its two classes. External mass is split
equally over the observed source/class cells, then uniformly within each cell.
If a source lacks one class, no missing source/class cell is invented; observed
cell membership is explicitly recorded. Without external rows all mass is official.
    """
    y = _labels(official_y, "official_y")
    if isinstance(external_weight, bool) or not np.isscalar(external_weight) or not np.isfinite(external_weight) or not 0 <= external_weight < 1:
        raise ValueError("external_weight must be finite and in [0, 1)")
    n = len(y)
    if external_y is None:
        if external_sources is not None:
            raise ValueError("external_sources provided without external labels")
        ey, sources, fraction = np.empty(0, np.int64), np.empty(0, dtype=str), 0.0
    else:
        ey = _labels(external_y, "external_y")
        sources = np.asarray(external_sources if external_sources is not None else ["external"] * len(ey))
        if sources.ndim != 1 or len(sources) != len(ey):
            raise ValueError("external_sources must contain one source per external row")
        if any(not isinstance(s, (str, np.str_)) or not s.strip() for s in sources.tolist()):
            raise ValueError("External sources must be nonempty strings")
        sources = sources.astype(str)
        fraction = float(external_weight)
    ow = np.empty(n, np.float64)
    official_classes = {}
    for label in (0, 1):
        mask = y == label
        ow[mask] = (1.0 - fraction) * n / (2 * int(mask.sum()))
        official_classes[str(label)] = {"n": int(mask.sum()), "weight_sum": float(ow[mask].sum())}
    ew = np.empty(len(ey), np.float64)
    cells = sorted({(str(s), int(label)) for s, label in zip(sources, ey)})
    external_cells = []
    for source, label in cells:
        mask = (sources == source) & (ey == label)
        ew[mask] = fraction * n / (len(cells) * int(mask.sum()))
        external_cells.append({"source": source, "label": label, "n": int(mask.sum()), "weight_sum": float(ew[mask].sum())})
    metadata = {"official_n": n, "external_n": len(ey), "external_fraction": fraction,
                "official_weight_sum": float(ow.sum()), "external_weight_sum": float(ew.sum()),
                "total_weight_sum": float(ow.sum() + ew.sum()), "target_total_weight": n,
                "official_classes": official_classes, "external_source_classes": external_cells,
                "external_policy": "equal weight per observed source/class cell"}
    if not np.isclose(metadata["total_weight_sum"], n, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Training sample weights do not sum to the official sample count")
    return ow, ew, metadata


@dataclass
class FrozenFeatureHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def __post_init__(self):
        self.mean = np.asarray(self.mean, dtype=np.float64)
        self.scale = np.asarray(self.scale, dtype=np.float64)
        self.coef = np.asarray(self.coef, dtype=np.float64)
        if self.mean.ndim != 1 or not len(self.mean) or self.scale.shape != self.mean.shape or self.coef.shape != self.mean.shape:
            raise ValueError("Head mean, scale and coefficient vectors must have the same nonempty shape")
        if any(not np.isfinite(x).all() for x in (self.mean, self.scale, self.coef)) or (self.scale <= 0).any():
            raise ValueError("Head arrays must be finite with strictly positive scales")
        self.intercept = float(self.intercept)
        if not np.isfinite(self.intercept):
            raise ValueError("Head intercept must be finite")

    def predict_proba(self, X):
        x = _matrix(X, "X", allow_empty=True)
        if x.shape[1] != len(self.mean):
            raise ValueError("Feature dimension differs from fitted head")
        with np.errstate(over="ignore"):
            logits = ((x - self.mean) / self.scale) @ self.coef + self.intercept
        if np.isnan(logits).any():
            raise ValueError("Feature normalization overflow produced undefined logits")
        probabilities = np.empty(len(logits), np.float64)
        positive = logits >= 0
        probabilities[positive] = 1 / (1 + np.exp(-logits[positive]))
        exp_logits = np.exp(logits[~positive])
        probabilities[~positive] = exp_logits / (1 + exp_logits)
        return probabilities

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Opening the file explicitly avoids NumPy silently adding a .npz suffix.
        with path.open("wb") as handle:
            np.savez_compressed(handle, schema=np.asarray(1, np.int64),
                                kind=np.asarray("FrozenFeatureHead_v1"), mean=self.mean,
                                scale=self.scale, coef=self.coef, intercept=np.asarray(self.intercept))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            required = {"schema", "kind", "mean", "scale", "coef", "intercept"}
            if set(saved.files) != required or saved["schema"].shape != () or int(saved["schema"]) != 1:
                raise ValueError("Unsupported frozen head checkpoint schema")
            if saved["kind"].shape != () or str(saved["kind"]) != "FrozenFeatureHead_v1" or saved["intercept"].shape != ():
                raise ValueError("Unsupported frozen head checkpoint type")
            return cls(saved["mean"], saved["scale"], saved["coef"], float(saved["intercept"]))


def save_head(head, path):
    head.save(path)


def load_head(path):
    return FrozenFeatureHead.load(path)


def fit_head(official_X, official_y, external_X=None, external_y=None,
             external_sources=None, external_weight=.25, C=.01, seed=20261110):
    """Fit only supplied training features; there is no holdout argument or access."""
    ox, oy = _matrix(official_X, "official_X"), _labels(official_y, "official_y")
    if len(ox) != len(oy):
        raise ValueError("Official feature/label lengths differ")
    if isinstance(C, bool) or not np.isscalar(C) or not np.isfinite(C) or C <= 0:
        raise ValueError("C must be finite and positive")
    if (external_X is None) != (external_y is None):
        raise ValueError("External features and labels must be supplied together")
    ex = None
    if external_X is not None:
        ex = _matrix(external_X, "external_X")
        ey = _labels(external_y, "external_y")
        if len(ex) != len(ey) or ex.shape[1] != ox.shape[1]:
            raise ValueError("External feature/label shape differs from official features")
    ow, ew, weight_metadata = build_training_weights(oy, external_y, external_sources, external_weight)
    scaler = StandardScaler().fit(ox)
    x = scaler.transform(ox)
    labels, weights = oy, ow
    if ex is not None:
        x = np.concatenate((x, scaler.transform(ex)))
        labels, weights = np.concatenate((oy, ey)), np.concatenate((ow, ew))
    if not np.isfinite(x).all():
        raise ValueError("Scaled training features are nonfinite")
    estimator = LogisticRegression(C=float(C), solver="lbfgs", max_iter=2000,
                                   tol=1e-5, random_state=int(seed))
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, labels, sample_weight=weights)
    convergence = [str(w.message) for w in emitted if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise RuntimeError("LogisticRegression failed to converge: " + " | ".join(convergence))
    if estimator.classes_.tolist() != [0, 1]:
        raise RuntimeError("Unexpected logistic-regression class order")
    head = FrozenFeatureHead(scaler.mean_, scaler.scale_, estimator.coef_[0], estimator.intercept_[0])
    metadata = {"schema": 1, "model": "LogisticRegression", "C": float(C), "solver": "lbfgs",
                "max_iter": 2000, "tol": 1e-5, "seed": int(seed), "iterations": int(estimator.n_iter_[0]),
                "converged": True, "feature_dim": ox.shape[1], "scaler_fit": "official_training_only",
                "scaler_fit_n": len(ox), "weights": weight_metadata,
                "warnings": [str(w.message) for w in emitted],
                "holdout_access": "none; caller supplies training rows only"}
    return head, metadata


def calibrate_threshold_exact(labels, scores):
    """Choose max F1 on the empirical PR curve of inner calibration rows only.

All distinct scores are considered with >= decision semantics. F1 ties are
resolved by higher precision and then higher threshold. Single-class calibration
is refused explicitly because it cannot identify a two-class operating point.
    """
    y = _labels(labels, "calibration_labels")
    s = np.asarray(scores)
    if s.ndim != 1 or len(s) != len(y) or not np.issubdtype(s.dtype, np.number) or np.issubdtype(s.dtype, np.complexfloating):
        raise ValueError("Calibration scores must be a matching numeric probability vector")
    s = np.asarray(s, np.float64)
    if not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError("Calibration probabilities must be finite and in [0, 1]")
    order = np.argsort(-s, kind="stable")
    ordered_scores, ordered_y = s[order], y[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    thresholds = ordered_scores[ends]
    tp = np.cumsum(ordered_y, dtype=np.int64)[ends]
    predicted = ends + 1
    positives = int(y.sum())
    precision = tp / predicted
    recall = tp / positives
    f1 = 2 * tp / (predicted + positives)
    best = int(np.lexsort((thresholds, precision, f1))[-1])
    result = {"threshold": float(thresholds[best]), "f1": float(f1[best]),
              "precision": float(precision[best]), "recall": float(recall[best]),
              "tp": int(tp[best]), "fp": int(predicted[best] - tp[best]), "fn": int(positives - tp[best]),
              "n": len(y), "positives": positives, "candidate_thresholds": len(thresholds),
              "score_min": float(s.min()), "score_max": float(s.max()),
              "selection": "all distinct inner-calibration scores; maximize F1, then precision, then threshold",
              "decision": "score >= threshold", "holdout_policy": "caller must supply inner calibration only"}
    return result["threshold"], result


# Readable alias for callers that follow the existing calibration_threshold name.
calibration_threshold_exact = calibrate_threshold_exact
