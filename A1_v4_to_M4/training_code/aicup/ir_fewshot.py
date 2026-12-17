"""Training-only prototype heads on frozen IR image and thermal features.

SimpleShot-inspired centering/L2/centroids: https://arxiv.org/abs/1911.04623
Episodic prototype learning: https://arxiv.org/abs/1703.05175
Block fusion and cross-source episodes are this project's adaptations. These
heads do not change polygons, access holdouts, or generate unseen defect types.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


MOBILE_DIM, THERMAL_DIM, PROJECTED_DIM = 576, 124, 64
FUSED_DIM = MOBILE_DIM + THERMAL_DIM
TEMPERATURE = .1
METHODS = ("simpleshot", "episodic_proto")
NORMALIZATION = {"mobile": "training mean subtraction then row L2",
                 "thermal": "training mean/std (zero std -> 1), clip [-10,10], row L2",
                 "fusion": "concatenate blocks each divided by sqrt(2)",
                 "l2_epsilon": 1e-12, "fit_domain": "supplied training rows only"}


def _matrix(value, name, width, *, empty=False):
    x = np.asarray(value)
    if (x.ndim != 2 or x.shape[1] != width or (not empty and len(x) == 0)
            or not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x)):
        raise ValueError(f"{name} must be a real numeric matrix with {width} columns")
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite features")
    return x


def _strings(value, name, n):
    raw = np.asarray(value)
    if raw.ndim != 1 or len(raw) != n or any(
            not isinstance(s, (str, np.str_)) or not s.strip() for s in raw.tolist()):
        raise ValueError(f"{name} must contain one nonempty string per training row")
    return raw.astype(str)


def _l2(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("Feature normalization overflow")
    return x / np.maximum(norms, NORMALIZATION["l2_epsilon"])


def _hash_strings(values):
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class FewShotHead:
    """Safe NumPy inference state; ``method`` and normalization arrays are public."""

    method: str
    mobile_mean: np.ndarray
    thermal_mean: np.ndarray
    thermal_scale: np.ndarray
    projection: np.ndarray
    prototypes: np.ndarray
    temperature: float = TEMPERATURE

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Unsupported few-shot method")
        for name, shape in (("mobile_mean", (MOBILE_DIM,)), ("thermal_mean", (THERMAL_DIM,)),
                            ("thermal_scale", (THERMAL_DIM,)),
                            ("projection", ((0, FUSED_DIM) if self.method == "simpleshot"
                                            else (PROJECTED_DIM, FUSED_DIM))),
                            ("prototypes", (2, FUSED_DIM if self.method == "simpleshot" else PROJECTED_DIM))):
            raw = np.asarray(getattr(self, name))
            if raw.shape != shape or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
                raise ValueError(f"Invalid checkpoint array {name}: expected {shape}")
            array = np.array(raw, dtype=np.float64, copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite checkpoint array: {name}")
            setattr(self, name, array)
        if (self.thermal_scale <= 0).any():
            raise ValueError("Thermal scales must be strictly positive")
        if isinstance(self.temperature, bool) or not np.isscalar(self.temperature) or self.temperature != TEMPERATURE:
            raise ValueError("Unsupported prototype temperature; this recipe fixes it at 0.1")
        self.temperature = float(self.temperature)

    def fused_features(self, mobile, thermal):
        m = _matrix(mobile, "mobile", MOBILE_DIM, empty=True)
        t = _matrix(thermal, "thermal", THERMAL_DIM, empty=True)
        if len(m) != len(t):
            raise ValueError("Mobile and thermal row counts differ")
        with np.errstate(over="ignore", invalid="ignore"):
            centered = m - self.mobile_mean
            z = (t - self.thermal_mean) / self.thermal_scale
        if not np.isfinite(centered).all() or not np.isfinite(z).all():
            raise ValueError("Feature normalization overflow")
        return np.concatenate((_l2(centered), _l2(np.clip(z, -10., 10.))), axis=1) / np.sqrt(2.)

    def embed(self, mobile, thermal):
        fused = self.fused_features(mobile, thermal)
        return fused if self.method == "simpleshot" else _l2(fused @ self.projection.T)

    def predict_proba(self, mobile, thermal):
        """One hotspot probability per row; softmax of negative squared distances."""
        z = self.embed(mobile, thermal)
        distances = np.maximum((z*z).sum(1, keepdims=True)
                               + (self.prototypes*self.prototypes).sum(1)[None, :]
                               - 2*z @ self.prototypes.T, 0.)
        logits = -distances / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities[:, 1] / probabilities.sum(axis=1)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez_compressed(handle, schema=np.asarray(1, np.int64),
                                kind=np.asarray("IRFewShotHead_v1"), method=np.asarray(self.method),
                                mobile_mean=self.mobile_mean, thermal_mean=self.thermal_mean,
                                thermal_scale=self.thermal_scale, projection=self.projection,
                                prototypes=self.prototypes, temperature=np.asarray(self.temperature))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            fields = {"schema", "kind", "method", "mobile_mean", "thermal_mean", "thermal_scale",
                      "projection", "prototypes", "temperature"}
            if set(data.files) != fields or any(data[name].shape != () for name in
                                              ("schema", "kind", "method", "temperature")):
                raise ValueError("Unsupported few-shot checkpoint schema")
            if data["schema"].dtype.kind not in "iu" or int(data["schema"]) != 1 or str(data["kind"]) != "IRFewShotHead_v1":
                raise ValueError("Unsupported few-shot checkpoint version/type")
            return cls(str(data["method"]), data["mobile_mean"], data["thermal_mean"],
                       data["thermal_scale"], data["projection"], data["prototypes"],
                       float(data["temperature"]))


class _EpisodeSampler:
    """Cross-group support/query indices; no features or holdout information."""

    def __init__(self, labels, groups, stems, ids):
        self.y, self.groups, self.stems, self.ids = labels, groups, stems, ids
        self.cells = {(str(g), c): np.flatnonzero((groups == g) & (labels == c))
                      for g in sorted(set(groups)) for c in (0, 1)}
        self.positive_groups = sorted(g for g, c in self.cells if c == 1 and len(self.cells[g, c]))
        self.normal_groups = sorted(g for g, c in self.cells if c == 0 and len(self.cells[g, c]))
        self.support_groups = [g for g in self.positive_groups
                               if len(self.cells[g, 1]) >= 5 and len(self.cells[g, 0]) >= 5]
        if len(self.positive_groups) < 2 or not self.support_groups:
            raise ValueError("Episodic training requires >=2 positive groups and a group with >=5 rows of each class")

    def sample(self, rng):
        # A conflicting-frame or class-empty episode is never accepted silently.
        # All normal groups are sampled uniformly before exclusions, including
        # normal-only groups. Retries are reported in the audit.
        for attempts in range(1, 101):
            support_group = str(rng.choice(self.support_groups))
            support = np.concatenate([rng.choice(self.cells[support_group, c], 5, replace=False)
                                      for c in (0, 1)])
            allowed = ~np.isin(self.stems, self.stems[support])
            available_groups = [g for g in self.positive_groups if g != support_group
                                and allowed[self.cells[g, 1]].any()]
            if not available_groups:
                continue
            query_group = str(rng.choice(available_groups))
            extra_group = str(rng.choice(self.normal_groups))

            def draw(group, label, excluded=()):
                pool = self.cells[group, label]
                pool = pool[allowed[pool] & ~np.isin(pool, excluded)]
                return rng.choice(pool, min(8, len(pool)), replace=False)

            positives = draw(query_group, 1)
            normals = draw(query_group, 0)
            extra_normals = draw(extra_group, 0, normals)
            query = np.concatenate((positives, normals, extra_normals))
            if len(positives) == 0 or len(normals) + len(extra_normals) == 0:
                continue
            if (len(set(query.tolist())) != len(query) or np.intersect1d(support, query).size
                    or np.intersect1d(self.stems[support], self.stems[query]).size):
                raise RuntimeError("Episode support/query disjointness invariant failed")
            return {"support": support, "query": query, "support_group": support_group,
                    "query_positive_group": query_group, "additional_normal_group": extra_group,
                    "additional_normal_count": len(extra_normals), "attempts": attempts}
        raise ValueError("Cannot sample a class-complete episode with disjoint support/query frames")


def _equal_class_query_loss(logits, labels):
    import torch
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    if not bool((labels == 0).any()) or not bool((labels == 1).any()):
        raise ValueError("Query loss requires both classes")
    return .5 * (losses[labels == 0].mean() + losses[labels == 1].mean())


def _episode_audit(episode, labels, groups, stems, ids, step):
    support, query = episode["support"], episode["query"]
    return {"step": step, "support_group": episode["support_group"],
            "query_positive_group": episode["query_positive_group"],
            "additional_normal_group": episode["additional_normal_group"],
            "additional_normal_count": int(episode["additional_normal_count"]),
            "sampling_attempts": episode["attempts"],
            "support_class_counts": [int((labels[support] == c).sum()) for c in (0, 1)],
            "query_class_counts": [int((labels[query] == c).sum()) for c in (0, 1)],
            "support_frame_count": len(set(stems[support])), "query_frame_count": len(set(stems[query])),
            "query_groups": sorted(set(groups[query].tolist())),
            "support_ids_sha256": _hash_strings(ids[support].tolist()),
            "query_ids_sha256": _hash_strings(ids[query].tolist()),
            "support_frames_sha256": _hash_strings(sorted(set(stems[support].tolist()))),
            "query_frames_sha256": _hash_strings(sorted(set(stems[query].tolist()))),
            "support_query_frames_disjoint": not bool(np.intersect1d(stems[support], stems[query]).size),
            "support_query_ids_disjoint": not bool(np.intersect1d(ids[support], ids[query]).size),
            "query_ids_unique": len(set(ids[query])) == len(query),
            "positive_support_query_groups_disjoint": episode["support_group"] != episode["query_positive_group"]}


def fit_fewshot(mobile, thermal, labels, groups, stems, ids, method, seed, steps=400):
    """Fit supplied training rows only; no calibration/outer/test argument exists.

    Episodic settings are fixed: linear 700->64 without bias, output L2,
    AdamW(lr=.001, weight_decay=.01), 2-way 5-shot supports, at most 8 query
    positives and 8+8 normals, class-equal query loss, CPU and four threads.
    ``steps`` is explicit to support short tests; experiment callers use 400.
    Both methods finally use class means of ALL training embeddings.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative integer below 2**63")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("steps must be a positive integer")
    seed, steps = int(seed), int(steps)
    m, t = _matrix(mobile, "mobile", MOBILE_DIM), _matrix(thermal, "thermal", THERMAL_DIM)
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(m) or not np.isin(y, (0, 1)).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("labels must align with training rows and contain both binary classes")
    y = y.astype(np.int64)
    if len(t) != len(m):
        raise ValueError("Mobile and thermal row counts differ")
    group = _strings(groups, "groups", len(m))
    stem = _strings(stems, "stems", len(m))
    identity = _strings(ids, "ids", len(m))
    if len(set(identity)) != len(identity):
        raise ValueError("Training IDs must be unique")
    scale = t.std(axis=0)
    scale[scale == 0.] = 1.
    projected_dim = FUSED_DIM if method == "simpleshot" else PROJECTED_DIM
    head = FewShotHead(method, m.mean(axis=0), t.mean(axis=0), scale,
                       np.empty((0, FUSED_DIM)) if method == "simpleshot" else np.zeros((PROJECTED_DIM, FUSED_DIM)),
                       np.zeros((2, projected_dim)))
    group_counts = {g: {"normal": int(np.sum((group == g) & (y == 0))),
                        "hotspot": int(np.sum((group == g) & (y == 1)))} for g in sorted(set(group.tolist()))}
    metadata = {"method": method, "seed": seed, "requested_steps": steps,
                "optimization_steps": 0, "train_n": len(y), "train_class_counts": np.bincount(y, minlength=2).tolist(),
                "train_group_count": len(group_counts), "train_groups": group_counts,
                "train_frame_count": len(set(stem)), "training_ids_sha256": _hash_strings(identity.tolist()),
                "training_ids_sorted_sha256": _hash_strings(sorted(identity.tolist())),
                "normalization_fit_n": len(y), "normalization": dict(NORMALIZATION),
                "prototype_source": "all supplied training embeddings, arithmetic mean per class",
                "temperature": TEMPERATURE, "threads": 4, "holdout_access": False,
                "episodes": [], "episode_audit": {"episode_count": 0, "all_invariants_passed": True}}
    with threadpool_limits(limits=4):
        if method == "episodic_proto":
            import torch
            import torch.nn.functional as functional

            sampler = _EpisodeSampler(y, group, stem, identity)
            rng = np.random.default_rng(seed)
            tensors = torch.from_numpy(head.fused_features(m, t).astype(np.float32))
            target = torch.from_numpy(y)
            previous_threads = torch.get_num_threads()
            losses = []
            try:
                torch.set_num_threads(4)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    projection = torch.nn.Linear(FUSED_DIM, PROJECTED_DIM, bias=False)
                    optimizer = torch.optim.AdamW(projection.parameters(), lr=.001, weight_decay=.01)
                    for step in range(steps):
                        episode = sampler.sample(rng)
                        support, query = episode["support"], episode["query"]
                        embedded_support = functional.normalize(projection(tensors[support]), p=2, dim=1, eps=1e-12)
                        embedded_query = functional.normalize(projection(tensors[query]), p=2, dim=1, eps=1e-12)
                        prototypes = torch.stack([embedded_support[target[support] == c].mean(0) for c in (0, 1)])
                        distances = ((embedded_query[:, None, :] - prototypes[None, :, :])**2).sum(2)
                        loss = _equal_class_query_loss(-distances / TEMPERATURE, target[query])
                        if not bool(torch.isfinite(loss)):
                            raise RuntimeError("Nonfinite episodic loss")
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in projection.parameters()):
                            raise RuntimeError("Nonfinite episodic gradient")
                        optimizer.step()
                        losses.append(float(loss.detach()))
                        metadata["episodes"].append(_episode_audit(episode, y, group, stem, identity, step))
                    head.projection = projection.weight.detach().cpu().numpy().astype(np.float64)
            finally:
                torch.set_num_threads(previous_threads)
            if not np.isfinite(head.projection).all():
                raise RuntimeError("Nonfinite learned projection")
            audits = metadata["episodes"]
            invariants = ("support_query_frames_disjoint", "support_query_ids_disjoint", "query_ids_unique",
                          "positive_support_query_groups_disjoint")
            metadata.update({"optimization_steps": steps,
                             "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .01},
                             "projection": {"in_features": FUSED_DIM, "out_features": PROJECTED_DIM, "bias": False},
                             "query_loss": "mean class0 and mean class1 loss, each weighted 0.5",
                             "loss_first": losses[0], "loss_last": losses[-1], "loss_mean": float(np.mean(losses)),
                             "loss_trace": losses})
            metadata["episode_audit"] = {
                "episode_count": steps, "all_invariants_passed": all(a[k] for a in audits for k in invariants),
                "support_groups_available": sampler.support_groups,
                "positive_groups_available": sampler.positive_groups,
                "normal_groups_available": sampler.normal_groups,
                "support_group_counts": dict(Counter(a["support_group"] for a in audits)),
                "query_positive_group_counts": dict(Counter(a["query_positive_group"] for a in audits)),
                "additional_normal_group_draw_counts": {g: sum(a["additional_normal_group"] == g for a in audits)
                                                        for g in sampler.normal_groups},
                "normal_only_groups_available": [g for g in sampler.normal_groups if g not in sampler.positive_groups],
                "sampling_attempts_total": sum(a["sampling_attempts"] for a in audits),
                "episode_ids_sha256": _hash_strings([a["support_ids_sha256"] + a["query_ids_sha256"] for a in audits])}
        embedding = head.embed(m, t)
        head.prototypes = np.stack([embedding[y == c].mean(axis=0) for c in (0, 1)])
    # Revalidate learned state through the same constructor used by safe loading.
    head.__post_init__()
    return head, metadata
