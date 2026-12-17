"""Small RGB module classifier with an explicit external-pretrain / official-finetune path.

No detector weights are trained here. Images are module crops, not hotspot pixel masks.
The CPU model is deliberately small enough to run the full grouped comparison locally.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


class ModuleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        last = 3
        for channels in (12, 24, 48):
            blocks += [nn.Conv2d(last, channels, 3, stride=2, padding=1),
                       nn.BatchNorm2d(channels), nn.SiLU()]
            last = channels
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 4, 64),
                                  nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_crop(rgb):
    """Match external panel crops to the portrait crop shape used for official modules."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
        raise ValueError("Expected nonempty RGB module image")
    if rgb.shape[1] > rgb.shape[0]:
        rgb = np.rot90(rgb)
    return cv2.resize(rgb, (32, 64), interpolation=cv2.INTER_AREA)


def read_external(manifest):
    from PIL import Image

    manifest = Path(manifest)
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate external IDs")
    if not records or any(r["split"] not in ("train", "val") or r["label"] not in (0, 1) for r in records):
        raise ValueError("Invalid external split or binary label")
    train_groups = {r["group"] for r in records if r["split"] == "train"}
    val_groups = {r["group"] for r in records if r["split"] == "val"}
    if train_groups & val_groups:
        raise ValueError("External source groups cross train/validation")
    images = []
    for r in records:
        p = (manifest.parent / r["path"]).resolve()
        if not p.is_relative_to(manifest.parent.resolve()):
            raise ValueError("External image escaped manifest directory")
        with Image.open(p) as im:
            images.append(normalize_crop(np.asarray(im.convert("RGB"))))
    return np.stack(images), np.asarray([r["label"] for r in records], dtype=np.int64), records


def as_tensor(images, device="cpu"):
    return torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).to(device).float() / 255.0


def augment(x, generator):
    """Label-independent flips, mild global brightness, and thermal palette augmentation.

    Only grayscale crops are colorized. Palette conversion is per image, never fitted on
    validation/test images. No hue jitter, local spot synthesis or class-specific colors.
    """
    x = x.clone()
    n = len(x)
    hflip = torch.rand(n, generator=generator) < .5
    vflip = torch.rand(n, generator=generator) < .5
    x[hflip] = x[hflip].flip(-1)
    x[vflip] = x[vflip].flip(-2)
    scale = .90 + .20 * torch.rand(n, 1, 1, 1, generator=generator)
    x = (x * scale.to(x.device)).clamp(0, 1)
    gray = (x.amax(1) - x.amin(1)).mean((1, 2)).cpu() < .015
    choices = torch.randint(0, 3, (n,), generator=generator)
    for choice, cmap in ((1, cv2.COLORMAP_INFERNO), (2, cv2.COLORMAP_MAGMA)):
        selected = gray & (choices == choice)
        if selected.any():
            lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cmap)
            lut = torch.from_numpy(lut[:, 0, ::-1].copy()).to(x.device).float() / 255.0
            indices = (x[selected].mean(1) * 255).round().long()
            colored = lut[indices].permute(0, 3, 1, 2)
            colored *= (x[selected].amax(1, keepdim=True) > 0.02)
            x[selected] = colored
    return x


def train_model(images, labels, *, initial=None, strata=None, epochs=16, draws=4096,
                batch=128, lr=.001, seed=20261110, device="cpu", verbose=True):
    """Train fixed epochs; all model selection and threshold tuning happen elsewhere.

    Class/source-balanced sampling avoids 10,000 external normals dominating the 444
    official hotspots. Labels for this function must be training-side labels only.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be a vector of binary 0/1 values")
    labels = labels.astype(np.int64)
    if set(labels.tolist()) != {0, 1} or len(images) != len(labels):
        raise ValueError("Training requires both binary classes and matching images")
    seed_all(seed)
    model = ModuleClassifier().to(device)
    if initial is not None:
        model.load_state_dict(copy.deepcopy(initial))
    x = as_tensor(images, device)
    y = torch.from_numpy(labels).to(device).float()
    strata = np.asarray(strata if strata is not None else ["official"] * len(labels))
    if strata.ndim != 1 or len(strata) != len(labels):
        raise ValueError("Strata must have one entry per training image")
    if min(epochs, draws, batch) <= 0 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Training counts and learning rate must be positive")
    buckets = np.asarray([f"{s}:{v}" for s, v in zip(strata, labels)])
    weights = np.zeros(len(labels), dtype=np.float64)
    for key in np.unique(buckets):
        mask = buckets == key
        weights[mask] = 1.0 / mask.sum()
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    aug_rng = torch.Generator().manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    for epoch in range(epochs):
        model.train()
        indices = rng.choice(len(labels), size=draws, replace=True, p=weights)
        loss_sum = 0.0
        for start in range(0, draws, batch):
            ix = indices[start:start + batch]
            xb = augment(x[ix], aug_rng)
            logits = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * len(ix)
        history.append({"epoch": epoch + 1, "loss": loss_sum / draws})
        if verbose:
            print(f"epoch {epoch + 1}/{epochs} loss={loss_sum / draws:.5f}", flush=True)
    return model.eval(), history


@torch.inference_mode()
def predict(model, images, batch=256, device="cpu"):
    model.eval()
    results = []
    for i in range(0, len(images), batch):
        results.append(model(as_tensor(images[i:i + batch], device)).sigmoid().cpu().numpy())
    return np.concatenate(results) if results else np.empty(0, np.float32)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def binary_metrics(labels, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("Metrics require equal nonempty label and score vectors")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Metrics require binary labels and finite probability scores")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite probability")
    y = labels.astype(bool)
    pos = scores >= threshold
    tp, fp, fn = int((pos & y).sum()), int((pos & ~y).sum()), int((~pos & y).sum())
    return {"n": len(y), "positives": int(y.sum()), "threshold": float(threshold),
            "tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "ap": float(average_precision_score(y, scores)) if y.any() else None,
            "auc": float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None}


def calibration_threshold(labels, scores):
    """Select max F1 using ONLY inner calibration GT crops, tie-break by precision."""
    candidates = np.unique(np.r_[np.linspace(.02, .98, 49), .99, .995, .999, 1.0])
    rows = [binary_metrics(labels, scores, t) for t in candidates]
    best = max(rows, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    return best["threshold"], rows
