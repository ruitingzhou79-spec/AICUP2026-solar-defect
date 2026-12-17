"""Training/evaluation ground truth built from the raw Labelme JSON (raw files untouched).

Cleaning (Phase 0 findings): repair self-intersecting polygons, clip to the image, drop
near-duplicates (IoU > 0.5; an anomaly wins over a solar_panel duplicate, e.g. train_1011).
Auto-labelled panels are kept (user decision 2026-10-15), including low-confidence ones.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from aicup.data import TRAIN_ROOT, load_annotation
from aicup.geometry import clip_to_image, dedupe, to_polygon


def clean_shapes(stem: str, modality: str, root: Path = TRAIN_ROOT) -> list[dict]:
    a = load_annotation(stem, modality, root)
    items = []
    for sh in a.shapes:
        pts = clip_to_image(sh.points, a.width, a.height)
        if len(pts) < 3:
            continue
        items.append((sh.label, to_polygon(pts), pts, sh.reason))
    items = dedupe(items, 0.5, priority=lambda it: int(it[0] != "solar_panel"))
    return [{"label": l, "points": np.asarray(p, float).round(2).tolist(), **({"reason": r} if r else {})}
            for l, _, p, r in items]


def key_of(stem: str, modality: str, split: str = "train") -> str:
    """Same key style as the submission ('test/EO/image/test_001.jpg')."""
    return f"{split}/{modality}/image/{stem}.jpg"


def gt_dict(stems_: list[str], root: Path = TRAIN_ROOT) -> dict:
    return {key_of(s, m): clean_shapes(s, m, root) for s in stems_ for m in ("EO", "IR")}
