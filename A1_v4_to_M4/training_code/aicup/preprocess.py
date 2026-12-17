"""Image loading shared by export / training / inference.

IR images are loaded as single-channel gray (test pseudocolor IR comes from Phase 1's converted
PNGs) and returned as 3-channel BGR for the detector. Optional per-image IR normalisation
stretches the foreground percentiles to a fixed range (Phase 1: converted test IR is brighter
than training IR, absolute intensity is not comparable across sources).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from aicup.data import REPO, TEST_ROOT, TRAIN_ROOT

IR_GRAY_TEST = REPO / "derived" / "ir_gray" / "test" / "IR" / "image"
FG_THR = 15


def normalize_ir(gray: np.ndarray, lo_q: float = 1.0, hi_q: float = 99.5, lo_v: int = 40, hi_v: int = 230) -> np.ndarray:
    fg = gray > FG_THR
    if fg.sum() < 50:
        return gray
    lo, hi = np.percentile(gray[fg], [lo_q, hi_q])
    out = np.zeros_like(gray)
    v = (gray[fg].astype(np.float32) - lo) / max(hi - lo, 1.0) * (hi_v - lo_v) + lo_v
    out[fg] = np.clip(np.round(v), 1, 255).astype(np.uint8)
    return out


def image_file(stem: str, modality: str, split: str) -> Path:
    if split == "test" and modality == "IR":
        return IR_GRAY_TEST / f"{stem}.png"  # Phase 1 output (pseudocolor converted, gray passed through)
    root = TRAIN_ROOT if split == "train" else TEST_ROOT
    return root / modality / "image" / f"{stem}.jpg"


def load_image(stem: str, modality: str, split: str, ir_norm: bool = False) -> np.ndarray:
    """BGR uint8 (H, W, 3)."""
    p = image_file(stem, modality, split)
    if modality == "EO":
        return cv2.imread(str(p), cv2.IMREAD_COLOR)
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if ir_norm:
        g = normalize_ir(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
