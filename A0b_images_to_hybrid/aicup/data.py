"""Dataset access helpers shared by all phases.

Raw data is never modified; everything here is read-only.
Paths default to the layout shipped by the organizers and can be overridden by CLI flags.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TRAIN_ROOT = REPO / "train_set" / "9_16_train_set" / "train"
TEST_ROOT = Path(os.environ.get("AICUP_TEST_ROOT", REPO / "test_set" / "9_30_test_set" / "test"))  # run_A0b.py sets this
SUBMISSION_TOOL = REPO / "train_set" / "9_16_train_set" / "make_submission.py"
MODALITIES = ("EO", "IR")
ANOMALY_OF = {"EO": "crack", "IR": "hotspot"}
CLASSES = ("solar_panel", "hotspot", "crack")
IMG_SIZE = {"EO": (1920, 1080), "IR": (640, 512)}  # (W, H)


@dataclass
class Shape:
    label: str
    points: np.ndarray  # (N, 2) float, pixel coords
    reason: str | None
    raw: dict = field(repr=False, default_factory=dict)


@dataclass
class Annotation:
    stem: str
    modality: str
    width: int
    height: int
    shapes: list[Shape]


def stems(root: Path = TRAIN_ROOT) -> list[str]:
    return sorted(p.stem for p in (root / "EO" / "image").glob("*.jpg"))


def image_path(stem: str, modality: str, root: Path = TRAIN_ROOT) -> Path:
    return root / modality / "image" / f"{stem}.jpg"


def load_annotation(stem: str, modality: str, root: Path = TRAIN_ROOT) -> Annotation:
    with open(root / modality / "label" / f"{stem}.json", encoding="utf-8") as f:
        d = json.load(f)
    shapes = [
        Shape(s["label"], np.asarray(s["points"], dtype=np.float64), s.get("reason"), s)
        for s in d["shapes"]
    ]
    return Annotation(stem, modality, d["imageWidth"], d["imageHeight"], shapes)


def load_all(root: Path = TRAIN_ROOT) -> dict[tuple[str, str], Annotation]:
    return {(s, m): load_annotation(s, m, root) for s in stems(root) for m in MODALITIES}


# ---------------------------------------------------------------- polygon helpers

def poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def min_area_rect(pts: np.ndarray) -> tuple[float, float, float]:
    """(short side, long side, angle deg) of the minimum-area enclosing rectangle."""
    import cv2

    (_, _), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    return min(w, h), max(w, h), ang


def quad_sides(pts: np.ndarray) -> tuple[float, float]:
    """Mean of opposite side lengths for a 4-point polygon -> (short, long)."""
    e = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    return min(a, b), max(a, b)
