"""Small, deterministic RGB module crops for hotspot classification.

Geometry is used only to obtain a crop; these helpers never alter the source
polygon used by the detection evaluator. Arrays are uint8 NHWC RGB.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from aicup.modules import rectify


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_unique(path: Path):
    """Reject duplicate JSON keys instead of silently losing prediction entries."""
    def hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=hook)


def polygon_problem(points, width: int, height: int) -> str | None:
    """Return why a raw polygon cannot safely supply a classification crop."""
    try:
        pts = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return "non_numeric_points"
    if pts.ndim != 2 or pts.shape[1:] != (2,) or len(pts) < 3:
        return "fewer_than_three_xy_points"
    if not np.isfinite(pts).all():
        return "nonfinite_points"
    poly = Polygon(pts)
    if not poly.is_valid:
        return "invalid_polygon"
    if poly.area < 1:
        return "area_below_one_pixel"
    if (pts[:, 0] < 0).any() or (pts[:, 0] > width).any() or (pts[:, 1] < 0).any() or (pts[:, 1] > height).any():
        return "outside_image"
    (_, _), (a, b), _ = cv2.minAreaRect(pts.astype(np.float32))
    if min(a, b) < 1:
        return "short_side_below_one_pixel"
    return None


def rgb_module_crop(image_rgb: np.ndarray, points, size: tuple[int, int] = (32, 64)) -> np.ndarray:
    """Rectify to portrait orientation and black out pixels outside the polygon.

``size`` is (width, height); the result is (height, width, 3). Valid quadrilaterals
retain their perspective transform. Other valid polygons use the existing
minimum-area rectangle transform plus a transformed polygon mask.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 HWC RGB image")
    width, height = map(int, size)
    if width < 2 or height < width:
        raise ValueError("Crop must have width >= 2 and portrait height >= width")
    problem = polygon_problem(points, image_rgb.shape[1], image_rgb.shape[0])
    if problem:
        raise ValueError(problem)
    pts = np.asarray(points, dtype=np.float32)
    crop = rectify(image_rgb, pts, size=(width, height))
    mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
    warped_mask = rectify(mask, pts, size=(width, height))
    crop[warped_mask < 128] = 0
    return np.ascontiguousarray(crop, dtype=np.uint8)


def load_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
