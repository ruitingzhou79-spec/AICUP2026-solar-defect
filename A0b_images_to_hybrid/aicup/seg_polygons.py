"""Prediction-only polygon repair; does not change raw-label cleaning or training assets."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.validation import make_valid
from aicup.geometry import clip_to_image, to_polygon


def legacy_polygon(points, width, height, epsilon=.5):
    """The v1-v3 export, retained for reproducible comparisons."""
    p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(p) < 3:
        return None
    if epsilon > 0:
        p = cv2.approxPolyDP(p.reshape(-1, 1, 2), epsilon, True).reshape(-1, 2)
    p = clip_to_image(p, width, height)
    if len(p) < 3 or to_polygon(p).area <= 0:
        return None
    return p.tolist()


def polygon_parts(geometry):
    """Yield Polygon leaves, including those nested in GeometryCollection(MultiPolygon, ...)."""
    if geometry.is_empty:
        return
    if geometry.geom_type == 'Polygon':
        if geometry.area > 0:
            yield geometry
    elif geometry.geom_type in ('MultiPolygon', 'GeometryCollection'):
        for child in geometry.geoms:
            yield from polygon_parts(child)


def polygon(points, width, height, epsilon=.5):
    """Preserve every previously valid contour; recover nested polygon components on rejection.

    OpenCV/Ultralytics contours can contain backtracking lines joining separate mask islands.
    make_valid then returns a GeometryCollection with a MultiPolygon inside. A shallow search
    misses ALL of its positive-area polygons. The fallback recursively selects the largest one.
    It never substitutes a box, convex hull, or GT-derived boundary.
    """
    p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(p) < 3 or not np.isfinite(p).all():
        return None
    previous = legacy_polygon(p, width, height, epsilon)
    if previous is not None:
        return previous
    if epsilon > 0:
        p = cv2.approxPolyDP(p.reshape(-1, 1, 2), epsilon, True).reshape(-1, 2)
    if len(p) < 3:
        return None
    g = Polygon(p)
    g = make_valid(g) if not g.is_valid else g
    selected = max(polygon_parts(g), key=lambda x: x.area, default=None)
    if selected is None:
        return None
    clipped = selected.intersection(box(0, 0, width, height))
    selected = max(polygon_parts(clipped), key=lambda x: x.area, default=None)
    return np.asarray(selected.exterior.coords)[:-1].tolist() if selected is not None else None
