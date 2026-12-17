"""Pseudocolor thermal (IR) images -> grayscale, plus the forward model used to simulate them.

Conversion uses only the pixels of the image being converted (no palette pooled across images).

Methods (``Inverter(method=...)``):
    luma       OpenCV RGB->gray (Rec.601 Y). Palette-free baseline.
    lightness  CIE L* * 2.55. Palette-free; monotonic for any palette with monotonic lightness.
    nn         nearest neighbour (Lab) to a fixed reference palette; gray = palette index.
    refined    like nn, but the reference curve is first adapted to this image's own colours
               (a few rounds of: assign pixels to the nearest index -> move each index's colour
               toward the median colour of its pixels -> smooth along the index -> force lightness
               monotonic). The index axis stays anchored to the reference palette.
Pixels whose colour is far from the curve (JPEG ringing, overlays) are replaced by the median of
their neighbourhood. Background (max channel <= FG_THR, the organizers' black mask) stays 0.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

FG_THR = 15
PSEUDOCOLOR_SPREAD_THR = 12.0  # Phase 0: gray images have spread 0, pseudocolor >= 148

# ImageJ "Fire" LUT control points (ironbow-like: black-blue-purple-red-orange-yellow-white)
_FIRE = (
    [0, 0, 1, 25, 49, 73, 98, 122, 146, 162, 173, 184, 195, 207, 217, 229, 240, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 35, 57, 79, 101, 117, 133, 147, 161, 175, 190, 205, 219, 234, 248, 255, 255, 255, 255],
    [0, 61, 96, 130, 165, 192, 220, 227, 210, 181, 151, 122, 93, 64, 35, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 35, 98, 160, 223, 255],
)


def standard_palette(name: str, n: int = 256) -> np.ndarray:
    """(n, 3) uint8 RGB lookup table: any matplotlib colormap name, or 'fire' (ImageJ)."""
    t = np.linspace(0, 1, n)
    if name == "fire":
        x = np.linspace(0, 1, len(_FIRE[0]))
        rgb = np.stack([np.interp(t, x, c) for c in _FIRE], 1)
    else:
        import matplotlib

        rgb = matplotlib.colormaps[name](t)[:, :3] * 255
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB (..., 3) -> float32 Lab (..., 3) with L in [0, 100]."""
    f = rgb.reshape(-1, 1, 3).astype(np.float32) / 255.0
    return cv2.cvtColor(f, cv2.COLOR_RGB2Lab).reshape(rgb.shape).astype(np.float32)


def foreground(rgb: np.ndarray) -> np.ndarray:
    return rgb.max(axis=-1) > FG_THR


def channel_spread(rgb: np.ndarray) -> float:
    fg = foreground(rgb)
    if not fg.any():
        return 0.0
    x = rgb[fg].astype(np.int16)
    return float((x.max(1) - x.min(1)).mean())


def is_pseudocolor(rgb: np.ndarray, thr: float = PSEUDOCOLOR_SPREAD_THR) -> bool:
    return channel_spread(rgb) > thr


# ------------------------------------------------------------------ forward model (simulation)

def colorize(gray: np.ndarray, palette: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """gray uint8 (H, W) -> RGB via palette; pixels outside mask set to black."""
    rgb = palette[gray]
    if mask is not None:
        rgb[~mask] = 0
    return rgb


def jpeg(rgb: np.ndarray, quality: int, subsampling: int) -> np.ndarray:
    """JPEG round trip with PIL. subsampling: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def simulate_pseudocolor(gray: np.ndarray, palette: np.ndarray, mask: np.ndarray,
                         camera_q: int | None = 90, camera_sub: int = 2, final_q: int = 95) -> np.ndarray:
    """Mimic the test pipeline: palette -> camera JPEG -> black mask -> organizer JPEG (q95, 4:4:4).

    The organizers' files are all q95 4:4:4 (Phase 1 check); the camera stage is unknown, so it is
    a parameter (None = skip)."""
    rgb = colorize(gray, palette)
    if camera_q is not None:
        rgb = jpeg(rgb, camera_q, camera_sub)
    rgb = rgb.copy()
    rgb[~mask] = 0
    return jpeg(rgb, final_q, 0)


# ------------------------------------------------------------------ inverse

@dataclass
class Inverter:
    method: str = "refined"
    reference: str = "inferno"
    w_L: float = 1.0  # weight of L vs (a, b) in the nearest-neighbour distance
    n_iter: int = 4
    alpha: float = 0.6  # how far each index colour moves toward its pixels per round
    min_count: int = 20
    smooth_sigma: float = 3.0
    outlier_lab: float = 25.0
    max_fit_px: int = 30000
    seed: int = 0
    _ref_lab: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self._ref_lab = to_lab(standard_palette(self.reference)[None])[0]

    def _w(self, lab):
        return lab * np.array([self.w_L, 1.0, 1.0], np.float32)

    def fit_curve(self, lab_fg: np.ndarray) -> np.ndarray:
        """Adapt the reference curve (256, 3 Lab) to this image's own foreground colours."""
        P = self._ref_lab.copy()
        if self.method != "refined" or len(lab_fg) == 0:
            return P
        rng = np.random.default_rng(self.seed)
        X = lab_fg if len(lab_fg) <= self.max_fit_px else lab_fg[rng.choice(len(lab_fg), self.max_fit_px, replace=False)]
        for _ in range(self.n_iter):
            _, idx = cKDTree(self._w(P)).query(self._w(X))
            counts = np.bincount(idx, minlength=len(P)).astype(np.float32)
            target = P.copy()
            order = np.argsort(idx, kind="stable")
            bounds = np.searchsorted(idx[order], np.arange(len(P) + 1))
            for k in np.nonzero(counts >= self.min_count)[0]:
                target[k] = np.median(X[order[bounds[k]:bounds[k + 1]]], axis=0)
            wgt = self.alpha * counts / (counts + self.min_count)
            P = (1 - wgt[:, None]) * P + wgt[:, None] * target
            P = gaussian_filter1d(P, self.smooth_sigma, axis=0, mode="nearest")
            P[:, 0] = np.maximum.accumulate(P[:, 0])  # lightness must not decrease with heat
        return P.astype(np.float32)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        """RGB uint8 (H, W, 3) -> gray uint8 (H, W), diagnostics."""
        fg = foreground(rgb)
        out = np.zeros(rgb.shape[:2], np.uint8)
        if self.method == "luma":
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            out[fg] = g[fg]
            return out, {"method": "luma"}
        lab = to_lab(rgb)
        if self.method == "lightness":
            out[fg] = np.clip(np.round(lab[..., 0][fg] * 2.55), 0, 255).astype(np.uint8)
            return out, {"method": "lightness"}
        lab_fg = lab[fg]
        P = self.fit_curve(lab_fg)
        d, idx = cKDTree(self._w(P)).query(self._w(lab_fg))
        out[fg] = idx.astype(np.uint8)
        outl = d > self.outlier_lab
        if outl.any():  # replace off-curve pixels by the local median of the converted image
            med = cv2.medianBlur(out, 5)
            ys, xs = np.nonzero(fg)
            out[ys[outl], xs[outl]] = med[ys[outl], xs[outl]]
        info = {"method": self.method, "reference": self.reference,
                "median_dist": float(np.median(d)) if len(d) else 0.0,
                "outlier_frac": float(outl.mean()) if len(d) else 0.0,
                "curve_shift_lab": float(np.linalg.norm(P - self._ref_lab, axis=1).mean())}
        return out, info


# ------------------------------------------------------------------ training augmentation

AUG_PALETTES = ("inferno", "magma", "fire", "inferno+fire", "CMRmap")  # all with monotonic lightness


def palette_by_name(name: str) -> np.ndarray:
    if name == "inferno+fire":  # Lab average of inferno and ImageJ fire, an ironbow stand-in
        m = ((to_lab(standard_palette("inferno")[None])[0] + to_lab(standard_palette("fire")[None])[0]) / 2)
        rgb = cv2.cvtColor(m.reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(-1, 3)
        return np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
    return standard_palette(name)


_PAL_CACHE: dict[str, np.ndarray] = {}


def roundtrip_augment(gray: np.ndarray, rng: np.random.Generator, mask: np.ndarray | None = None,
                      method: str = "lightness") -> np.ndarray:
    """Phase 2 IR augmentation: gray -> random palette -> random camera JPEG -> black mask ->
    q95 4:4:4 JPEG -> invert with the same method used on the test set. Returns uint8 gray."""
    name = AUG_PALETTES[rng.integers(len(AUG_PALETTES))]
    if name not in _PAL_CACHE:
        _PAL_CACHE[name] = palette_by_name(name)
    mask = gray > FG_THR if mask is None else mask
    cam_q = None if rng.random() < 0.25 else int(rng.integers(70, 96))
    sim = simulate_pseudocolor(gray, _PAL_CACHE[name], mask, camera_q=cam_q, camera_sub=2)
    out, _ = Inverter(method=method)(sim)
    return out


def to_gray_any(rgb: np.ndarray, inverter: Inverter | None = None) -> tuple[np.ndarray, dict]:
    """Grayscale images pass through (R=G=B); pseudocolor ones are inverted."""
    if not is_pseudocolor(rgb):
        return rgb[..., 0].copy(), {"pseudocolor": False}
    g, info = (inverter or Inverter())(rgb)
    return g, {"pseudocolor": True, **info}
