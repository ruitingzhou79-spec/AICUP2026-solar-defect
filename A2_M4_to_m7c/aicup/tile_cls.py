"""Module-tile hotspot classifier (experiment ``tile_cls``).

One crop = one IR module ("tile"). External single-module datasets give the
pretraining signal, matched by colour domain:

    gray   <- InfraredSolarModules (24x40 grayscale)
    pseudo <- PVF-10 Ori (inferno-like pseudocolour, rotated module on black)

Official GT module crops then fine-tune the same network. The classifier only
re-labels existing module polygons; it never creates or moves geometry.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from aicup.ir_hotspot_crops import rgb_module_crop
from aicup.ir_palette import foreground

CROP_W, CROP_H = 64, 96
DOMAINS = ("gray", "pseudo")
EXTERNAL_OF = {"gray": "ism", "pseudo": "pvf10"}
ARCHS = ("convnext_tiny", "convnext_small", "resnet18", "resnet50", "efficientnet_v2_s")
BLACK = 15            # same foreground threshold as aicup.ir_palette.FG_THR
SCALE_FLOOR = 2.5     # gray levels; keeps flat modules from being amplified into noise
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- crops
def image_context(rgb: np.ndarray) -> tuple[float, float]:
    """Median and MAD of the gray level over the frame's foreground (all modules)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[foreground(rgb)].astype(np.float32)
    if gray.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(gray))
    return med, float(np.median(np.abs(gray - med)))


def module_crop(rgb: np.ndarray, points) -> np.ndarray:
    """Portrait, perspective-rectified (CROP_H, CROP_W, 3) crop; outside-polygon pixels black."""
    return rgb_module_crop(rgb, points, size=(CROP_W, CROP_H))


def external_crop(rgb: np.ndarray) -> np.ndarray:
    """Bring an external single-module image to the same canonical frame.

    PVF-10 crops are axis-aligned boxes around a rotated module on black; the module
    is rectified so it fills the frame like an official polygon crop. Images already
    filled by the module (all of InfraredSolarModules) are only rotated/resized.
    """
    if rgb.shape[1] > rgb.shape[0]:
        rgb = np.ascontiguousarray(np.rot90(rgb))
    h, w = rgb.shape[:2]
    mask = (rgb.max(axis=-1) > BLACK).astype(np.uint8)
    if mask.mean() < 0.92:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(biggest) >= 0.25 * h * w:
                box = cv2.boxPoints(cv2.minAreaRect(biggest))
                box[:, 0] = box[:, 0].clip(0, w)
                box[:, 1] = box[:, 1].clip(0, h)
                try:
                    return module_crop(rgb, box)
                except ValueError:
                    pass
    interp = cv2.INTER_AREA if w > CROP_W else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(rgb, (CROP_W, CROP_H), interpolation=interp))


# ----------------------------------------------------------------------- preprocessing
def _inferno_lut(device) -> torch.Tensor:
    bgr = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_INFERNO)[0]
    return torch.from_numpy(np.ascontiguousarray(bgr[:, ::-1])).to(device=device, dtype=torch.float32)


def _gray_and_stats(x: torch.Tensor):
    """x: (B,H,W,3) float 0..255 -> gray (B,H,W), valid mask, per-crop median and MAD."""
    gray = x.mean(dim=-1)
    valid = x.amax(dim=-1) > BLACK
    flat = torch.where(valid, gray, torch.full_like(gray, float("nan"))).flatten(1)
    med = torch.nanmedian(flat, dim=1).values
    mad = torch.nanmedian((flat - med[:, None]).abs(), dim=1).values
    med, mad = torch.nan_to_num(med, nan=0.0), torch.nan_to_num(mad, nan=0.0)
    return gray, valid, med, mad


def prepare(x_u8: torch.Tensor, ctx: torch.Tensor, colorize: torch.Tensor, domain: str,
            generator: torch.Generator | None = None) -> torch.Tensor:
    """uint8 (B,H,W,3) crops -> network input (B,3,H,W).

    gray:   three relative channels, robust to per-site gain/offset:
            ch0/ch2 = (g - crop median) / crop MAD, ch1 = (g - frame median) / frame MAD.
            External crops have no frame, so ch1 falls back to the crop statistics.
    pseudo: native RGB with ImageNet normalisation. Rows flagged ``colorize`` are gray
            official crops rendered through inferno, centred on their frame median, to
            imitate a thermal camera's auto-ranged pseudocolour. A ``generator`` randomises
            that rendering (training); without it the rendering is fixed (evaluation).
    """
    x = x_u8.float()
    gray, valid, med, mad = _gray_and_stats(x)
    ctx = ctx.to(x.device, torch.float32)
    has_ctx = torch.isfinite(ctx).all(dim=1)
    img_med = torch.where(has_ctx, ctx[:, 0], med)
    img_mad = torch.where(has_ctx, ctx[:, 1], mad)
    if domain == "gray":
        def rel(center, spread):
            scale = (1.4826 * spread).clamp_min(SCALE_FLOOR)
            z = ((gray - center[:, None, None]) / scale[:, None, None]).clamp(-4, 12) / 4
            return torch.where(valid, z, torch.zeros_like(z))
        a = rel(med, mad)
        return torch.stack([a, rel(img_med, img_mad), a], dim=1)
    if domain != "pseudo":
        raise ValueError(f"Unknown domain: {domain}")
    colorize = colorize.to(x.device)
    if colorize.any():
        n = int(colorize.sum())
        if generator is None:
            gain = torch.full((n,), 1.5, device=x.device)
            centre = torch.full((n,), 170.0, device=x.device)
        else:
            gain = 1.0 + 2.0 * torch.rand(n, generator=generator, device=x.device)
            centre = 140.0 + 60.0 * torch.rand(n, generator=generator, device=x.device)
        g = gray[colorize]
        index = (gain[:, None, None] * (g - img_med[colorize][:, None, None]) + centre[:, None, None])
        rgb = _inferno_lut(x.device)[index.clamp(0, 255).long()]
        rgb = torch.where(valid[colorize][..., None], rgb, torch.zeros_like(rgb))
        x = x.clone()
        x[colorize] = rgb
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x.permute(0, 3, 1, 2) / 255.0 - mean) / std


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Flips, small affine jitter, resolution jitter (ISM is 24x40 px), contrast and noise."""
    b, _, h, w = x.shape
    dev = x.device

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=dev)

    flip_h, flip_v = rand(b) < 0.5, rand(b) < 0.5
    x = torch.where(flip_h[:, None, None, None], x.flip(3), x)
    x = torch.where(flip_v[:, None, None, None], x.flip(2), x)
    angle = (rand(b) - 0.5) * 2 * math.radians(4)
    scale = 0.9 + 0.2 * rand(b)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = torch.cos(angle) * scale
    theta[:, 0, 1] = -torch.sin(angle) * scale
    theta[:, 1, 0] = torch.sin(angle) * scale
    theta[:, 1, 1] = torch.cos(angle) * scale
    theta[:, :, 2] = (rand(b, 2) - 0.5) * 0.12
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if float(rand(1)) < 0.5:
        s = 0.35 + 0.65 * float(rand(1))
        small = F.interpolate(x, size=(max(8, int(h * s)), max(6, int(w * s))), mode="area")
        x = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    x = x * (0.8 + 0.45 * rand(b, 1, 1, 1)) + 0.05 * torch.randn(b, 1, 1, 1, generator=generator, device=dev)
    return x + 0.02 * torch.randn(x.shape, generator=generator, device=dev)


# ------------------------------------------------------------------------------ model
def build_model(arch: str = "convnext_tiny", pretrained: bool = True) -> nn.Module:
    """torchvision backbone with ImageNet weights and a single-logit head."""
    import torchvision.models as tvm

    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}")
    model = getattr(tvm, arch)(weights="DEFAULT" if pretrained else None)
    if arch.startswith("convnext"):
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, 1)
    else:
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def _forward(model, x):
    # Crops are 64x96; the 2x upsample keeps a 4x6 final feature map at stride 32.
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    return model(x).squeeze(1)


def as_tensors(arrays: dict) -> dict:
    """numpy crop arrays -> CPU tensors used by fit/predict."""
    n = len(arrays["images"])
    return {"images": torch.from_numpy(np.ascontiguousarray(arrays["images"])),
            "ctx": torch.from_numpy(np.asarray(arrays["ctx"], dtype=np.float32)),
            "colorize": torch.from_numpy(np.asarray(arrays.get("colorize", np.zeros(n, bool)), dtype=bool)),
            "labels": torch.from_numpy(np.asarray(arrays.get("labels", np.zeros(n)), dtype=np.float32))}


def concat(parts: list[dict]) -> dict:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def fit(model: nn.Module, data: dict, weights: np.ndarray, *, domain: str, epochs: int, draws: int,
        batch: int, lr: float, device: str, seed: int, weight_decay: float = 0.05,
        smoothing: float = 0.05, log=print) -> list[dict]:
    """Weighted sampling with replacement; fixed epochs, cosine schedule, no early stopping."""
    weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(data["images"]) or not np.isfinite(weights).all() or weights.min() < 0 or weights.sum() <= 0:
        raise ValueError("Sampling weights must be finite, non-negative and match the data")
    dev = torch.device(device)
    model.to(dev).train()
    cpu_gen = torch.Generator().manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, draws // batch)
    total, warm = epochs * steps_per_epoch, max(1, int(0.05 * epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    p = torch.from_numpy(weights / weights.sum())
    history = []
    for epoch in range(epochs):
        order = torch.multinomial(p, steps_per_epoch * batch, replacement=True, generator=cpu_gen)
        loss_sum = 0.0
        for step in range(steps_per_epoch):
            idx = order[step * batch:(step + 1) * batch]
            x = prepare(data["images"][idx].to(dev), data["ctx"][idx], data["colorize"][idx], domain, gen)
            x = augment(x, gen)
            y = data["labels"][idx].to(dev)
            target = y * (1 - smoothing) + smoothing / 2
            with torch.autocast("cuda", enabled=amp):
                loss = F.binary_cross_entropy_with_logits(_forward(model, x).float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.detach())
        history.append({"epoch": epoch + 1, "loss": loss_sum / steps_per_epoch})
        log(f"    epoch {epoch + 1}/{epochs} loss {history[-1]['loss']:.4f}")
    return history


@torch.no_grad()
def predict(model: nn.Module, data: dict, *, domain: str, device: str, batch: int = 512) -> np.ndarray:
    """Probability averaged over the four flips; deterministic rendering for colourised rows."""
    dev = torch.device(device)
    model.to(dev).eval()
    out = []
    for start in range(0, len(data["images"]), batch):
        sl = slice(start, start + batch)
        x = prepare(data["images"][sl].to(dev), data["ctx"][sl], data["colorize"][sl], domain)
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            logits = sum(_forward(model, v).float() for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))) / 4
        out.append(torch.sigmoid(logits).cpu())
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros(0)


# --------------------------------------------------------------------------- sampling
def balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Equal total mass for the two classes."""
    labels = np.asarray(labels).astype(int)
    w = np.zeros(len(labels), dtype=np.float64)
    for c in (0, 1):
        m = labels == c
        if m.any():
            w[m] = 0.5 / m.sum()
    return w / w.sum()


def mix_weights(official: np.ndarray, external: np.ndarray, external_fraction: float) -> np.ndarray:
    """Concatenate two normalised weight vectors with a fixed share of draws from the second."""
    if not 0 <= external_fraction < 1:
        raise ValueError("external_fraction must be in [0, 1)")
    if len(external) == 0 or external_fraction == 0:
        return np.r_[official / official.sum(), np.zeros(len(external))]
    return np.r_[official / official.sum() * (1 - external_fraction), external / external.sum() * external_fraction]


def top1_hit(keys: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> dict:
    """Among frames that contain a hotspot: is the highest-scoring module a hotspot?"""
    hits = total = 0
    for key in np.unique(keys):
        m = keys == key
        if labels[m].any():
            total += 1
            hits += int(labels[m][np.argmax(scores[m])])
    return {"frames": total, "hits": hits, "rate": hits / total if total else None}
