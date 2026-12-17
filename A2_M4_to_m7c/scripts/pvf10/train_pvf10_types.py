"""Fault-TYPE classifier for pseudocolour modules, trained only on PVF-10 (all 10 classes).

PVF-10 crops are single modules in the same palette and look as the pseudocolour test frames
(junction-box dots, hot cells, edge bands, substring strips). Earlier work used only
"healthy" vs "hot cell" and then fine-tuned on recoloured official gray frames; this script keeps
the model purely in the pseudocolour domain and keeps the fault type, so that every test module
gets ten probabilities. Which types the competition calls "hotspot" is decided afterwards from
pools whose public precision is known (scripts/pvf10/analyse_types.py).

    python scripts/pvf10/train_pvf10_types.py --out outputs/pvf10_types/v1

CPU is enough (MobileNetV3-small, about 10 minutes). Nothing is downloaded: the ImageNet weights
are read from .runtime/ir_pretrained/. No competition label is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aicup.tile_cls import external_crop, module_crop  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


PVF_CLASSES = ("bottom dirt", "break", "debris cover", "healthy panel", "hot cell", "junction box heat", "shadow",
               "short circuit panel", "string short circuit", "substring open circuit")      # sorted folder names of PVF-10


def class_name(member: str) -> str:
    return Path(member).parent.name.lstrip("0123456789").strip().lower()


def load_pvf(zip_path: Path):
    z = zipfile.ZipFile(zip_path)
    members = sorted(m for m in z.namelist() if "/PVF_10_Ori/" in m and not m.endswith("/"))
    classes = sorted({class_name(m) for m in members})
    images, labels, groups, seen = [], [], [], set()
    for m in members:
        raw = z.read(m)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:            # train/test folders of PVF-10 share some files
            continue
        seen.add(digest)
        rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
        images.append(external_crop(rgb))
        labels.append(classes.index(class_name(m)))
        groups.append(Path(m).stem.rsplit("_", 1)[0])
    return np.stack(images), np.array(labels), np.array(groups), classes


def to_input(x_u8: torch.Tensor, size) -> torch.Tensor:
    x = x_u8.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    flip_h = torch.rand(n, generator=gen) < 0.5
    flip_v = torch.rand(n, generator=gen) < 0.5
    x = torch.where(flip_h.view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(-1, 1, 1, 1), x.flip(2), x)
    # small zoom / shift: the test quads are not pixel-exact
    scale = 1 + 0.08 * (torch.rand(n, generator=gen) * 2 - 1)
    shift = 0.05 * (torch.rand(n, 2, generator=gen) * 2 - 1)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = scale, scale, shift
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def build(weights: Path | None, n_classes: int) -> nn.Module:
    model = torchvision.models.mobilenet_v3_small(weights=None)
    if weights is not None:        # ImageNet start for training; not needed when trained weights are loaded
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    return model


@torch.no_grad()
def predict(model, images_u8: np.ndarray, size, batch=256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images_u8), batch):
        x = to_input(torch.from_numpy(images_u8[i:i + batch]), size)
        logits = sum(model(v) for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))) / 4
        out.append(torch.softmax(logits, 1))
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zip", type=Path, default=ROOT / "others/PVF-10.zip")
    ap.add_argument("--weights", type=Path, default=ROOT / ".runtime/ir_pretrained/mobilenet_v3_small-047dcff4.pth")
    ap.add_argument("--base", type=Path, default=ROOT / "datasets/tile_cls/index/base_submission.json")
    ap.add_argument("--domains", type=Path, nargs="+", default=[ROOT / "outputs/tile_cls/server_final_20261115/set2/test_scores.csv"],
                    help="CSV(s) with key and domain columns; only domain == pseudo is scored")
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--full", action="store_true", help="train on every crop (no validation split) before scoring test")
    ap.add_argument("--model", type=Path, default=None, help="score the test modules with these weights; no training")
    ap.add_argument("--flatten", action="store_true", help="remove each module's smooth brightness ramp before scoring")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    size = (args.height, args.width)

    t0 = time.time()
    if args.model:
        classes = list(PVF_CLASSES)      # scoring needs neither the PVF-10 archive nor the ImageNet weights
        model = build(None, len(classes))
        model.load_state_dict(torch.load(args.model, map_location="cpu"))
        score_test(args, model, classes, size, {"classes": classes, "model": str(args.model), "size": size}, t0)
        return
    images, labels, groups, classes = load_pvf(args.zip)
    print(f"PVF-10 crops {len(images)} classes {classes} ({time.time() - t0:.0f}s)", flush=True)
    is_val = np.array([int(hashlib.sha256(f"{args.seed}:{g}".encode()).hexdigest(), 16) % 100 < 15 for g in groups])
    if args.full:
        is_val[:] = False
    tr = np.flatnonzero(~is_val)
    counts = np.bincount(labels[tr], minlength=len(classes))
    class_w = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32)
    model = build(args.weights, len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    x_all, y_all = torch.from_numpy(images), torch.from_numpy(labels)
    history = []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=gen)]
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            x = augment(to_input(x_all[idx], size), gen)
            loss = F.cross_entropy(model(x), y_all[idx], weight=class_w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(idx)
        row = {"epoch": epoch + 1, "loss": loss_sum / len(tr), "seconds": round(time.time() - t0)}
        if is_val.any() and (epoch % 5 == 4 or epoch == args.epochs - 1):
            p = predict(model, images[is_val], size)
            row["val_acc"] = float((p.argmax(1) == labels[is_val]).mean())
        history.append(row)
        print(row, flush=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    report = {"classes": classes, "train": int(len(tr)), "val": int(is_val.sum()), "history": history, "size": size}
    if is_val.any():
        p = predict(model, images[is_val], size)
        pred, true = p.argmax(1), labels[is_val]
        conf = np.zeros((len(classes), len(classes)), int)
        for a, b in zip(true, pred):
            conf[a, b] += 1
        report["val_acc"] = float((pred == true).mean())
        report["val_recall"] = {c: float(conf[i, i] / max(conf[i].sum(), 1)) for i, c in enumerate(classes)}
        report["val_confusion_rows_true"] = conf.tolist()
        print("val acc", report["val_acc"], json.dumps(report["val_recall"], indent=0), flush=True)
    score_test(args, model, classes, size, report, t0)


def palette_lut(frames_rgb) -> np.ndarray:
    """Median RGB of the frames' own pixels at each luminance 0..255 (the palette is monotone in luminance)."""
    pix = np.concatenate([f.reshape(-1, 3)[:: 7] for f in frames_rgb])
    lum = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).ravel()
    lut = np.zeros((256, 3), np.float32)
    known = np.zeros(256, bool)
    for v in range(256):
        sel = pix[lum == v]
        if len(sel) >= 20:
            lut[v], known[v] = np.median(sel, axis=0), True
    idx = np.arange(256)
    for c in range(3):
        lut[:, c] = np.interp(idx, idx[known], lut[known, c])
    return lut.astype(np.uint8)


def flatten_crop(crop: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Remove the smooth brightness ramp across and along a module (viewing-angle gradient on the test
    frames, which the PVF-10 model otherwise reads as a substring strip); local spots are kept."""
    lum = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask = lum > 12
    if mask.sum() < 200:
        return crop
    masked = np.where(mask, lum, np.nan)
    med = float(np.nanmedian(masked))
    with np.errstate(all="ignore"):
        col = np.nanmedian(masked, axis=0)
        row = np.nanmedian(masked, axis=1)
    col = np.where(np.isfinite(col), col, med)
    row = np.where(np.isfinite(row), row, med)
    k = np.ones(7, np.float32) / 7
    col = np.convolve(np.pad(col, 3, mode="edge"), k, mode="valid")
    row = np.convolve(np.pad(row, 3, mode="edge"), k, mode="valid")
    flat = lum - (col - med)[None, :] - (row - med)[:, None]
    out = lut[np.clip(np.rint(flat), 0, 255).astype(np.uint8)]
    out[~mask] = 0
    return out


def score_test(args, model, classes, size, report, t0):
    """Ten type probabilities for every module of the pseudocolour test frames."""
    domain = {}
    for path in args.domains:
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                domain[r["key"]] = r["domain"]
    base = json.loads(args.base.read_text(encoding="utf-8"))
    crops, meta, skipped = [], [], []
    keys = sorted(k for k, d in domain.items() if d == "pseudo")
    frames = {}
    for key in keys:
        bgr = cv2.imdecode(np.fromfile(str(args.image_root / key), np.uint8), cv2.IMREAD_COLOR)
        frames[key] = np.ascontiguousarray(bgr[:, :, ::-1])
    lut = palette_lut([frames[k] for k in keys[::5]]) if args.flatten else None
    for key in keys:
        rgb = frames[key]
        for i, o in enumerate(base[key]):
            try:
                crop = module_crop(rgb, o["points"])
            except ValueError as problem:      # self-intersecting or degenerate quad: no crop, no type
                skipped.append([key, i, str(problem)])
                continue
            crops.append(flatten_crop(crop, lut) if args.flatten else crop)
            meta.append((key, i, o["label"]))
    report["test_skipped"] = skipped
    report["flatten"] = bool(args.flatten)
    if args.flatten:      # a few examples to look at
        sample = np.hstack([np.vstack([module_crop(frames[m[0]], base[m[0]][m[1]]["points"]), c])
                            for m, c in list(zip(meta, crops))[:: max(1, len(crops) // 24)][:24]])
        cv2.imencode(".png", cv2.resize(sample[:, :, ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))[1].tofile(
            str(args.out / "flatten_examples.png"))
    probs = predict(model, np.stack(crops), size)
    with (args.out / ("test_types_flat.csv" if args.flatten else "test_types.csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "object_index", "base_label"] + [c.replace(" ", "_") for c in classes])
        for (key, i, label), p in zip(meta, probs):
            w.writerow([key, i, label] + [f"{v:.5f}" for v in p])
    report["test_modules"] = len(meta)
    report["test_argmax_counts"] = {c: int((probs.argmax(1) == i).sum()) for i, c in enumerate(classes)}
    name = "report_flat.json" if args.flatten else "report_scoring.json" if args.model else "report.json"
    (args.out / name).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("test argmax", report["test_argmax_counts"], f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
