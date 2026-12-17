"""Phase 2 step 1: export a YOLO-seg dataset (EO + IR images, 3 classes) for one CV fold.

Classes: 0 solar_panel, 1 crack, 2 hotspot. Labels are the cleaned GT (aicup.labels).
Unprocessed images are symlinked (copied on Windows) to save quota; processed IR images
(--ir-norm, --roundtrip-copies) are written as PNG.

Usage (Linux server):
    python scripts/phase2/p2_1_export_yolo.py --fold 0                 # fold_site fold 0 as val
    python scripts/phase2/p2_1_export_yolo.py --fold -1                # all training data, no val
    python scripts/phase2/p2_1_export_yolo.py --fold 0 --ir-norm --roundtrip-copies 1
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import IMG_SIZE, REPO
from aicup.ir_palette import roundtrip_augment
from aicup.labels import clean_shapes
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.preprocess import image_file, normalize_ir

CLASS_ID = {"solar_panel": 0, "crack": 1, "hotspot": 2}
GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def label_lines(stem, modality):
    W, H = IMG_SIZE[modality]
    lines = []
    for o in clean_shapes(stem, modality):
        p = np.asarray(o["points"], float) / [W, H]
        p = np.clip(p, 0, 1)
        lines.append(f"{CLASS_ID[o['label']]} " + " ".join(f"{v:.6f}" for v in p.ravel()))
    return lines


def place(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if os.name == "nt":
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--fold", type=int, default=0, help="validation fold; -1 = train on everything")
    ap.add_argument("--ir-norm", action="store_true")
    ap.add_argument("--roundtrip-copies", type=int, default=0, help="extra pseudocolor round-trip copies per IR train image")
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep only the first N stems per split")
    args = ap.parse_args()
    seed_everything()
    rng = np.random.default_rng(SEED)
    tag = f"{args.fold_col}_f{args.fold}" + ("_irnorm" if args.ir_norm else "") + (f"_rt{args.roundtrip_copies}" if args.roundtrip_copies else "")
    out = args.out_root or (REPO / "datasets" / f"yolo_{tag}")
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    split_of = {r["stem"]: ("val" if int(r[args.fold_col]) == args.fold else "train") for r in rows}
    if args.limit:
        keep = [s for sp in ("train", "val") for s in sorted(k for k, v in split_of.items() if v == sp)[:args.limit]]
        split_of = {s: split_of[s] for s in keep}
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / d).mkdir(parents=True, exist_ok=True)

    n = {"train": 0, "val": 0, "roundtrip": 0}
    for stem, split in sorted(split_of.items()):
        for m in ("EO", "IR"):
            name = f"{m}_{stem}"
            lines = label_lines(stem, m)
            src = image_file(stem, m, "train")
            if m == "IR" and args.ir_norm:
                g = normalize_ir(cv2.imread(str(src), cv2.IMREAD_GRAYSCALE))
                cv2.imwrite(str(out / "images" / split / f"{name}.png"), g)
            else:
                place(src, out / "images" / split / f"{name}{src.suffix}")
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            n[split] += 1
            if m == "IR" and split == "train":
                for c in range(args.roundtrip_copies):
                    g = roundtrip_augment(cv2.imread(str(src), cv2.IMREAD_GRAYSCALE), rng)
                    if args.ir_norm:
                        g = normalize_ir(g)
                    cv2.imwrite(str(out / "images" / "train" / f"{name}_rt{c}.png"), g)
                    (out / "labels" / "train" / f"{name}_rt{c}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    n["roundtrip"] += 1
    val_dir = "images/val" if n["val"] else "images/train"  # fold -1: no held-out data, validate on train
    yaml = (f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: {val_dir}\n"
            "names:\n  0: solar_panel\n  1: crack\n  2: hotspot\n")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    (out / "val_stems.txt").write_text("\n".join(s for s, sp in sorted(split_of.items()) if sp == "val") + "\n", encoding="utf-8")
    print(f"{out}: {n}")
    write_manifest(out, __file__, vars(args), {"counts": n})


if __name__ == "__main__":
    main()
