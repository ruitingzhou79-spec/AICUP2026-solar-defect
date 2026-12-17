"""Montage of test modules per predicted PVF-10 type (cyan frame = hotspot in the base submission).

    python scripts/pvf10/montage_types.py --types outputs/pvf10_types/v1/test_types.csv --out outputs/pvf10_types/v1/montage
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aicup.tile_cls import module_crop  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=ROOT / "datasets/tile_cls/index/base_submission.json")
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--column", default=None, help="rank by this column instead of the arg-max type (one montage)")
    ap.add_argument("--range", type=float, nargs=2, default=None, help="with --column: random modules whose value is in [lo, hi)")
    ap.add_argument("--per", type=int, default=44)
    ap.add_argument("--mode", choices=("top", "random"), default="random")
    ap.add_argument("--only", choices=("hotspot", "solar_panel"), default=None, help="keep modules with this base label")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.types.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.only:
        rows = [r for r in rows if r["base_label"] == args.only]
        args.mode_tag = f"{args.only}_"
    else:
        args.mode_tag = ""
    classes = [c for c in rows[0] if c not in ("key", "object_index", "base_label")]
    base = json.loads(args.base.read_text(encoding="utf-8"))
    random.seed(5)
    cache = {}

    def crop(key, idx):
        if key not in cache:
            if len(cache) > 60:
                cache.clear()
            bgr = cv2.imdecode(np.fromfile(str(args.image_root / key), np.uint8), cv2.IMREAD_COLOR)
            cache[key] = np.ascontiguousarray(bgr[:, :, ::-1])
        return module_crop(cache[key], base[key][idx]["points"])[:, :, ::-1]

    def montage(name, picked):
        tiles = []
        for r in picked:
            c = cv2.resize(crop(r["key"], int(r["object_index"])), (96, 144), interpolation=cv2.INTER_CUBIC)
            colour = (255, 255, 0) if r["base_label"] == "hotspot" else (70, 70, 70)
            tiles.append(cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=colour))
        while len(tiles) % 11:
            tiles.append(np.full_like(tiles[0], 30))
        grid = np.vstack([np.hstack(tiles[i:i + 11]) for i in range(0, len(tiles), 11)])
        cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(args.out / f"{args.mode_tag}{name}.jpg"))

    if args.column and args.range:
        lo, hi = args.range
        inside = [r for r in rows if lo <= float(r[args.column]) < hi]
        print(f"{args.column} in [{lo}, {hi}): {len(inside)} modules")
        montage(f"{args.column}_{lo}_{hi}", random.sample(inside, min(args.per, len(inside))))
        return
    if args.column:
        ordered = sorted(rows, key=lambda r: -float(r[args.column]))
        montage(f"top_{args.column}", ordered[:args.per])
        return
    for c in classes:
        mine = [r for r in rows if max(classes, key=lambda k: float(r[k])) == c]
        if not mine:
            continue
        picked = sorted(mine, key=lambda r: -float(r[c]))[:args.per] if args.mode == "top" else random.sample(mine, min(args.per, len(mine)))
        montage(f"{args.mode}_{c}", picked)
        print(c, len(mine), "hotspot share in base %.3f" % np.mean([r["base_label"] == "hotspot" for r in mine]))


if __name__ == "__main__":
    main()
