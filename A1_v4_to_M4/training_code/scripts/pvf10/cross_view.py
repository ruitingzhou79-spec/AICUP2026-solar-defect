"""Cross-view persistence of hot spots on pseudocolour test frames.

A real hot cell stays on the same physical module in every overlapping frame; a reflection moves with the
viewpoint. Uses the saved near-duplicate registration (similarity transforms between test frames) to find,
for every module, the module at the same place in the other frames, and compares their break-like scores.

    python scripts/pvf10/cross_view.py --types outputs/pvf10_types/v1/test_types.csv --out outputs/pvf10_types/v1/cross_view
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aicup.tile_cls import module_crop  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--column", default="break")
    ap.add_argument("--homog", type=Path, default=ROOT / "outputs/ir_hotspot/probe_rel_top1_20261112/artifacts/homog2_test.pkl")
    ap.add_argument("--base", type=Path, default=ROOT / "datasets/tile_cls/index/base_submission.json")
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--montage", type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.types.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    score = {(r["key"], int(r["object_index"])): float(r[args.column]) for r in rows}
    label = {(r["key"], int(r["object_index"])): r["base_label"] for r in rows}
    pseudo_keys = sorted({k for k, _ in score})
    stem_key = {Path(k).stem: k for k in pseudo_keys}
    base = json.loads(args.base.read_text(encoding="utf-8"))
    polys = {k: [np.float32(o["points"]) for o in base[k]] for k in pseudo_keys}
    with args.homog.open("rb") as f:                 # written by this project's own homog2.py
        H = pickle.load(f)["H"]
    pairs = [(a, b, M) for (a, b), (M, _) in H.items() if a in stem_key and b in stem_key]
    print("registered pseudocolour pairs:", len(pairs), "| frames involved:", len({x for a, b, _ in pairs for x in (a, b)}), "of", len(pseudo_keys))

    links = collections.defaultdict(set)
    for a, b, M in pairs:
        ka, kb = stem_key[a], stem_key[b]
        for i, p in enumerate(polys[ka]):
            q = cv2.perspectiveTransform(np.float32([[p.mean(0)]]), M)[0, 0]
            if not (0 <= q[0] < 640 and 0 <= q[1] < 512):
                continue
            for j, r in enumerate(polys[kb]):
                if cv2.pointPolygonTest(r, (float(q[0]), float(q[1])), False) >= 0:
                    if (ka, i) in score and (kb, j) in score:
                        links[(ka, i)].add((kb, j))
                        links[(kb, j)].add((ka, i))
                    break
    with_view = [m for m in score if links[m]]
    print("modules with at least one counterpart: %d of %d (%.0f%%)" % (len(with_view), len(score), 100 * len(with_view) / len(score)))

    def persistence(m, thr=0.1):
        v = [score[x] >= thr for x in links[m]]
        return float(np.mean(v)) if v else None

    print("\nown score -> share of counterparts whose score is >= 0.1 (mean), by own-score bin; n = modules with a counterpart")
    for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.01)):
        ms = [m for m in with_view if lo <= score[m] < hi]
        p = np.array([persistence(m) for m in ms])
        hot = np.array([label[m] == "hotspot" for m in ms])
        if len(ms):
            print(f"   [{lo:.2f}, {hi:.2f})  n={len(ms):5d}  mean {p.mean():.3f}  share with persistence>=0.5: {np.mean(p >= 0.5):.3f}  "
                  f"(M4 hotspots only: n={hot.sum()}, {p[hot].mean() if hot.any() else float('nan'):.3f})")
    out_rows = [(k, i, round(score[(k, i)], 5), len(links[(k, i)]),
                 "" if not links[(k, i)] else round(persistence((k, i)), 4),
                 "" if not links[(k, i)] else round(float(np.mean([score[x] for x in links[(k, i)]])), 5),
                 "" if not links[(k, i)] else round(float(np.max([score[x] for x in links[(k, i)]])), 5)) for (k, i) in score]
    with (args.out / "cross_view.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "object_index", "score", "views", "persistence", "mean_other", "max_other"])
        w.writerows(out_rows)

    # look at it: own crop | counterparts, for strong modules
    random.seed(11)
    strong = [m for m in with_view if score[m] >= 0.5]
    cache = {}

    def crop(m):
        k = m[0]
        if k not in cache:
            bgr = cv2.imdecode(np.fromfile(str(args.image_root / k), np.uint8), cv2.IMREAD_COLOR)
            cache[k] = np.ascontiguousarray(bgr[:, :, ::-1])
        return module_crop(cache[k], base[k][m[1]]["points"])[:, :, ::-1]

    strips = []
    for m in random.sample(strong, min(args.montage, len(strong))):
        others = sorted(links[m])[:5]
        tiles = [cv2.copyMakeBorder(crop(m), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 0))]
        for x in others:
            colour = (0, 200, 0) if score[x] >= 0.1 else (0, 0, 220)
            tiles.append(cv2.copyMakeBorder(crop(x), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=colour))
        while len(tiles) < 6:
            tiles.append(np.full_like(tiles[0], 40))
        strips.append(np.hstack(tiles))
    half = len(strips) // 2
    grid = np.hstack([np.vstack(strips[:half]), np.full((half * strips[0].shape[0], 12, 3), 40, np.uint8), np.vstack(strips[half:2 * half])])
    cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(args.out / "strong_and_counterparts.jpg"))


if __name__ == "__main__":
    main()
