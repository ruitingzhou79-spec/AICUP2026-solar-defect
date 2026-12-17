"""Phase 3 step 0: convert module-level predictions to the sample_submission.json convention.

  * every module is output as solar_panel (anomalous modules too, as in the sample)
  * each anomaly becomes a LOCAL region inside its module (aicup.local_regions); if nothing stands
    out, --fallback decides: 'module' keeps the whole-module quad, 'drop' removes the anomaly
  * reasons are kept (cross-modal cue rule)

Modes
  --mode test  : input = <run>_test_final.json; writes a checked submission + overlay sheets
  --mode train : applies the extractors to the GT anomaly modules of the training set (no local
                 GT exists, so this is a visual sanity check + statistics only)

Usage:
    python scripts/phase3/p3_0_sample_style.py --mode test --final server_results/phase2_final/baseline_all_test_final.json
    python scripts/phase3/p3_0_sample_style.py --mode train
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO, SUBMISSION_TOOL, stems
from aicup.labels import clean_shapes
from aicup.local_regions import crack_region_eo, hot_region_ir
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.preprocess import load_image

TEST_CSV = REPO / "derived" / "submission" / "test_images.csv"


def poly_area(p):
    p = np.asarray(p, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def localize(img, mod, objs, rng):
    """objs: module-level objects of one image -> (local anomaly polygons list aligned with objs)."""
    normal = [o["points"] for o in objs if o["label"] == "solar_panel"]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for o in objs:
        if o["label"] == "solar_panel":
            out.append(None)
        elif mod == "IR":
            out.append(hot_region_ir(gray, o["points"]))
        else:
            out.append(crack_region_eo(img, o["points"], normal, rng=rng))
    return out


def tile(img, quad, region, label):
    q = np.asarray(quad)
    side = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
    x0, y0 = np.maximum(q.min(0) - 0.15 * side, 0).astype(int)
    x1, y1 = np.minimum(q.max(0) + 0.15 * side, [img.shape[1], img.shape[0]]).astype(int)
    vis = img.copy()
    cv2.polylines(vis, [np.round(q).astype(np.int32)], True, (0, 255, 0), 2 if img.shape[1] > 1000 else 1)
    if region is not None:
        cv2.polylines(vis, [np.round(np.asarray(region)).astype(np.int32)], True, (0, 0, 255), 2 if img.shape[1] > 1000 else 1)
    c = vis[y0:y1, x0:x1]
    s = 200 / max(c.shape[:2])
    c = cv2.resize(c, None, fx=s, fy=s)
    t = np.full((214, 200, 3), 40, np.uint8)
    t[14:14 + c.shape[0], :c.shape[1]] = c[:200, :200]
    cv2.putText(t, label, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    return t


def save_sheet(tiles, path, cols=8):
    if not tiles:
        return
    tiles = tiles[:48]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 40))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("test", "train"), required=True)
    ap.add_argument("--final", type=Path, default=None)
    ap.add_argument("--fallback", choices=("module", "drop"), default="module")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase3" / "00_sample_style")
    args = ap.parse_args()
    seed_everything()
    rng = np.random.default_rng(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    rel_area = collections.defaultdict(list)
    tiles = collections.defaultdict(list)

    if args.mode == "test":
        base = json.loads(args.final.read_text(encoding="utf-8"))
        sub = {}
        for key, objs in base.items():
            _, mod, _, fn = key.split("/")
            stem = fn[:-4]
            img = load_image(stem, mod, "test")
            regions = localize(img, mod, objs, rng)
            new = []
            for o, r in zip(objs, regions):
                new.append({"label": "solar_panel", "points": o["points"]})
                if o["label"] == "solar_panel":
                    continue
                if r is None:
                    stats[f"{o['label']}_no_region"] += 1
                    if args.fallback == "drop":
                        continue
                    r = o["points"]
                else:
                    stats[f"{o['label']}_local"] += 1
                    rel_area[o["label"]].append(poly_area(r) / max(poly_area(o["points"]), 1))
                new.append({"label": o["label"], "points": r, "reason": o.get("reason", "")})
                if len(tiles[o["label"]]) < 48:
                    tiles[o["label"]].append(tile(img, o["points"], None if r is o["points"] else r, f"{stem} {o['label'][:5]}"))
            sub[key] = new
        name = f"{args.final.stem.replace('_final', '')}_sample_style_{args.fallback}"
        p = args.out / f"{name}.json"
        p.write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([sys.executable, str(SUBMISSION_TOOL), "--check", str(p), "--test-images", str(TEST_CSV)],
                           capture_output=True, text=True, encoding="utf-8")
        print(r.stdout)
        for lab, t in tiles.items():
            save_sheet(t, args.out / f"test_{lab}_local.jpg")
    else:
        for stem in stems():
            for mod in ("EO", "IR"):
                objs = clean_shapes(stem, mod)
                if not any(o["label"] != "solar_panel" for o in objs):
                    continue
                img = load_image(stem, mod, "train")
                for o, r in zip(objs, localize(img, mod, objs, rng)):
                    if o["label"] == "solar_panel":
                        continue
                    stats[f"{o['label']}_{'local' if r is not None else 'no_region'}"] += 1
                    if r is not None:
                        rel_area[o["label"]].append(poly_area(r) / max(poly_area(o["points"]), 1))
                    if len(tiles[o["label"]]) < 48 and rng.random() < 0.3:
                        tiles[o["label"]].append(tile(img, o["points"], r, f"{stem[-4:]} {o['label'][:5]}"))
        for lab, t in tiles.items():
            save_sheet(t, args.out / f"train_{lab}_local.jpg")
    summary = {"counts": dict(stats), "region_area_over_module_p10/p50/p90": {
        k: [round(float(np.percentile(v, q)), 3) for q in (10, 50, 90)] for k, v in rel_area.items()}}
    print(json.dumps(summary, indent=1))
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
