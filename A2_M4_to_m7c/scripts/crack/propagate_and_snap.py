"""Crack recall and geometry from scene consistency (EO frames only, no training).

1. Propagation. The G01-type surface crack is one physical module (bright, white blotches) seen in a run of
   near-identical frames. In training, a frame whose foreground mask matches a crack frame (IoU >= 0.97) has
   the crack at the same place in 100% (G01) / 99% (G04) of the pairs. So for every EO frame WITHOUT a crack
   whose mask matches a blotched crack frame (IoU >= --mask-iou), the module at the same place becomes a crack
   if it shows the same blotches (>= --min-blotches, at least two at the same relative positions).
   The check on the blotches is what keeps the dark G07-type scene out: its look-alike frames show the
   module without the dark patch.
2. Snap. Where a crack module is its own foreground component (the black background is the complement of the
   GT polygons), the polygon is rebuilt from that component; training IoU with GT 0.993-0.996.
3. IR hotspots on the pairs of newly added crack frames are relabelled solar_panel (same rule as
   scripts/hotspot/drop_crack_pair_hotspots.py).

    python scripts/crack/propagate_and_snap.py --input BEST.json --out NEW.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/crack"))
sys.path.insert(0, str(ROOT / "scripts/text"))
from blotch_scan import blotches  # noqa: E402
from crack_pool_reasons import POOL  # noqa: E402

CHECKER = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"
TYPES = ROOT / "configs/text/crack_types.json"


def poly_mask(points, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(points)).astype(np.int32)], 1)
    return m


def iou(a, b):
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def relative(centres, points):
    pts = np.float32(points)
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    return [((x - x0) / (x1 - x0), (y - y0) / (y1 - y0)) for x, y in centres]


def component_polygon(fg, lab, target_mask):
    """Polygon of the foreground component under target_mask if that component is one module, else None."""
    ids, counts = np.unique(lab[target_mask > 0], return_counts=True)
    counts = np.where(ids == 0, 0, counts)
    if counts.max() == 0:
        return None, 0.0
    comp = (lab == ids[np.argmax(counts)]).astype(np.uint8)
    overlap = iou(comp, target_mask)
    ratio = comp.sum() / max(target_mask.sum(), 1)
    if overlap < 0.93 or not 0.9 <= ratio <= 1.1:
        return None, overlap
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True)[:, 0, :]
    return ([[float(x), float(y)] for x, y in poly] if len(poly) >= 3 else None), overlap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--mask-iou", type=float, default=0.80)
    ap.add_argument("--min-blotches", type=int, default=3)
    ap.add_argument("--white", type=int, default=242)
    ap.add_argument("--min-area", type=int, default=14)
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--no-propagate", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sub = json.loads(args.input.read_text(encoding="utf-8"))
    out = json.loads(json.dumps(sub))
    kinds = {n: k for n, k in json.loads(TYPES.read_text(encoding="utf-8"))["cracks"].items()}
    eo_keys = sorted(k for k in sub if "/EO/" in k)
    images, small = {}, {}

    def image(key):
        if key not in images:
            if len(images) > 40:
                images.clear()
            images[key] = cv2.imdecode(np.fromfile(str(args.image_root / key), np.uint8), cv2.IMREAD_COLOR)
        return images[key]

    for key in eo_keys:
        fg = (image(key).max(axis=2) > 12).astype(np.uint8)
        small[key] = cv2.resize(fg, (192, 108), interpolation=cv2.INTER_AREA) > 0

    # seeds: blotched bright cracks
    seeds = []
    for key in eo_keys:
        for i, o in enumerate(sub[key]):
            if o["label"] == "crack" and kinds.get(f"{key}#{i}") == "bright":
                pts = np.round(np.float32(o["points"])).astype(np.int32)
                n, _, centres = blotches(image(key), pts, args.white, args.min_area)
                if n >= args.min_blotches:
                    seeds.append({"key": key, "points": o["points"], "rel": relative(centres, o["points"]), "blotches": n})
    info = {"seeds": [(s["key"], s["blotches"]) for s in seeds], "added": [], "rejected": [], "snapped": [], "hotspots_dropped": []}
    turn = sum(o["label"] == "crack" and kinds.get(f"{k}#{i}") == "bright" for k in eo_keys for i, o in enumerate(sub[k]))

    if not args.no_propagate:
        for key in eo_keys:
            if any(o["label"] == "crack" for o in sub[key]):
                continue
            sims = [(iou(small[key], small[s["key"]]), s) for s in seeds]
            sim, seed = max(sims, key=lambda t: t[0]) if sims else (0.0, None)
            if seed is None or sim < args.mask_iou:
                continue
            img = image(key)
            shape = img.shape[:2]
            target = poly_mask(seed["points"], shape)
            best = max(((iou(poly_mask(o["points"], shape), target), j) for j, o in enumerate(sub[key]) if o["label"] == "solar_panel"),
                       default=(0.0, -1))
            fg = (img.max(axis=2) > 12).astype(np.uint8)
            _, lab = cv2.connectedComponents(fg, connectivity=4)
            if best[0] >= 0.5:
                points, source, j = sub[key][best[1]]["points"], f"panel#{best[1]} IoU {best[0]:.2f}", best[1]
            else:
                points, ov = component_polygon(fg, lab, target)
                source, j = f"foreground component IoU {ov:.2f}", None
            if points is None:
                info["rejected"].append([key, round(sim, 3), "no module at the seed position"])
                continue
            n, _, centres = blotches(img, np.round(np.float32(points)).astype(np.int32), args.white, args.min_area)
            rel = relative(centres, points)
            same = sum(any(abs(u - a) < 0.08 and abs(v - b) < 0.08 for a, b in rel) for u, v in seed["rel"])
            if n < args.min_blotches or same < 2:
                info["rejected"].append([key, round(sim, 3), f"{source}; blotches {n}, at seed positions {same}"])
                continue
            reason = POOL["bright"][turn % len(POOL["bright"])]
            turn += 1
            new = {"label": "crack", "points": points, "reason": reason, "confidence": 0.9}
            if j is None:
                out[key].append(new)
            else:
                out[key][j] = new
            info["added"].append([key, round(sim, 3), source, f"blotches {n}, at seed positions {same}", Path(seed["key"]).stem])
            ir = key.replace("/EO/", "/IR/")
            for i, o in enumerate(out.get(ir, [])):
                if o["label"] == "hotspot":
                    o["label"], o["reason"] = "solar_panel", None
                    info["hotspots_dropped"].append([ir, i])

    if not args.no_snap:
        for key in eo_keys:
            idx = [i for i, o in enumerate(out[key]) if o["label"] == "crack"]
            if not idx:
                continue
            img = image(key)
            fg = (img.max(axis=2) > 12).astype(np.uint8)
            _, lab = cv2.connectedComponents(fg, connectivity=4)
            for i in idx:
                before = poly_mask(out[key][i]["points"], fg.shape)
                points, ov = component_polygon(fg, lab, before)
                if points is not None:
                    out[key][i]["points"] = points
                    info["snapped"].append([key, i, round(ov, 3), len(points)])

    # everything that is not a crack (old or new) or a dropped hotspot must be untouched
    dropped = {(k, i) for k, i in info["hotspots_dropped"]}
    for key in sub:
        for i, (a, b) in enumerate(zip(sub[key], out[key])):
            if a != b:
                assert b["label"] == "crack" or (key, i) in dropped, (key, i)
                if (key, i) in dropped:
                    assert a["points"] == b["points"]
        assert len(out[key]) - len(sub[key]) in (0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    check = subprocess.run([sys.executable, "-X", "utf8", str(CHECKER), "--check", str(args.out)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    info.update({"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                 "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), "official_check_exit": check.returncode,
                 "cracks": sum(o["label"] == "crack" for v in out.values() for o in v)})
    details = args.out.parent / "details"
    details.mkdir(exist_ok=True)
    (details / (args.out.stem + ".info.json")).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"seeds {len(seeds)} | added {len(info['added'])} | rejected {len(info['rejected'])} | snapped {len(info['snapped'])} | "
          f"IR hotspots dropped {len(info['hotspots_dropped'])} | cracks now {info['cracks']} | official check exit {check.returncode}")
    for row in info["added"]:
        print("   added   ", row)
    for row in info["rejected"][:60]:
        print("   rejected", row)
    print((check.stdout or "")[-260:])


if __name__ == "__main__":
    main()
