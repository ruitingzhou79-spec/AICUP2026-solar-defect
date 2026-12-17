"""List the modules a submission leaves as solar_panel although they show a ring-square on the module's right edge.

Right edge only: in the pseudocolour frames the confirmed ring-squares sit in the right fifth of the module
(the low long edge of the tilted module), while ring responses in the left corners recur on most modules of a
frame and are structural (frame/junction corners).

    python scripts/hotspot/ring_candidates.py --input m5b.json --ring ring/test_ring_score.csv --out list.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--ring", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-ring", type=float, default=12.0)
    ap.add_argument("--min-u", type=float, default=0.8, help="ring centre must be at least this far to the right (0..1)")
    args = ap.parse_args()
    sub = json.loads(args.input.read_text(encoding="utf-8"))
    picked, seen = [], {"hotspot": 0, "solar_panel": 0}
    with args.ring.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            score = float(r["ring"])
            if score < args.min_ring:
                continue
            key, i = r["key"], int(r["object_index"])
            pts = np.float32(sub[key][i]["points"])
            x0, x1 = pts[:, 0].min(), pts[:, 0].max()
            if (float(r["x"]) - x0) / (x1 - x0) < args.min_u:
                continue
            seen[sub[key][i]["label"]] = seen.get(sub[key][i]["label"], 0) + 1
            if sub[key][i]["label"] == "solar_panel":
                picked.append((key, i, score))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "object_index", "ring"])
        w.writerows(sorted(picked))
    print(f"right-edge ring >= {args.min_ring}: already hotspot {seen['hotspot']}, still solar_panel {len(picked)} -> {args.out}")


if __name__ == "__main__":
    main()
