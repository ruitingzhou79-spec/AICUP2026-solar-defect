"""P(break) of the PVF-10 fault-type classifier as a one-score table for scripts/tile_cls/make_candidates.py.

    python scripts/pvf10/break_scores.py --types outputs/pvf10_types/v1/test_types.csv --out test_break_scores.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--column", default="break")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.types.open(encoding="utf-8") as f, args.out.open("w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["key", "object_index", "domain", "base_label", "score"])
        n = 0
        for r in csv.DictReader(f):
            w.writerow([r["key"], r["object_index"], "pseudo", r["base_label"], r[args.column]])
            n += 1
    print(f"{n} modules -> {args.out}")


if __name__ == "__main__":
    main()
