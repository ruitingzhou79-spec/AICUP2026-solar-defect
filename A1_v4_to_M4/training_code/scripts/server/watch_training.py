"""Compact per-epoch view of an Ultralytics run: one line per epoch from results.csv.

Shows progress, elapsed time / ETA, the best epoch so far (mask mAP50-95) and, for the last
--last epochs: train losses and validation mask precision / recall / mAP.

Usage (from the project root; refresh every minute with `watch`):
    python scripts/server/watch_training.py                    # most recently updated run
    python scripts/server/watch_training.py --name baseline_f0
    watch -n 60 python scripts/server/watch_training.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

COLS = [  # (results.csv column, header, format)
    ("train/box_loss", "box", "{:.3f}"),
    ("train/seg_loss", "seg", "{:.3f}"),
    ("train/cls_loss", "cls", "{:.3f}"),
    ("metrics/precision(M)", "P(M)", "{:.3f}"),
    ("metrics/recall(M)", "R(M)", "{:.3f}"),
    ("metrics/mAP50(M)", "mAP50(M)", "{:.3f}"),
    ("metrics/mAP50-95(M)", "mAP50-95(M)", "{:.3f}"),
    ("val/seg_loss", "val_seg", "{:.3f}"),
]


def fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/phase2"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--last", type=int, default=15)
    args = ap.parse_args()

    if args.name:
        run = args.runs_dir / args.name
    else:
        cands = [p.parent for p in args.runs_dir.glob("*/results.csv")]
        if not cands:
            print(f"no results.csv under {args.runs_dir} yet (first epoch not finished?)")
            return
        run = max(cands, key=lambda p: (p / "results.csv").stat().st_mtime)
    with open(run / "results.csv", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        print(f"{run}: results.csv is empty")
        return

    total = None
    args_yaml = run / "args.yaml"
    if args_yaml.exists():
        for line in args_yaml.read_text().splitlines():
            if line.startswith("epochs:"):
                total = int(line.split(":")[1])
    done = int(float(rows[-1]["epoch"]))
    head = f"{run.name}: epoch {done}/{total or '?'}"
    if "time" in rows[-1]:
        el = float(rows[-1]["time"])
        head += f" | elapsed {fmt_time(el)}"
        if total:
            head += f" | ETA {fmt_time(el / done * (total - done))} (early stop may end sooner)"
    key = "metrics/mAP50-95(M)"
    best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
    head += f"\nbest so far: epoch {int(float(best['epoch']))}  mask mAP50-95 {float(best[key]):.3f}  mAP50 {float(best['metrics/mAP50(M)']):.3f}"
    print(head)
    cols = [c for c in COLS if c[0] in rows[0]]
    print(f"{'ep':>4} " + " ".join(f"{h:>11}" for _, h, _ in cols))
    for r in rows[-args.last:]:
        mark = " *" if r is best else ""
        print(f"{int(float(r['epoch'])):>4} " + " ".join(f"{fm.format(float(r[c])):>11}" for c, _, fm in cols) + mark)


if __name__ == "__main__":
    main()
