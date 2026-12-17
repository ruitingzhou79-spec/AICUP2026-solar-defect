"""Hit rate of pseudocolour modules as a function of the "break-like" score, calibrated on public pools.

On the test frames the PVF-10 class "break" fires on the sharp, cell-sized, saturated squares with a dark
outline and a halo (and on large saturated blobs); it is the only type whose share follows the measured
pool hit rates. Modules are binned by that score and a hit rate per bin is fitted so that each pool's
bin make-up reproduces its public hit rate (bounded least squares, leave-one-pool-out for stability).
Targets are the hit rates of the joint hotspot+panel fit (scripts/pvf10/public_two_channel.py).

    python scripts/pvf10/calibrate_break.py --types outputs/pvf10_types/v1/test_types.csv [--flat ..._flat.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_types import pools  # noqa: E402

TARGET = {"v4 originals": 0.33, "U  union add": 0.19, "E  plain, removed": 0.09, "B  strong dots": 0.25,
          "C  vote2 top-400": 0.17, "R  plain, removed": 0.07, "D  votes x dots": 0.37, "X  zero-vote/white": 0.16}


def read(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    classes = [c for c in rows[0] if c not in ("key", "object_index", "base_label")]
    return {(r["key"], int(r["object_index"])): {c: float(r[c]) for c in classes} for r in rows}, \
           {(r["key"], int(r["object_index"])): r["base_label"] for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--flat", type=Path, default=None, help="scores of the ramp-removed crops; the larger break score is used")
    ap.add_argument("--edges", type=float, nargs="+", default=[0.03, 0.1, 0.3, 0.7])
    args = ap.parse_args()
    prob, label = read(args.types)
    score = {k: v["break"] for k, v in prob.items()}
    if args.flat:
        flat, _ = read(args.flat)
        score = {k: max(v, flat[k]["break"]) for k, v in score.items()}
    edges = np.array(args.edges)
    nb = len(edges) + 1
    names = ["<%.2f" % edges[0]] + ["%.2f-%.2f" % (a, b) for a, b in zip(edges[:-1], edges[1:])] + [">=%.2f" % edges[-1]]

    def shares(items):
        b = np.digitize([score[x] for x in items if x in score], edges)
        return np.bincount(b, minlength=nb) / max(len(b), 1), len(b)

    pl = pools()
    print(f"{'pool':22s} {'n':>5s} {'target':>6s} | " + " ".join(f"{n:>10s}" for n in names))
    A, y, keep = [], [], []
    for name, (items, _, _) in pl.items():
        s, n = shares(items)
        t = TARGET.get(name)
        print(f"{name:22s} {n:5d} {('%.2f' % t) if t is not None else '   - ':>6s} | " + " ".join(f"{v:10.3f}" for v in s))
        if t is not None:
            A.append(s); y.append(t); keep.append(name)
    A, y = np.array(A), np.array(y)
    fit = lsq_linear(A, y, bounds=(0, 1))
    print("\nfitted hit rate per score bin:", {n: round(float(v), 2) for n, v in zip(names, fit.x)})
    print("reproduced:", np.round(A @ fit.x, 3).tolist(), "target:", y.tolist())
    print("leave-one-pool-out:")
    for i, name in enumerate(keep):
        m = np.arange(len(y)) != i
        f = lsq_linear(A[m], y[m], bounds=(0, 1))
        print(f"   without {name:20s} -> " + " ".join(f"{v:.2f}" for v in f.x) + f"   predicts {float(A[i] @ f.x):.3f} (target {y[i]:.2f})")
    hot = [k for k, v in label.items() if v == "hotspot"]
    cold = [k for k, v in label.items() if v != "hotspot"]
    bh = np.bincount(np.digitize([score[k] for k in hot], edges), minlength=nb)
    bc = np.bincount(np.digitize([score[k] for k in cold], edges), minlength=nb)
    print("\ncurrent pseudocolour hotspots per bin:", dict(zip(names, bh.tolist())), "expected true:", round(float(bh @ fit.x), 1))
    print("current pseudocolour panels   per bin:", dict(zip(names, bc.tolist())))


if __name__ == "__main__":
    main()
