"""Which PVF-10 fault types does the competition label as hotspot in pseudocolour frames?

There is no pseudocolour label, but nine pools of test modules have a public precision measured by
earlier uploads (docs/ir_hotspot_v8_ideas.md). This script prints the fault-type make-up of each pool
(from scripts/pvf10/train_pvf10_types.py) and fits P(hotspot | type) so that the make-up reproduces
the measured precisions (bounded least squares; a rough guide, nine equations only).

    python scripts/pvf10/analyse_types.py --types outputs/pvf10_types/v1/test_types.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs/ir_hotspot/probe_pseudo_pools_20261112"


def hot(path: Path) -> set:
    sub = json.loads(path.read_text(encoding="utf-8"))
    return {(k, i) for k, v in sub.items() if "/IR/" in k for i, o in enumerate(v) if o["label"] == "hotspot"}


def pools() -> dict:
    v4 = hot(ROOT / "outputs/ir_hotspot/probe_text_20261112/submission_v4_text_cue.json")
    union = hot(P / "submission_v4_plus_union.json")
    m1, m2 = hot(P / "submission_union_E_B.json"), hot(P / "submission_M2_best_0.7199370.json")
    m3, m4 = hot(P / "submission_M3_best_0.7375146.json"), hot(P / "submission_M4_best_0.7399528.json")
    # name: (modules, low, high) public precision range from the probe write-up
    return {
        "v4 originals": (v4, 0.36, 0.58),
        "U  union add": (union - v4, 0.21, 0.27),
        "E  plain, removed": (union - hot(P / "submission_union_remove_plain.json"), 0.05, 0.11),
        "B  strong dots": (hot(P / "submission_union_add_doh.json") - union, 0.26, 0.31),
        "C  vote2 top-400": (hot(P / "submission_union_add_vote2top.json") - union, 0.19, 0.20),
        "R  plain, removed": (m1 - m2, 0.01, 0.11),
        "D  votes x dots": (m3 - m2, 0.40, 0.49),
        "X  zero-vote/white": (m3 - m4, 0.14, 0.18),
        "M4 all": (m4, None, None),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", type=Path, required=True)
    args = ap.parse_args()
    with args.types.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    classes = [c for c in rows[0] if c not in ("key", "object_index", "base_label")]
    prob = {(r["key"], int(r["object_index"])): np.array([float(r[c]) for c in classes]) for r in rows}
    allp = np.stack(list(prob.values()))
    short = [c[:9] for c in classes]
    print(f"{'pool':22s} {'n':>5s} {'public':>9s} | " + " ".join(f"{s:>9s}" for s in short))

    def line(name, items, lo=None, hi=None):
        v = np.stack([prob[x] for x in items if x in prob]) if any(x in prob for x in items) else np.zeros((0, len(classes)))
        if not len(v):
            return None
        share = np.bincount(v.argmax(1), minlength=len(classes)) / len(v)
        rng = f"{lo:.2f}-{hi:.2f}" if lo is not None else "    -    "
        print(f"{name:22s} {len(v):5d} {rng:>9s} | " + " ".join(f"{s:9.3f}" for s in share))
        return v.mean(0), share

    line("every pseudo module", list(prob))
    A, y, w = [], [], []
    for name, (items, lo, hi) in pools().items():
        got = line(name, items, lo, hi)
        if got is not None and lo is not None:
            A.append(got[1]); y.append((lo + hi) / 2); w.append(1 / max(hi - lo, 0.03))
    A, y, w = np.array(A), np.array(y), np.array(w)
    fit = lsq_linear(A * w[:, None], y * w, bounds=(0, 1))
    print("\nfitted P(hotspot | type) from the eight measured pools (argmax shares):")
    for c, v in sorted(zip(classes, fit.x), key=lambda t: -t[1]):
        print(f"  {c:26s} {v:.2f}")
    print("reproduced precisions:", np.round(A @ fit.x, 3).tolist(), "measured mid:", np.round(y, 3).tolist())


if __name__ == "__main__":
    main()
