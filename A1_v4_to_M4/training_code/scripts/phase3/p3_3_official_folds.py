"""Phase 3 step 3: CV folds from the OFFICIAL train groups (supplement train_groups.csv).

The official groups are continuous shooting sessions; the test set comes from other sessions, and
each cause family lives almost entirely in one session (G04: C1/H1/H4, G01: C2, G02: H2, G03: H3).
Folds therefore hold out whole official groups (decided 2026-10-23):
    0: G04   1: G01   2: G02   3: G03+G10+G07   4: G11+G12+G09+G05+G08+G06
Adds/overwrites the columns `official_group` and `fold_group` in train_pair_groups.csv (other
columns untouched) and prints the per-fold family counts. Use with --fold-col fold_group.

Usage:
    python scripts/phase3/p3_3_official_folds.py [--groups external/supplement/SolarDefectDataset_supplement/train_groups.csv]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase0"))

import pandas as pd

from aicup.data import REPO
from aicup.labels import clean_shapes
from aicup.manifest import seed_everything, write_manifest

FOLDS = {"G04": 0, "G01": 1, "G02": 2, "G03": 3, "G10": 3, "G07": 3,
         "G11": 4, "G12": 4, "G09": 4, "G05": 4, "G08": 4, "G06": 4}
PAIRS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=Path, default=REPO / "external" / "supplement" / "SolarDefectDataset_supplement" / "train_groups.csv")
    args = ap.parse_args()
    seed_everything()
    from p0_5_reasons import family_of

    off = pd.read_csv(args.groups).set_index("frame_id")["group"]
    df = pd.read_csv(PAIRS, dtype=str)
    df["official_group"] = df["stem"].map(off)
    assert df["official_group"].notna().all(), "stems missing from train_groups.csv"
    unknown = set(df["official_group"]) - set(FOLDS)
    assert not unknown, f"official groups without a fold: {unknown}"
    df["fold_group"] = df["official_group"].map(FOLDS).astype(int).astype(str)
    df.to_csv(PAIRS, index=False)

    summary = {}
    for k, sub in df.groupby("fold_group"):
        fam = collections.Counter()
        for s in sub["stem"]:
            for m in ("EO", "IR"):
                for o in clean_shapes(s, m):
                    if o["label"] != "solar_panel":
                        fam[family_of(o["label"], o.get("reason"))] += 1
        summary[k] = {"groups": sorted(sub["official_group"].unique()), "frames": len(sub), "families": dict(fam)}
    print(json.dumps(summary, indent=1))
    (PAIRS.parent / "fold_group_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_manifest(PAIRS.parent, __file__, vars(args))


if __name__ == "__main__":
    main()
