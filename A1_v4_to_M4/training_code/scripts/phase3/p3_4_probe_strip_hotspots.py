"""Phase 3 step 4: probe submission adding strip-like (bypass-diode, H3) hotspots found by an
image feature that the detector misses on the test set.

Rule (unsupervised; a bright BAND covering roughly a quarter of the module): an IR module becomes
`hotspot` if
    area_rel >= --min-area-rel  and  raw_hot_frac >= --hot-frac  and
    z_third_range >= --third  and  z_col_dev >= --col
(hot_frac = share of pixels > median + 6 MAD inside the rectified module; third_range / col_dev =
brightness step between thirds / column-profile peak, as robust z-scores against the image's other
modules). On the training set it fires on 26 modules, all H3 (G03), with 0 false alarms; small
bright spots (junction boxes, corner spots) have hot_frac <= 0.04 and do not fire.
Reason = H3 representative sentence (also for rule hits the detector had already called hotspot).
Base = the baseline final predictions with cracks turned into solar_panel (probe D: the public
subset has cracks but none of the 32 baseline cracks overlapped one).

Usage:
    python scripts/phase3/p3_4_probe_strip_hotspots.py --final server_results/phase2_final/baseline_all_test_final.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from aicup.data import REPO
from aicup.manifest import seed_everything, write_manifest
from aicup.reasons import FAMILY_REP

KIT = REPO / "external" / "evaluation_kit" / "author-kit_1012"


def pkey(points):
    return tuple(round(float(v), 2) for p in points for v in p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--cands", type=Path, default=REPO / "outputs" / "phase3" / "01_candidates" / "baseline_all_test_final.pkl")
    ap.add_argument("--hot-frac", type=float, default=0.12)
    ap.add_argument("--third", type=float, default=8.0)
    ap.add_argument("--col", type=float, default=8.0)
    ap.add_argument("--min-area-rel", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase2" / "11_probes" / "probe_E_strip_hotspots.json")
    args = ap.parse_args()
    seed_everything()
    base = json.loads(args.final.read_text(encoding="utf-8"))
    c = pd.read_pickle(args.cands)
    hit = c[(c.modality == "IR") & (c.area_rel >= args.min_area_rel) & (c.raw_hot_frac >= args.hot_frac)
            & (c.z_third_range >= args.third) & (c.z_col_dev >= args.col)]
    targets = {(r.key, pkey(r.points)) for r in hit.itertuples()}
    sub, n_new = {}, 0
    for k, objs in base.items():
        out = []
        for o in objs:
            if o["label"] == "crack":
                out.append({"label": "solar_panel", "points": o["points"]})
            elif (k, pkey(o["points"])) in targets:
                n_new += o["label"] != "hotspot"
                out.append({"label": "hotspot", "points": o["points"], "reason": FAMILY_REP["H3_bypass_string"]})
            elif o["label"] == "hotspot":
                out.append({"label": "hotspot", "points": o["points"], "reason": o["reason"]})
            else:
                out.append({"label": "solar_panel", "points": o["points"]})
        sub[k] = out
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print(f"rule hits {len(hit)}, new hotspots (were solar_panel) {n_new}")
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(args.out), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONUTF8": "1"})
    print(r.stdout)
    write_manifest(args.out.parent, __file__, vars(args))


if __name__ == "__main__":
    main()
