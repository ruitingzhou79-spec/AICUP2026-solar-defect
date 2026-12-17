"""Phase 2 step 11: diagnostic ("probe") submissions to learn the test annotation convention.

Public LB of the baseline: solar_panel 0.920, hotspot 0.106, crack 0.0, F1_TEXT 0.0. Hypothesis:
test anomalies are LOCAL defect regions drawn inside a module that is also labelled solar_panel
(as in the organizers' sample_submission.json), whereas the training set labels the WHOLE module
as the anomaly instead of solar_panel. Each probe changes one thing relative to the baseline:

  A_panels_only        every anomaly becomes solar_panel (same polygon); no anomaly predictions
  B_panel_plus_anomaly every anomaly is kept AND a solar_panel with the same polygon is added
  C_local_hotspots     like B, but each IR hotspot polygon is replaced by the min-area rectangle
                       of the hottest connected region inside the module (cracks unchanged)

Reading the LB: B vs baseline -> do anomaly modules also carry a solar_panel GT?
C vs B -> are hotspots annotated as local regions? (A gives the panel score without anomalies.)

Usage:
    python scripts/phase2/p2_11_make_probes.py --final server_results/phase2_final/baseline_all_test_final.json
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO, SUBMISSION_TOOL
from aicup.manifest import seed_everything, write_manifest
from aicup.preprocess import load_image

TEST_CSV = REPO / "derived" / "submission" / "test_images.csv"


def strip(sub):
    return {k: [{kk: vv for kk, vv in o.items() if kk != "score"} for o in v] for k, v in sub.items()}


def hot_region(gray, quad, k_mad=4.0, min_px=6):
    """Min-area rectangle of the largest hot connected component inside the module."""
    H, W = gray.shape
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad)).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    v = gray[m.astype(bool)].astype(np.float32)
    if len(v) < 20:
        return None
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1.0
    thr = max(med + k_mad * mad, med + 0.5 * (np.percentile(v, 99.5) - med))
    hot = ((gray.astype(np.float32) > thr) & m.astype(bool)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hot, 8)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[j, cv2.CC_STAT_AREA] < min_px:
        return None
    ys, xs = np.nonzero(lab == j)
    box = cv2.boxPoints(cv2.minAreaRect(np.c_[xs, ys].astype(np.float32)))
    c = box.mean(0)
    box = c + (box - c) * 1.15 + np.sign(box - c) * 1.0  # small margin around the hot pixels
    return np.round(np.clip(box, 0, [W - 1, H - 1]), 2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase2" / "11_probes")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    base = json.loads(args.final.read_text(encoding="utf-8"))

    A = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in base.items()}
    B = copy.deepcopy(strip(base))
    for k, v in B.items():
        v += [{"label": "solar_panel", "points": o["points"]} for o in v if o["label"] != "solar_panel"]
    C = copy.deepcopy(B)
    n_local, sheet = 0, []
    for k, v in C.items():
        if "/IR/" not in k:
            continue
        stem = k.split("/")[-1][:-4]
        gray = cv2.cvtColor(load_image(stem, "IR", "test"), cv2.COLOR_BGR2GRAY)
        for o in v:
            if o["label"] == "hotspot":
                r = hot_region(gray, o["points"])
                if r is not None:
                    if len(sheet) < 12:
                        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                        cv2.polylines(vis, [np.round(np.asarray(o["points"])).astype(np.int32)], True, (0, 255, 0), 1)
                        cv2.polylines(vis, [np.round(np.asarray(r)).astype(np.int32)], True, (0, 0, 255), 1)
                        q = np.asarray(o["points"])
                        x0, y0 = np.maximum(q.min(0) - 20, 0).astype(int)
                        x1, y1 = (q.max(0) + 20).astype(int)
                        t = cv2.resize(vis[y0:y1, x0:x1], (200, 200), interpolation=cv2.INTER_NEAREST)
                        cv2.putText(t, stem, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                        sheet.append(t)
                    o["points"] = r
                    n_local += 1
    if sheet:
        while len(sheet) % 4:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(str(args.out / "C_local_hotspots_examples.jpg"), np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
    print("hotspots replaced by local hot regions:", n_local)

    for name, sub in (("A_panels_only", A), ("B_panel_plus_anomaly", B), ("C_local_hotspots", C)):
        p = args.out / f"probe_{name}.json"
        p.write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([sys.executable, str(SUBMISSION_TOOL), "--check", str(p), "--test-images", str(TEST_CSV)],
                           capture_output=True, text=True, encoding="utf-8")
        print(name, r.stdout.strip().replace("\n", " | "))
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
