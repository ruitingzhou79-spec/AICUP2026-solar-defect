"""One row per pseudocolour test module with every score we use, so candidates can be ranked without re-running a model.

Columns
    key, object_index      IR image key and the object's position in that image's list (same order in every file since M4)
    label_m7a, in_m4       label in the best uploaded file / was a hotspot in M4
    group                  ring | hi | mid | low  (m7a hotspots, see README)   back (M4 hotspot removed since m5b)   empty otherwise
    candidate              g1..g5: the untested / tested add-groups of 2026-11-16 (g1 measured ~0.1 right)
    ring, ring_u, ring_v   ring score and its position inside the module box (0..1; u = 1 is the right edge)
    p_*                    the ten PVF-10 fault-type probabilities (p_break is the one that carries signal)
    pools                  earlier probe pools the module belonged to (needs the old probe files; empty in the package copy)

    python scripts/handoff/module_table.py --out scores/module_table.csv --anomalies scores/m7a_anomalies.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs/ir_hotspot/probe_pseudo_pools_20261112"
POOL_FILES = {
    "v4": ROOT / "outputs/ir_hotspot/probe_text_20261112/submission_v4_text_cue.json",
    "union": P / "submission_v4_plus_union.json", "union_rm_plain": P / "submission_union_remove_plain.json",
    "union_doh": P / "submission_union_add_doh.json", "union_vote2": P / "submission_union_add_vote2top.json",
    "m1": P / "submission_union_E_B.json", "m2": P / "submission_M2_best_0.7199370.json", "m3": P / "submission_M3_best_0.7375146.json",
}


def hot(sub) -> set:
    return {(k, i) for k, v in sub.items() if "/IR/" in k for i, o in enumerate(v) if o["label"] == "hotspot"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", type=Path, default=ROOT / "outputs/crack_20261115/submission_m7a_crack_scene.json")
    ap.add_argument("--m4", type=Path, default=P / "submission_M4_best_0.7399528.json")
    ap.add_argument("--types", type=Path, default=ROOT / "outputs/pvf10_types/v1/test_types.csv")
    ap.add_argument("--ring", type=Path, default=ROOT / "outputs/hotspot_20261115/ring/test_ring_score.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--anomalies", type=Path, default=None)
    args = ap.parse_args()
    best = json.loads(args.best.read_text(encoding="utf-8"))
    m4 = hot(json.loads(args.m4.read_text(encoding="utf-8")))
    with args.types.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    classes = [c for c in rows[0] if c not in ("key", "object_index", "base_label")]
    ring = {}
    with args.ring.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ring[(r["key"], int(r["object_index"]))] = (float(r["ring"]), float(r["x"]), float(r["y"]))
    pools = {}
    if all(p.is_file() for p in POOL_FILES.values()):
        h = {n: hot(json.loads(p.read_text(encoding="utf-8"))) for n, p in POOL_FILES.items()}
        pools = {"v4": h["v4"], "U": h["union"] - h["v4"], "E": h["union"] - h["union_rm_plain"], "B": h["union_doh"] - h["union"],
                 "C": h["union_vote2"] - h["union"], "R": h["m1"] - h["m2"], "D": h["m3"] - h["m2"], "X": h["m3"] - m4}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = []
    for r in rows:
        key, i = r["key"], int(r["object_index"])
        o = best[key][i]
        p = np.float32(o["points"])
        x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
        s, x, y = ring.get((key, i), (0.0, -1.0, -1.0))
        u = (x - x0) / max(x1 - x0, 1.0) if x >= 0 else -1.0
        v = (y - y0) / max(y1 - y0, 1.0) if y >= 0 else -1.0
        pr = {c: float(r[c]) for c in classes}
        was = (key, i) in m4
        group = cand = ""
        if o["label"] == "hotspot":
            group = "ring" if (s >= 12 and u >= 0.8) else "hi" if pr["break"] >= 0.7 else "mid" if pr["break"] >= 0.3 else "low"
        elif was:
            group = "back"
            cand = "g2" if pr["break"] >= 0.06 else "g4" if pr["break"] >= 0.04 else ""
        else:
            cand = ("g1" if 0.1 <= pr["break"] < 0.3 else "g3" if 0.07 <= pr["break"] < 0.1
                    else "g5" if pr["break"] < 0.07 and pr["hot_cell"] >= 0.5 else "")
        table.append([key, i, o["label"], int(was), group, cand, round(s, 2), round(float(u), 3), round(float(v), 3)]
                     + [r[c] for c in classes] + ["+".join(n for n, members in pools.items() if (key, i) in members)])
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "object_index", "label_m7a", "in_m4", "group", "candidate", "ring", "ring_u", "ring_v"] + [f"p_{c}" for c in classes] + ["pools"])
        w.writerows(table)
    count = {}
    for t in table:
        count[t[4] or "-"] = count.get(t[4] or "-", 0) + 1
    print(f"{len(table)} modules -> {args.out} | groups {count} | pool columns {'filled' if pools else 'empty (old probe files not present)'}")
    if args.anomalies:
        gmap = {(t[0], t[1]): t[4] for t in table}
        with args.anomalies.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key", "object_index", "label", "domain", "group", "reason"])
            for key in sorted(best):
                for i, o in enumerate(best[key]):
                    if o["label"] != "solar_panel":
                        dom = "EO" if "/EO/" in key else ("pseudo" if (key, i) in gmap else "gray")
                        w.writerow([key, i, o["label"], dom, gmap.get((key, i), ""), o.get("reason") or ""])
        print(f"anomaly list -> {args.anomalies}")


if __name__ == "__main__":
    main()
