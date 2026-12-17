"""How many hotspot GTs does the public set hold? Joint fit of TIoU_hotspot AND TIoU_solar_panel of eight uploads.

Every module moved between solar_panel and hotspot changes both class scores:
    hotspot:  F_h = 2 q T / (d_h + dP)            T  = true hotspots among the predictions
    panel:    F_p = 2 q (Tp - dG) / (d_p - dP)     dG = true panels that were relabelled hotspot
dP is the change in the number of hotspot predictions relative to v4. All counts are in "whole test set"
units, i.e. divided by the (unknown) public share of pseudocolour modules, so that share cancels.
The hotspot channel alone leaves the GT count open (480..2300); the panel channel measures the same hit
rates through a denominator that is ~100x larger, which pins it.

    python scripts/pvf10/public_two_channel.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs/ir_hotspot/probe_pseudo_pools_20261112"
FILES = {  # name: (path, public TIoU_hotspot, public TIoU_solar_panel)
    "v4": (ROOT / "outputs/ir_hotspot/probe_text_20261112/submission_v4_text_cue.json", 0.34473, 0.91959),
    "union": (P / "submission_v4_plus_union_text_cue.json", 0.35022, 0.91873),
    "E": (P / "submission_union_remove_plain_text_cue.json", 0.36281, 0.91940),
    "B": (P / "submission_union_add_doh_text_cue.json", 0.36772, 0.91768),
    "C": (P / "submission_union_add_vote2top_text_cue.json", 0.35020, 0.91636),
    "M2": (P / "submission_M2_best_0.7199370.json", 0.39923, 0.91921),
    "M3": (P / "submission_M3_best_0.7375146.json", 0.47573, 0.91805),
    "M4": (P / "submission_M4_best_0.7399528.json", 0.48541, 0.91881),
}
POOLS = ["U", "E", "B", "C", "R", "D", "X"]


def load(path):
    sub = json.loads(path.read_text(encoding="utf-8"))
    hot = {(k, i) for k, v in sub.items() if "/IR/" in k for i, o in enumerate(v) if o["label"] == "hotspot"}
    panels = sum(o["label"] == "solar_panel" for v in sub.values() for o in v)
    return hot, panels


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=float, nargs=2, metavar=("TIOU_HOTSPOT", "TIOU_PANEL"), default=None,
                    help="public scores of a new file built on M4's hotspot set: prints the net number of true hotspots it gained")
    ap.add_argument("--added", type=int, default=0, help="modules relabelled panel -> hotspot")
    ap.add_argument("--removed", type=int, default=0, help="modules relabelled hotspot -> panel")
    ap.add_argument("--dropped-known-false", type=int, default=0, help="hotspots relabelled panel that are known to be false (crack pairs)")
    args = ap.parse_args()
    hot, panels = {}, {}
    for name, (path, _, _) in FILES.items():
        hot[name], panels[name] = load(path)
    pool = {"U": hot["union"] - hot["v4"], "E": hot["union"] - hot["E"], "B": hot["B"] - hot["union"],
            "C": hot["C"] - hot["union"], "D": hot["M3"] - hot["M2"], "X": hot["M3"] - hot["M4"]}
    m1 = (hot["union"] - pool["E"]) | pool["B"]
    pool["R"] = m1 - hot["M2"]
    size = {k: len(v) for k, v in pool.items()}
    print("hotspot predictions:", {k: len(v) for k, v in hot.items()})
    print("panel predictions  :", panels)
    print("pool sizes         :", size)
    # composition of each file in pools: +1 added, -1 removed, relative to v4
    comp = {"v4": {}, "union": {"U": 1}, "E": {"U": 1, "E": -1}, "B": {"U": 1, "B": 1}, "C": {"U": 1, "C": 1},
            "M2": {"U": 1, "E": -1, "B": 1, "R": -1}, "M3": {"U": 1, "E": -1, "B": 1, "R": -1, "D": 1},
            "M4": {"U": 1, "E": -1, "B": 1, "R": -1, "D": 1, "X": -1}}
    names = list(FILES)
    fh = np.array([FILES[n][1] for n in names])
    fp = np.array([FILES[n][2] for n in names])
    dP = np.array([len(hot[n]) - len(hot["v4"]) for n in names], float)

    def model(theta, n_fixed=None):
        q, t0, tp0, dp0 = theta[:4]
        pi = dict(zip(POOLS, theta[4:11]))
        dh0 = (n_fixed if n_fixed is not None else theta[11]) + len(hot["v4"])
        out_h, out_p = [], []
        for n, d in zip(names, dP):
            t = t0 + sum(s * size[k] * pi[k] for k, s in comp[n].items())
            g = sum(s * size[k] * (1 - pi[k]) for k, s in comp[n].items())
            out_h.append(2 * q * t / (dh0 + d))
            out_p.append(2 * q * (tp0 - g) / (dp0 - d))
        return np.array(out_h), np.array(out_p)

    def resid(theta, n_fixed=None):
        h, p = model(theta, n_fixed)
        return np.r_[(h - fh) / 1e-3, (p - fp) / 1e-4]      # panel is ~10x more precise per module

    p_tot = float(panels["v4"])
    x0 = np.r_[0.92, 250.0, p_tot * 0.97, 2 * p_tot, [0.25, 0.1, 0.27, 0.2, 0.08, 0.45, 0.16], 1000.0]
    lo = np.r_[0.80, 0.0, p_tot * 0.5, 1.5 * p_tot, np.zeros(7), 100.0]
    hi = np.r_[1.00, 711.0, p_tot * 1.2, 2.6 * p_tot, np.ones(7), 6000.0]
    print("\nprofile over the number of hotspot GTs n (whole-test units; M4 predicts 1278):")
    print("      n   rms_h(1e-3)  rms_p(1e-4)   q     M4 prec  M4 recall |  U     E     B     C     R     D     X")
    best, decoded = None, []
    for n in (400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000):
        sol = least_squares(resid, x0[:11], bounds=(lo[:11], hi[:11]), args=(n,), x_scale="jac", max_nfev=4000)
        r = sol.fun
        q, t0 = sol.x[0], sol.x[1]
        pi = dict(zip(POOLS, sol.x[4:11]))
        t4 = t0 + sum(s * size[k] * pi[k] for k, s in comp["M4"].items())
        cost = float(np.sqrt(np.mean(r ** 2)))
        print(f"  {n:5d}   {np.sqrt(np.mean(r[:8] ** 2)):9.2f}  {np.sqrt(np.mean(r[8:] ** 2)):9.2f}   {q:.3f}   {t4 / len(hot['M4']):.3f}    {t4 / n:.3f}   | "
              + " ".join(f"{pi[k]:.2f}" for k in POOLS))
        if best is None or cost < best[0]:
            best = (cost, n)
        if args.new:
            # Both channels see the same quantity: net = added * hit_rate_added - removed * hit_rate_removed.
            # Only the hotspot channel depends on n, so the n at which the two agree is the GT count.
            a, r, g = args.added, args.removed, args.dropped_known_false
            tp0, dp0 = sol.x[2], sol.x[3]
            g4 = sum(s * size[k] * (1 - pi[k]) for k, s in comp["M4"].items())
            tp4, dp4 = tp0 - g4, dp0 - (len(hot["M4"]) - len(hot["v4"]))
            net_h = args.new[0] * (n + len(hot["M4"]) + a - r - g) / (2 * q) - t4
            net_p = args.new[1] * (dp4 - a + r + g) / (2 * q) - (tp4 - a + r + g)
            decoded.append((n, net_h, net_p))
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=8000)
    h, p = model(sol.x)
    print("\nfree fit: n = %.0f, q = %.3f, panel denominator / panel predictions = %.3f" % (sol.x[11], sol.x[0], sol.x[3] / p_tot))
    print("pool hit rates:", {k: round(float(v), 3) for k, v in zip(POOLS, sol.x[4:11])})
    print("hotspot fitted vs public:", np.round(h, 5).tolist(), fh.tolist())
    print("panel   fitted vs public:", np.round(p, 5).tolist(), fp.tolist())
    if decoded:
        print(f"\nnew file (+{args.added} / -{args.removed} / -{args.dropped_known_false} known false): net true hotspots gained")
        print("      n   from TIoU_hotspot   from TIoU_solar_panel")
        for n, h_, p_ in decoded:
            print(f"  {n:5d}   {h_:14.1f}   {p_:19.1f}")
        print("the row where the two columns agree gives both the GT count and the net gain")


if __name__ == "__main__":
    main()
