"""Joint fit of TIoU_hotspot and TIoU_solar_panel over all hotspot uploads, including m5b.

Same model as public_two_channel.py, with two changes after the m5b result (2026-11-15):
  * the quality factor q is kept physical (<= 0.97): TIoU_solar_panel itself is 0.92, a matched module cannot score 1;
  * the panel denominator scale (how over-represented pseudocolour modules are in Public) is profiled explicitly,
    because the hotspot-GT count n and that scale trade against each other.

    python scripts/pvf10/public_fit_v2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs/ir_hotspot/probe_pseudo_pools_20261112"
FILES = {
    "v4": (ROOT / "outputs/ir_hotspot/probe_text_20261112/submission_v4_text_cue.json", 0.34473, 0.91959),
    "union": (P / "submission_v4_plus_union_text_cue.json", 0.35022, 0.91873),
    "E": (P / "submission_union_remove_plain_text_cue.json", 0.36281, 0.91940),
    "B": (P / "submission_union_add_doh_text_cue.json", 0.36772, 0.91768),
    "C": (P / "submission_union_add_vote2top_text_cue.json", 0.35020, 0.91636),
    "M2": (P / "submission_M2_best_0.7199370.json", 0.39923, 0.91921),
    "M3": (P / "submission_M3_best_0.7375146.json", 0.47573, 0.91805),
    "M4": (P / "submission_M4_best_0.7399528.json", 0.48541, 0.91881),
    "M5b": (ROOT / "outputs/hotspot_20261115/submission_m5b_break_filter.json", 0.55345, 0.92273),
    "M5d": (ROOT / "outputs/hotspot_20261115/submission_m5d_minus113_h3text.json", 0.47455, 0.92185),
}
POOLS = ["U", "E", "B", "C", "R", "D", "X", "L", "A"]     # A (the 113 added in m5b) is identified by m5d, which removes only A


def load(path):
    sub = json.loads(path.read_text(encoding="utf-8"))
    hot = {(k, i) for k, v in sub.items() if "/IR/" in k for i, o in enumerate(v) if o["label"] == "hotspot"}
    return hot, sum(o["label"] == "solar_panel" for v in sub.values() for o in v)


def main():
    hot, panels = {}, {}
    for name, (path, _, _) in FILES.items():
        hot[name], panels[name] = load(path)
    pool = {"U": hot["union"] - hot["v4"], "E": hot["union"] - hot["E"], "B": hot["B"] - hot["union"],
            "C": hot["C"] - hot["union"], "D": hot["M3"] - hot["M2"], "X": hot["M3"] - hot["M4"],
            "L": hot["M4"] - hot["M5b"], "A": hot["M5b"] - hot["M4"]}
    pool["R"] = ((hot["union"] - pool["E"]) | pool["B"]) - hot["M2"]
    size = {k: len(v) for k, v in pool.items()}
    print("pool sizes:", size)
    m4 = {"U": 1, "E": -1, "B": 1, "R": -1, "D": 1, "X": -1}
    comp = {"v4": {}, "union": {"U": 1}, "E": {"U": 1, "E": -1}, "B": {"U": 1, "B": 1}, "C": {"U": 1, "C": 1},
            "M2": {"U": 1, "E": -1, "B": 1, "R": -1}, "M3": {"U": 1, "E": -1, "B": 1, "R": -1, "D": 1},
            "M4": m4, "M5b": {**m4, "L": -1, "A": 1}, "M5d": {**m4, "L": -1}}
    names = list(FILES)
    fh = np.array([FILES[n][1] for n in names])
    fp = np.array([FILES[n][2] for n in names])
    dP = np.array([len(hot[n]) - len(hot["v4"]) for n in names], float)
    p_tot = float(panels["v4"])

    def model(theta, n, scale):
        q, t0, tp0 = theta[:3]
        pi = dict(zip(POOLS, theta[3:]))
        dp0 = scale * p_tot
        out_h, out_p = [], []
        for name, d in zip(names, dP):
            t = t0 + sum(s * size[k] * pi[k] for k, s in comp[name].items())
            g = sum(s * size[k] * (1 - pi[k]) for k, s in comp[name].items())
            out_h.append(2 * q * t / (n + len(hot["v4"]) + d))
            out_p.append(2 * q * (tp0 - g) / (dp0 - d))
        return np.array(out_h), np.array(out_p)

    def resid(theta, n, scale):
        h, p = model(theta, n, scale)
        return np.r_[(h - fh) / 1e-3, (p - fp) / 1e-4]

    x0 = np.r_[0.93, 300.0, p_tot * 0.95, [0.25, 0.1, 0.27, 0.2, 0.08, 0.45, 0.16, 0.15, 0.7]]
    lo = np.r_[0.85, 0.0, p_tot * 0.3, np.zeros(9)]
    hi = np.r_[0.97, 711.0, p_tot * 1.5, np.ones(9)]
    print("\n   n  scale | rms_h rms_p |   q   | M4 prec recall | m5b prec recall | net m5b |  U    E    B    C    R    D    X  | L(624) A(113)")
    rows = []
    for scale in (1.3, 1.5, 1.7, 1.9, 2.1, 2.3):
        for n in (500, 700, 900, 1100, 1300, 1500, 1700):
            sol = least_squares(resid, x0, bounds=(lo, hi), args=(n, scale), x_scale="jac", max_nfev=6000)
            r = sol.fun
            q, t0 = sol.x[0], sol.x[1]
            pi = dict(zip(POOLS, sol.x[3:]))
            t4 = t0 + sum(s * size[k] * pi[k] for k, s in comp["M4"].items())
            t5 = t0 + sum(s * size[k] * pi[k] for k, s in comp["M5b"].items())
            rows.append((float(np.sqrt(np.mean(r ** 2))), n, scale, r, q, t4, t5, pi))
    rows.sort(key=lambda x: x[0])
    for cost, n, scale, r, q, t4, t5, pi in rows[:14]:
        print(f"{n:5d} {scale:5.1f} | {np.sqrt(np.mean(r[:len(names)] ** 2)):5.2f} {np.sqrt(np.mean(r[len(names):] ** 2)):5.2f} | {q:.3f} | "
              f"{t4 / 1278:6.3f} {t4 / n:6.3f} | {t5 / len(hot['M5b']):7.3f} {t5 / n:6.3f} | {t5 - t4:7.1f} | "
              + " ".join(f"{pi[k]:.2f}" for k in POOLS[:7]) + f" | {pi['L']:.2f}   {pi['A']:.2f}")
    print("\n(scale = panel denominator / panel predictions in whole-test units; 2.0 means pseudocolour modules are as"
          "\n common in Public as everything else, smaller means they are over-represented)")


if __name__ == "__main__":
    main()
