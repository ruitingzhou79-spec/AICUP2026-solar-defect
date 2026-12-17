"""Phase 2 step 8: evaluate post-processing on the CV predictions, leave-one-fold-out.

For fold k, everything that is fitted (score thresholds, quad margins) comes from the other
folds only. Variants are cumulative:
    V0 raw            thresholds only
    V1 +nms           same-class NMS on quad IoU > 0.5
    V2 +cross         one label per module (keep the higher score)
    V3 +margin        outward offset of each quad by a margin fitted per modality x size bin
                      (grid search maximising mean TIoU_r + TIoU_p of matched pairs)
    V4-V7             combinations without cross-class suppression, with 'keep the anomaly'
                      suppression, and with half margins (see VARIANTS)
Writes outputs/phase2/08_postprocess/<name>/{cv_table.md, results.json, postprocess.json}
(postprocess.json = thresholds + margins fitted on all folds, for the test set).

Usage:
    python scripts/phase2/p2_8_postprocess_cv.py --preds-dir server_results/phase2_baseline/outputs/phase2/preds --name baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aicup.data import IMG_SIZE, REPO
from aicup.evaluate import EvalConfig, aggregate, match_all
from aicup.geometry import iou, to_polygon
from aicup.labels import gt_dict
from aicup.manifest import SEED, seed_everything, write_manifest
from aicup.postprocess import SIZE_EDGES, apply_margins, cross_class, nms_same_class, offset_quad, size_bin

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"
GRID = np.round(np.arange(-1.0, 4.01, 0.25), 2)
NB = len(SIZE_EDGES) + 1


def pair_score(d_pts, g, margin, w, h):
    d = to_polygon(offset_quad(d_pts, margin, w, h))
    inter = d.intersection(g).area
    union = d.area + g.area - inter
    if union <= 0 or inter / union <= 0.5:
        return 0.0
    f = lambda x: 1.0 if x <= 0.01 else 1.0 - x
    tr = inter * f((g.area - inter) / g.area) / union
    return tr + inter / union  # TIoU_p ~ IoU when the quad does not cover other GTs


def collect_pairs(preds, gts, max_per_bin, rng):
    """Matched (pred, GT) pairs of the same class, IoU > 0.5, per (modality, size bin)."""
    pairs = {}
    for key, g in gts.items():
        mod = key.split("/")[1]
        gp = [(o["label"], to_polygon(o["points"])) for o in g]
        for o in preds.get(key, []):
            if o.get("score", 1) < 0.25:
                continue
            d = to_polygon(o["points"])
            best = max(((iou(d, p), p) for l, p in gp if l == o["label"]), default=(0, None), key=lambda t: t[0])
            if best[0] > 0.5:
                pairs.setdefault((mod, size_bin(o["points"])), []).append((o["points"], best[1]))
    for k, v in pairs.items():
        if len(v) > max_per_bin:
            pairs[k] = [v[i] for i in rng.choice(len(v), max_per_bin, replace=False)]
    return pairs


def grid_scores(pairs):
    """{(mod, bin): array over GRID of summed pair scores}"""
    out = {}
    for (mod, b), v in pairs.items():
        W, H = IMG_SIZE[mod]
        out[(mod, b)] = np.array([sum(pair_score(p, g, m, W, H) for p, g in v) for m in GRID])
    return out


def margins_from(score_tables):
    tot = {}
    for t in score_tables:
        for k, v in t.items():
            tot[k] = tot.get(k, 0) + v
    return {mod: [float(GRID[int(np.argmax(tot[(mod, b)]))]) if (mod, b) in tot else 0.0 for b in range(NB)] for mod in ("EO", "IR")}


def postprocess(preds, thr, steps, margins=None):
    """steps: 'nms', 'cross' (keep higher score), 'cross_anom' (always keep the anomaly),
    'margin' (fitted margins), 'margin_half' (half of them)."""
    out = {}
    for key, objs in preds.items():
        mod = key.split("/")[1]
        W, H = IMG_SIZE[mod]
        o = [x for x in objs if x.get("score", 1) >= thr.get(x["label"], 0)]
        if "nms" in steps:
            o = nms_same_class(o)
        if "cross" in steps:
            o = cross_class(o, "score")
        if "cross_anom" in steps:
            o = cross_class(o, "anomaly", anomaly_min=0.0)
        if margins and ("margin" in steps or "margin_half" in steps):
            f = 0.5 if "margin_half" in steps else 1.0
            o = apply_margins(o, mod, {m: [f * x for x in v] for m, v in margins.items()}, W, H)
        out[key] = o
    return out


VARIANTS = {
    "V0 raw": [], "V1 +nms": ["nms"], "V2 +nms+cross": ["nms", "cross"],
    "V3 +nms+cross+margin": ["nms", "cross", "margin"],
    "V4 +nms+margin": ["nms", "margin"], "V5 +nms+margin_half": ["nms", "margin_half"],
    "V6 +nms+cross_anom": ["nms", "cross_anom"], "V7 +nms+cross_anom+margin_half": ["nms", "cross_anom", "margin_half"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--max-pairs-per-bin", type=int, default=1500)
    ap.add_argument("--variants", default="all", help="comma-separated variant ids (V0,V4,...) or 'all'")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seed_everything()
    rng = np.random.default_rng(SEED)
    out = args.out or REPO / "outputs" / "phase2" / "08_postprocess" / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    folds = [k for k in range(5) if (args.preds_dir / f"{args.name}_f{k}_val.json").exists()]
    P, G, T, S = {}, {}, {}, {}
    for k in folds:
        P[k] = json.loads((args.preds_dir / f"{args.name}_f{k}_val.json").read_text(encoding="utf-8"))
        G[k] = gt_dict([r["stem"] for r in rows if int(r[args.fold_col]) == k])
        T[k] = json.loads((args.preds_dir / f"{args.name}_f{k}_val.thr.json").read_text(encoding="utf-8"))
        cache = out / f"pair_scores_f{k}.pkl"
        if cache.exists():
            S[k] = pickle.loads(cache.read_bytes())
        else:
            S[k] = grid_scores(collect_pairs(P[k], G[k], args.max_pairs_per_bin, rng))
            cache.write_bytes(pickle.dumps(S[k]))
        print(f"fold {k}: pairs fitted", flush=True)

    sel = None if args.variants == "all" else set(args.variants.split(","))
    variants = {v: st for v, st in VARIANTS.items() if sel is None or v.split()[0] in sel}
    cfg = EvalConfig()
    res = {v: {} for v in variants}
    lofo = {}
    for k in folds:
        others = [j for j in folds if j != k]
        thr = {c: float(np.mean([T[j][c] for j in others])) for c in T[k]}
        margins = margins_from([S[j] for j in others])
        lofo[k] = {"thr": thr, "margins": margins}
        for v, steps in variants.items():
            r = aggregate(match_all(postprocess(P[k], thr, steps, margins), G[k], cfg))
            res[v][k] = {"final": r["final"], "F1_macro": r["F1_macro"], "F1_micro": r["F1_micro"],
                         "text": r["text"]["soft_f1"], **{f"F1_{c}": r["per_class"][c]["F1"] for c in r["per_class"]}}
        print(f"fold {k}: " + " | ".join(f"{v} {res[v][k]['final']:.4f}" for v in variants), flush=True)

    keys = ["final", "F1_macro", "F1_micro", "text", "F1_solar_panel", "F1_crack", "F1_hotspot"]
    lines = ["| variant | " + " | ".join(keys) + " | final per fold |", "|---" * (len(keys) + 2) + "|"]
    for v in variants:
        mean = {kk: np.mean([res[v][k][kk] for k in folds if not (kk == "F1_crack" and k == 4)]) for kk in keys}
        lines.append(f"| {v} | " + " | ".join(f"{mean[kk]:.4f}" for kk in keys) + " | "
                     + " ".join(f"{res[v][k]['final']:.4f}" for k in folds) + " |")
    table = "\n".join(lines) + "\n\n(F1_crack mean excludes fold 4, which has no cracks; thresholds and margins are leave-one-fold-out)\n"
    print(table)
    (out / f"cv_table_{args.variants.replace(',', '_')}.md").write_text(table, encoding="utf-8")
    final_cfg = {"thresholds": {c: float(np.mean([T[j][c] for j in folds])) for c in T[folds[0]]},
                 "margins": margins_from([S[j] for j in folds]), "steps": ["nms", "cross", "margin"],
                 "size_edges": list(SIZE_EDGES)}
    (out / "postprocess.json").write_text(json.dumps(final_cfg, indent=1), encoding="utf-8")
    (out / f"results_{args.variants.replace(',', '_')}.json").write_text(json.dumps({"per_fold": res, "lofo": lofo}, indent=1), encoding="utf-8")
    print(json.dumps(final_cfg, indent=1))
    write_manifest(out, __file__, vars(args))


if __name__ == "__main__":
    main()
