"""Phase 2 step 7: error analysis of CV validation predictions (no GPU needed).

For every fold of a run (preds <name>_f<k>_val.json) at the given per-class thresholds:
  1. localisation: TIoU / IoU of matched pairs by modality x GT module size, and the bias
     of predicted quads (area ratio pred/GT, centroid offset) -> is a systematic correction possible?
  2. duplicates: same-module predictions of two classes (panel + anomaly) and same-class duplicates
  3. misses / false alarms per class, with site group and (for anomalies) cause family;
     anomalies predicted as solar_panel are counted separately (class confusion)
  4. cause rule accuracy: family implied by the predicted reason vs GT family
Writes summary JSON / markdown and image sheets of the worst cases.

Usage:
    python scripts/phase2/p2_7_error_analysis.py --preds-dir server_results/phase2_baseline/outputs/phase2/preds \
        --name baseline [--thr-json .../baseline_cv_thr.json]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO, TRAIN_ROOT, min_area_rect
from aicup.evaluate import EvalConfig, match_image
from aicup.geometry import iou, to_polygon
from aicup.labels import gt_dict
from aicup.manifest import seed_everything, write_manifest
from aicup.reasons import FAMILY_REP

GROUPS = REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv"
SIZE_BINS = [0, 20, 40, 80, 160, 1e9]
SIZE_NAMES = ["<20", "20-40", "40-80", "80-160", ">=160"]
REP2FAM = {v: k for k, v in FAMILY_REP.items()}


def gt_family(label, reason):
    sys.path.insert(0, str(REPO / "scripts" / "phase0"))
    from p0_5_reasons import family_of  # keyword families from Phase 0

    return family_of(label, reason or "")


def size_bin(s):
    return SIZE_NAMES[int(np.digitize(s, SIZE_BINS[1:-1]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--thr-json", type=Path, default=None, help="default: <preds-dir>/<name>_cv_thr.json")
    ap.add_argument("--fold-col", default="fold_site")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seed_everything()
    out = args.out or REPO / "outputs" / "phase2" / "07_error_analysis" / args.name
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    thr = json.loads((args.thr_json or args.preds_dir / f"{args.name}_cv_thr.json").read_text(encoding="utf-8"))
    with open(GROUPS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    site = {r["stem"]: r["site_group"] for r in rows}
    cfg = EvalConfig()

    loc = []  # matched pairs
    misses, falses, confusions, dups, fam = [], [], [], collections.Counter(), collections.Counter()
    for k in range(5):
        p = args.preds_dir / f"{args.name}_f{k}_val.json"
        if not p.exists():
            continue
        preds_all = json.loads(p.read_text(encoding="utf-8"))
        val = [r["stem"] for r in rows if int(r[args.fold_col]) == k]
        gts = gt_dict(val)
        for key, g in gts.items():
            stem, mod = key.split("/")[-1][:-4], key.split("/")[1]
            pr = [o for o in preds_all.get(key, []) if o.get("score", 1) >= thr.get(o["label"], 0)]
            res = match_image(pr, g, cfg)
            gpolys = [to_polygon(o["points"]) for o in g]
            dpolys = [to_polygon(o["points"]) for o in pr]
            matched_gt = set()
            for rec in res["recs"]:
                d = pr[rec["pred_idx"]]
                if rec["matched"]:
                    j = rec["gt_idx"]
                    matched_gt.add(j)
                    G, D = gpolys[j], dpolys[rec["pred_idx"]]
                    gpts = np.asarray(g[j]["points"])
                    short = min_area_rect(gpts)[0]
                    loc.append({"fold": k, "mod": mod, "label": g[j]["label"], "short": short, "iou": rec["iou"],
                                "tiou_r": rec["tiou_r"], "tiou_p": rec["tiou_p"], "area_ratio": D.area / G.area,
                                "offset": float(np.hypot(D.centroid.x - G.centroid.x, D.centroid.y - G.centroid.y) / max(short, 1)),
                                "stem": stem, "pts": d["points"], "gt_pts": g[j]["points"]})
                    if g[j]["label"] != "solar_panel":
                        fam[(g[j]["label"], gt_family(g[j]["label"], g[j].get("reason")), REP2FAM.get(d.get("reason"), "?"))] += 1
                else:
                    # false alarm: does it sit on a GT of another class (confusion) or duplicate a kept pred?
                    best_g = max(range(len(gpolys)), key=lambda j: iou(dpolys[rec["pred_idx"]], gpolys[j]), default=-1)
                    bi = iou(dpolys[rec["pred_idx"]], gpolys[best_g]) if best_g >= 0 else 0.0
                    other = g[best_g]["label"] if best_g >= 0 else None
                    kind = ("cross_class_on_" + other) if bi > 0.5 and other != d["label"] else ("low_iou" if bi > 0.1 else "background")
                    if bi > 0.5 and other == d["label"]:
                        kind = "same_class_duplicate"
                    falses.append({"fold": k, "stem": stem, "mod": mod, "label": d["label"], "score": d.get("score"),
                                   "kind": kind, "best_iou": round(bi, 3), "site": site[stem], "pts": d["points"]})
            # duplicates across classes among kept predictions
            for a in range(len(pr)):
                for b in range(a + 1, len(pr)):
                    if iou(dpolys[a], dpolys[b]) > 0.5:
                        dups["cross_class" if pr[a]["label"] != pr[b]["label"] else "same_class"] += 1
            for j, o in enumerate(g):
                if j in matched_gt:
                    continue
                short = min_area_rect(np.asarray(o["points"]))[0]
                best_d = max(range(len(dpolys)), key=lambda i: iou(dpolys[i], gpolys[j]), default=-1)
                bi = iou(dpolys[best_d], gpolys[j]) if best_d >= 0 else 0.0
                as_label = pr[best_d]["label"] if best_d >= 0 and bi > 0.5 else None
                rec = {"fold": k, "stem": stem, "mod": mod, "label": o["label"], "short": round(short, 1),
                       "best_iou": round(bi, 3), "predicted_as": as_label, "site": site[stem],
                       "family": gt_family(o["label"], o.get("reason")) if o["label"] != "solar_panel" else None,
                       "pts": o["points"]}
                (confusions if as_label and as_label != o["label"] else misses).append(rec)

    # ---- summaries
    S = {"thresholds": thr}
    tab = collections.defaultdict(list)
    for r in loc:
        tab[(r["mod"], r["label"], size_bin(r["short"]))].append(r)
    S["localisation"] = {
        f"{m}|{l}|{b}": {"n": len(v), "TIoU_r": round(float(np.mean([x["tiou_r"] for x in v])), 4),
                         "TIoU_p": round(float(np.mean([x["tiou_p"] for x in v])), 4),
                         "IoU": round(float(np.mean([x["iou"] for x in v])), 4),
                         "area_ratio_median": round(float(np.median([x["area_ratio"] for x in v])), 4),
                         "offset_median(rel)": round(float(np.median([x["offset"] for x in v])), 4)}
        for (m, l, b), v in sorted(tab.items())}
    # what would a perfect scale correction give? (upper bound of a pure size bias fix)
    S["panel_area_ratio_by_mod"] = {m: [round(float(np.percentile([x["area_ratio"] for x in loc if x["mod"] == m and x["label"] == "solar_panel"], q)), 4)
                                        for q in (10, 25, 50, 75, 90)] for m in ("EO", "IR")}
    S["duplicates_among_kept"] = dict(dups)
    S["false_alarms"] = {f"{l}|{kd}": n for (l, kd), n in collections.Counter((f["label"], f["kind"]) for f in falses).items()}
    S["misses"] = dict(collections.Counter(f"{m['label']}|{size_bin(m['short'])}" for m in misses))
    S["class_confusions(GT->pred)"] = dict(collections.Counter(f"{c['label']}->{c['predicted_as']}" for c in confusions))
    S["missed_anomalies_by_site_family"] = dict(collections.Counter(f"{m['label']}|{m['site']}|{m['family']}" for m in misses + confusions if m["label"] != "solar_panel"))
    S["false_anomalies_by_site"] = dict(collections.Counter(f"{f['label']}|{f['site']}|{f['kind']}" for f in falses if f["label"] != "solar_panel"))
    S["cause_rule(label,gt_family,pred_family)"] = {"|".join(k): v for k, v in sorted(fam.items())}
    print(json.dumps(S, indent=1, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "cases.json", "w", encoding="utf-8") as f:
        json.dump({"misses": misses, "confusions": confusions, "false_alarms": falses,
                   "worst_localisation": sorted(loc, key=lambda r: r["tiou_r"] + r["tiou_p"])[:200]}, f, ensure_ascii=False)

    # ---- sheets: crops of anomaly misses/confusions, anomaly false alarms, worst panel localisation
    def crop(stem, mod, pts_list, cols):
        img = cv2.imread(str(TRAIN_ROOT / mod / "image" / f"{stem}.jpg"))
        P = np.asarray(pts_list[0], float)
        side = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
        x0, y0 = np.maximum(P.min(0) - side, 0).astype(int)
        x1, y1 = np.minimum(P.max(0) + side, [img.shape[1], img.shape[0]]).astype(int)
        s = 220 / max(x1 - x0, y1 - y0)
        c = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s)
        for pts, col in zip(pts_list, cols):
            cv2.polylines(c, [np.round((np.asarray(pts) - [x0, y0]) * s).astype(np.int32)], True, col, 2)
        t = np.full((236, 220, 3), 40, np.uint8)
        t[16:16 + c.shape[0], : c.shape[1]] = c[:220, :220]
        return t

    def sheet(items, fname, title_fn, pts_fn, cols):
        tiles = []
        for it in items[:24]:
            t = crop(it["stem"], it["mod"], pts_fn(it), cols)
            cv2.putText(t, title_fn(it), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            tiles.append(t)
        if not tiles:
            return
        while len(tiles) % 6:
            tiles.append(np.full_like(tiles[0], 40))
        cv2.imwrite(str(out / "sheets" / fname), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))

    an_miss = [m for m in misses + confusions if m["label"] != "solar_panel"]
    sheet(an_miss, "anomaly_misses.jpg", lambda m: f"f{m['fold']} {m['stem'][-4:]} {m['label'][:5]} {m['family']} as={m['predicted_as']}",
          lambda m: [m["pts"]], [(0, 255, 0)])
    an_fa = sorted([f for f in falses if f["label"] != "solar_panel"], key=lambda f: -(f["score"] or 0))
    sheet(an_fa, "anomaly_false_alarms.jpg", lambda f: f"f{f['fold']} {f['stem'][-4:]} {f['label'][:5]} s={f['score']:.2f} {f['kind'][:14]}",
          lambda f: [f["pts"]], [(0, 0, 255)])
    worst = sorted([r for r in loc if r["label"] == "solar_panel"], key=lambda r: r["tiou_r"] + r["tiou_p"])
    sheet(worst, "worst_panel_localisation.jpg", lambda r: f"f{r['fold']} {r['stem'][-4:]} {r['mod']} iou={r['iou']:.2f}",
          lambda r: [r["gt_pts"], r["pts"]], [(0, 255, 0), (0, 0, 255)])
    # typical (median) localisation, small IR modules
    small = sorted([r for r in loc if r["label"] == "solar_panel" and r["mod"] == "IR" and r["short"] < 20], key=lambda r: r["iou"])
    if small:
        mid = small[len(small) // 2 - 12: len(small) // 2 + 12]
        sheet(mid, "typical_small_IR_panels.jpg", lambda r: f"f{r['fold']} {r['stem'][-4:]} iou={r['iou']:.2f} ar={r['area_ratio']:.2f}",
              lambda r: [r["gt_pts"], r["pts"]], [(0, 255, 0), (0, 0, 255)])
    write_manifest(out, __file__, vars(args))


if __name__ == "__main__":
    main()
