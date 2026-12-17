"""Local evaluator: F1_TIoU (polygons) + F1_TEXT (BERTScore) -> 0.7 / 0.3 final score.

TIoU follows Yuliang-Liu/TIoU-metric (script.py):
  * one-to-one matching, a pair qualifies when plain IoU > iou_thr (strict, default 0.5);
  * TIoU recall    = inter * f(Ct / |G|) / union,  Ct = |G| - inter (GT area not covered);
  * TIoU precision = inter * f(Ot / |D|) / union,  Ot = |D ∩ other GTs| - |D ∩ G ∩ other GTs|;
  * f(x) = 1 if x <= 0.01 else 1 - x;
  * dataset level: R = sum TIoU_r / #GT, P = sum TIoU_p / #Det, F = harmonic mean.
The reference script matches greedily in index order. Here predictions are processed by
descending score (then IoU), which gives the same pairs whenever GT polygons do not overlap
(true for this data) and makes score-threshold sweeps exact without re-matching.

Things the official kit has not fixed yet are parameters (EvalConfig): class handling
(macro / micro / agnostic), which GTs count for Ot, TIoU vs plain IoU, text aggregation
(mean over matched pairs vs soft F1 that also penalises unmatched anomalies), BERTScore model
and baseline rescaling. All variants are always reported; `final` uses the configured ones.

Data format: {key: [{"label", "points", "reason"?, "score"?}, ...]} for both preds and GT.
GT keys define the evaluated set; missing prediction keys count as empty.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from shapely.strtree import STRtree

from aicup.geometry import to_polygon

CLASSES = ("solar_panel", "crack", "hotspot")
ANOMALY = ("crack", "hotspot")


@dataclass
class EvalConfig:
    iou_thr: float = 0.5
    class_mode: str = "macro"  # macro | micro | agnostic  (used for `final`)
    tiou: bool = True  # False -> matched pairs count 1 (plain F1)
    ot_scope: str = "all"  # all | same : which other GT polygons count as outliers for Ot
    text_mode: str = "soft_f1"  # soft_f1 | mean_matched  (used for `final`)
    bert_model: str = "bert-base-chinese"
    bert_rescale: bool = True
    w_loc: float = 0.7
    w_text: float = 0.3


def _f(x: float) -> float:
    return 1.0 if x <= 0.01 else 1.0 - x


def _hmean(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def _ot(d, g_idx, gpolys, glabels, label, scope):
    others = [gpolys[j] for j in range(len(gpolys)) if j != g_idx and (scope == "all" or glabels[j] == label)]
    if not others:
        return 0.0
    from shapely.ops import unary_union

    u = unary_union([o for o in others if o.intersects(d)]) if any(o.intersects(d) for o in others) else None
    if u is None:
        return 0.0
    ot = d.intersection(u).area - d.intersection(gpolys[g_idx]).intersection(u).area
    return max(ot, 0.0) if ot > 1e-10 else 0.0


def match_image(preds: list, gts: list, cfg: EvalConfig, agnostic: bool = False) -> dict:
    """Per-image matching. Returns per-pred records and per-GT labels."""
    gpolys = [to_polygon(g["points"]) for g in gts]
    glabels = [g["label"] for g in gts]
    dpolys = [to_polygon(p["points"]) for p in preds]
    scores = [float(p.get("score", 1.0)) for p in preds]
    order = sorted(range(len(preds)), key=lambda i: -scores[i])
    tree = STRtree(gpolys) if gpolys else None
    gt_taken = [False] * len(gts)
    recs = []
    for i in order:
        d, lab = dpolys[i], preds[i]["label"]
        rec = {"label": lab, "score": scores[i], "matched": False, "tiou_p": 0.0, "tiou_r": 0.0, "iou": 0.0,
               "gt_idx": -1, "pred_idx": i, "reason": preds[i].get("reason"), "gt_reason": None}
        if tree is not None and not d.is_empty and d.area > 0:
            best, bj = cfg.iou_thr, -1
            for j in tree.query(d):
                j = int(j)
                if gt_taken[j] or (not agnostic and glabels[j] != lab):
                    continue
                g = gpolys[j]
                inter = d.intersection(g).area
                union = d.area + g.area - inter
                v = inter / union if union > 0 else 0.0
                if v > best:
                    best, bj = v, j
            if bj >= 0:
                g = gpolys[bj]
                inter = d.intersection(g).area
                union = d.area + g.area - inter
                gt_taken[bj] = True
                if cfg.tiou:
                    tr = inter * _f((g.area - inter) / g.area) / union
                    tp = inter * _f(_ot(d, bj, gpolys, glabels, glabels[bj], cfg.ot_scope) / d.area) / union
                else:
                    tr = tp = 1.0
                rec.update(matched=True, tiou_p=tp, tiou_r=tr, iou=best, gt_idx=bj, gt_reason=gts[bj].get("reason"))
        recs.append(rec)
    return {"recs": recs, "gt_labels": glabels}


def _bertscore(cands, refs, cfg):
    if not cands:
        return np.zeros(0)
    from bert_score import BERTScorer

    key = (cfg.bert_model, cfg.bert_rescale)
    if key not in _SCORERS:
        _SCORERS[key] = BERTScorer(model_type=cfg.bert_model, lang="zh", rescale_with_baseline=cfg.bert_rescale)
    _, _, f1 = _SCORERS[key].score(cands, refs)
    return np.clip(f1.numpy(), 0.0, 1.0)


_SCORERS: dict = {}


@dataclass
class Matched:
    """All matching results for a prediction set; aggregate() applies score thresholds."""
    cfg: EvalConfig
    aware: dict = field(default_factory=dict)  # key -> match_image (class-aware)
    agnostic: dict = field(default_factory=dict)  # key -> match_image (class-agnostic)
    text: dict = field(default_factory=dict)  # (key, rec_idx) -> BERTScore F1 of matched anomaly


def match_all(preds: dict, gts: dict, cfg: EvalConfig | None = None, with_text: bool = True) -> Matched:
    cfg = cfg or EvalConfig()
    M = Matched(cfg)
    for k, g in gts.items():
        p = preds.get(k, [])
        M.aware[k] = match_image(p, g, cfg)
        M.agnostic[k] = match_image(p, g, cfg, agnostic=True)
    if with_text:
        idx, cands, refs = [], [], []
        for k, r in M.aware.items():
            for i, rec in enumerate(r["recs"]):
                if rec["matched"] and rec["label"] in ANOMALY:
                    reason = rec["reason"] if isinstance(rec["reason"], str) else ""
                    if reason.strip():
                        idx.append((k, i))
                        cands.append(reason)
                        refs.append(rec["gt_reason"] or "")
                    else:
                        M.text[(k, i)] = 0.0
        for kk, s in zip(idx, _bertscore(cands, refs, cfg)):
            M.text[kk] = float(s)
    return M


def aggregate(M: Matched, thr: dict | None = None) -> dict:
    """Scores for score thresholds thr = {class: min score} (default 0 for all)."""
    thr = thr or {}
    keep = lambda rec: rec["score"] >= thr.get(rec["label"], 0.0)
    out = {"per_class": {}}
    tot = dict(sum_p=0.0, sum_r=0.0, n_gt=0, n_det=0)
    for c in CLASSES:
        s = dict(sum_p=0.0, sum_r=0.0, n_gt=0, n_det=0, n_match=0)
        for r in M.aware.values():
            s["n_gt"] += sum(l == c for l in r["gt_labels"])
            for rec in r["recs"]:
                if rec["label"] == c and keep(rec):
                    s["n_det"] += 1
                    if rec["matched"]:
                        s["n_match"] += 1
                        s["sum_p"] += rec["tiou_p"]
                        s["sum_r"] += rec["tiou_r"]
        P = s["sum_p"] / s["n_det"] if s["n_det"] else 0.0
        R = s["sum_r"] / s["n_gt"] if s["n_gt"] else 0.0
        out["per_class"][c] = {"P": P, "R": R, "F1": _hmean(P, R), "n_gt": s["n_gt"], "n_det": s["n_det"],
                               "n_match": s["n_match"],
                               "plain_P": s["n_match"] / s["n_det"] if s["n_det"] else 0.0,
                               "plain_R": s["n_match"] / s["n_gt"] if s["n_gt"] else 0.0}
        for k in tot:
            tot[k] += s[k]
    present = [c for c in CLASSES if out["per_class"][c]["n_gt"] or out["per_class"][c]["n_det"]]
    out["F1_macro"] = float(np.mean([out["per_class"][c]["F1"] for c in present])) if present else 0.0
    Pm = tot["sum_p"] / tot["n_det"] if tot["n_det"] else 0.0
    Rm = tot["sum_r"] / tot["n_gt"] if tot["n_gt"] else 0.0
    out["F1_micro"] = _hmean(Pm, Rm)
    # class-agnostic
    sp = sr = 0.0
    ng = nd = 0
    for r in M.agnostic.values():
        ng += len(r["gt_labels"])
        for rec in r["recs"]:
            if keep(rec):
                nd += 1
                sp += rec["tiou_p"] if rec["matched"] else 0.0
                sr += rec["tiou_r"] if rec["matched"] else 0.0
    out["F1_agnostic"] = _hmean(sp / nd if nd else 0.0, sr / ng if ng else 0.0)
    # text
    vals, n_pred_an, n_gt_an = [], 0, 0
    for k, r in M.aware.items():
        n_gt_an += sum(l in ANOMALY for l in r["gt_labels"])
        for i, rec in enumerate(r["recs"]):
            if rec["label"] in ANOMALY and keep(rec):
                n_pred_an += 1
                if rec["matched"]:
                    vals.append(M.text.get((k, i), 0.0))
    s = float(np.sum(vals))
    out["text"] = {
        "mean_matched": float(np.mean(vals)) if vals else 0.0,
        "soft_f1": _hmean(s / n_pred_an if n_pred_an else 0.0, s / n_gt_an if n_gt_an else 0.0),
        "n_matched_anomalies": len(vals), "n_pred_anomalies": n_pred_an, "n_gt_anomalies": n_gt_an,
    }
    cfg = M.cfg
    loc = out[{"macro": "F1_macro", "micro": "F1_micro", "agnostic": "F1_agnostic"}[cfg.class_mode]]
    txt = out["text"][cfg.text_mode]
    out["F1_TIoU"], out["F1_TEXT"] = loc, txt
    out["final"] = cfg.w_loc * loc + cfg.w_text * txt
    out["config"] = asdict(cfg)
    out["thresholds"] = dict(thr)
    return out


def sweep_thresholds(M: Matched, grid=None, objective: str = "final") -> tuple[dict, dict]:
    """Coordinate search of per-class score thresholds maximising `objective`."""
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.96, 0.05), 2)
    thr = {c: 0.0 for c in CLASSES}
    best = aggregate(M, thr)
    for _ in range(2):
        for c in CLASSES:
            for t in grid:
                cand = dict(thr, **{c: float(t)})
                r = aggregate(M, cand)
                if r[objective] > best[objective] + 1e-12:
                    best, thr = r, cand
    return thr, best


def evaluate(preds: dict, gts: dict, cfg: EvalConfig | None = None, thr: dict | None = None) -> dict:
    return aggregate(match_all(preds, gts, cfg), thr)
