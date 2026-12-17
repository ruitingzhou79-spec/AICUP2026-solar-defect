"""Phase 0 step 5: root-cause text analysis.

1. Unique reasons per class with counts.
2. Cause families from keyword rules, cross-checked by sentence-embedding clustering
   (agglomerative, cosine, k = number of families), clusters matched to families by Hungarian.
3. BERTScore (several models, raw and baseline-rescaled where a zh baseline exists):
   (a) one best sentence per class, expected F1 over that class's GT reasons (count-weighted)
   (b) oracle: correct family known, output that family's representative sentence
   Representative = sentence with the highest count-weighted mean F1 to its group.
   Each is reported "with self" (test reuses the training templates) and "leave-self-out"
   (exact-match contributions removed; test uses unseen paraphrases).
4. Directional words in reasons.
5. Family vs observable cues (EO crack in the same pair, image scale, site group).

Outputs: reason_table.csv (utf-8-sig, for manual review), reason_family_definitions.csv,
bertscore.json, family_cues.json.

Usage:
    python scripts/phase0/p0_5_reasons.py [--models bert-base-chinese,...] [--embed-model ...]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.optimize import linear_sum_assignment

from aicup.data import REPO, TRAIN_ROOT, load_all, min_area_rect
from aicup.manifest import seed_everything, write_manifest

FAMILIES = {
    "crack": {
        "C1_deep": "破裂深及板體／導電結構，導電路徑受損",
        "C2_surface": "表層局部實體破損（外力衝擊），範圍侷限於表面",
    },
    "hotspot": {
        "H1_module_crack": "模組板破裂 → 導電路徑受損、電阻上升 → 發熱",
        "H2_internal": "內部隱裂／微裂、電性異常或接觸電阻上升 → 發熱",
        "H3_bypass_string": "旁路二極體導通／電池串工作異常（整串發熱）",
        "H4_cell_crack": "單一電池片裂紋 → 導電路徑受損 → 發熱",
    },
}

DIRECTION_RE = re.compile(r"左|右|上方|下方|上側|下側|上半|下半|頂|底|東|西|南|北|邊緣|邊角|角落|中央|中間|左上|右上|左下|右下")


def family_of(label: str, r: str) -> str:
    if label == "crack":
        if re.search(r"導電|電流|電性|通路|導通|不僅止於表面|並非單純|貫穿|深及|內部", r):
            return "C1_deep"
        return "C2_surface"
    if re.search(r"旁路", r) or (re.search(r"電池串|整串|條狀", r) and not re.search(r"裂", r)):
        return "H3_bypass_string"
    if re.search(r"電池片|單片電池|該片電池", r) and "裂紋" in r:
        return "H4_cell_crack"
    if re.search(r"隱裂|微裂|電性|接觸", r) and "模組板" not in r:
        return "H2_internal"
    if re.search(r"破裂|破損|裂損|龜裂|碎裂|裂開", r):
        return "H1_module_crack"
    return "H2_internal"


def bertscore_matrix(sents, model_type, rescale, batch_size=64):
    from bert_score import BERTScorer

    scorer = BERTScorer(model_type=model_type, lang="zh", rescale_with_baseline=rescale, batch_size=batch_size)
    n = len(sents)
    cands = [sents[i] for i in range(n) for j in range(n)]
    refs = [sents[j] for i in range(n) for j in range(n)]
    _, _, f1 = scorer.score(cands, refs)
    return f1.numpy().reshape(n, n)  # [cand, ref]


def expected_f1(F, w, cand_idx, ref_idx, leave_self_out):
    """Count-weighted mean F1 of one candidate over a set of references."""
    ref_idx = np.asarray(ref_idx)
    if leave_self_out:
        ref_idx = ref_idx[ref_idx != cand_idx]
        if len(ref_idx) == 0:
            return np.nan
    return float((F[cand_idx, ref_idx] * w[ref_idx]).sum() / w[ref_idx].sum())


def best_candidate(F, w, members, leave_self_out):
    scores = [expected_f1(F, w, c, members, leave_self_out) for c in members]
    k = int(np.nanargmax(scores))
    return members[k], scores[k]


def analyze(F, w, fam, leave_self_out):
    n = len(w)
    allidx = list(range(n))
    c_a, _ = best_candidate(F, w, allidx, leave_self_out)
    # (a) expected F1 over all GT instances (weights) with a single sentence
    a = expected_f1(F, w, c_a, allidx, leave_self_out)
    # (b) family oracle
    reps, num, den = {}, 0.0, 0.0
    for f in sorted(set(fam)):
        mem = [i for i in allidx if fam[i] == f]
        c, s = best_candidate(F, w, mem, leave_self_out)
        reps[f] = c
        wm = w[mem].sum() if not leave_self_out else w[[m for m in mem if m != c]].sum()
        if not np.isnan(s):
            num += s * wm
            den += wm
    b = num / den
    return {"a_single_best": a, "a_sentence_idx": c_a, "b_family_oracle": b, "b_reps": reps}


def embed_clusters(sents, k, model_name):
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import AgglomerativeClustering

    model = SentenceTransformer(model_name)
    E = model.encode(sents, normalize_embeddings=True)
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(E)
    return lab, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    ap.add_argument("--models", default="bert-base-chinese,bert-base-multilingual-cased,xlm-roberta-large")
    ap.add_argument("--embed-model", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--groups-csv", type=Path, default=REPO / "outputs" / "phase0" / "01_audit" / "train_pair_groups.csv")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase0" / "05_reasons")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    from bert_score.utils import model2layers
    import bert_score

    baseline_dir = Path(bert_score.__file__).parent / "rescale_baseline" / "zh"

    anns = load_all(args.train_root)
    inst = []  # every anomaly instance
    for (stem, m), a in sorted(anns.items()):
        for i, sh in enumerate(a.shapes):
            if sh.label in ("crack", "hotspot"):
                s, l, _ = min_area_rect(sh.points)
                inst.append({"stem": stem, "modality": m, "idx": i, "label": sh.label, "reason": sh.reason.strip(),
                             "short_side": float(s)})

    results, table_rows = {}, []
    for label in ("crack", "hotspot"):
        cnt = collections.Counter(x["reason"] for x in inst if x["label"] == label)
        sents = sorted(cnt, key=lambda s: (-cnt[s], s))
        w = np.array([cnt[s] for s in sents], float)
        fam = [family_of(label, s) for s in sents]
        fam_names = sorted(FAMILIES[label])

        # embedding cross-check
        k = len(fam_names)
        emb_lab, E = embed_clusters(sents, k, args.embed_model)
        C = np.zeros((k, k))
        for c, f in zip(emb_lab, fam):
            C[c, fam_names.index(f)] += 1
        r_, c_ = linear_sum_assignment(-C)
        cl2fam = {int(r): fam_names[c] for r, c in zip(r_, c_)}
        emb_fam = [cl2fam[int(c)] for c in emb_lab]
        agree = float(np.mean([a == b for a, b in zip(fam, emb_fam)]))
        agree_w = float(np.sum(w * np.array([a == b for a, b in zip(fam, emb_fam)])) / w.sum())

        res = {"n_unique": len(sents), "n_instances": int(w.sum()),
               "family_counts_instances": {f: int(w[[i for i in range(len(w)) if fam[i] == f]].sum()) for f in fam_names},
               "family_counts_unique": dict(collections.Counter(fam)),
               "embed_agreement_unique": round(agree, 3), "embed_agreement_weighted": round(agree_w, 3),
               "bertscore": {}}
        # BERTScore under several models
        F_by_model = {}
        for mt in [x for x in args.models.split(",") if x]:
            variants = [False] + ([True] if (baseline_dir / f"{mt}.tsv").exists() else [])
            for rescale in variants:
                key = f"{mt}|layer{model2layers.get(mt)}|{'rescaled' if rescale else 'raw'}"
                F = bertscore_matrix(sents, mt, rescale)
                F_by_model[key] = F
                entry = {}
                for lso in (False, True):
                    an = analyze(F, w, fam, lso)
                    entry["leave_self_out" if lso else "with_self"] = {
                        "a_single_best": round(an["a_single_best"], 4),
                        "a_sentence": sents[an["a_sentence_idx"]],
                        "b_family_oracle": round(an["b_family_oracle"], 4),
                        "b_minus_a": round(an["b_family_oracle"] - an["a_single_best"], 4),
                        "b_representatives": {f: sents[i] for f, i in an["b_reps"].items()},
                    }
                # how separable are families under this metric: mean within vs between family F1
                same = np.equal.outer(np.array(fam), np.array(fam))
                off = ~np.eye(len(sents), dtype=bool)
                entry["mean_F1_within_family"] = round(float(F[same & off].mean()), 4)
                entry["mean_F1_between_family"] = round(float(F[~same].mean()), 4) if (~same).any() else None
                res["bertscore"][key] = entry
                print(label, key, json.dumps(entry["with_self"], ensure_ascii=False)[:300])
        results[label] = res
        np.savez_compressed(args.out / f"bertscore_matrices_{label}.npz", sentences=np.array(sents),
                            **{k.replace("|", "__"): v for k, v in F_by_model.items()})

        ref_key = next(iter(F_by_model))
        Fref = F_by_model[ref_key]
        for i, s in enumerate(sents):
            mem = [j for j in range(len(sents)) if fam[j] == fam[i] and j != i]
            oth = [j for j in range(len(sents)) if fam[j] != fam[i]]
            table_rows.append({
                "class": label, "reason": s, "count": int(w[i]),
                "keyword_family": fam[i], "family_desc": FAMILIES[label][fam[i]],
                "embed_family": emb_fam[i], "agree": "Y" if emb_fam[i] == fam[i] else "N  <-- 請確認",
                f"meanF1_to_own_family({ref_key})": round(float(Fref[i, mem].mean()), 4) if mem else "",
                f"meanF1_to_other_families({ref_key})": round(float(Fref[i, oth].mean()), 4) if oth else "",
                "direction_words": ",".join(sorted(set(DIRECTION_RE.findall(s)))),
                "manual_family(填寫)": "",
            })

    # ---- direction words
    dir_hits = [r for r in table_rows if r["direction_words"]]
    results["direction_words"] = {"n_unique_with_direction": len(dir_hits),
                                  "examples": [(r["reason"], r["direction_words"]) for r in dir_hits[:20]]}

    # ---- family vs observable cues
    fam_of_inst = {(x["stem"], x["modality"], x["idx"]): family_of(x["label"], x["reason"]) for x in inst}
    eo_crack = {s for (s, m, _), f in fam_of_inst.items() if m == "EO"}
    ir_hot = {s for (s, m, _), f in fam_of_inst.items() if m == "IR"}
    site = {}
    if args.groups_csv.exists():
        with open(args.groups_csv, encoding="utf-8") as f:
            site = {r["stem"]: r["site_group"] for r in csv.DictReader(f)}
    cues = {}
    for label, other_set, other_name in (("hotspot", eo_crack, "EO_has_crack"), ("crack", ir_hot, "IR_has_hotspot")):
        X = [x for x in inst if x["label"] == label]
        by_f = collections.defaultdict(list)
        for x in X:
            by_f[fam_of_inst[(x["stem"], x["modality"], x["idx"])]].append(x)
        cues[label] = {
            f: {"n": len(v),
                f"P({other_name})": round(np.mean([x["stem"] in other_set for x in v]), 3),
                "short_side_p10/p50/p90": [round(float(np.percentile([x["short_side"] for x in v], p)), 1) for p in (10, 50, 90)],
                "n_site_groups": len({site.get(x["stem"]) for x in v}),
                "top_sites": collections.Counter(site.get(x["stem"]) for x in v).most_common(4)}
            for f, v in sorted(by_f.items())
        }
        # within-image consistency: images with >=2 anomalies, all same family?
        per_img = collections.defaultdict(set)
        for x in X:
            per_img[(x["stem"], x["modality"])].add(fam_of_inst[(x["stem"], x["modality"], x["idx"])])
        multi = [v for (s, m), v in per_img.items() if sum(1 for y in X if y["stem"] == s and y["modality"] == m) >= 2]
        cues[label]["_images_with_2plus"] = {"n": len(multi), "all_same_family": sum(len(v) == 1 for v in multi)}
    results["family_cues"] = cues
    print(json.dumps({"direction_words": results["direction_words"], "family_cues": cues}, ensure_ascii=False, indent=1))

    with open(args.out / "reason_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        wr.writeheader()
        wr.writerows(table_rows)
    with open(args.out / "reason_family_definitions.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "family", "description"])
        for lab, d in FAMILIES.items():
            for k, v in d.items():
                wr.writerow([lab, k, v])
    with open(args.out / "bertscore.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    write_manifest(args.out, __file__, vars(args), {"transformers": __import__("transformers").__version__,
                                                    "bert_score": bert_score.__version__})


if __name__ == "__main__":
    main()
