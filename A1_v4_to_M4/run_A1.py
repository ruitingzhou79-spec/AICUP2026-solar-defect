"""A1: test images + the 0.6324079 submission  ->  M4 (public 0.7399528), one command, no hand-made step.

    python run_A1.py --base submission_hotspot_union_conf_0.020.json --test-root <dataset>/9_30_test_set/test --out out_A1

Steps (everything that depends on the test set is recomputed from the test images here):
  1  v4  : 124 thermal features per IR panel polygon of the base, 5 HGB models (models/v4), threshold -> label-only
           NMS (IoU > 0.5) per model, hotspot if >= 3 of 5.                       -> inputs/v4_submission.json + votes
  2  v5  : same features, 16 HGB heads in 5 bundles (models/v5); per bundle strict majority, then >= 3 of 5 bundles.
                                                                                -> inputs/union_src_v5_source_vote.json
  3  P4  : image presence (10 HGB models on absolute and within-image robust-z features, models/p4) blended with the
           median of the image's scene (thumbnail-correlation groups of the test images, corr >= 0.85, same colour
           domain); top module by fused within-image rank (rel logit + two training-free blob statistics); optional
           adjacent 2nd module. Two thresholds fixed from out-of-fold TRAINING candidates (models/p4/p4_config.json).
                                                                                -> inputs/union_src_p4_fused_scene_pooled.json
  4  features.py : pseudocolour flag per IR image and white-dot / near-white features per pseudocolour module.
  5  reproduce.py: union -> M1 -> M2 -> M3 -> M4 rules (thresholds in reproduce.py), each step compared with the
           SHA-256 of the uploaded file (expected/sha256.json).
Final file: <out>/m4/submission_m3_rm_v0_noncompact_text_cue.json
CPU only. Needs scikit-learn 1.9.1 (the joblib/pickle models were saved with it), numpy, scipy, pandas, opencv-python,
shapely, threadpoolctl.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import joblib
import numpy as np
import sklearn
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from aicup.ir_hotspot_crops import load_rgb
from aicup.ir_hotspot_dedup import deduplicate_decisions
from aicup.ir_hotspot_eval import apply_scores, assert_preserved, modality_of
from aicup.ir_thermal_features import image_features

BASE_SHA256 = "5979e524836398b7775edfd6431d551227ef6c2d7eb3d3f9347235ee00b44ee1"
H1 = '推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'
H2 = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
H3 = '推測可能旁路二極體導通/異常或部分電池串工作異常。'


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def load_models(spec_dir: Path, rows, key="file"):
    out = []
    for row in rows:
        path = spec_dir / row[key]
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"model file changed: {path}")
        out.append(joblib.load(path))
    return out


# ---------------------------------------------------------------- step 1: features + v4
def thermal_features(base, test_root: Path, names, t0):
    ir_keys = [k for k in base if modality_of(k) == "IR"]
    locations = [(k, i) for k in ir_keys for i in range(len(base[k]))]
    row_of = {loc: r for r, loc in enumerate(locations)}
    X = np.zeros((len(locations), len(names)), np.float32)
    valid = np.zeros(len(locations), bool)
    protected = []
    cv2.setNumThreads(1)
    for n, key in enumerate(ir_keys, 1):
        rgb = load_rgb(test_root / "IR" / "image" / key.split("/")[-1])
        rows = image_features(rgb, base[key])
        for i, values in enumerate(rows):
            if values is None:
                protected.append((key, i))
                continue
            if sorted(values) != names:
                raise SystemExit("feature names differ from the trained models")
            X[row_of[(key, i)]] = [values[c] for c in names]
            valid[row_of[(key, i)]] = True
        if n % 100 == 0 or n == len(ir_keys):
            log(f"  thermal features {n}/{len(ir_keys)} IR images", t0)
    return ir_keys, locations, row_of, X, valid, protected


def head_decisions(base, model, threshold, X, valid, locations, row_of, ir_keys, protected):
    baseline = np.asarray([int(base[k][i]["label"] == "hotspot") for k, i in locations], np.float64)
    prob = baseline.copy()
    prob[valid] = model.predict_proba(X[valid])[:, 1]
    scores = {k: [float(prob[row_of[(k, i)]]) for i in range(len(base[k]))] for k in ir_keys}
    decisions, _ = deduplicate_decisions(base, scores, threshold, protected=protected)
    return decisions


def majority(base, maps, ir_keys):
    required = len(maps) // 2 + 1
    votes = {k: np.sum([np.asarray(m[k], np.int64) for m in maps], 0) for k in ir_keys}
    return {k: [float(v >= required) for v in votes[k]] for k in ir_keys}, votes


# ---------------------------------------------------------------- step 3: P4
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))


def relz(X, stems):
    Xz = np.zeros_like(X); idx = collections.defaultdict(list)
    for i, s in enumerate(stems): idx[s].append(i)
    for s, ii in idx.items():
        a = X[ii]; med = np.median(a, 0); mad = np.median(np.abs(a - med), 0) * 1.4826 + 1e-6; sd = a.std(0) + 1e-6
        Xz[ii] = np.clip((a - med) / np.maximum(mad, 0.1 * sd), -20, 20)
    return Xz


def blob_features(sub, test_root: Path):
    """Training-free bright-blob statistics per IR module (research_scripts/blob.py, test split)."""
    def lum(img):
        if np.abs(img[:, :, 0].astype(int) - img[:, :, 2]).mean() < 1: return img[:, :, 0].astype(np.float32)
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    out = {}
    for key, v in sub.items():
        if '/IR/' not in key: continue
        objs = [(i, o['points']) for i, o in enumerate(v) if o['label'] in ('solar_panel', 'hotspot')]
        if not objs: continue
        L = lum(cv2.imread(str(test_root / key.split('test/', 1)[1])))
        resp = []
        for s in (1.5, 2.5):
            g1 = cv2.GaussianBlur(L, (0, 0), s); g2 = cv2.GaussianBlur(L, (0, 0), s * 3)
            resp.append(g1 - g2)
        R = np.maximum(*resp)
        fg = np.zeros(L.shape, np.uint8); masks = []
        for i, pts in objs:
            m = np.zeros(L.shape, np.uint8); cv2.fillPoly(m, [np.round(np.float32(pts)).astype(np.int32)], 1)
            (_, (w, h), _) = cv2.minAreaRect(np.float32(pts)); e = max(1, int(round(min(w, h) * 0.06)))
            me = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8)); masks.append(me if me.sum() > 20 else m); fg |= m
        vals = R[fg > 0]; med = np.median(vals); mad = np.median(np.abs(vals - med)) + 1e-3
        Lv = L[fg > 0]; Lmed = np.median(Lv); Lmad = np.median(np.abs(Lv - Lmed)) + 1e-3
        stem = key.split('/')[-1][:-4]
        for (i, pts), m in zip(objs, masks):
            r = R[m > 0]; lm = L[m > 0]
            if r.size == 0: f = [0, 0, 0, 0]
            else: f = [(r.max() - med) / mad, (np.sort(r)[-5:].mean() - med) / mad, (lm.max() - Lmed) / Lmad,
                       (np.percentile(lm, 99.5) - np.median(lm)) / Lmad]
            out[(stem, i)] = np.asarray(f, np.float32)
    return out


def test_scenes(test_root: Path, pc, thr):
    """Label-free scene groups: union-find over IR thumbnails (64x52 gray) with correlation >= thr, same colour domain."""
    stems = sorted(pc)
    A = np.stack([cv2.resize(cv2.imread(str(test_root / 'IR' / 'image' / f'{s}.jpg'), cv2.IMREAD_GRAYSCALE), (64, 52),
                             interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for s in stems])
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6); C = A @ A.T / A.shape[1]; np.fill_diagonal(C, -1)
    par = list(range(len(stems)))
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(stems)):
        for j in np.where(C[i] >= thr)[0]:
            if pc[stems[i]] == pc[stems[j]]: par[f(i)] = f(j)
    return {s: stems[f(i)] for i, s in enumerate(stems)}


def p4_decode(sub, X, keys, indices, models, cfg, blobs, scenes, pc):
    FOLD_SETS = {k: tuple(j for j in range(5) if j != k) for k in range(5)}
    TX = X.astype(np.float64); TZ = relz(TX, keys)
    ta = np.mean([lg(models[('abs', FOLD_SETS[k])].predict_proba(TX)[:, 1]) for k in range(5)], 0)
    tr = np.mean([lg(models[('rel', FOLD_SETS[k])].predict_proba(TZ)[:, 1]) for k in range(5)], 0)
    ts = collections.defaultdict(dict)
    for k, i, x, y in zip(keys, indices, ta, tr):
        if sub[str(k)][int(i)]['label'] in ('solar_panel', 'hotspot'): ts[str(k).split('/')[-1][:-4]][int(i)] = (x, y)
    stat = lambda s, cand: max(s[i][0] for i in cand) + max(s[i][1] for i in cand)
    img_stat = {st: stat(s_, list(s_)) for st, s_ in ts.items() if s_}
    comp = collections.defaultdict(list)
    for st, v in img_stat.items(): comp[scenes[st]].append(v)
    pres = {st: 0.5 * v + 0.5 * float(np.median(comp[scenes[st]])) for st, v in img_stat.items()}
    pres_thr, thr = cfg['presence_threshold'], cfg['image_threshold_for_2nd_module']

    def ranked(stem, s):
        cand = list(s)
        lm = np.array([blobs[(stem, i)][2] for i in cand])
        lmr = rankdata(lm) if (lm >= lm.max() - 1e-3).sum() == 1 else np.zeros(len(cand))
        f = rankdata([s[i][1] for i in cand]) + rankdata([blobs[(stem, i)][3] for i in cand]) + lmr
        fr = dict(zip(cand, f)); return sorted(cand, key=lambda i: (-fr[i], -s[i][1]))

    def adjacent(pa, pb):
        (_, (w, h), _) = cv2.minAreaRect(np.float32(pa)); short = max(min(w, h), 1)
        return 1.5 <= np.linalg.norm(np.mean(pa, 0) - np.mean(pb, 0)) / short <= 2.5

    out = json.loads(json.dumps(sub))
    for key, objs in out.items():
        if '/IR/' not in key: continue
        stem = key.split('/')[-1][:-4]
        eo_crack = any(o['label'] == 'crack' for o in sub[key.replace('/IR/', '/EO/')])
        s = ts.get(stem, {}); chosen = {}
        if s and pres[stem] >= pres_thr:
            order = ranked(stem, s); chosen[order[0]] = H1 if eo_crack else H2
            if len(order) > 1 and adjacent(objs[order[0]]['points'], objs[order[1]]['points']) and s[order[1]][0] + s[order[1]][1] >= thr + 2:
                chosen[order[1]] = H3
        for i, o in enumerate(objs):
            if o['label'] not in ('solar_panel', 'hotspot'): continue
            after = 'hotspot' if i in chosen else 'solar_panel'
            if o['label'] != after:
                o['label'] = after; o['reason'] = chosen[i] if after == 'hotspot' else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="submission_hotspot_union_conf_0.020.json (public 0.6324079)")
    ap.add_argument("--test-root", type=Path, required=True, help="folder that holds IR/image/*.jpg and EO/image/*.jpg")
    ap.add_argument("--out", type=Path, default=HERE / "out_A1")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    out = args.out.resolve(); inputs = out / "inputs"; feats = out / "features"
    inputs.mkdir(parents=True, exist_ok=True)
    report = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
                          "sklearn": sklearn.__version__, "numpy": np.__version__, "opencv": cv2.__version__}, "steps": {}}
    if sha256(args.base) != BASE_SHA256:
        print("WARNING: --base is not the 0.6324079 file; outputs will not match the recorded hashes", flush=True)
    base_bytes = args.base.read_bytes()
    base = json.loads(base_bytes.decode("utf-8"))

    # 1 ------------------------------------------------------------------ v4
    v4spec = json.loads((HERE / "models/v4/v4_models.json").read_text(encoding="utf-8"))
    names = v4spec["feature_names"]
    if sklearn.__version__ != v4spec["sklearn_version"]:
        print(f"WARNING: scikit-learn {sklearn.__version__}; models were saved with {v4spec['sklearn_version']}", flush=True)
    log("step 1/5 v4: thermal features + 5 HGB models", t0)
    ir_keys, locations, row_of, X, valid, protected = thermal_features(base, args.test_root, names, t0)
    v4models = load_models(HERE / "models/v4", v4spec["folds"])
    with threadpool_limits(limits=args.threads):
        maps = [head_decisions(base, m, float(r["threshold"]), X, valid, locations, row_of, ir_keys, protected)
                for m, r in zip(v4models, v4spec["folds"])]
    totals = {k: np.sum([np.asarray(m[k], np.uint8) for m in maps], 0) for k in ir_keys}
    v4 = apply_scores(base, {k: (totals[k] >= 3).astype(np.uint8).tolist() for k in ir_keys}, .5)
    assert_preserved(base, v4)
    v4_path = inputs / "v4_submission.json"
    v4_path.write_text(json.dumps(v4, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    np.savez_compressed(inputs / "v4_test_scores_votes.npz", object_keys=np.asarray([k for k, _ in locations]),
                        object_indices=np.asarray([i for _, i in locations], np.int32),
                        vote_counts=np.asarray([totals[k][i] for k, i in locations], np.uint8))
    (inputs / "union_src_teammate_0.6324079.json").write_bytes(base_bytes)
    report["steps"]["v4"] = {"sha256": sha256(v4_path), "matches_recorded": sha256(v4_path) == v4spec["output_sha256"], "seconds": round(time.time() - t0, 1)}
    log(f"  v4 done, identical to the uploaded v4: {report['steps']['v4']['matches_recorded']}", t0)

    # 2 ------------------------------------------------------------------ v5
    t1 = time.time()
    v5spec = json.loads((HERE / "models/v5/v5_models.json").read_text(encoding="utf-8"))
    v5models = load_models(HERE / "models/v5", v5spec["heads"])
    bundles = collections.defaultdict(list)
    with threadpool_limits(limits=args.threads):
        for m, r in zip(v5models, v5spec["heads"]):
            bundles[r["bundle"]].append(head_decisions(base, m, float(r["threshold"]), X, valid, locations, row_of, ir_keys, protected))
    bundle_maps = []
    for b in range(5):
        decided, _ = majority(base, bundles[b], ir_keys)
        pred = apply_scores(base, decided, .5)
        bundle_maps.append({k: [int(o["label"] == "hotspot") for o in pred[k]] for k in ir_keys})
    final, _ = majority(base, bundle_maps, ir_keys)
    v5 = apply_scores(base, final, .5)
    assert_preserved(base, v5)
    v5_path = inputs / "union_src_v5_source_vote.json"
    v5_path.write_text(json.dumps(v5, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    report["steps"]["v5"] = {"sha256": sha256(v5_path), "matches_recorded": sha256(v5_path) == v5spec["output_sha256"], "seconds": round(time.time() - t1, 1)}
    log(f"step 2/5 v5 done, identical to the recorded v5: {report['steps']['v5']['matches_recorded']}", t0)

    # 4 (needed by P4 for the colour flag) -------------------------------- image features
    t1 = time.time()
    env = {**os.environ, "A1_INPUTS": str(inputs), "A1_FEATURES": str(feats)}
    subprocess.run([sys.executable, "-X", "utf8", str(HERE / "features.py"), "--test-root", str(args.test_root),
                    "--v4", str(v4_path), "--out", str(feats)], check=True, env=env)
    report["steps"]["features"] = {"seconds": round(time.time() - t1, 1)}
    log("step 3/5 image features (pseudocolour flag, white dots, near-white pixels) done", t0)
    import csv
    pc = {r['stem']: int(r['pseudocolor']) for r in csv.DictReader(open(feats / 'test_ir_pseudocolor.csv', encoding='utf-8'))}

    # 3 ------------------------------------------------------------------ P4
    t1 = time.time()
    cfg = json.loads((HERE / "models/p4/p4_config.json").read_text(encoding="utf-8"))
    if sha256(HERE / "models/p4" / cfg["models_file"]) != cfg["models_sha256"]:
        raise SystemExit("P4 model file changed")
    with open(HERE / "models/p4" / cfg["models_file"], "rb") as fh:
        p4models = pickle.load(fh)
    blobs = blob_features(v4, args.test_root)
    scenes = test_scenes(args.test_root, pc, cfg["scene_corr"])
    keys = np.asarray([k for k, _ in locations]); idxs = np.asarray([i for _, i in locations], np.int32)
    with threadpool_limits(limits=args.threads):
        p4 = p4_decode(v4, X, keys, idxs, p4models, cfg, blobs, scenes, pc)
    p4_path = inputs / "union_src_p4_fused_scene_pooled.json"
    p4_path.write_text(json.dumps(p4, ensure_ascii=False), encoding="utf-8")
    report["steps"]["p4"] = {"sha256": sha256(p4_path), "matches_recorded": sha256(p4_path) == cfg["output_sha256"], "seconds": round(time.time() - t1, 1)}
    log(f"step 4/5 P4 done, identical to the recorded P4: {report['steps']['p4']['matches_recorded']}", t0)

    # 5 ------------------------------------------------------------------ M1..M4 rules
    t1 = time.time()
    subprocess.run([sys.executable, "-X", "utf8", str(HERE / "reproduce.py"), "--features", str(feats), "--out", str(out / "m4")],
                   check=True, env=env)
    final = out / "m4" / "submission_m3_rm_v0_noncompact_text_cue.json"
    expected = json.loads((HERE / "expected/sha256.json").read_text(encoding="utf-8"))["step5_M4_text_cue"]
    report["steps"]["m4"] = {"sha256": sha256(final), "matches_upload": sha256(final) == expected, "seconds": round(time.time() - t1, 1)}
    report["total_seconds"] = round(time.time() - t0, 1)
    (out / "run_A1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"step 5/5 M1-M4 done -> {final}", t0)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
