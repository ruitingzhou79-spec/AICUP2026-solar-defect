"""P2 probe: image-level presence x within-image top-1 (+ gated adjacent 2nd module), on the exact v4 base.

Pre-registered from the nested 5-fold OOF study (docs/ir_hotspot_v8_ideas.md, section 3):
- Module models: HGB on the existing 124-d thermal features ('abs') and on within-image robust-z of the same
  features ('rel'); five models per kind, each trained on four official folds of GT crops (sqrt group/class
  weights). Test score = mean logit of the five.
- Presence statistic: max abs logit + max rel logit over the image's IR panel objects.
- Presence threshold: argmax of pooled image-level F1 on out-of-fold detector candidates
  (fold k candidates scored by the models that exclude fold k). Fixed before any test inference.
- Selection: highest rel logit (--rank rel) or highest within-image rank(rel)+rank(p99.5 contrast)+rank(image-max
  pixel, only when a single module holds the image maximum) (--rank fused; the last two are training-free blob statistics from blob.py); the 2nd-ranked module is added only if it is a long-axis neighbour
  (centre distance 1.5-2.5 short sides) and its own abs+rel logit >= threshold + 2.
- Optional --scenes: presence = 0.5*image statistic + 0.5*median over the image's scene (label-free thumbnail-
  correlation components, same split), threshold chosen the same way on OOF candidates with training scenes.
- Optional --smooth: average each module's logits with the matched modules of registered near-duplicate
  frames (SIFT+RANSAC homography from unlabeled pixels), for both the OOF threshold and the test decode.
No test labels, no test-dependent tuning. Geometry, object order and the entire EO branch are unchanged.
Retained hotspots keep their v4 reason. New hotspots: H1 template if the paired EO has a predicted crack,
H3 template for the adjacent 2nd module, else the existing H2 template. Demoted -> reason None.
"""
import argparse, json, csv, hashlib, collections, subprocess, sys, pickle
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--cache', required=True, help='pickle of fitted module models keyed (kind, train_folds)')
ap.add_argument('--homog-train', required=True); ap.add_argument('--homog-test', required=True)
ap.add_argument('--smooth', action='store_true'); ap.add_argument('--name', required=True)
ap.add_argument('--rank', choices=['rel', 'fused'], default='rel', help='fused = within-image rank(rel)+rank(p99.5 contrast)+rank(image-max pixel)')
ap.add_argument('--objective', choices=['pooled', 'meanF1'], default='pooled', help='presence threshold objective over OOF folds with positives')
ap.add_argument('--blob-cand', default=None); ap.add_argument('--blob-test', default=None)
ap.add_argument('--scenes', default=None, help='scenes.pkl from scenes.py; enables scene-blend presence = 0.5*image + 0.5*scene median')
ap.add_argument('--scene-corr', type=float, default=0.85)
args = ap.parse_args()

H1 = '推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'
H2 = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
H3 = '推測可能旁路二極體導通/異常或部分電池串工作異常。'
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))


def relz(X, stems):
    Xz = np.zeros_like(X); idx = collections.defaultdict(list)
    for i, s in enumerate(stems): idx[s].append(i)
    for s, ii in idx.items():
        a = X[ii]; med = np.median(a, 0); mad = np.median(np.abs(a - med), 0) * 1.4826 + 1e-6; sd = a.std(0) + 1e-6
        Xz[ii] = np.clip((a - med) / np.maximum(mad, 0.1 * sd), -20, 20)
    return Xz


M = pickle.load(open(args.cache, 'rb'))
FOLD_SETS = {k: tuple(j for j in range(5) if j != k) for k in range(5)}

# ---------- OOF candidates (train) for the presence threshold ----------
C = np.load(ROOT / 'datasets/ir_hotspot_thermal/v1/candidates.npz', allow_pickle=True)
cv_ = C['valid']; CX = C['features'].astype(np.float64); Cs = C['stems']; Cf = C['folds']; Coi = C['object_indices']
CZ = np.zeros_like(CX); CZ[cv_] = relz(CX[cv_], Cs[cv_])
has_hot = {}
for lp in (ROOT / 'train_set/9_16_train_set/train/IR/label').glob('*.json'):
    has_hot[lp.stem] = any(s['label'] == 'hotspot' for s in json.loads(lp.read_text(encoding='utf-8'))['shapes'])
train_polys = {}
for k in range(5):
    P = json.loads((ROOT / f'outputs/ir_hotspot/reclassification_v4/fold{k}/tempered_prior_dedup/predictions.json').read_text(encoding='utf-8'))
    for kk, v in P.items():
        if '/IR/' in kk: train_polys[kk.split('/')[-1][:-4]] = [np.float32(o['points']) for o in v]
oof = collections.defaultdict(dict)  # stem -> obj idx -> (abs logit, rel logit)
for k in range(5):
    sel = (Cf == k) & cv_
    a = lg(M[('abs', FOLD_SETS[k])].predict_proba(CX[sel])[:, 1]); r = lg(M[('rel', FOLD_SETS[k])].predict_proba(CZ[sel])[:, 1])
    for i, x, y in zip(np.where(sel)[0], a, r): oof[str(Cs[i])][int(Coi[i])] = (x, y)


def neighbours(path):
    H = pickle.load(open(path, 'rb'))['H']; nb = collections.defaultdict(list)
    for (a, b), (h, n) in H.items():
        nb[a].append((b, h))
        try: nb[b].append((a, np.linalg.inv(h)))
        except np.linalg.LinAlgError: pass
    return nb


def smooth(scores, polys, nb):
    out = {}
    for a, s in scores.items():
        acc = {i: [np.array(v)] for i, v in s.items()}
        for b, h in nb.get(a, []):
            if b not in scores: continue
            for i in s:
                q = cv2.perspectiveTransform(np.float32([[polys[a][i].mean(0)]]), h)[0, 0]
                if not (0 <= q[0] < 640 and 0 <= q[1] < 512): continue
                for j, p in enumerate(polys[b]):
                    if j in scores[b] and cv2.pointPolygonTest(p, (float(q[0]), float(q[1])), False) >= 0:
                        acc[i].append(np.array(scores[b][j])); break
        out[a] = {i: tuple(np.mean(v, 0)) for i, v in acc.items()}
    return out


if args.smooth:
    oof = smooth(oof, train_polys, neighbours(args.homog_train))
stat = lambda s, cand: max(s[i][0] for i in cand) + max(s[i][1] for i in cand)
stem_fold = {str(st): int(f) for st, f in zip(Cs, Cf)}
keys_ = [st for st, s in oof.items() if s]
vals = np.array([stat(oof[st], list(oof[st])) for st in keys_]); labs = np.array([has_hot[st] for st in keys_]); folds_ = np.array([stem_fold[st] for st in keys_])
best = (-1, None)
for t in np.unique(vals):
    pr = vals >= t
    if args.objective == 'pooled':
        tp = (pr & labs).sum(); f1 = 2 * tp / (pr.sum() + labs.sum())
    else:  # mean of per-fold image F1 over folds that contain positives
        f1 = np.mean([2 * (pr & labs & (folds_ == q)).sum() / max(1, (pr & (folds_ == q)).sum() + (labs & (folds_ == q)).sum())
                      for q in range(5) if (labs & (folds_ == q)).any()])
    if f1 > best[0]: best = (f1, t)
thr = float(best[1])  # image-level threshold (also gates the adjacent 2nd module)


def blend(img_stat, scene_of):
    comp = collections.defaultdict(list)
    for st_, v_ in img_stat.items(): comp[scene_of[st_]].append(v_)
    return {st_: 0.5 * v_ + 0.5 * float(np.median(comp[scene_of[st_]])) for st_, v_ in img_stat.items()}


pres_thr = thr
if args.scenes:
    SCN = pickle.load(open(args.scenes, 'rb'))
    bl = blend({st: v for st, v in zip(keys_, vals)}, SCN[('train', args.scene_corr)])
    bv = np.array([bl[st] for st in keys_]); bestb = (-1, None)
    for t in np.unique(bv):
        pr = bv >= t
        if args.objective == 'pooled':
            tp = (pr & labs).sum(); f1 = 2 * tp / (pr.sum() + labs.sum())
        else:
            f1 = np.mean([2 * (pr & labs & (folds_ == q)).sum() / max(1, (pr & (folds_ == q)).sum() + (labs & (folds_ == q)).sum())
                          for q in range(5) if (labs & (folds_ == q)).any()])
        if f1 > bestb[0]: bestb = (f1, t)
    pres_thr = float(bestb[1])

# ---------- test ----------
V4 = ROOT / 'outputs/ir_hotspot/test_tempered_v4_20261111'
F = np.load(V4 / 'test_features.npz', allow_pickle=True)
TX = F['features'].astype(np.float64); Tk = F['object_keys']; Ti = F['object_indices']; TZ = relz(TX, Tk)
ta = np.mean([lg(M[('abs', FOLD_SETS[k])].predict_proba(TX)[:, 1]) for k in range(5)], 0)
tr = np.mean([lg(M[('rel', FOLD_SETS[k])].predict_proba(TZ)[:, 1]) for k in range(5)], 0)
sub = json.loads((V4 / 'submission_ir_hotspot_tempered_5fold.json').read_text(encoding='utf-8'))
test_polys = {k.split('/')[-1][:-4]: [np.float32(o['points']) for o in v] for k, v in sub.items() if '/IR/' in k}
ts = collections.defaultdict(dict)
for k, i, x, y in zip(Tk, Ti, ta, tr):
    if sub[str(k)][int(i)]['label'] in ('solar_panel', 'hotspot'): ts[str(k).split('/')[-1][:-4]][int(i)] = (x, y)
if args.smooth:
    ts = smooth(ts, test_polys, neighbours(args.homog_test))


def adjacent(pa, pb):
    (_, (w, h), _) = cv2.minAreaRect(np.float32(pa)); short = max(min(w, h), 1)
    return 1.5 <= np.linalg.norm(np.mean(pa, 0) - np.mean(pb, 0)) / short <= 2.5


pc = {r['stem']: int(r['pseudocolor']) for r in csv.DictReader(open(ROOT / 'outputs/phase0/07_testset/test_ir_pseudocolor.csv'))}
test_img_stat = {st: stat(s_, list(s_)) for st, s_ in ts.items() if s_}
test_pres = blend(test_img_stat, SCN[('test', args.scene_corr)]) if args.scenes else test_img_stat
from scipy.stats import rankdata
BT = None
if args.rank == 'fused':
    b = np.load(args.blob_test); BT = {(str(k).split('/')[-1][:-4], int(i)): f for k, i, f in zip(b['key'], b['idx'], b['f'])}


def ranked(stem, s):
    cand = list(s)
    if BT is None: return sorted(cand, key=lambda i: -s[i][1])
    lm = np.array([BT[(stem, i)][2] for i in cand])
    # image-max pixel only counts when exactly one module holds the image maximum (inferno white end saturates)
    lmr = rankdata(lm) if (lm >= lm.max() - 1e-3).sum() == 1 else np.zeros(len(cand))
    f = rankdata([s[i][1] for i in cand]) + rankdata([BT[(stem, i)][3] for i in cand]) + lmr
    fr = dict(zip(cand, f)); return sorted(cand, key=lambda i: (-fr[i], -s[i][1]))


out = json.loads(json.dumps(sub)); cnt = collections.Counter(); changes = []
for key, objs in out.items():
    if '/IR/' not in key: continue
    stem = key.split('/')[-1][:-4]; dom = 'pseudo' if pc[stem] else 'gray'
    eo_crack = any(o['label'] == 'crack' for o in sub[key.replace('/IR/', '/EO/')])
    s = ts.get(stem, {}); chosen = {}
    if s and test_pres[stem] >= pres_thr:
        order = ranked(stem, s); chosen[order[0]] = H1 if eo_crack else H2
        if len(order) > 1 and adjacent(objs[order[0]]['points'], objs[order[1]]['points']) and s[order[1]][0] + s[order[1]][1] >= thr + 2:
            chosen[order[1]] = H3
    for i, o in enumerate(objs):
        if o['label'] not in ('solar_panel', 'hotspot'): continue
        before = o['label']; after = 'hotspot' if i in chosen else 'solar_panel'
        if before != after:
            o['label'] = after; o['reason'] = chosen[i] if after == 'hotspot' else None
            changes.append({'key': key, 'index': i, 'to': after, 'abs_rel_logit': list(map(float, s.get(i, (np.nan, np.nan))))})
            cnt[(dom, 'promoted' if after == 'hotspot' else 'demoted')] += 1
        cnt[(dom, 'hotspot_after')] += after == 'hotspot'; cnt[(dom, 'hotspot_before')] += before == 'hotspot'
    cnt[(dom, 'images_with_hotspot')] += bool(chosen)
assert list(out) == list(sub)
for key in sub:
    assert len(out[key]) == len(sub[key])
    for a, b in zip(sub[key], out[key]):
        assert a['points'] == b['points']
        if '/EO/' in key: assert a == b
p = OUT / f'submission_{args.name}.json'; p.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
chk = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'external/evaluation_kit/author-kit_1012/make_submission.py'), '--check', str(p),
                      '--test-images', str(ROOT / 'external/evaluation_kit/author-kit_1012/test_images.csv')], capture_output=True, text=True, encoding='utf-8')
summary = {'args': vars(args), 'presence_threshold': pres_thr, 'image_threshold_for_2nd_module': thr, 'oof_image_f1': float(best[0]),
           'oof_scene_blend_f1': float(bestb[0]) if args.scenes else None,
           'counts': {f'{a}_{b}': int(c) for (a, b), c in sorted(cnt.items())},
           'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'official_check_exit': chk.returncode,
           'base_sha256': hashlib.sha256((V4 / 'submission_ir_hotspot_tempered_5fold.json').read_bytes()).hexdigest()}
(OUT / f'summary_{args.name}.json').write_text(json.dumps({'summary': summary, 'changes': changes}, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT / f'official_format_check_{args.name}.log').write_text(chk.stdout + chk.stderr, encoding='utf-8')
print(json.dumps(summary, indent=1, ensure_ascii=False)); print(chk.stdout[-250:])
