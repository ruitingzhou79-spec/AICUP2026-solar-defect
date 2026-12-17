"""Rewrite anomaly reasons with family-specific TRAINING sentences chosen by the cross-modal cue rule.

Only the `reason` field of hotspot/crack objects changes; labels, points, order and solar_panel objects are
byte-identical to the input, so TIoU and text matching are unchanged (matching ignores reasons).

Cue rule (Phase 0): crack with a hotspot in the paired IR image -> C1 (deep); crack without -> a sentence that
is robust to C1/C2. Hotspot with a crack in the paired EO image -> H1-weighted; hotspot that already carried an H3 template
(or, with --strip-from-adjacency, has an adjacent hotspot) -> H3; other hotspots -> H2.
Sentences were chosen on local BERTScore (bert-base-chinese, layer 8, zh baseline, leave-self-out max over each
family's training reasons); see robust_reasons.json and bertscore_matrix*.  No test labels used.
"""
import argparse, json, hashlib, subprocess, sys, collections
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[3]
R = json.loads((Path(__file__).resolve().parent / 'robust_reasons.json').read_text(encoding='utf-8'))
C1 = R['crack_IRhot (C1 .95)']; CROBUST = R['crack_maxmin(C1,C2)']
# H1: the H1-family sentence that is robust across H1/H2/H4 (min 0.704); an exact H1 training sentence, unlike the
# H1-weighted pick, which belongs to the H4 keyword family.
H1 = R['hot_maxmin(H1,H2,H4)']; H3 = R['hot_strip (H3)']
# H2: keep the exact training sentence already used by v4 (ties the best H2 choice at 0.747; avoids 500+ needless edits)
H2 = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'
OLD_H3 = '推測可能旁路二極體導通/異常或部分電池串工作異常。'

ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--strip-from-adjacency', action='store_true', help='treat adjacent hotspot pairs as strip/H3 (only for decoders whose 2nd module is the gated adjacency rule)')
args = ap.parse_args()
src = Path(args.input); sub = json.loads(src.read_text(encoding='utf-8')); out = json.loads(json.dumps(sub))


def adjacent(pa, pb):
    (_, (w, h), _) = cv2.minAreaRect(np.float32(pa)); short = max(min(w, h), 1)
    return 1.5 <= np.linalg.norm(np.mean(pa, 0) - np.mean(pb, 0)) / short <= 2.5


cnt = collections.Counter()
for key, objs in out.items():
    if '/EO/' in key:
        ir_hot = any(o['label'] == 'hotspot' for o in sub[key.replace('/EO/', '/IR/')])
        for o in objs:
            if o['label'] == 'crack':
                o['reason'] = C1 if ir_hot else CROBUST; cnt['crack_C1' if ir_hot else 'crack_robust'] += 1
    else:
        eo_crack = any(o['label'] == 'crack' for o in sub[key.replace('/IR/', '/EO/')])
        hot = [i for i, o in enumerate(objs) if o['label'] == 'hotspot']
        for i in hot:
            o = objs[i]
            strip = o.get('reason') in (OLD_H3, H3) or (args.strip_from_adjacency and any(j != i and adjacent(objs[i]['points'], objs[j]['points']) for j in hot))
            if eo_crack: o['reason'] = H1; cnt['hot_H1'] += 1
            elif strip: o['reason'] = H3; cnt['hot_H3'] += 1
            else: o['reason'] = H2; cnt['hot_H2'] += 1
assert list(out) == list(sub)
for key in sub:
    for a, b in zip(sub[key], out[key]):
        assert a['label'] == b['label'] and a['points'] == b['points']
        if a['label'] == 'solar_panel': assert a == b
p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
chk = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'external/evaluation_kit/author-kit_1012/make_submission.py'), '--check', str(p),
                      '--test-images', str(ROOT / 'external/evaluation_kit/author-kit_1012/test_images.csv')], capture_output=True, text=True, encoding='utf-8')
info = {'input': str(src), 'input_sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'output_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
        'counts': dict(cnt), 'strip_from_adjacency': args.strip_from_adjacency, 'official_check_exit': chk.returncode, 'sentences': {'C1': C1, 'crack_robust': CROBUST, 'H1': H1, 'H2': H2, 'H3': H3}}
p.with_suffix('.info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(info, ensure_ascii=False, indent=1)); print(chk.stdout[-200:])
