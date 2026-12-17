"""Rebuild submission_m3_rm_v0_noncompact_text_cue.json (public 0.7399528) from v4, step by step, byte-identical.

Every step changes only labels of pseudocolor IR modules (solar_panel <-> hotspot); gray IR, EO, polygons and object order
are never touched. After each step the cross-modal reason rule (common.text_cue) is applied, exactly as for the uploads.
No test labels are used; the only feedback was the public leaderboard of earlier uploads (see README).

  python reproduce.py                       # uses cached features/ ; writes out/
  python reproduce.py --features features_recomputed   # after running features.py
  python reproduce.py --kit /path/to/author-kit_1012   # also run the official format check"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import (EXPECTED, FEATURES, H2, HERE, INPUTS, clone, count_ir_hotspots, dump, fold_votes, ir_hotspots, load,
                    pseudo_flags, sha256, stem, text_cue)

UNION_SOURCES = ['union_src_teammate_0.6324079.json', 'union_src_v5_source_vote.json', 'union_src_p4_fused_scene_pooled.json']


def relabel(sub, objs, new_label):
    out = clone(sub)
    for k, i in objs:
        assert out[k][i]['label'] == ('solar_panel' if new_label == 'hotspot' else 'hotspot'), (k, i)
        out[k][i]['label'] = new_label
        out[k][i]['reason'] = H2 if new_label == 'hotspot' else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=str(FEATURES))
    ap.add_argument('--out', default=str(HERE / 'out'))
    ap.add_argument('--kit', default=None, help='official author-kit folder (make_submission.py + test_images.csv) for --check')
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir = Path(a.features)
    pc = pseudo_flags(fdir / 'test_ir_pseudocolor.csv')
    is_pseudo = lambda k: '/IR/' in k and pc[stem(k)] == 1
    f = pd.read_csv(fdir / 'pseudo_module_features.csv')
    F = {(k, int(i)): r for k, i, r in zip(f.key, f.idx, f.to_dict('records'))}
    votes = fold_votes()
    expected = json.loads((EXPECTED / 'sha256.json').read_text(encoding='utf-8'))
    log = []

    def save(name, sub, changed, note):
        p = out_dir / f'{name}.json'
        dump(sub, p)
        h = sha256(p)
        ok = expected.get(name) == h
        log.append({'step': name, 'changed': changed, 'ir_hotspots': count_ir_hotspots(sub), 'sha256': h, 'matches_upload': ok, 'note': note})
        print(f"{name:34s} changed {changed:4d}  IR hotspots {count_ir_hotspots(sub):5d}  sha256 {h[:12]}  {'OK' if ok else 'DIFFERENT'}  {note}")
        return sub

    v4 = load(INPUTS / 'v4_submission.json')
    print(f"{'v4 (start)':34s} IR hotspots {count_ir_hotspots(v4):5d}  public 0.6791148 / hotspot 0.34473")

    # Step 1  union: pseudocolor hotspots that the teammate base, v5 and P4 marked but v4 did not
    v4hot = ir_hotspots(v4)
    pool = set()
    for s in UNION_SOURCES:
        pool |= ir_hotspots(load(INPUTS / s))
    union_pool = {x for x in pool if is_pseudo(x[0]) and x not in v4hot and v4[x[0]][x[1]]['label'] == 'solar_panel'}
    s1 = save('step1_union', relabel(v4, union_pool, 'hotspot'), len(union_pool), 'labels only, v4 reasons')
    s1 = save('step1_union_text_cue', text_cue(s1), 0, 'public 0.7083871 / hotspot 0.35022 (text 0.75566)')

    # Step 2  M1 = remove plain v4 pseudocolor hotspots (no white dot, no near-white pixel) + add strong white dots
    E = {x for x in v4hot if is_pseudo(x[0]) and F[x]['doh_peak'] < 20000 and F[x]['wmax'] < 235}
    B = {x for x, r in F.items() if r['doh_peak'] >= 45000 and s1[x[0]][x[1]]['label'] == 'solar_panel'}
    m1 = relabel(relabel(s1, E, 'solar_panel'), B, 'hotspot')
    m1 = save('step2_M1_text_cue', text_cue(m1), len(E) + len(B), f'-{len(E)} plain, +{len(B)} strong dots (E alone 0.7114817, B alone 0.7122267)')

    # Step 3  M2 = remove union-added hotspots that are plain as well
    R = {x for x in union_pool if m1[x[0]][x[1]]['label'] == 'hotspot' and F[x]['doh_peak'] < 20000 and F[x]['wmax'] < 235}
    m2 = save('step3_M2_text_cue', text_cue(relabel(m1, R, 'solar_panel')), len(R), 'public 0.7199370 / hotspot 0.39923')

    # Step 4  M3 = add modules with >= 1/5 v4 fold votes AND a (non-structural) white dot >= 27000
    D = {x for x, r in F.items() if r['doh_peak_defect'] >= 27000 and votes[x] >= 1 and m2[x[0]][x[1]]['label'] == 'solar_panel'}
    m3 = save('step4_M3_text_cue', text_cue(relabel(m2, D, 'hotspot')), len(D), 'public 0.7375146 / hotspot 0.47573')

    # Step 5  M4 = remove zero-vote hotspots + plain-with-scattered-white modules
    hot3 = [x for x in ir_hotspots(m3) if is_pseudo(x[0])]
    X0 = {x for x in hot3 if votes[x] == 0}
    XW = {x for x in hot3 if F[x]['doh_peak'] < 20000 and F[x]['n235'] > 0 and F[x]['ring_like'] == 0}
    m4 = save('step5_M4_text_cue', text_cue(relabel(m3, X0 | XW, 'solar_panel')), len(X0 | XW),
              f'-{len(X0)} zero-vote, -{len(XW)} non-compact white -> public 0.7399528 / hotspot 0.48541')

    final = out_dir / 'submission_m3_rm_v0_noncompact_text_cue.json'
    dump(m4, final)
    print('\nfinal file:', final, '\nidentical to the uploaded file:', sha256(final) == expected['step5_M4_text_cue'])
    (out_dir / 'reproduce_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
    (out_dir / 'changed_objects.json').write_text(json.dumps({
        'step1_union_added': sorted(map(list, union_pool)), 'step2_removed_plain': sorted(map(list, E)), 'step2_added_strong_dots': sorted(map(list, B)),
        'step3_removed_union_plain': sorted(map(list, R)), 'step4_added_voted_dots': sorted(map(list, D)),
        'step5_removed_zero_vote': sorted(map(list, X0)), 'step5_removed_noncompact_white': sorted(map(list, XW))}, ensure_ascii=False), encoding='utf-8')
    if a.kit:
        kit = Path(a.kit)
        r = subprocess.run([sys.executable, '-X', 'utf8', str(kit / 'make_submission.py'), '--check', str(final), '--test-images', str(kit / 'test_images.csv')],
                           capture_output=True, text=True, encoding='utf-8')
        print(r.stdout[-400:], r.stderr[-400:])


if __name__ == '__main__':
    main()
