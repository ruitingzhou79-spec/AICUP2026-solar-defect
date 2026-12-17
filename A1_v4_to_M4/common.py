"""Shared constants and helpers. All paths are relative to this folder, so the package runs anywhere (Linux / Windows)."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = Path(os.environ.get('A1_INPUTS', HERE / 'inputs'))        # run_A1.py points these at its own outputs
FEATURES = Path(os.environ.get('A1_FEATURES', HERE / 'features'))
EXPECTED = HERE / 'expected'

# Reason sentences. All six are exact sentences from the official training labels (see README, section 文字).
H2 = '研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。'      # hotspot, internal micro-crack / electrical
H1 = '推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。'  # hotspot whose EO pair has a crack
H3 = '可能為旁路二極體故障或電池串內部斷路，使該區工作異常。'              # strip / bypass-diode hotspot
OLD_H3 = '推測可能旁路二極體導通/異常或部分電池串工作異常。'               # v4's strip template (mapped to H3)
C1 = '該模組面板出現破裂，結構損傷波及內部導電結構。'                      # crack whose IR pair has a hotspot
CROBUST = '模組板結構破裂，電流路徑的完整性受到破壞。'                     # other cracks


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(obj, path):
    """Same serialisation as every file uploaded so far (byte-identical output)."""
    Path(path).write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')


def clone(obj):
    return json.loads(json.dumps(obj))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem(key):
    return key.split('/')[-1][:-4]


def pseudo_flags(path=FEATURES / 'test_ir_pseudocolor.csv'):
    return {r['stem']: int(r['pseudocolor']) for r in csv.DictReader(open(path, encoding='utf-8'))}


def fold_votes(path=INPUTS / 'v4_test_scores_votes.npz'):
    """(image key, object index) -> number of v4 fold models (0-5) that voted hotspot."""
    z = np.load(path, allow_pickle=True)
    return {(str(k), int(i)): int(v) for k, i, v in zip(z['object_keys'], z['object_indices'], z['vote_counts'])}


def ir_hotspots(sub):
    return {(k, i) for k, v in sub.items() if '/IR/' in k for i, o in enumerate(v) if o['label'] == 'hotspot'}


def count_ir_hotspots(sub):
    return sum(o['label'] == 'hotspot' for k, v in sub.items() if '/IR/' in k for o in v)


def text_cue(sub):
    """Cross-modal cue rule for reasons; labels and points are untouched.
    crack: C1 if the paired IR image has a hotspot, else CROBUST.
    hotspot: H1 if the paired EO image has a crack; H3 if it already carried a strip template; else H2."""
    out = clone(sub)
    for key, objs in out.items():
        if '/EO/' in key:
            ir_hot = any(o['label'] == 'hotspot' for o in sub[key.replace('/EO/', '/IR/')])
            for o in objs:
                if o['label'] == 'crack':
                    o['reason'] = C1 if ir_hot else CROBUST
        else:
            eo_crack = any(o['label'] == 'crack' for o in sub[key.replace('/IR/', '/EO/')])
            for o in objs:
                if o['label'] != 'hotspot':
                    continue
                if eo_crack:
                    o['reason'] = H1
                elif o.get('reason') in (OLD_H3, H3):
                    o['reason'] = H3
                else:
                    o['reason'] = H2
    for key in sub:  # safety: only reasons may change
        for a, b in zip(sub[key], out[key]):
            assert a['label'] == b['label'] and a['points'] == b['points']
    return out
