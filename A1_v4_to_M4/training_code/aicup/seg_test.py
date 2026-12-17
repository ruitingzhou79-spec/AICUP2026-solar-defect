"""Test-only inference utilities. No training or test annotations are read here."""
from __future__ import annotations

from collections import Counter
import csv
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from shapely.strtree import STRtree

from aicup.data import REPO, ANOMALY_OF
from aicup.ir_palette import Inverter, to_gray_any
from aicup.official_eval import kit_polygon
from aicup.reasons import reason_for
from aicup.seg_polygons import polygon
from aicup.separate_seg import read_json, sha256

KIT = REPO / 'external/evaluation_kit/author-kit_1012'
TEST_CONFIG = REPO / 'configs/separate_seg/test_submission_v1.json'


def atomic_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False,
                  indent=None if compact else 2, separators=(',', ':') if compact else None)
    temp.replace(path)


def check_config(path):
    c = read_json(path)
    if c['schema'] != 1 or c['polygon_policy'] != 'recursive_fallback' or not c['retina_masks']:
        raise ValueError('Expected repaired original-resolution polygons')
    if c['exclusive_iou'] is not None or c['ir_conversion'] != 'lightness':
        raise ValueError('This workflow retains raw classes and the validated lightness IR conversion')
    if c['fusion']['method'] != 'same_class_seed_iou_mean_zero' or not 0 < c['fusion']['iou'] <= 1:
        raise ValueError('Unknown fusion policy')
    if c['reason_mode'] not in ('reference_then_cue', 'cue', 'single'):
        raise ValueError('Unknown reason mode')
    if set(c['thresholds']) != {'crack', 'hotspot', 'solar_panel'}:
        raise ValueError('Expected thresholds for three classes')
    if not all(c['confidence_floor'] <= t < 1 for t in c['thresholds'].values()) or not 0 < c['confidence_floor'] < 1:
        raise ValueError('Invalid thresholds')
    if not 0 < c['nms_iou'] <= 1 or c['max_det'] != 500 or c['simplify_px'] < 0:
        raise ValueError('Invalid NMS/polygon settings')
    for mod, label in ANOMALY_OF.items():
        if c['modalities'][mod] != {'multi_label': mod == 'IR', 'anomaly': label}:
            raise ValueError('Expected EO single label / IR multi-label')
    return c


def load_test_ids(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [r['filename'] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty/duplicate test-image list')
    for key in ids:
        parts = PurePosixPath(key).parts
        if len(parts) != 4 or parts[0] != 'test' or parts[1] not in ANOMALY_OF or parts[2] != 'image':
            raise ValueError(f'Noncanonical test key: {key}')
        if not parts[3].endswith('.jpg') or '\\' in key or ':' in key or '..' in parts or '/'.join(parts) != key:
            raise ValueError(f'Unsafe test key: {key}')
    eo = {PurePosixPath(k).name for k in ids if '/EO/' in k}
    ir = {PurePosixPath(k).name for k in ids if '/IR/' in k}
    if not eo or eo != ir:
        raise ValueError('Test EO/IR names must pair exactly')
    return ids


def write_test_ids(path, ids):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['filename'])
        writer.writerows([k] for k in ids)


def require_separate_output(out, protected):
    out = Path(out).resolve()
    for raw in protected:
        raw = Path(raw).resolve()
        if out == raw or raw in out.parents or out in raw.parents:
            raise ValueError(f'Output must be separate from inputs: {out} / {raw}')


def checkpoint_info(data_root, project, mod, fold, smoke=False):
    split = Path(data_root) / mod / f'fold{fold}/split.json'
    data = split.with_name('data.yaml')
    weights = Path(project) / f'{mod}_fold{fold}/weights/best.pt'
    experiment = weights.parent.parent / 'experiment.json'
    for p in (split, data, weights, experiment):
        if not p.is_file():
            raise FileNotFoundError(f'Missing existing model/data metadata: {p}')
    meta, exp = read_json(split), read_json(experiment)
    identity = exp['identity']
    if exp.get('status') != 'complete' or bool(identity['smoke']) != smoke or bool(meta['smoke']) != smoke:
        raise ValueError(f'{mod} fold{fold}: incomplete or wrong smoke/formal checkpoint')
    if (meta['modality'], meta['fold']) != (mod, fold) or (identity['modality'], identity['fold']) != (mod, fold):
        raise ValueError('Checkpoint identity mismatch')
    if identity['split_sha256'] != sha256(split) or identity['data_sha256'] != sha256(data):
        raise ValueError('Training split/data metadata changed')
    digest = sha256(weights)
    if digest != exp.get('best_sha256'):
        raise ValueError(f'Checkpoint hash mismatch: {weights}')
    if meta['config']['names'] != [ANOMALY_OF[mod], 'solar_panel'] or read_json(data)['names'] != meta['config']['names']:
        raise ValueError('Unexpected training class mapping')
    return {'job': f'{mod}_fold{fold}', 'modality': mod, 'fold': fold,
            'weights': str(weights.resolve()), 'weights_sha256': digest,
            'experiment_sha256': sha256(experiment), 'split_sha256': sha256(split),
            'imgsz': identity['train_args']['imgsz'], 'names': meta['config']['names'],
            'ir_normalize': meta['config']['ir_normalize'], 'smoke': smoke}


def versions_and_devices(devices):
    if importlib.metadata.version('ultralytics') != '8.4.177':
        raise RuntimeError('Keep ultralytics==8.4.177; install requirements-separate-seg.txt')
    import torch
    info = {'ultralytics': '8.4.177', 'torch': torch.__version__, 'devices': []}
    for device in devices:
        if device == 'cpu':
            continue
        i = int(device)
        if not torch.cuda.is_available() or i >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {i} not visible; check GPU allocation/CUDA_VISIBLE_DEVICES')
        info['devices'].append({'index': i, 'name': torch.cuda.get_device_name(i),
                                'memory_gib': torch.cuda.get_device_properties(i).total_memory / 1024**3})
    return info


def decode_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable test image: {path}')
    return image


def prepare_test(test_root, official_csv, out, config, smoke=False, resume=False):
    """Prepare IR once, validate all canonical keys, preserve raw pixels/files."""
    test_root, out = Path(test_root).resolve(), Path(out).resolve()
    require_separate_output(out, [test_root])
    full_ids = load_test_ids(official_csv)
    if not smoke and len(full_ids) != 2 * config['expected_pairs']:
        raise ValueError('Official image count differs from configured test set')
    for mod in ANOMALY_OF:
        expected = {PurePosixPath(k).name for k in full_ids if f'/{mod}/' in k}
        actual = {p.name for p in (test_root / mod / 'image').glob('*.jpg')}
        if actual != expected:
            raise ValueError(f'{mod} test images differ: missing={sorted(expected-actual)[:5]}, extra={sorted(actual-expected)[:5]}. Upload the complete original test directory.')
    ids = full_ids
    if smoke:
        # Two paired frames only; explicit smoke outputs are never named submission.json.
        chosen = sorted({PurePosixPath(k).name for k in ids})[:2]
        ids = [k for k in ids if PurePosixPath(k).name in chosen]
    signature = {'test_root': str(test_root), 'official_csv_sha256': sha256(official_csv),
                 'ir_conversion': config['ir_conversion'], 'smoke': smoke,
                 'source_hashes': {k: sha256(test_root.joinpath(*PurePosixPath(k).parts[1:])) for k in ids}}
    ready = out / 'test_manifest.json'
    if ready.exists():
        existing = read_json(ready)
        if not resume or existing['signature'] != signature:
            raise ValueError('Existing test assets differ; choose a new output name')
        verify_test_assets(ready)
        return existing
    out.mkdir(parents=True, exist_ok=True)
    inv, images = Inverter(method='lightness'), {}
    for i, key in enumerate(ids):
        mod, name = PurePosixPath(key).parts[1], PurePosixPath(key).name
        raw = test_root / mod / 'image' / name
        bgr = decode_image(raw)
        h, w = bgr.shape[:2]
        source, info = raw, {'pseudocolor': False}
        if mod == 'IR':
            gray, info = to_gray_any(bgr[..., ::-1], inv)
            source = out / 'IR' / (Path(name).stem + '.png')
            source.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode('.png', gray)
            if not ok:
                raise IOError(source)
            encoded.tofile(source)
        images[key] = {'source': str(raw), 'source_sha256': signature['source_hashes'][key],
                       'prepared': str(source), 'prepared_sha256': sha256(source),
                       'width': w, 'height': h, **info}
        if i % 100 == 0:
            print('PREPARE TEST', i + 1, '/', len(ids), flush=True)
    write_test_ids(out / 'test_images.csv', ids)
    result = {'schema': 1, 'signature': signature, 'images': images,
              'test_images_csv': str(out / 'test_images.csv'), 'csv_sha256': sha256(out / 'test_images.csv'),
              'pseudocolor_IR': sum(v['pseudocolor'] for k, v in images.items() if '/IR/' in k)}
    atomic_json(ready, result)
    return result


def verify_test_assets(path, modality=None):
    d = read_json(path)
    if sha256(d['test_images_csv']) != d['csv_sha256'] or set(load_test_ids(d['test_images_csv'])) != set(d['images']):
        raise ValueError('Prepared test list changed')
    for key, row in d['images'].items():
        if modality and f'/{modality}/' not in key:
            continue
        for field in ('source', 'prepared'):
            if sha256(row[field]) != row[field + '_sha256']:
                raise ValueError(f'Test pixel bytes changed: {key}/{field}')
    return d


def iou(a, b):
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter else 0.


def fuse_image(model_objects, thresholds, merge_iou=.5):
    """Class-wise seed matching. One vote/model; missing class detections contribute zero.

    Keep the highest-confidence member's polygon, not averaged/unrelated vertex indices.
    STRtree only filters candidates; deterministic ordering and exact polygon IoU decide matches.
    """
    if not model_objects:
        raise ValueError('No model predictions')
    output = []
    for label in sorted(thresholds):
        members = [(m, j, o) for m, objs in enumerate(model_objects) for j, o in enumerate(objs) if o['label'] == label]
        members.sort(key=lambda r: (-r[2]['score'], r[0], r[1]))
        if not members:
            continue
        polys = [kit_polygon(o['points']) for _, _, o in members]
        if any(p is None for p in polys):
            raise ValueError('Invalid candidate polygon')
        tree, used = STRtree(polys), set()
        for i, (m, _, obj) in enumerate(members):
            if i in used:
                continue
            votes = {}
            # Anchor remains fixed: chain-connected neighbouring panels cannot grow a cluster.
            for j in sorted(int(x) for x in tree.query(polys[i])):
                if j in used or iou(polys[i], polys[j]) < merge_iou:
                    continue
                used.add(j)
                model, _, candidate = members[j]
                if model not in votes:  # sorted by score; duplicates from a model never add votes
                    votes[model] = candidate['score']
            score = math.fsum(votes.values()) / len(model_objects)
            if score >= thresholds[label]:
                output.append({'label': label, 'points': obj['points'], 'score': score,
                               'support': len(votes), 'seed_model': m,
                               'model_scores': {str(k): v for k, v in sorted(votes.items())}})
    return sorted(output, key=lambda o: (-o['score'], o['label'], o['seed_model']))


def submission_points(points, width, height):
    """Enforce the official 100-vertex limit only when necessary; record geometric change."""
    before = kit_polygon(points)
    if before is None:
        raise ValueError('Invalid geometry before submission')
    p = np.asarray(points, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > [width, height]).any():
        raise ValueError('Out-of-bounds/non-finite polygon')
    epsilon = .5
    while len(p) > 100:
        simplified = polygon(points, width, height, epsilon)
        if simplified is None:
            raise ValueError('Cannot simplify submission polygon safely')
        p = np.asarray(simplified)
        epsilon *= 1.25
        if epsilon > max(width, height):
            raise ValueError('Cannot satisfy 100-vertex limit')
    result = np.round(p, 3).tolist()
    after = kit_polygon(result)
    if after is None or not 3 <= len(result) <= 100:
        raise ValueError('Invalid polygon after submission rounding')
    agreement = iou(before, after)
    if agreement < .98:
        raise ValueError(f'100-vertex conversion changes geometry too much: IoU={agreement:.4f}')
    return result, agreement


def assign_reasons(submission, mode, reference=None, threshold=.5):
    """Reuse prior *predicted* reasons only on same-class one-to-one IoU matches; never GT."""
    stats = Counter()
    for key, objs in submission.items():
        partner = key.replace('/EO/', '/IR/') if '/EO/' in key else key.replace('/IR/', '/EO/')
        has_anomaly = any(o['label'] != 'solar_panel' for o in submission.get(partner, []))
        for obj in objs:
            if obj['label'] != 'solar_panel':
                obj['reason'] = reason_for(obj['label'], has_anomaly, mode='single' if mode == 'single' else 'cue')
                stats['fallback'] += 1
        if mode != 'reference_then_cue':
            continue
        refs = (reference or {}).get(key, [])
        pairs = []
        for i, obj in enumerate(objs):
            if obj['label'] == 'solar_panel':
                continue
            for j, ref in enumerate(refs):
                if ref['label'] != obj['label']:
                    continue
                overlap = iou(kit_polygon(obj['points']), kit_polygon(ref['points']))
                if overlap >= threshold:
                    pairs.append((-overlap, i, j))
        used, used_ref = set(), set()
        for _, i, j in sorted(pairs):
            if i not in used and j not in used_ref:
                objs[i]['reason'] = refs[j]['reason']
                used.add(i); used_ref.add(j)
                stats['reference_matched'] += 1
                stats['fallback'] -= 1
    return dict(stats)


def read_reason_reference(path):
    if path is None:
        return None
    data = read_json(path)
    if data['kind'] != 'previous_submission_predictions_NOT_ground_truth':
        raise ValueError('Invalid reason-reference provenance')
    refs = data['predictions']
    for key, objs in refs.items():
        for obj in objs:
            mod = PurePosixPath(key).parts[1]
            if obj['label'] != ANOMALY_OF[mod] or kit_polygon(obj['points']) is None:
                raise ValueError('Invalid reason-reference object')
            if not isinstance(obj.get('reason'), str) or not obj['reason'].strip() or len(obj['reason']) > 500:
                raise ValueError('Blank/invalid reference reason')
    return refs
