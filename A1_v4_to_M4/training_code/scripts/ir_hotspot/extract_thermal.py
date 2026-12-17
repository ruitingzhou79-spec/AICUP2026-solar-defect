"""Extract panel-masked local/neighbor intensity features from original IR JPEGs.

No labels are used in feature construction. Keep v1 row IDs and indices, marking
excluded/below-confidence rows invalid rather than silently changing alignment.
Per-image chunks are resumable only with exactly the same code/source recipe.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from aicup.ir_hotspot_crops import load_rgb, sha256_file
from aicup.ir_thermal_features import RECIPE, image_features
from scripts.ir_hotspot.extract_pretrained import atomic_json, atomic_npz, object_hash


def run(args):
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.competition
    meta = json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    base = json.loads((source/'base_predictions.json').read_text(encoding='utf-8'))
    gt = json.loads((source/'ground_truth_raw.json').read_text(encoding='utf-8'))
    hashes = json.loads((source/'source_image_hashes.json').read_text(encoding='utf-8'))
    data = {}
    for name, filename in (('gt', 'gt_crops.npz'), ('candidates', 'candidate_crops.npz')):
        if sha256_file(source/filename) != meta['outputs'][filename]['sha256']:
            raise ValueError(f'Changed source {filename}')
        with np.load(source/filename, allow_pickle=False) as z:
            data[name] = {k: z[k] for k in z.files if k != 'images'}
    for filename in ('base_predictions.json', 'ground_truth_raw.json'):
        if sha256_file(source/filename) != meta['outputs'][filename]['sha256']:
            raise ValueError(f'Changed source {filename}')
    recipe = {'feature_recipe': RECIPE, 'confidence': .25,
        'context': 'GT polygons for GT features; fixed confidence>=.25 polygons for candidate features',
        'image_hashes_sha256': sha256_file(source/'source_image_hashes.json'),
        'source_manifest_sha256': sha256_file(source/'metadata.json'),
        'code': {p: sha256_file(ROOT/p) for p in ('aicup/ir_thermal_features.py', 'scripts/ir_hotspot/extract_thermal.py')},
        'object_sources': {p: sha256_file(source/p) for p in ('base_predictions.json', 'ground_truth_raw.json')}}
    identity = object_hash(recipe)
    manifest = args.out/'recipe.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))['fingerprint'] != identity:
        raise ValueError('Cache recipe changed; use a new --out directory')
    atomic_json(manifest, {'fingerprint': identity, 'recipe': recipe})
    keys = sorted(set(data['gt']['keys'].tolist()) | set(data['candidates']['keys'].tolist()))
    rows = {name: {} for name in data}
    for name, records in data.items():
        for row, (key, index) in enumerate(zip(records['keys'], records['object_indices'])):
            rows[name].setdefault(key, []).append((row, int(index)))
    chunks = args.out/'chunks'
    chunks.mkdir(exist_ok=True)

    def extract(key):
        stem = Path(key).stem
        chunk = chunks/f'{stem}.json'
        path = Path(meta['train_root']).parent/key
        if sha256_file(path) != hashes[stem]:
            raise ValueError(f'Changed raw IR image: {stem}')
        if chunk.exists():
            cached = json.loads(chunk.read_text(encoding='utf-8'))
            if cached['fingerprint'] != identity or cached['key'] != key:
                raise ValueError('Invalid chunk provenance')
            return cached
        image = load_rgb(path)
        result = {'fingerprint': identity, 'key': key, 'gt': [], 'candidates': []}
        for name, objects in (('gt', gt[key]), ('candidates', base[key])):
            indices = [i for i, obj in enumerate(objects) if name == 'gt' or float(obj.get('score', 1.)) >= .25]
            features = image_features(image, [objects[i] for i in indices])
            by_index = dict(zip(indices, features))
            for row, index in rows[name].get(key, []):
                result[name].append({'row': row, 'index': index, 'features': by_index.get(index),
                    'excluded': 'below_confidence' if index not in by_index else ('invalid_patch' if by_index[index] is None else None)})
        atomic_json(chunk, result)
        return result

    started = time.perf_counter()
    packed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i, result in enumerate(executor.map(extract, keys)):
            packed.append(result)
            if i % 50 == 0 or i == len(keys)-1:
                print(f'{i+1}/{len(keys)} IR images, elapsed={time.perf_counter()-started:.1f}s', flush=True)
    exclusions = []
    names = None
    for name, records in data.items():
        all_rows = [row for part in packed for row in part[name]]
        if sorted(row['row'] for row in all_rows) != list(range(len(records['ids']))):
            raise ValueError('Feature row alignment is incomplete or duplicated')
        if names is None:
            names = sorted(next(row['features'] for row in all_rows if row['features'] is not None))
        matrix = np.zeros((len(records['ids']), len(names)), np.float32)
        valid = np.zeros(len(matrix), bool)
        for row in all_rows:
            if row['features'] is None:
                exclusions.append({'dataset': name, 'id': str(records['ids'][row['row']]), 'reason': row['excluded']})
                continue
            if sorted(row['features']) != names:
                raise ValueError('Feature schema mismatch')
            matrix[row['row']] = [row['features'][k] for k in names]
            valid[row['row']] = True
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite feature')
        output = args.out/f'{name}.npz'
        atomic_npz(output, features=matrix, feature_names=np.array(names), valid=valid, **records)
        filename = 'gt_crops.npz' if name == 'gt' else 'candidate_crops.npz'
        atomic_json(args.out/f'{name}.meta.json', {'complete': True, 'fingerprint': identity,
            'recipe': {**recipe, 'source_sha256': sha256_file(source/filename)},
            'output_sha256': sha256_file(output), 'rows': len(matrix), 'valid': int(valid.sum()), 'dim': len(names)})
        print(f'{name}: {valid.sum()}/{len(valid)} valid, {len(names)} features', flush=True)
    atomic_json(args.out/'exclusions.json', exclusions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--competition', type=Path, default=ROOT/'datasets/ir_hotspot_competition')
    parser.add_argument('--out', type=Path, default=ROOT/'datasets/ir_hotspot_thermal/v1')
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args())
