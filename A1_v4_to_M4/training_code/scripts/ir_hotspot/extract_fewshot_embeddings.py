"""Frozen ImageNet features on thermal-v3's consistent polygon-interior crops.

No fitting or label-dependent transformation occurs here. RGB outside the valid
polygon interior is median-filled; GT and candidate use the same 64x128 warp.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from aicup.ir_hotspot_crops import load_rgb, read_json_unique, sha256_file
from aicup.ir_pretrained import FrozenEncoder, image_array_sha256
from aicup.ir_thermal_features import panel_patch, RECIPE
from scripts.ir_hotspot.extract_pretrained import atomic_json, atomic_npz, object_hash


def rgb_panel_patch(rgb, points):
    _, mask, patch = panel_patch(rgb, points)
    patch = patch.copy()
    patch[~mask] = np.rint(np.median(patch[mask], axis=0)).astype(np.uint8)
    return patch


def run(args):
    cv2.setNumThreads(1)
    source, thermal = args.competition, args.thermal
    metadata = read_json_unique(source/'metadata.json')
    for name in ('base_predictions.json', 'ground_truth_raw.json', 'source_image_hashes.json'):
        if sha256_file(source/name) != metadata['outputs'][name]['sha256']:
            raise ValueError(f'Changed original source: {name}')
    sources = {'gt': read_json_unique(source/'ground_truth_raw.json'),
               'candidates': read_json_unique(source/'base_predictions.json')}
    image_hashes = read_json_unique(source/'source_image_hashes.json')
    data, tm = {}, {}
    for name in ('gt', 'candidates'):
        tm[name] = read_json_unique(thermal/f'{name}.meta.json')
        if not tm[name]['complete'] or sha256_file(thermal/f'{name}.npz') != tm[name]['output_sha256']:
            raise ValueError('Incomplete/changed thermal cache')
        for path, checksum in tm[name]['recipe']['code'].items():
            if sha256_file(ROOT/path) != checksum:
                raise ValueError('Thermal source code changed')
        with np.load(thermal/f'{name}.npz', allow_pickle=False) as z:
            data[name] = {k: z[k] for k in z.files if k not in ('features', 'feature_names')}
    encoder = FrozenEncoder(backbone='mobilenet_v3_small', size=128, batch=64, threads=args.threads)
    encoder_info = {**encoder.metadata, 'source_resolution_note': 'Original JPEG -> consistent64x128 minimum-rectangle polygon-interior crop; RGB median fill outside; resize128x128'}
    common = {'encoder': encoder_info, 'crop_recipe': RECIPE, 'padding': 'per-channel median of valid polygon interior',
        'source_manifest_sha256': sha256_file(source/'metadata.json'),
        'source_image_hashes_sha256': sha256_file(source/'source_image_hashes.json'),
        'thermal_recipe_fingerprint': tm['gt']['fingerprint'],
        'code': {p: sha256_file(ROOT/p) for p in ('scripts/ir_hotspot/extract_fewshot_embeddings.py',
            'aicup/ir_pretrained.py', 'aicup/ir_thermal_features.py', 'aicup/ir_hotspot_crops.py', 'aicup/modules.py')}}
    identity = object_hash(common)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'recipe.json'
    if manifest.exists() and read_json_unique(manifest)['fingerprint'] != identity:
        raise ValueError('Changed cache recipe; use a new output directory')
    atomic_json(manifest, {'fingerprint': identity, 'recipe': common})
    keys = sorted(set(data['gt']['keys']) | set(data['candidates']['keys']))
    lookup = {name: {} for name in data}
    for name, d in data.items():
        for row in np.flatnonzero(d['valid']):
            lookup[name].setdefault(str(d['keys'][row]), []).append((int(row), int(d['object_indices'][row])))
    matrices = {name: np.zeros((len(d['ids']), 576), np.float32) for name, d in data.items()}
    seen = {name: np.zeros(len(d['ids']), bool) for name, d in data.items()}
    chunks = args.out/'chunks'
    chunks.mkdir(exist_ok=True)
    start = time.perf_counter()
    for begin in range(0, len(keys), 32):
        current_keys = keys[begin:begin+32]
        chunk, cm = chunks/f'{begin:04d}.npz', chunks/f'{begin:04d}.json'
        for key in current_keys:
            path = Path(metadata['train_root']).parent/key
            if sha256_file(path) != image_hashes[Path(key).stem]:
                raise ValueError(f'Changed original image: {key}')
        if cm.exists():
            info = read_json_unique(cm)
            if info['fingerprint'] != identity or info['keys'] != current_keys or sha256_file(chunk) != info['sha256']:
                raise ValueError('Changed embedding chunk')
        else:
            images, datasets, rows = [], [], []
            for key in current_keys:
                rgb = load_rgb(Path(metadata['train_root']).parent/key)
                for dataset, name in enumerate(('gt', 'candidates')):
                    for row, index in lookup[name].get(key, []):
                        images.append(rgb_panel_patch(rgb, sources[name][key][index]['points']))
                        datasets.append(dataset)
                        rows.append(row)
            pixels = np.stack(images)
            features = encoder.encode(pixels)
            atomic_npz(chunk, features=features, datasets=np.array(datasets, np.int8), rows=np.array(rows, np.int64))
            atomic_json(cm, {'fingerprint': identity, 'keys': current_keys, 'sha256': sha256_file(chunk),
                            'input_pixels_sha256': image_array_sha256(pixels), 'n': len(images)})
            del pixels, images
        with np.load(chunk, allow_pickle=False) as z:
            for dataset, name in enumerate(('gt', 'candidates')):
                selected = z['datasets'] == dataset
                indices = z['rows'][selected]
                if len(set(indices.tolist())) != len(indices) or seen[name][indices].any():
                    raise ValueError('Repeated embedding row')
                matrices[name][indices] = z['features'][selected]
                seen[name][indices] = True
        print(f'{min(begin+32,len(keys))}/{len(keys)} IR images, {time.perf_counter()-start:.1f}s', flush=True)
    for name, d in data.items():
        if not np.array_equal(seen[name], d['valid']) or not np.isfinite(matrices[name]).all():
            raise ValueError('Missing/nonfinite embeddings')
        target = args.out/f'{name}.npz'
        atomic_npz(target, features=matrices[name], **d)
        atomic_json(args.out/f'{name}.meta.json', {'complete': True, 'fingerprint': identity,
            'recipe': {**common, 'thermal_source_sha256': tm[name]['output_sha256'],
                       'source_sha256': tm[name]['recipe']['source_sha256']},
            'output_sha256': sha256_file(target), 'rows': len(d['ids']), 'valid': int(d['valid'].sum()), 'dim': 576})
        print(f'{name}: {d["valid"].sum()} valid embeddings', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--competition', type=Path, default=ROOT/'datasets/ir_hotspot_competition')
    parser.add_argument('--thermal', type=Path, default=ROOT/'datasets/ir_hotspot_thermal/v1')
    parser.add_argument('--out', type=Path, default=ROOT/'datasets/ir_hotspot_fewshot/mobilenet_thermal_v1')
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
