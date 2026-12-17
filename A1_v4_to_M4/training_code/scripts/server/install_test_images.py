"""Install the exact original test pixels; existing files must match and are never overwritten."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def install(archive, root=ROOT):
    root = Path(root).resolve()
    with (root / 'external/evaluation_kit/author-kit_1012/test_images.csv').open(encoding='utf-8-sig', newline='') as f:
        ids = [r['filename'] for r in csv.DictReader(f)]
    expected = {'test_set/9_30_test_set/' + k for k in ids}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifest_name = 'test_images_bundle_manifest.json'
        if len(names) != len(set(names)) or set(names) != expected | {manifest_name}:
            raise ValueError('Archive is not the exact expected test-image bundle')
        hashes = json.loads(z.read(manifest_name).decode('utf-8'))
        if set(hashes) != expected:
            raise ValueError('Manifest differs from official image list')
        missing, preserved = [], 0
        # Verify every archive member and every existing target BEFORE creating any raw image.
        for name in sorted(expected):
            destination = (root / name).resolve()
            if not destination.is_relative_to(root / 'test_set/9_30_test_set/test'):
                raise ValueError('Unsafe path or symlink in test bundle destination')
            info = z.getinfo(name)
            if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Directories/symlinks are not allowed as images')
            if hashlib.sha256(z.read(name)).hexdigest() != hashes[name]:
                raise ValueError(f'Corrupted archive member: {name}')
            if destination.exists():
                if not destination.is_file() or hashlib.sha256(destination.read_bytes()).hexdigest() != hashes[name]:
                    raise ValueError(f'Existing original differs; nothing overwritten: {destination}')
                preserved += 1
            else:
                missing.append((name, destination))
        for name, destination in missing:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as f:  # refuse overwrite even if a target appeared since validation
                f.write(z.read(name))
    print(f'TEST IMAGES VERIFIED: {len(expected)}; copied {len(missing)}, preserved {preserved}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, required=True)
    args = ap.parse_args()
    install(args.archive)


if __name__ == '__main__':
    main()
