"""Verify installed bundle files, listing every missing/unreadable/mismatched path."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify(root):
    root = Path(root).resolve()
    try:
        manifest = json.loads((root / 'separate_seg_bundle_manifest.json').read_text(encoding='utf-8'))
        if not isinstance(manifest, dict):
            raise ValueError('Expected an object mapping paths to SHA256 values')
    except (OSError, ValueError) as exc:
        print(f'MANIFEST ERROR: {exc!a}')
        return 1
    problems = []
    for name, expected in manifest.items():
        try:
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                problems.append(f'UNSAFE PATH: {name!a}')
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            problems.append(f'MISSING: {name!a}')
            continue
        except OSError as exc:
            problems.append(f'UNREADABLE: {name!a}: {type(exc).__name__}: {exc.strerror!a}')
            continue
        if actual != expected:
            problems.append(f'HASH MISMATCH: {name!a}; expected={expected}, actual={actual}')
    if problems:
        print(f'BUNDLE CHECK FAILED: {len(problems)} / {len(manifest)} files')
        for problem in problems:
            print(problem)
        print('Re-extract the checksum-verified code ZIP with Python to preserve UTF-8 filenames:')
        print('python -X utf8 -m zipfile -e /path/to/separate_seg_code.zip /path/to/aicupvlm')
        return 1
    print(f'BUNDLE VERIFIED: {len(manifest)} files')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Installed project directory')
    return verify(parser.parse_args().root)


if __name__ == '__main__':
    raise SystemExit(main())
