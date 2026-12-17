"""Create a small portable code/config bundle; optionally bundle unmodified training data."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def pack(target, files):
    if target.exists():
        raise FileExistsError(f"Choose a new --out directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(set(files)):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            data = p.read_bytes()
            if p.suffix in (".py", ".sh", ".json", ".md", ".txt", ".csv"):
                data = data.replace(b"\r\n", b"\n")
            name = p.relative_to(ROOT).as_posix()
            manifest[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("separate_seg_bundle_manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    # Write bytes: Windows text mode would turn LF into CRLF, which GNU sha256sum
    # interprets as a trailing carriage return in the archive filename.
    target.with_suffix(".zip.sha256").write_bytes(f"{digest}  {target.name}\n".encode("ascii"))
    print(target, f"{target.stat().st_size / 1024**2:.2f} MiB", digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "upload/separate_seg_v2_multigpu")
    ap.add_argument("--with-train-data", action="store_true")
    ap.add_argument("--with-test-data", action="store_true", help="Companion archive of unmodified test pixels; safe installer preserves existing files")
    args = ap.parse_args()
    required = [ROOT / p for p in (
        "requirements-separate-seg.txt", "scripts/server/run_separate_seg.sh", "scripts/server/pack_separate_seg.py",
        "docs/separate_seg_server.md", "docs/separate_seg_validation.md", "docs/separate_seg_mask_audit.md", "docs/separate_seg_export_fix.md", "docs/separate_seg_test_submission.md", "scripts/phase2/p2_12_test_official_eval.py",
        "scripts/server/install_test_images.py", "scripts/server/verify_separate_seg_bundle.py", "scripts/server/build_reason_reference.py",
        "external/evaluation_kit/author-kit_1012/make_submission.py", "external/evaluation_kit/author-kit_1012/test_images.csv",
        "external/supplement/SolarDefectDataset_supplement/train_groups.csv",
        "external/supplement/SolarDefectDataset_supplement/README_資料集說明.md")]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(p)
    files = required[:]
    for d in ("aicup", "scripts/separate_seg", "configs/separate_seg"):
        files.extend((ROOT / d).rglob("*"))
    pack(args.out / "separate_seg_code.zip", files)
    if args.with_train_data:
        # No text/newline normalization for raw data: preserve every original byte.
        target = args.out / "separate_seg_train.zip"
        if target.exists():
            raise FileExistsError(target)
        raw = ROOT / "train_set/9_16_train_set/train"
        if not raw.is_dir():
            raise FileNotFoundError(raw)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as z:
            for p in sorted(raw.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(ROOT).as_posix())
        print(target, f"{target.stat().st_size / 1024**3:.2f} GiB")
    if args.with_test_data:
        import csv
        with (ROOT / 'external/evaluation_kit/author-kit_1012/test_images.csv').open(encoding='utf-8-sig', newline='') as f:
            ids = [r['filename'] for r in csv.DictReader(f)]
        if len(ids) != 1392 or len(set(ids)) != len(ids):
            raise ValueError('Expected complete official test list')
        target = args.out / 'separate_seg_test_images.zip'
        if target.exists():
            raise FileExistsError(target)
        names = ['test_set/9_30_test_set/' + k for k in ids]
        for name in names:
            if not (ROOT / name).is_file():
                raise FileNotFoundError(name)
        hashes = {}
        with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_STORED) as z:
            for name in names:
                data = (ROOT / name).read_bytes()  # no normalization/re-encoding of original pixels
                hashes[name] = hashlib.sha256(data).hexdigest()
                z.writestr(name, data)
            z.writestr('test_images_bundle_manifest.json', json.dumps(hashes, sort_keys=True, indent=2))
        hasher = hashlib.sha256()
        with target.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                hasher.update(block)
        digest = hasher.hexdigest()
        target.with_suffix('.zip.sha256').write_bytes(f'{digest}  {target.name}\n'.encode('ascii'))
        print(target, f'{target.stat().st_size / 1024**2:.2f} MiB', digest)


if __name__ == "__main__":
    main()
