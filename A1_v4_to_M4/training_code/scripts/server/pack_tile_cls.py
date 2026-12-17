"""Bundle the tile_cls experiment for the Linux GPU server.

    tile_cls_code.zip  code, README, small index files (folds, fixed OOF candidates, base submission)
    tile_cls_data.zip  train_add + the IR images of train and test, bytes unmodified

The index is rebuilt from datasets/ir_hotspot_competition (the v1..v4 protocol files).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEXT = (".py", ".sh", ".json", ".md", ".txt", ".csv", ".jsonl")
BEST = "outputs/ir_hotspot/probe_pseudo_pools_20261112/submission_M4_best_0.7399528.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_index(base_submission: Path) -> Path:
    src, dst = ROOT / "datasets/ir_hotspot_competition", ROOT / "datasets/tile_cls/index"
    dst.mkdir(parents=True, exist_ok=True)
    gt = np.load(src / "gt_crops.npz", allow_pickle=False)
    np.savez_compressed(dst / "gt_index.npz", **{k: gt[k] for k in ("keys", "object_indices", "labels", "folds", "groups", "ids")})
    cand = np.load(src / "candidate_crops.npz", allow_pickle=False)
    np.savez_compressed(dst / "cand_index.npz", **{k: cand[k] for k in ("keys", "object_indices", "folds", "ids")})
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    stem_folds = {s: r["fold"] for r in meta["fold_metadata"] if r["modality"] == "IR" for s in r["val_stems"]}
    (dst / "stem_folds.json").write_text(json.dumps(stem_folds, sort_keys=True), encoding="utf-8")
    for name in ("base_predictions.json", "ground_truth_raw.json", "excluded_crops.json"):
        shutil.copyfile(src / name, dst / name)
    shutil.copyfile(base_submission, dst / "base_submission.json")
    manifest = {"source": "datasets/ir_hotspot_competition", "base_submission": str(base_submission.relative_to(ROOT)),
                "frames": len(stem_folds), "gt_modules": int(len(gt["keys"])), "candidates": int(len(cand["keys"])),
                "sha256": {p.name: sha(p) for p in sorted(dst.iterdir()) if p.name != "index_manifest.json"}}
    (dst / "index_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"index: {manifest['frames']} frames, {manifest['gt_modules']} GT modules, {manifest['candidates']} candidates")
    return dst


def pack(target: Path, files, normalise: bool):
    if target.exists():
        raise FileExistsError(f"Choose a new --out directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED if normalise else zipfile.ZIP_STORED) as z:
        for p in sorted(set(files)):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            data = p.read_bytes()
            if normalise and p.suffix in TEXT:
                data = data.replace(b"\r\n", b"\n")   # Windows checkouts must not break bash on Linux
            z.writestr(p.relative_to(ROOT).as_posix(), data)
            count += 1
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    target.with_suffix(".zip.sha256").write_bytes(f"{sha(target)}  {target.name}\n".encode("ascii"))
    print(f"{target}  {count} files  {target.stat().st_size / 1024**2:.1f} MiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "upload/tile_cls_v1")
    ap.add_argument("--base-submission", type=Path, default=ROOT / BEST, help="test submission whose module polygons are scored")
    ap.add_argument("--code-only", action="store_true", help="skip the data archive (already on the server)")
    args = ap.parse_args()
    index = build_index(args.base_submission)
    required = [ROOT / p for p in (
        "requirements-tile-cls.txt", "docs/tile_hotspot_README.md", "scripts/server/run_tile_cls.sh",
        "scripts/server/pack_tile_cls.py", "external/evaluation_kit/author-kit_1012/make_submission.py",
        "external/evaluation_kit/author-kit_1012/test_images.csv")]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(p)
    code = required + list((ROOT / "aicup").glob("*.py")) + list((ROOT / "scripts/tile_cls").glob("*.py")) + list(index.iterdir())
    pack(args.out / "tile_cls_code.zip", code, normalise=True)
    if not args.code_only:
        data = [ROOT / "train_add" / n for n in ("README.md", "records.jsonl", "summary.json")]
        data += list((ROOT / "train_add/images").rglob("*.png"))
        data += list((ROOT / "train_set/9_16_train_set/train/IR/image").glob("*"))
        data += list((ROOT / "test_set/9_30_test_set/test/IR/image").glob("*"))
        pack(args.out / "tile_cls_data.zip", data, normalise=False)


if __name__ == "__main__":
    main()
