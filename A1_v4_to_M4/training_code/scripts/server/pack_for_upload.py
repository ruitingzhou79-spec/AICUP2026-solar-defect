"""Build the zip files to upload to the GPU server (run locally, from the project root).

  upload/aicup_code.zip : code + small derived files needed on the server (re-upload after edits)
                          aicup/, scripts/, requirements-*.txt, docs/, outputs/phase0/01_audit/train_pair_groups.csv,
                          derived/submission/, derived/ir_gray/  (Phase 1 converted test IR)
  upload/aicup_data.zip : raw competition data, upload once (--with-data)
                          train_set/, test_set/

Shell scripts are stored with LF line endings so they run on Linux.

Usage:
    python scripts/server/pack_for_upload.py [--with-data]
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.data import REPO

CODE = ["aicup", "scripts", "docs", "requirements-phase0.txt", "requirements-phase2.txt",
        "outputs/phase0/01_audit/train_pair_groups.csv", "derived/submission", "derived/ir_gray",
        "outputs/phase2/08_postprocess/baseline/postprocess_final.json"]
DATA = ["train_set", "test_set"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}


def add(zf: zipfile.ZipFile, rel: str) -> int:
    p = REPO / rel
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and not SKIP_DIRS & set(f.parts)]
    for f in files:
        arc = f.relative_to(REPO).as_posix()
        if f.suffix in (".sh", ".py", ".md", ".txt", ".yaml", ".csv"):
            data = f.read_bytes().replace(b"\r\n", b"\n")
            zf.writestr(arc, data)
        else:
            zf.write(f, arc)
    return len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-data", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "upload")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    jobs = [("aicup_code.zip", CODE)] + ([("aicup_data.zip", DATA)] if args.with_data else [])
    for name, items in jobs:
        path = args.out / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            n = sum(add(zf, it) for it in items)
        print(f"{path}: {n} files, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
