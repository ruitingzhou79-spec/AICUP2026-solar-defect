"""Rebuild the submission chain M4 -> m7a / m7c step by step and compare every file with the recorded SHA-256.

    M4 (input)                                                          public 0.7399528
     1 crack sentences by module type      -> m4_text_crack_pools        0.8109406
     2 no hotspot on bright-crack pairs    -> m5a
     3 PVF-10 P(break): add >= 0.3, remove < 0.1 (pseudocolour)  -> m5b  0.8277296
     4 right-edge ring-squares + sentence per colour domain      -> m6a  0.8379033
     5 crack scene propagation + polygon snap (EO images)        -> m7a  0.8683625
       same with mask IoU >= 0.80                                -> m7c  (its 2 extra cracks scored 0.94454 inside m8b / m9a)

A2 copy (called by run_A2.py): the PVF-10 type table and the ring table are computed from the test images by
run_A2.py and passed in with --types / --ring; nothing precomputed is read. Step 5 reads the EO test images.
A different OpenCV / JPEG decoder can move a polygon vertex by a pixel, so a hash mismatch is followed by a
content comparison (labels, reasons, largest vertex shift) against expected/.

    python scripts/handoff/reproduce_chain.py --m4 M4.json --types test_types.csv --ring test_ring_score.csv \
        --image-root <dataset>/9_30_test_set --out repro
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# A2 copy: M4, the PVF-10 type table and the ring table are passed in by run_A2.py (all computed from the images there).
H2 = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
H3 = "可能為旁路二極體故障或電池串內部斷路，使該區工作異常。"
EXPECTED = {
    "M4": "f41b2269f8a298765ececb606b6078d4fdcc17c500fcc17342475c7388ef3097",
    "submission_m4_text_crack_pools.json": "fad4491d844d39e0513b80e9927822d4d252aa321590dcd9404d8be085d800e9",
    "submission_m5a_drop_crackpair29.json": "3ff66b75a386386ec2d057c136bdc7d08f6c67464e5f156905d17ac414d27ef4",
    "submission_m5b_break_filter.json": "5eea7352f37de8db11e2616d0e8446dacff843c2bed32af15f8d10dab71bd59e",
    "submission_m6a_ring_h3gray.json": "447a35754b8c604c732e771c03b2ffcb67032b07ee88f41a0cc5989c00a28a17",
    "submission_m7a_crack_scene.json": "ebd110036e5682c9f30acce99ad6b9cad87598be56c9a0ec561543238b011b05",
    "submission_m7c_crack_scene_plus2.json": "0e56af19014742c7d595313e121377eaedaedea680521114b7f1c919236def5b",
}
RESULT = []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args) -> None:
    cmd = [sys.executable, "-X", "utf8", *map(str, args)]
    print("\n$", " ".join(str(a) for a in args))
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (done.stdout or "").strip().splitlines()[-3:]
    print("  " + "\n  ".join(tail))
    if done.returncode != 0:
        print(done.stderr[-2000:])
        raise SystemExit(f"step failed: {args[0]}")


def content_diff(a: Path, b: Path) -> str:
    x, y = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
    if set(x) != set(y):
        return "different image keys"
    n_obj = labels = reasons = shape = 0
    shift = 0.0
    for key in x:
        if len(x[key]) != len(y[key]):
            n_obj += 1
            continue
        for p, q in zip(x[key], y[key]):
            labels += p["label"] != q["label"]
            reasons += p.get("reason") != q.get("reason")
            if len(p["points"]) != len(q["points"]):
                shape += 1
            elif p["points"] != q["points"]:
                shift = max(shift, float(np.abs(np.float64(p["points"]) - np.float64(q["points"])).max()))
    return (f"frames with another object count {n_obj}, labels differing {labels}, reasons differing {reasons}, "
            f"polygons with another vertex count {shape}, largest vertex shift {shift:.2f} px")


def check(path: Path, reference: Path | None = None) -> None:
    got, want = sha(path), EXPECTED[path.name]
    if got == want:
        RESULT.append((path.name, "IDENTICAL (SHA-256 matches)"))
    elif reference is not None and reference.is_file():
        RESULT.append((path.name, "hash differs; " + content_diff(path, reference)))
    else:
        RESULT.append((path.name, f"hash differs ({got[:12]} vs {want[:12]}); no reference file to compare"))
    print("  ->", RESULT[-1][1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "repro")
    ap.add_argument("--image-root", type=Path, default=ROOT / "test_set/9_30_test_set")
    ap.add_argument("--m4", type=Path, required=True, help="M4 submission (output of A1)")
    ap.add_argument("--types", type=Path, required=True, help="test_types.csv from train_pvf10_types.py --model")
    ap.add_argument("--ring", type=Path, required=True, help="test_ring_score.csv from ring_score.py")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --out (nothing is overwritten)")
    M4, TYPES = args.m4.resolve(), args.types.resolve()
    assert sha(M4) == EXPECTED["M4"], "the M4 input file is not the recorded one"
    have_images = (args.image_root / "test/EO/image").is_dir()
    ring = args.ring.resolve()

    text = out / "text/submission_m4_text_crack_pools.json"
    run("scripts/text/crack_pool_reasons.py", "--input", M4, "--out", text)
    check(text)
    m5a = out / "hotspot/submission_m5a_drop_crackpair29.json"
    run("scripts/hotspot/drop_crack_pair_hotspots.py", "--input", text, "--out", m5a)
    check(m5a)
    scores = out / "scores/test_break_scores.csv"
    run("scripts/pvf10/break_scores.py", "--types", TYPES, "--out", scores)
    run("scripts/tile_cls/make_candidates.py", "--base", m5a, "--scores", scores, "--out", out / "hotspot", "--tag", "m5b_break_filter",
        "--add-pseudo", -1, "--rm-pseudo", -1, "--add-min-score", 0.3, "--rm-max-score", 0.1)
    m5b = out / "hotspot/submission_m5b_break_filter.json"
    check(m5b)
    rings = out / "hotspot/details/ring_right12_not_in_m5b.csv"
    run("scripts/hotspot/ring_candidates.py", "--input", m5b, "--ring", ring, "--out", rings)
    m6a = out / "hotspot/submission_m6a_ring_h3gray.json"
    run("scripts/hotspot/relabel.py", "--input", m5b, "--out", m6a, "--to-hotspot", rings, "--pseudo-keys", TYPES, "--pseudo-hotspot-reason", H2, "--gray-reason", H2, H3)
    check(m6a)
    if have_images:
        for name, thr in (("submission_m7a_crack_scene.json", 0.90), ("submission_m7c_crack_scene_plus2.json", 0.80)):
            target = out / "crack" / name
            run("scripts/crack/propagate_and_snap.py", "--input", m6a, "--out", target, "--image-root", args.image_root, "--mask-iou", thr)
            check(target, ROOT / "expected" / name)
    else:
        print(f"\nno test images under {args.image_root}: step 5 (m7a / m7c) skipped; pass --image-root")
    print("\n================ result ================")
    for name, verdict in RESULT:
        print(f"{name:42s} {verdict}")
    print(f"files written under {out}")


if __name__ == "__main__":
    main()
