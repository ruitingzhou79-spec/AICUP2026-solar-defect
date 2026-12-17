"""A2: M4 (public 0.7399528) -> m7c, one command; every score table is recomputed from the test images.

    python run_A2.py --m4 submission_m3_rm_v0_noncompact_text_cue.json --image-root <dataset>/9_30_test_set --out out_A2

--m4 is the output of A1 (out_A1/m4/submission_m3_rm_v0_noncompact_text_cue.json, SHA-256 f41b2269...).
--image-root is the folder that holds test/IR/image and test/EO/image.

  1 pseudocolour flag per IR image (mean channel spread over the non-black pixels > 12; the function is copied
    from A1 features.py; gives the same 200 images as the tile_cls "pseudo" domain the original run used)
  2 PVF-10 fault types: scripts/pvf10/train_pvf10_types.py --model (MobileNetV3-small, 4-flip TTA) on every module
    of the pseudocolour images                                                  -> pvf10/test_types.csv
  3 ring score per module: scripts/hotspot/ring_score.py                        -> scores/test_ring_score.csv
  4 chain M4 -> m4_text_crack_pools -> m5a -> m5b -> m6a -> m7a / m7c: scripts/handoff/reproduce_chain.py
  5 module table for A3: scripts/handoff/module_table.py --best m7a              -> scores/module_table.csv
Every output is compared with expected/sha256.json (files from the 2026-11-16 hand-over package).
CPU only. Needs torch + torchvision (PVF-10 model), opencv-python, numpy, shapely.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
EXPECTED = json.loads((HERE / "expected/sha256.json").read_text(encoding="utf-8"))
MODEL = HERE / "models/pvf10_mobilenetv3_small.pt"
MODEL_SHA256 = "51ba046e4d9454842c14ee42ec3c73bb15e87661fe081c2e3aff5a740b7eb349"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args) -> None:
    cmd = [sys.executable, "-X", "utf8", *map(str, args)]
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def compare(path: Path, name: str, report: dict) -> bool:
    same = sha(path) == EXPECTED[name]
    report["files"][name] = {"sha256": sha(path), "identical": same}
    print(f"  {name}: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
    return same


FG_THR, PC_THR = 15, 12.0       # same values and function as A1 features.py


def chan_spread(bgr):
    """Mean max-min channel spread over non-black pixels; > 12 means a pseudocolour IR frame."""
    import cv2
    import numpy as np
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    mx = np.maximum(np.maximum(r, g), b)
    fg = mx > FG_THR
    spread = mx - np.minimum(np.minimum(r, g), b)
    return float(spread[fg].mean()) if fg.any() else 0.0


def table_diff(new: Path, old: Path) -> dict:
    """Column-by-column comparison; 'pools' only lists old probe submissions and is empty without those files."""
    a = list(csv.reader(open(new, encoding="utf-8"))); b = list(csv.reader(open(old, encoding="utf-8")))
    if a[0] != b[0] or len(a) != len(b):
        return {"same_header_and_rows": False}
    cols = a[0]
    diff = {c: sum(x[j] != y[j] for x, y in zip(a[1:], b[1:])) for j, c in enumerate(cols)}
    return {"same_header_and_rows": True, "rows": len(a) - 1, "rows_differing_per_column": {c: n for c, n in diff.items() if n},
            "identical_except_pools": all(n == 0 for c, n in diff.items() if c != "pools")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m4", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "out_A2")
    a = ap.parse_args()
    out, m4, root = a.out.resolve(), a.m4.resolve(), a.image_root.resolve()
    if (out / "chain").exists():
        raise SystemExit(f"{out} already holds a run; choose another --out")
    if sha(m4) != EXPECTED["M4_input"]:
        raise SystemExit("--m4 is not the M4 file (SHA-256 f41b2269...)")
    if sha(MODEL) != MODEL_SHA256:
        raise SystemExit("PVF-10 model file changed")
    out.mkdir(parents=True, exist_ok=True)
    import cv2
    import numpy as np
    report = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
                          "opencv": cv2.__version__, "numpy": np.__version__}, "files": {}, "seconds": {}}
    t0 = time.time()

    # 1 pseudocolour flag -> domain table
    sub = json.loads(m4.read_text(encoding="utf-8"))
    rows = []
    for key in sorted(k for k in sub if "/IR/" in k):
        img = cv2.imread(str(root / key))
        if img is None:
            raise SystemExit(f"cannot read {root / key}")
        rows.append((key, "pseudo" if chan_spread(img) > PC_THR else "gray"))
    domains = out / "domains.csv"
    with domains.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "domain"]); w.writerows(rows)
    n_pc = sum(d == "pseudo" for _, d in rows)
    report["pseudocolour_images"] = n_pc
    report["seconds"]["domain"] = round(time.time() - t0, 1)
    print(f"[{time.time() - t0:6.0f}s] 1/5 pseudocolour images: {n_pc} / {len(rows)}", flush=True)

    # 2 PVF-10 fault types
    t1 = time.time()
    run("scripts/pvf10/train_pvf10_types.py", "--model", MODEL, "--base", m4, "--domains", domains, "--image-root", root, "--out", out / "pvf10")
    types = out / "pvf10/test_types.csv"
    report["seconds"]["pvf10_types"] = round(time.time() - t1, 1)
    print(f"[{time.time() - t0:6.0f}s] 2/5 PVF-10 types done", flush=True)
    compare(types, "test_types.csv", report)

    # 3 ring score
    t1 = time.time()
    ring = out / "scores/test_ring_score.csv"
    run("scripts/hotspot/ring_score.py", "--base", m4, "--keys", types, "--image-root", root, "--out", ring)
    report["seconds"]["ring_score"] = round(time.time() - t1, 1)
    print(f"[{time.time() - t0:6.0f}s] 3/5 ring score done", flush=True)
    compare(ring, "test_ring_score.csv", report)

    # 4 chain M4 -> m7a / m7c
    t1 = time.time()
    run("scripts/handoff/reproduce_chain.py", "--m4", m4, "--types", types, "--ring", ring, "--image-root", root, "--out", out / "chain")
    m7a = out / "chain/crack/submission_m7a_crack_scene.json"
    m7c = out / "chain/crack/submission_m7c_crack_scene_plus2.json"
    report["seconds"]["chain"] = round(time.time() - t1, 1)
    print(f"[{time.time() - t0:6.0f}s] 4/5 chain done", flush=True)
    compare(m7a, "submission_m7a_crack_scene.json", report)
    compare(m7c, "submission_m7c_crack_scene_plus2.json", report)

    # 5 module table for A3
    t1 = time.time()
    table = out / "scores/module_table.csv"
    run("scripts/handoff/module_table.py", "--best", m7a, "--m4", m4, "--types", types, "--ring", ring, "--out", table)
    report["seconds"]["module_table"] = round(time.time() - t1, 1)
    if not compare(table, "module_table.csv", report):
        report["module_table_vs_handoff"] = table_diff(table, HERE / "expected/module_table.csv")
        print("  module_table.csv vs hand-over copy:", report["module_table_vs_handoff"], flush=True)
    report["seconds"]["total"] = round(time.time() - t0, 1)
    (out / "run_A2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"final file: {m7c}")


if __name__ == "__main__":
    main()
