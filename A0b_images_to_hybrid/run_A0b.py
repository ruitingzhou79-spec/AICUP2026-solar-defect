"""A0b: test images -> stack_v2_submission.json -> hybrid_hotspot_union_submission.json, one command.

    python run_A0b.py --test-root <dataset>/9_30_test_set/test --reference submission_current_model_compact.json --device 0 --out out_A0b

Steps (the scripts are the original phase 0-3 programs; this file only chains them and checks every output):
  1 pseudocolour flag per test IR image (mean channel spread > 12; p0_7_testset.py) -> outputs/phase0/07_testset/test_ir_pseudocolor.csv
  2 test IR -> single-channel PNG (pseudocolour inverted by CIE L*, gray passed through; scripts/phase1/p1_2 loop)
                                                                          -> derived/ir_gray/test/IR/image/*.png
  3 YOLO11m-seg baseline_all test inference + CV-selected post-processing (scripts/phase2/p2_3_predict.py)
                                                                          -> <out>/preds/baseline_all_test_final.json
  4 test candidates (scripts/phase3/p3_1_build_candidates.py --split test) -> <out>/cands/baseline_all_test_final.pkl
  5 DINOv2-small embeddings of the EO candidates (scripts/phase3/p3_2_embed.py), in the same two stem batches as the
    original run (seed 20261010)                                          -> <out>/cands/*_emb_EO.npz, *_emb_EO_rest.npz
  6 stack_v2 (scripts/phase3/p3_8_make_submission_stack.py --name stack_v2 --crack-min-short 120)
                                                                          -> <out>/stack/stack_v2_submission.json
  7 union with the teammate's submission (scripts/phase3/p3_9_teammate_fusion.py --hotspot-mode union)
                                                                          -> <out>/union/hybrid_hotspot_union_submission.json
The training side of step 6 (OOF candidates and embeddings of the training images) is shipped in
outputs/phase3/01_candidates/; README.md gives the commands that made them.
--yolo-preds FILE skips step 3 and uses an existing p2_3 output (for checking steps 4-7 without a GPU).
--from-stack FILE --reference REF runs only step 7 on an existing stack_v2_submission.json (a few seconds).
The report (<out>/run_A0b_report.json) lists every output's SHA-256 and whether it equals the original.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "expected/sha256.json").read_text(encoding="utf-8"))
DINOV2 = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")
YOLO = HERE / "models/baseline_all_last.pt"
YOLO_SHA256 = "1512fc606257e80a0ea57b7b7226b0f88d82e3ff357e8154fb05c0e34b9fdaa4"
FG_THR, PC_THR = 15, 12.0


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(env, *args) -> None:
    cmd = [sys.executable, "-X", "utf8", *map(str, args)]
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True, env=env)


def verdict(report, name, same, digest, note=""):
    report["checks"][name] = {"identical": bool(same), "sha256": digest, **({"note": note} if note else {})}
    print(f"  {name}: {'IDENTICAL' if same else 'DIFFERENT'} {digest if isinstance(digest, str) else ''} {note}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-root", type=Path, required=True, help="folder with IR/image/*.jpg and EO/image/*.jpg")
    ap.add_argument("--weights", type=Path, default=YOLO, help="YOLO11m-seg baseline_all last.pt (default: models/, SHA-256 1512fc60...)")
    ap.add_argument("--reference", type=Path, help="submission_current_model_compact.json (SHA-256 8dfe0849...)")
    ap.add_argument("--device", default="0", help="YOLO device: 0 (first GPU) or cpu")
    ap.add_argument("--yolo-preds", type=Path, default=None, help="use this baseline_all_test_final.json instead of step 3")
    ap.add_argument("--from-stack", type=Path, default=None,
                    help="skip steps 1-6 and run only step 7 on this stack_v2_submission.json (needs --reference)")
    ap.add_argument("--out", type=Path, default=HERE / "out_A0b")
    a = ap.parse_args()
    out, root = a.out.resolve(), a.test_root.resolve()
    if not (root / "IR/image").is_dir() or not (root / "EO/image").is_dir():
        raise SystemExit(f"{root} must hold IR/image and EO/image")
    if a.from_stack is not None and a.reference is None:
        raise SystemExit("--from-stack needs --reference")
    if a.from_stack is None and a.yolo_preds is None and not a.weights.is_file():
        raise SystemExit(f"{a.weights} not found: copy core/models/teammate_base_3class/last.pt from the 0.6324079 package there")
    if a.from_stack is None and a.yolo_preds is None and sha(a.weights) != YOLO_SHA256:
        raise SystemExit(f"{a.weights} is not the baseline_all last.pt (SHA-256 1512fc60...)")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "AICUP_TEST_ROOT": str(root), "PYTHONHASHSEED": "0"}
    os.environ.update(env)
    sys.path.insert(0, str(HERE))
    import cv2
    import numpy as np
    import pandas as pd
    report = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0]},
              "checks": {}, "seconds": {}}
    t0 = time.time()

    if a.from_stack is not None:
        stack = a.from_stack.resolve()
        report["from_stack"] = "steps 1-6 skipped; step 7 run on the given stack_v2 file"
        verdict(report, "stack_v2_submission.json", sha(stack) == EXPECTED["stack_v2_submission.json"], sha(stack))
    else:
        # 1 pseudocolour flags (same code as A1 features.py; same file as phase 0 p0_7)
        pcs = []
        for p in sorted((root / "IR/image").glob("*.jpg")):
            b, g, r = [c.astype(np.int16) for c in cv2.split(cv2.imread(str(p)))]
            mx = np.maximum(np.maximum(r, g), b); fg = mx > FG_THR
            sp = float((mx - np.minimum(np.minimum(r, g), b))[fg].mean()) if fg.any() else 0.0
            pcs.append((p.stem, sp))
        pc_csv = HERE / "outputs/phase0/07_testset/test_ir_pseudocolor.csv"
        pc_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(pc_csv, "w", encoding="utf-8", newline="\r\n") as f:      # byte-for-byte the p0_7_testset.py format
            f.write("stem,chan_spread_fg,pseudocolor\n")
            for s, sp in pcs:
                f.write(f"{s},{sp:.3f},{int(sp > PC_THR)}\n")
        verdict(report, "test_ir_pseudocolor.csv", sha(pc_csv) == EXPECTED["test_ir_pseudocolor.csv"], sha(pc_csv))

        # 2 IR -> gray PNG (the conversion loop of scripts/phase1/p1_2_convert_test.py, without its train-set diagnostics)
        from aicup.ir_palette import Inverter, is_pseudocolor
        from aicup.manifest import seed_everything
        seed_everything()
        inv = Inverter(method="lightness")
        gray_dir = HERE / "derived/ir_gray/test/IR/image"
        gray_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        for p in sorted((root / "IR/image").glob("*.jpg")):
            rgb = cv2.imread(str(p))[..., ::-1]
            g = inv(rgb)[0] if is_pseudocolor(rgb) else rgb[..., 0].copy()
            cv2.imwrite(str(gray_dir / f"{p.stem}.png"), g)
            h.update(f"{p.stem}.png".encode()); h.update(hashlib.sha256((gray_dir / f"{p.stem}.png").read_bytes()).digest())
        verdict(report, "ir_gray_png_set", h.hexdigest() == EXPECTED["ir_gray_png_set"], h.hexdigest())
        report["seconds"]["pseudocolour_and_gray"] = round(time.time() - t0, 1)
        print(f"[{time.time() - t0:6.0f}s] 1-2/7 pseudocolour flags and gray IR done", flush=True)

        # 3 YOLO test inference
        t1 = time.time()
        preds_dir = out / "preds"
        if a.yolo_preds is None:
            run(env, "scripts/phase2/p2_3_predict.py", "--weights", a.weights.resolve(), "--split", "test", "--imgsz", 1280,
                "--postprocess-json", "outputs/phase2/08_postprocess/baseline/postprocess_final.json",
                "--out", preds_dir / "baseline_all_test.json", "--device", a.device)
            preds = preds_dir / "baseline_all_test_final.json"
        else:
            preds_dir.mkdir(parents=True, exist_ok=True)
            preds = preds_dir / "baseline_all_test_final.json"
            preds.write_bytes(a.yolo_preds.read_bytes())
            report["yolo_step"] = f"skipped; used {a.yolo_preds.name}"
        verdict(report, "baseline_all_test_final.json", sha(preds) == EXPECTED["baseline_all_test_final.json"], sha(preds))
        report["seconds"]["yolo"] = round(time.time() - t1, 1)
        print(f"[{time.time() - t0:6.0f}s] 3/7 YOLO test predictions ready", flush=True)

        # 4 test candidates
        t1 = time.time()
        cands_dir = out / "cands"
        cands_dir.mkdir(parents=True, exist_ok=True)
        run(env, "scripts/phase3/p3_1_build_candidates.py", "--split", "test", "--test-preds", preds, "--out", cands_dir)
        cands = cands_dir / "baseline_all_test_final.pkl"
        verdict(report, "baseline_all_test_final.pkl", sha(cands) == EXPECTED["baseline_all_test_final.pkl"], sha(cands),
                "" if sha(cands) == EXPECTED["baseline_all_test_final.pkl"] else "(pickle bytes depend on the pandas version; compare the stack_v2 file)")
        report["seconds"]["candidates"] = round(time.time() - t1, 1)

        # 5 DINOv2 embeddings, two stem batches exactly as in the original run
        t1 = time.time()
        rows = pd.read_csv(pc_csv, dtype={"stem": str})
        pc = [s for s, f in zip(rows.stem, rows.pseudocolor) if f == 1]
        gray = [s for s, f in zip(rows.stem, rows.pseudocolor) if f == 0]
        rng = np.random.default_rng(20261010)
        sel = gray + sorted(rng.choice(pc, 40, replace=False).tolist())
        (cands_dir / "test_embed_stems.txt").write_text("\n".join(sel), encoding="utf-8")
        done = set(sel)
        (cands_dir / "test_embed_stems_rest.txt").write_text("\n".join(s for s in rows.stem if s not in done), encoding="utf-8")
        for stems, tag in (("test_embed_stems.txt", ""), ("test_embed_stems_rest.txt", "_rest")):
            run(env, "scripts/phase3/p3_2_embed.py", "--cands", cands, "--modality", "EO", "--min-short", 60,
                "--model", DINOV2[0], "--revision", DINOV2[1], "--only-stems", cands_dir / stems, *(["--tag", tag] if tag else []))
        embs = [cands_dir / "baseline_all_test_final_emb_EO.npz", cands_dir / "baseline_all_test_final_emb_EO_rest.npz"]
        for e in embs:
            z = np.load(e); ref = EXPECTED[e.name]
            got = {k: hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest() for k in ("index", "emb")}
            verdict(report, e.name, got == {k: ref[k] for k in ("index", "emb")}, got, "(SHA-256 of the index / emb arrays)")
        report["seconds"]["dinov2"] = round(time.time() - t1, 1)
        print(f"[{time.time() - t0:6.0f}s] 4-5/7 candidates and embeddings done", flush=True)

        # 6 stack_v2
        t1 = time.time()
        run(env, "scripts/phase3/p3_8_make_submission_stack.py", "--name", "stack_v2", "--crack-min-short", 120,
            "--test-cands", cands, "--test-emb", *embs, "--out", out / "stack")
        stack = out / "stack/stack_v2_submission.json"
        verdict(report, "stack_v2_submission.json", sha(stack) == EXPECTED["stack_v2_submission.json"], sha(stack))
        report["seconds"]["stack_v2"] = round(time.time() - t1, 1)
        print(f"[{time.time() - t0:6.0f}s] 6/7 stack_v2 done", flush=True)

    # 7 union with the teammate's submission
    if a.reference is None:
        print("no --reference given: step 7 (hybrid union) skipped", flush=True)
    else:
        t1 = time.time()
        ok = sha(a.reference) == EXPECTED["reference_sha256"]
        print(f"  reference file {'is' if ok else 'is NOT'} the recorded 8dfe0849... file", flush=True)
        run(env, "scripts/phase3/p3_9_teammate_fusion.py", "--base", stack, "--reference", a.reference.resolve(),
            "--out", out / "union", "--name", "hybrid_hotspot_union", "--hotspot-mode", "union")
        hybrid = out / "union/hybrid_hotspot_union_submission.json"
        report["reference_sha256"] = sha(a.reference)
        verdict(report, "hybrid_hotspot_union_submission.json", sha(hybrid) == EXPECTED["hybrid_hotspot_union_submission.json"], sha(hybrid))
        report["seconds"]["union"] = round(time.time() - t1, 1)
    report["seconds"]["total"] = round(time.time() - t0, 1)
    (out / "run_A0b_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
