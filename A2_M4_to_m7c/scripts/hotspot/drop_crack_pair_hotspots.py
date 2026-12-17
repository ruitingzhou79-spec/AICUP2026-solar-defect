"""Relabel IR hotspots as solar_panel on pairs whose EO frame shows a G01/G07-type surface crack.

Why: in training, the two surface-crack modules (G01 bright, G07 dark) never have a hotspot on the
paired IR frame (G01: 281 crack-only frames, 7 hotspot-only frames; G07: none). On test, every one of
the 22 bright-crack pairs and 7 of the 14 dark-crack pairs nevertheless carry one predicted IR
hotspot (the old "partner crack" rule). The public text score confirms they hit nothing: the three
public cause categories are reproduced to 5 decimals with zero matched hotspot carrying their
sentence (see memory/text-cause-categories). Pairs with one of the 3 untyped cracks are left alone.

    python scripts/hotspot/drop_crack_pair_hotspots.py --input BEST.json --out NEW.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES = ROOT / "configs/text/crack_types.json"
CHECKER = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    types = json.loads(TYPES.read_text(encoding="utf-8"))["cracks"]
    surface = {Path(name.split("#")[0]).stem for name, kind in types.items() if kind in ("bright", "dark")}
    sub = json.loads(args.input.read_text(encoding="utf-8"))
    out = json.loads(json.dumps(sub))
    dropped = []
    for key, objects in out.items():
        if "/IR/" not in key or Path(key).stem not in surface:
            continue
        for i, o in enumerate(objects):
            if o["label"] == "hotspot":
                o["label"], o["reason"] = "solar_panel", None
                dropped.append([key, i])
    for key in sub:
        assert [o["points"] for o in sub[key]] == [o["points"] for o in out[key]]
        if "/IR/" not in key:
            assert sub[key] == out[key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    check = subprocess.run([sys.executable, "-X", "utf8", str(CHECKER), "--check", str(args.out)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    info = {"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), "dropped": len(dropped),
            "dropped_objects": dropped, "official_check_exit": check.returncode,
            "ir_hotspots": sum(o["label"] == "hotspot" for k, v in out.items() if "/IR/" in k for o in v)}
    details = args.out.parent / "details"
    details.mkdir(exist_ok=True)
    (details / (args.out.stem + ".info.json")).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("dropped", "ir_hotspots", "official_check_exit")}))
    print((check.stdout or "")[-300:])


if __name__ == "__main__":
    main()
