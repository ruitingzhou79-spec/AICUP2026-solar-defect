"""Small, explicit edits of IR hotspot labels / reasons in a submission (never uploads).

    --to-panel FILE.csv        modules (columns key, object_index) relabelled hotspot -> solar_panel
    --to-hotspot FILE.csv      modules relabelled solar_panel -> hotspot (reason = --reason)
    --pseudo-hotspot-reason S  every hotspot on a pseudocolour IR frame gets the sentence S
                               (pseudocolour frames = the keys of --pseudo-keys, a CSV with a key column)
    --gray-reason OLD NEW      hotspots on the other (gray) IR frames that carry OLD get NEW

Geometry, order, EO objects and every untouched object stay identical; the official checker is run.

    python scripts/hotspot/relabel.py --input BEST.json --out NEW.json --to-panel list.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"
H2 = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"


def read_list(path):
    with path.open(encoding="utf-8") as f:
        return [(r["key"], int(r["object_index"])) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--to-panel", type=Path, default=None)
    ap.add_argument("--to-hotspot", type=Path, default=None)
    ap.add_argument("--reason", default=H2)
    ap.add_argument("--pseudo-hotspot-reason", default=None)
    ap.add_argument("--pseudo-keys", type=Path, default=ROOT / "outputs/pvf10_types/v1/test_types.csv")
    ap.add_argument("--gray-reason", nargs=2, metavar=("OLD", "NEW"), default=None,
                    help="hotspots on gray (non-pseudocolour) IR frames whose reason is OLD get NEW")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sub = json.loads(args.input.read_text(encoding="utf-8"))
    out = json.loads(json.dumps(sub))
    done = {"to_panel": 0, "to_hotspot": 0, "reason_changed": 0}
    if args.to_panel:
        for key, i in read_list(args.to_panel):
            if out[key][i]["label"] != "hotspot":
                raise ValueError(f"{key}#{i} is not a hotspot")
            out[key][i]["label"], out[key][i]["reason"] = "solar_panel", None
            done["to_panel"] += 1
    if args.to_hotspot:
        for key, i in read_list(args.to_hotspot):
            if out[key][i]["label"] != "solar_panel":
                raise ValueError(f"{key}#{i} is not a solar_panel")
            out[key][i]["label"], out[key][i]["reason"] = "hotspot", args.reason
            done["to_hotspot"] += 1
    if args.pseudo_hotspot_reason:
        with args.pseudo_keys.open(encoding="utf-8") as f:
            pseudo = {r["key"] for r in csv.DictReader(f)}
        for key in pseudo:
            for o in out[key]:
                if o["label"] == "hotspot" and o["reason"] != args.pseudo_hotspot_reason:
                    o["reason"] = args.pseudo_hotspot_reason
                    done["reason_changed"] += 1
    if args.gray_reason:
        with args.pseudo_keys.open(encoding="utf-8") as f:
            pseudo = {r["key"] for r in csv.DictReader(f)}
        old, new = args.gray_reason
        for key, objects in out.items():
            if "/IR/" in key and key not in pseudo:
                for o in objects:
                    if o["label"] == "hotspot" and o["reason"] == old:
                        o["reason"] = new
                        done["reason_changed"] += 1
    for key in sub:
        assert [o["points"] for o in sub[key]] == [o["points"] for o in out[key]]
        if "/IR/" not in key:
            assert sub[key] == out[key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    check = subprocess.run([sys.executable, "-X", "utf8", str(CHECKER), "--check", str(args.out)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    info = {"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), **done,
            "pseudo_hotspot_reason": args.pseudo_hotspot_reason, "official_check_exit": check.returncode,
            "ir_hotspots": sum(o["label"] == "hotspot" for k, v in out.items() if "/IR/" in k for o in v)}
    details = args.out.parent / "details"
    details.mkdir(exist_ok=True)
    (details / (args.out.stem + ".info.json")).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k not in ("input", "input_sha256", "output_sha256")}, ensure_ascii=False))
    print((check.stdout or "")[-260:])


if __name__ == "__main__":
    main()
