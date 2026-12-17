"""Turn tile-classifier test scores into candidate submission files (never uploads).

Only labels and reasons of existing IR objects change; polygons, order and all EO
objects stay byte-identical to the base submission. Pool sizes are explicit counts so
each file tests one pool, like the earlier public probes:

    --add-pseudo 150   promote the 150 highest-scoring pseudocolour modules the base calls normal
    --rm-pseudo 100    demote the 100 lowest-scoring pseudocolour hotspots of the base
    (--add-gray / --rm-gray likewise; -1 = every eligible module)

Eligibility can be narrowed, so a pool can be "classifier support AND another cue":
    --add-min-score 0.5   only modules scoring at least this may be promoted
    --rm-max-score 0.03   only hotspots scoring at most this may be demoted
    --eligible FILE.csv   only modules listed there (columns key and idx or object_index) may change
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "external/evaluation_kit/author-kit_1012/make_submission.py"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=ROOT / "datasets/tile_cls/index/base_submission.json")
    ap.add_argument("--scores", type=Path, nargs="+", required=True, help="test_scores.csv of the gray and/or pseudo final run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    for domain in ("gray", "pseudo"):
        ap.add_argument(f"--add-{domain}", type=int, default=0)
        ap.add_argument(f"--rm-{domain}", type=int, default=0)
    ap.add_argument("--add-min-score", type=float, default=None)
    ap.add_argument("--rm-max-score", type=float, default=None)
    ap.add_argument("--eligible", type=Path, default=None)
    args = ap.parse_args()
    eligible = None
    if args.eligible:
        with args.eligible.open(encoding="utf-8") as f:
            eligible = {(r["key"], int(r["idx"] if "idx" in r else r["object_index"])) for r in csv.DictReader(f)}
    base = json.loads(args.base.read_text(encoding="utf-8"))
    rows = []
    for path in args.scores:
        with path.open(encoding="utf-8") as f:
            rows += [(r["key"], int(r["object_index"]), r["domain"], float(r["score"])) for r in csv.DictReader(f)]
    if len({(k, i) for k, i, _, _ in rows}) != len(rows):
        raise ValueError("A module is scored twice; pass one CSV per colour domain")
    domain_of_key = {k: d for k, _, d, _ in rows}
    reasons = collections.defaultdict(collections.Counter)
    for key, objects in base.items():
        for obj in objects:
            if "/IR/" in key and obj["label"] == "hotspot" and obj.get("reason"):
                reasons[domain_of_key.get(key, "any")][obj["reason"]] += 1
                reasons["any"][obj["reason"]] += 1

    out = deepcopy(base)
    info = {"base": str(args.base), "scores": [str(p) for p in args.scores], "changes": {},
            "filters": {"add_min_score": args.add_min_score, "rm_max_score": args.rm_max_score,
                        "eligible": str(args.eligible) if args.eligible else None,
                        "eligible_modules": len(eligible) if eligible is not None else None}}
    for domain in ("gray", "pseudo"):
        pool = [(s, k, i) for k, i, d, s in rows if d == domain]
        add_n, rm_n = getattr(args, f"add_{domain}"), getattr(args, f"rm_{domain}")
        if (add_n or rm_n) and not pool:
            raise ValueError(f"No scores for domain {domain}")
        if eligible is not None:
            pool = [x for x in pool if (x[1], x[2]) in eligible]
        normal = sorted((x for x in pool if base[x[1]][x[2]]["label"] == "solar_panel"
                         and (args.add_min_score is None or x[0] >= args.add_min_score)), reverse=True)
        hot = sorted(x for x in pool if base[x[1]][x[2]]["label"] == "hotspot"
                     and (args.rm_max_score is None or x[0] <= args.rm_max_score))
        normal = normal[:add_n] if add_n >= 0 else normal     # -1 = every eligible module
        hot = hot[:rm_n] if rm_n >= 0 else hot
        if add_n:
            reason = (reasons[domain] or reasons["any"]).most_common(1)[0][0]
            for _, k, i in normal:
                out[k][i]["label"], out[k][i]["reason"] = "hotspot", reason
        for _, k, i in hot:
            out[k][i]["label"], out[k][i]["reason"] = "solar_panel", None
        info["changes"][domain] = {
            "added": len(normal), "lowest_added_score": normal[-1][0] if normal else None,
            "removed": len(hot), "highest_removed_score": hot[-1][0] if hot else None,
            "added_objects": [[k, i, round(s, 4)] for s, k, i in normal],
            "removed_objects": [[k, i, round(s, 4)] for s, k, i in hot]}
        print(f"{domain}: +{len(normal)} (score >= {info['changes'][domain]['lowest_added_score']}), "
              f"-{len(hot)} (score <= {info['changes'][domain]['highest_removed_score']})")

    # Geometry, order and EO must be untouched. Promotions use the base's own sentence, so
    # compare everything except label/reason instead of the fixed-template check.
    for key in base:
        a = [{f: v for f, v in o.items() if f not in ("label", "reason")} for o in base[key]]
        b = [{f: v for f, v in o.items() if f not in ("label", "reason")} for o in out[key]]
        if a != b or ("/IR/" not in key and base[key] != out[key]):
            raise RuntimeError(f"Protected content changed: {key}")
    info["ir_hotspots"] = {"base": sum(o["label"] == "hotspot" for k, v in base.items() if "/IR/" in k for o in v),
                           "new": sum(o["label"] == "hotspot" for k, v in out.items() if "/IR/" in k for o in v)}
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"submission_{args.tag}.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    details = args.out / "details"        # kept apart so that only uploadable files sit in the folder
    details.mkdir(exist_ok=True)
    (details / f"submission_{args.tag}.info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {target}; IR hotspots {info['ir_hotspots']['base']} -> {info['ir_hotspots']['new']}")
    if CHECKER.is_file():
        result = subprocess.run([sys.executable, str(CHECKER), "--check", str(target)], capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        print((result.stdout or "")[-1500:], (result.stderr or "")[-500:])
        print("official format check exit code:", result.returncode)
    else:
        print(f"official checker not found at {CHECKER}; run it before any upload")


if __name__ == "__main__":
    main()
