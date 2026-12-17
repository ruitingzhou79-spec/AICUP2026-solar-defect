"""Audit and combine an existing submission with a teammate's anomaly branch.

Does not train on test data, execute archive code, or send a competition submission.
All inputs are required explicitly. Test scores require the official service.

python scripts/phase3/p3_9_teammate_fusion.py --base BASE.json --reference TEAM.json \
    --out outputs/phase3/09_teammate_fusion --name hybrid_reference
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aicup.data import REPO
from aicup.manifest import write_manifest
from aicup.official_eval import kit_polygon
from aicup.submission_fusion import ANOMALIES, compose, overlap, projection_digest

KIT = REPO / "external/evaluation_kit/author-kit_1012"


def load_checker():
    spec = importlib.util.spec_from_file_location("official_submission_check", KIT / "make_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_file(checker, path, ids):
    data, _, duplicates = checker.load_prediction(str(path))
    problems = checker.validate(data, ids)
    errors = list(problems.groups)
    if duplicates:
        errors.append("Duplicate JSON keys are disallowed in this integration")
    return errors


def stats(sub):
    counts = collections.Counter(o["label"] for v in sub.values() for o in v)
    invalid = blank = wrong = 0
    invalid_by_class = collections.Counter()
    for key, objs in sub.items():
        for o in objs:
            if kit_polygon(o["points"]) is None:
                invalid += 1
                invalid_by_class[o["label"]] += 1
            if o["label"] in ANOMALIES:
                blank += not isinstance(o.get("reason"), str) or not o.get("reason", "").strip()
                wrong += ("/EO/" in key and o["label"] != "crack") or ("/IR/" in key and o["label"] != "hotspot")
    return {"images": len(sub), "counts": dict(counts), "invalid_geometry": invalid,
            "invalid_geometry_by_class": dict(invalid_by_class),
            "blank_reasons": blank, "wrong_modality": wrong,
            "crack_digest": projection_digest(sub, "crack"),
            "hotspot_digest": projection_digest(sub, "hotspot")}


def compare(base, reference):
    rows = []
    for key, objs in reference.items():
        targets = [(i, o) for i, o in enumerate(objs) if o["label"] in ANOMALIES]
        if not targets:
            continue
        base_objs = base.get(key, [])
        polys = [kit_polygon(o["points"]) for o in base_objs]
        for i, o in targets:
            p = kit_polygon(o["points"])
            values = [overlap(p, q)[0] for q in polys]
            j = max(range(len(values)), key=values.__getitem__, default=None)
            same = max((v for v, b in zip(values, base_objs) if b["label"] == o["label"]), default=0.)
            rows.append({"key": key, "reference_index": i, "reference_label": o["label"],
                         "base_index": j, "best_base_iou": values[j] if j is not None else 0.,
                         "best_base_label": base_objs[j]["label"] if j is not None else None,
                         "best_same_class_iou": same})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="hybrid_reference")
    ap.add_argument("--hotspot-mode", choices=("reference", "union"), default="reference")
    ap.add_argument("--panel-iou", type=float, default=0.5)
    ap.add_argument("--panel-coverage", type=float, default=0.8)
    ap.add_argument("--hotspot-union-iou", type=float, default=0.1)
    ap.add_argument("--test-images", type=Path, default=KIT / "test_images.csv")
    args = ap.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        raise ValueError("name must be a filename stem")
    checker = load_checker()
    ids = checker.load_test_list(str(args.test_images))
    subs = {}
    hashes = {}
    for role, path in (("base", args.base), ("reference", args.reference)):
        errors = check_file(checker, path, ids)
        if errors:
            raise ValueError(f"{role} fails official format checker: {errors[:10]}")
        data = path.read_bytes()
        subs[role] = json.loads(data.decode("utf-8-sig"))
        hashes[role] = hashlib.sha256(data).hexdigest()
        if set(subs[role]) != set(ids):
            raise ValueError(f"{role}: image list must be complete")
        s = stats(subs[role])
        # Reference normal panels are not used; their zero-area polygons must not
        # block integrating the valid anomaly branch.
        invalid_used = s["invalid_geometry"] if role == "base" else sum(
            s["invalid_geometry_by_class"].get(c, 0) for c in ANOMALIES)
        if invalid_used or s["blank_reasons"] or s["wrong_modality"]:
            raise ValueError(f"{role}: invalid predictions: {s}")
    fused, events = compose(subs["base"], subs["reference"], args.panel_iou,
                            args.panel_coverage, args.hotspot_mode, args.hotspot_union_iou)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.name}_submission.json"
    if dest.resolve() in (args.base.resolve(), args.reference.resolve()):
        raise ValueError("Output must not overwrite an input")
    # Never replace an existing result silently; a new name makes experiments traceable.
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(fused, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    errors = check_file(checker, dest, ids)
    if errors:
        raise ValueError(f"Output fails format checker: {errors}")
    summary = {"base": stats(subs["base"]), "reference": stats(subs["reference"]),
               "output": stats(fused), "source_sha256": hashes,
               "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
               "actions": dict(collections.Counter(e["action"] for e in events)),
               "format_check_errors": errors,
               "reference_anomalies_identical": projection_digest(fused) == projection_digest(subs["reference"]),
               "reference_cracks_identical": projection_digest(fused, "crack") == projection_digest(subs["reference"], "crack"),
               "official_score": None,
               "note": "Predictions are not GT. Exact anomaly preservation implies identical anomaly TIoU and F1_TEXT on the same official subset/kit. Union mode has NO such text guarantee."}
    for suffix, obj in (("summary", summary), ("actions", events), ("comparison", compare(subs["base"], subs["reference"]))):
        (args.out / f"{args.name}_{suffix}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args), {"source_sha256": hashes})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
