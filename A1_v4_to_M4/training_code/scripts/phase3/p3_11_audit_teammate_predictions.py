"""Read-only comparison of teammate and local predictions; no test labels used.

Reports agreement, NOT precision/recall. Draws disagreement crops and traces the
stored stack_v2 classifier scores for each teammate crack candidate.
"""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import pandas as pd
from aicup.data import REPO, TEST_ROOT
from aicup.manifest import write_manifest
from aicup.official_eval import kit_polygon
from aicup.submission_fusion import overlap
from scripts.phase3.p3_9_teammate_fusion import compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase3/09_teammate_fusion/audit")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    basepaths = [REPO / "server_results/phase2_final/baseline_all_test_submission.json"] + sorted(
        (REPO / "outputs/phase3/08_submissions").glob("stack_v*_submission.json"))
    summary, details = {}, {}
    for path in basepaths:
        base = json.loads(path.read_text(encoding="utf-8"))
        rows = compare(base, reference)
        summary[path.stem] = {}
        for label in ("crack", "hotspot"):
            rr = [r for r in rows if r["reference_label"] == label]
            summary[path.stem][label] = {
                "reference_count": len(rr),
                "base_count": sum(o["label"] == label for v in base.values() for o in v),
                "reference_with_base_geometry_iou_ge_05": sum(r["best_base_iou"] >= .5 for r in rr),
                "reference_with_same_class_iou_ge_05": sum(r["best_same_class_iou"] >= .5 for r in rr),
                "best_base_labels": dict(collections.Counter(r["best_base_label"] for r in rr)),
            }
        details[path.stem] = rows
    candidates = pd.read_pickle(REPO / "outputs/phase3/01_candidates/baseline_all_test_final.pkl")
    scores = pd.read_pickle(REPO / "outputs/phase3/08_submissions/stack_v2_scored.pkl")
    crack_rows = []
    for r in details["stack_v2_submission"]:
        if r["reference_label"] != "crack":
            continue
        p = kit_polygon(reference[r["key"]][r["reference_index"]]["points"])
        c = candidates[candidates.key == r["key"]]
        best, idx = max(((overlap(p, kit_polygon(row.points))[0], idx) for idx, row in c.iterrows()), default=(0, None))
        row = dict(r)
        if idx is not None:
            if scores.loc[idx, "key"] != r["key"]:
                raise ValueError("Candidate/score indices differ")
            row.update(candidate_index=int(idx), candidate_iou=best,
                       crack_probability=float(scores.loc[idx, "crack_p"]),
                       short_side=float(scores.loc[idx, "short"]),
                       detector_anomaly_score=float(scores.loc[idx, "anomaly_score"]))
        crack_rows.append(row)
    missed = [r for r in crack_rows if r["best_same_class_iou"] < .5]
    summary["stack_v2_crack_disagreements"] = {
        "n": len(missed),
        "classifier_probability_min_median_max": np.percentile([r["crack_probability"] for r in missed], [0, 50, 100]).tolist(),
        "short_side_below_120": sum(r["short_side"] < 120 for r in missed),
        "note": "Teammate predictions are not GT; these are disagreements, not confirmed misses."
    }
    base = json.loads((REPO / "outputs/phase3/08_submissions/stack_v2_submission.json").read_text(encoding="utf-8"))
    tiles = []
    for r in crack_rows:
        key = r["key"]
        image = cv2.imread(str(TEST_ROOT.parent / key))
        if image is None:
            raise FileNotFoundError(key)
        q = np.asarray(reference[key][r["reference_index"]]["points"])
        b = np.asarray(base[key][r["base_index"]]["points"])
        lo = np.floor(np.minimum(q.min(0), b.min(0)) - 25).astype(int)
        hi = np.ceil(np.maximum(q.max(0), b.max(0)) + 25).astype(int)
        lo = np.maximum(lo, 0); hi = np.minimum(hi, [image.shape[1], image.shape[0]])
        cv2.polylines(image, [np.round(b).astype(np.int32)], True, (0, 220, 0), 3)
        cv2.polylines(image, [np.round(q).astype(np.int32)], True, (0, 0, 255), 2)
        crop = image[lo[1]:hi[1], lo[0]:hi[0]]
        scale = min(300/crop.shape[1], 215/crop.shape[0])
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        tile = np.full((260, 310, 3), 32, np.uint8)
        tile[42:42+crop.shape[0], :crop.shape[1]] = crop
        title = f"{Path(key).stem} base={r['best_base_label']}"
        detail = f"IoU={r['best_base_iou']:.2f} crack_p={r['crack_probability']:.4f}"
        cv2.putText(tile, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
        cv2.putText(tile, detail, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
        tiles.append(tile)
    for page, start in enumerate(range(0, len(tiles), 12), 1):
        batch = tiles[start:start+12]
        while len(batch) % 4:
            batch.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(batch[i:i+4]) for i in range(0, len(batch), 4)])
        cv2.imwrite(str(args.out / f"crack_comparison_{page}.jpg"), sheet)
    for name, data in (("comparison_summary", summary), ("comparison_details", details), ("crack_score_trace", crack_rows)):
        (args.out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
