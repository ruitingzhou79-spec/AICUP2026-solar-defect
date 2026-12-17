from pathlib import Path
import argparse
import csv
import json
import math
from collections import defaultdict

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

BASE_JSON = ROOT / r"results\submission_final_hybrid_v2_eodomain.json"
COLOR_CSV = ROOT / r"results\ir_color_classifier\ir_color_classification.csv"
IR_MODEL = ROOT / r"runs\segment\results\IR_pseudocolor_training\finetune_v1_3class\weights\best.pt"
IR_TEST_DIR = ROOT / r"test\IR\image"

MATCH_IOU = 0.25
MIN_CONF = 0.01

SWEEP = [0.25, 0.20, 0.15, 0.10, 0.075, 0.05, 0.03, 0.02, 0.01]

HOTSPOT_REASON = (
    "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_color_flags(path):
    flags = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            flags[row["filename"]] = (
                str(row["is_color_thermal"]).strip().lower()
                in {"1", "true", "yes"}
            )
    return flags


def sanitize(points):
    out = []
    for p in points or []:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                x, y = float(p[0]), float(p[1])
                if math.isfinite(x) and math.isfinite(y):
                    out.append([x, y])
            except Exception:
                pass
    return out


def polygon_bbox(points):
    pts = sanitize(points)
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def get_image_path(folder, filename):
    p = folder / filename
    if p.exists():
        return p

    stem = Path(filename).stem
    for ext in EXTS:
        q = folder / f"{stem}{ext}"
        if q.exists():
            return q
    return None


def extract_hotspots(result):
    out = []

    if result.boxes is None:
        return out

    for i in range(len(result.boxes)):
        cid = int(result.boxes.cls[i].item())
        label = str(result.names[cid]).strip().lower()

        if label != "hotspot":
            continue

        conf = float(result.boxes.conf[i].item())
        bbox = [float(v) for v in result.boxes.xyxy[i].tolist()]

        out.append({
            "conf": conf,
            "bbox": bbox,
        })

    return out


def match_predictions_to_base(predictions, objects):
    candidate_indices = [
        i
        for i, obj in enumerate(objects)
        if str(obj.get("label", "")).strip().lower()
        in {"solar_panel", "hotspot"}
    ]

    matches = []
    used = set()

    for pred in sorted(predictions, key=lambda x: x["conf"], reverse=True):
        best_i = None
        best_iou = 0.0

        for i in candidate_indices:
            if i in used:
                continue

            base_box = polygon_bbox(
                objects[i].get("points", [])
            )

            score = bbox_iou(
                pred["bbox"],
                base_box,
            )

            if score > best_iou:
                best_iou = score
                best_i = i

        if best_i is not None and best_iou >= MATCH_IOU:
            used.add(best_i)
            matches.append({
                "obj_index": best_i,
                "pred_conf": pred["conf"],
                "iou": best_iou,
                "old_label": str(
                    objects[best_i].get("label", "")
                ).strip().lower(),
            })

    return matches


def count_classes(data):
    counts = defaultdict(int)

    for objects in data.values():
        for obj in objects:
            counts[
                str(obj.get("label", "")).strip().lower()
            ] += 1

    return dict(counts)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--write-conf",
        type=float,
        default=None,
        help="If set, write a union submission using this confidence threshold.",
    )

    ap.add_argument(
        "--output",
        type=str,
        default="",
    )

    args = ap.parse_args()

    for p in [BASE_JSON, COLOR_CSV, IR_MODEL, IR_TEST_DIR]:
        if not p.exists():
            raise FileNotFoundError(p)

    data = json.loads(
        BASE_JSON.read_text(encoding="utf-8")
    )

    flags = load_color_flags(COLOR_CSV)
    color_files = sorted(
        fn for fn, is_color in flags.items()
        if is_color
    )

    model = YOLO(str(IR_MODEL))

    # Store all model-to-base matches once at the lowest confidence.
    image_matches = {}

    print("Running new IR model once at conf=0.01...")

    for idx, filename in enumerate(color_files, start=1):
        key = f"test/IR/image/{filename}"

        if key not in data:
            raise KeyError(key)

        image_path = get_image_path(
            IR_TEST_DIR,
            filename,
        )

        if image_path is None:
            raise FileNotFoundError(filename)

        result = model.predict(
            source=str(image_path),
            conf=MIN_CONF,
            verbose=False,
        )[0]

        preds = extract_hotspots(result)

        matches = match_predictions_to_base(
            preds,
            data[key],
        )

        image_matches[key] = matches

        if idx % 25 == 0 or idx == len(color_files):
            print(f"[{idx}/{len(color_files)}]")

    print()
    print("=" * 96)
    print("IR COLOR HOTSPOT UNION SWEEP")
    print("=" * 96)
    print("Base counts:", count_classes(data))
    print("Color images:", len(color_files))
    print()

    sweep_results = {}

    for threshold in SWEEP:
        supported_old = 0
        new_promotions = 0
        images_with_new = set()
        matched_total = 0

        for key, matches in image_matches.items():
            for m in matches:
                if m["pred_conf"] < threshold:
                    continue

                matched_total += 1

                if m["old_label"] == "hotspot":
                    supported_old += 1
                elif m["old_label"] == "solar_panel":
                    new_promotions += 1
                    images_with_new.add(key)

        sweep_results[threshold] = {
            "matched": matched_total,
            "supported_old": supported_old,
            "new": new_promotions,
            "new_images": len(images_with_new),
        }

        print(
            f"conf={threshold:0.3f}  "
            f"matched={matched_total:4d}  "
            f"old-hotspot-supported={supported_old:4d}  "
            f"NEW-promotions={new_promotions:4d}  "
            f"new-images={len(images_with_new):3d}  "
            f"final-hotspot≈{369 + new_promotions:4d}"
        )

    if args.write_conf is None:
        print()
        print("Dry run only. No submission written.")
        print("Use --write-conf <threshold> after choosing a threshold.")
        return

    threshold = args.write_conf

    if threshold < MIN_CONF:
        raise ValueError(
            f"write-conf must be >= {MIN_CONF}"
        )

    # Union only: preserve every existing hotspot and add only new solar->hotspot promotions.
    promoted = 0

    for key, matches in image_matches.items():
        for m in matches:
            if m["pred_conf"] < threshold:
                continue

            if m["old_label"] != "solar_panel":
                continue

            obj = data[key][m["obj_index"]]

            # Re-check current label in case multiple logic paths ever touch it.
            if str(obj.get("label", "")).strip().lower() != "solar_panel":
                continue

            obj["label"] = "hotspot"
            obj["reason"] = HOTSPOT_REASON
            promoted += 1

    output = (
        Path(args.output)
        if args.output
        else ROOT / rf"results\submission_hotspot_union_conf_{threshold:.3f}.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    print()
    print("=" * 96)
    print("SUBMISSION WRITTEN")
    print("=" * 96)
    print("Threshold:", threshold)
    print("New hotspot promotions:", promoted)
    print("Final counts:", count_classes(data))
    print("Saved:", output)


if __name__ == "__main__":
    main()
