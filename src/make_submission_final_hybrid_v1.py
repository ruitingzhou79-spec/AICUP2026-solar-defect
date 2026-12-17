from pathlib import Path
import argparse
import copy
import csv
import json
import math

import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------
# Default paths
# ------------------------------------------------------------

BASE_CANDIDATES = [
    PROJECT_ROOT / "hybrid_hotspot_union_submission.json",
    PROJECT_ROOT / r"results\hybrid_hotspot_union_submission.json",
]

COLOR_CSV = (
    PROJECT_ROOT
    / r"results\ir_color_classifier\ir_color_classification.csv"
)

IR_NEW_MODEL = (
    PROJECT_ROOT
    / r"runs\segment\results\IR_pseudocolor_training\finetune_v1_3class\weights\best.pt"
)

EO_CRACK_MODEL = (
    PROJECT_ROOT
    / r"runs\segment\results\EO\crack_oversample_x4\weights\best.pt"
)

IR_TEST_DIR = PROJECT_ROOT / r"test\IR\image"
EO_TEST_DIR = PROJECT_ROOT / r"test\EO\image"

OUTPUT_JSON = (
    PROJECT_ROOT
    / r"results\submission_final_hybrid_v1.json"
)

IR_CONF = 0.25
EO_CRACK_CONF = 0.25

# New color-IR hotspot only promotes an existing base polygon
# when geometry overlaps sufficiently.
IR_PROMOTE_BBOX_IOU = 0.25

HOTSPOT_REASON = (
    "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
)

CRACK_REASON = (
    "影像中可見太陽能模組裂痕與局部結構損傷，"
    "研判可能由外力撞擊造成，並導致表面結構損傷。"
)


def find_base_json():
    for p in BASE_CANDIDATES:
        if p.exists():
            return p

    raise FileNotFoundError(
        "找不到 hybrid_hotspot_union_submission.json。\n"
        "請把高分 JSON 放到專案根目錄或 results 資料夾。"
    )


def load_color_flags(path):
    flags = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            value = str(
                row["is_color_thermal"]
            ).strip().lower()

            flags[row["filename"]] = (
                value in {
                    "1",
                    "true",
                    "yes",
                }
            )

    return flags


def sanitize_polygon(points):
    out = []

    for p in points or []:
        if (
            isinstance(p, (list, tuple))
            and len(p) == 2
        ):
            try:
                x = float(p[0])
                y = float(p[1])

                if (
                    math.isfinite(x)
                    and math.isfinite(y)
                ):
                    out.append([x, y])

            except Exception:
                pass

    return out


def polygon_bbox(points):
    pts = sanitize_polygon(points)

    if len(pts) < 3:
        return None

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    return [
        min(xs),
        min(ys),
        max(xs),
        max(ys),
    ]


def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    inter = iw * ih

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - inter

    return (
        inter / union
        if union > 0
        else 0.0
    )


def get_image_path(folder, filename):
    p = folder / filename

    if p.exists():
        return p

    # fallback by stem
    stem = Path(filename).stem

    for ext in [
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
    ]:
        q = folder / f"{stem}{ext}"

        if q.exists():
            return q

    return None


def extract_yolo_objects(result, wanted_label):
    out = []

    if result.boxes is None:
        return out

    for i in range(len(result.boxes)):
        cid = int(
            result.boxes.cls[i].item()
        )

        label = str(
            result.names[cid]
        ).strip().lower()

        if label != wanted_label:
            continue

        conf = float(
            result.boxes.conf[i].item()
        )

        bbox = [
            float(v)
            for v
            in result.boxes.xyxy[i].tolist()
        ]

        polygon = []

        if (
            result.masks is not None
            and result.masks.xy is not None
            and i < len(result.masks.xy)
        ):
            polygon = sanitize_polygon(
                result.masks.xy[i].tolist()
            )

        if len(polygon) < 3:
            x1, y1, x2, y2 = bbox

            polygon = [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2],
            ]

        out.append(
            {
                "label": label,
                "conf": conf,
                "bbox": bbox,
                "points": polygon,
            }
        )

    return out


def normalize_reason_text(submission):
    """
    Keep output safely Traditional Chinese.
    Solar panels do not need reasons.
    """

    for _, objects in submission.items():
        for obj in objects:
            label = str(
                obj.get("label", "")
            ).strip().lower()

            if label == "hotspot":
                obj["reason"] = HOTSPOT_REASON

            elif label == "crack":
                obj["reason"] = CRACK_REASON

            else:
                obj.pop(
                    "reason",
                    None,
                )


def process_color_ir(
    submission,
    color_flags,
    model,
):
    promoted = 0
    matched_existing_hotspot = 0
    unmatched_new_hotspot = 0
    new_hotspot_predictions = 0

    color_filenames = sorted(
        filename
        for filename, is_color
        in color_flags.items()
        if is_color
    )

    print(
        f"Color IR images: "
        f"{len(color_filenames)}"
    )

    for index, filename in enumerate(
        color_filenames,
        start=1,
    ):
        image_path = get_image_path(
            IR_TEST_DIR,
            filename,
        )

        if image_path is None:
            raise FileNotFoundError(
                f"IR test image missing: "
                f"{filename}"
            )

        json_key = (
            f"test/IR/image/{filename}"
        )

        if json_key not in submission:
            raise KeyError(
                f"Base JSON missing: "
                f"{json_key}"
            )

        result = model.predict(
            source=str(image_path),
            conf=IR_CONF,
            verbose=False,
        )[0]

        predicted_hotspots = (
            extract_yolo_objects(
                result,
                "hotspot",
            )
        )

        new_hotspot_predictions += len(
            predicted_hotspots
        )

        base_objects = submission[
            json_key
        ]

        candidate_indices = [
            i
            for i, obj
            in enumerate(base_objects)
            if str(
                obj.get("label", "")
            ).strip().lower()
            in {
                "solar_panel",
                "hotspot",
            }
        ]

        used_indices = set()

        for pred in predicted_hotspots:
            best_index = None
            best_score = 0.0

            for obj_index in candidate_indices:
                if obj_index in used_indices:
                    continue

                base_obj = base_objects[
                    obj_index
                ]

                base_bbox = polygon_bbox(
                    base_obj.get(
                        "points",
                        [],
                    )
                )

                score = bbox_iou(
                    pred["bbox"],
                    base_bbox,
                )

                if score > best_score:
                    best_score = score
                    best_index = obj_index

            if (
                best_index is None
                or best_score
                < IR_PROMOTE_BBOX_IOU
            ):
                unmatched_new_hotspot += 1
                continue

            used_indices.add(
                best_index
            )

            base_obj = base_objects[
                best_index
            ]

            old_label = str(
                base_obj.get(
                    "label",
                    "",
                )
            ).strip().lower()

            if old_label == "hotspot":
                matched_existing_hotspot += 1

            elif old_label == "solar_panel":
                base_obj["label"] = "hotspot"
                base_obj["reason"] = HOTSPOT_REASON
                promoted += 1

        if (
            index % 25 == 0
            or index
            == len(color_filenames)
        ):
            print(
                f"IR color "
                f"[{index}/"
                f"{len(color_filenames)}]"
            )

    return {
        "color_images":
            len(color_filenames),

        "new_hotspot_predictions":
            new_hotspot_predictions,

        "promoted_solar_to_hotspot":
            promoted,

        "matched_existing_hotspot":
            matched_existing_hotspot,

        "unmatched_predictions":
            unmatched_new_hotspot,
    }


def replace_eo_cracks(
    submission,
    model,
):
    total_new_cracks = 0
    image_count = 0

    eo_keys = sorted(
        key
        for key in submission.keys()
        if key.startswith(
            "test/EO/image/"
        )
    )

    for index, json_key in enumerate(
        eo_keys,
        start=1,
    ):
        filename = Path(
            json_key
        ).name

        image_path = get_image_path(
            EO_TEST_DIR,
            filename,
        )

        if image_path is None:
            raise FileNotFoundError(
                f"EO test image missing: "
                f"{filename}"
            )

        # Keep base solar geometry,
        # remove old base crack objects only.
        base_objects = [
            obj
            for obj in submission[
                json_key
            ]
            if str(
                obj.get("label", "")
            ).strip().lower()
            != "crack"
        ]

        result = model.predict(
            source=str(image_path),
            conf=EO_CRACK_CONF,
            verbose=False,
        )[0]

        cracks = extract_yolo_objects(
            result,
            "crack",
        )

        for crack in cracks:
            base_objects.append(
                {
                    "label":
                        "crack",

                    "points":
                        crack["points"],

                    "reason":
                        CRACK_REASON,
                }
            )

        submission[
            json_key
        ] = base_objects

        total_new_cracks += len(
            cracks
        )

        image_count += 1

        if (
            index % 100 == 0
            or index == len(eo_keys)
        ):
            print(
                f"EO "
                f"[{index}/"
                f"{len(eo_keys)}]"
            )

    return {
        "eo_images":
            image_count,

        "new_cracks":
            total_new_cracks,
    }


def count_classes(submission):
    counts = {
        "solar_panel": 0,
        "hotspot": 0,
        "crack": 0,
    }

    modality = {
        "EO": {
            "solar_panel": 0,
            "hotspot": 0,
            "crack": 0,
        },
        "IR": {
            "solar_panel": 0,
            "hotspot": 0,
            "crack": 0,
        },
    }

    for key, objects in submission.items():
        mod = (
            "EO"
            if "/EO/" in key
            else "IR"
        )

        for obj in objects:
            label = str(
                obj.get(
                    "label",
                    "",
                )
            ).strip().lower()

            if label in counts:
                counts[label] += 1
                modality[mod][label] += 1

    return counts, modality


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-json",
        type=str,
        default="",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_JSON),
    )

    args = parser.parse_args()

    base_json = (
        Path(args.base_json)
        if args.base_json
        else find_base_json()
    )

    output_json = Path(
        args.output
    )

    for p in [
        base_json,
        COLOR_CSV,
        IR_NEW_MODEL,
        EO_CRACK_MODEL,
        IR_TEST_DIR,
        EO_TEST_DIR,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    print(
        "=" * 80
    )

    print(
        "FINAL HYBRID SUBMISSION GENERATOR"
    )

    print(
        "=" * 80
    )

    print(
        "Base:",
        base_json,
    )

    print(
        "IR color model:",
        IR_NEW_MODEL,
    )

    print(
        "EO crack model:",
        EO_CRACK_MODEL,
    )

    print()

    with base_json.open(
        "r",
        encoding="utf-8",
    ) as f:
        base = json.load(f)

    submission = copy.deepcopy(
        base
    )

    before_counts, before_modality = (
        count_classes(
            submission
        )
    )

    print(
        "BASE counts:",
        before_counts,
    )

    print(
        "BASE modality counts:",
        before_modality,
    )

    flags = load_color_flags(
        COLOR_CSV
    )

    print()
    print(
        "Loading new IR model..."
    )

    ir_model = YOLO(
        str(
            IR_NEW_MODEL
        )
    )

    ir_stats = process_color_ir(
        submission,
        flags,
        ir_model,
    )

    print()
    print(
        "IR stats:",
        ir_stats,
    )

    # free reference before loading second model
    del ir_model

    print()
    print(
        "Loading improved EO crack model..."
    )

    crack_model = YOLO(
        str(
            EO_CRACK_MODEL
        )
    )

    crack_stats = replace_eo_cracks(
        submission,
        crack_model,
    )

    print()
    print(
        "EO crack stats:",
        crack_stats,
    )

    # Ensure no Simplified-Chinese VLM tail survives.


    after_counts, after_modality = (
        count_classes(
            submission
        )
    )

    output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Compact JSON to stay well under upload limit.
    with output_json.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            submission,
            f,
            ensure_ascii=False,
            separators=(
                ",",
                ":",
            ),
        )

    size_mb = (
        output_json.stat().st_size
        / 1024
        / 1024
    )

    print()
    print(
        "=" * 80
    )

    print(
        "SUBMISSION COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "Images:",
        len(submission),
    )

    print(
        "Before:",
        before_counts,
    )

    print(
        "After:",
        after_counts,
    )

    print(
        "After by modality:",
        after_modality,
    )

    print(
        f"File size MB: "
        f"{size_mb:.2f}"
    )

    print()
    print(
        "Saved:"
    )

    print(
        output_json
    )


if __name__ == "__main__":
    main()
