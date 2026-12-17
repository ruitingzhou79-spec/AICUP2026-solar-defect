from pathlib import Path
import argparse
import csv
import json
import math

import torch
from PIL import Image
from ultralytics import YOLO

import run_end_to_end_inference as e2e

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# Submission constraints from official make_submission.py
# ============================================================

VALID_LABELS = {"solar_panel", "hotspot", "crack"}
ANOMALY_LABELS = {"hotspot", "crack"}

MAX_VERTICES = 100
MAX_REASON_CHARS = 500

# Current YOLO threshold.
# Because submission has no confidence field and every submitted object
# contributes to Precision denominator, do not set this too low.
YOLO_CONF = e2e.YOLO_CONF


# ============================================================
# Path helpers
# ============================================================

def resolve_project_path(value):
    p = Path(value)

    if not p.is_absolute():
        p = e2e.PROJECT_ROOT / p

    return p.resolve()


def load_test_list(test_csv):
    with test_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(
            "test_images.csv 是空的。"
        )

    if "filename" not in rows[0]:
        raise RuntimeError(
            "test_images.csv 缺少 filename 欄位。"
        )

    return [
        row["filename"].strip()
        for row in rows
        if row.get("filename", "").strip()
    ]


def modality_from_key(key):
    k = key.replace("\\", "/").lower()

    if "/eo/" in k:
        return "EO"

    if "/ir/" in k:
        return "IR"

    raise RuntimeError(
        f"無法由路徑判斷 EO/IR：{key}"
    )


def resolve_test_image(key, test_root):
    relative = Path(
        key.replace("/", "\\")
    )

    candidates = [
        test_root / relative,
        e2e.PROJECT_ROOT / relative,
    ]

    for p in candidates:
        p = p.resolve()

        if p.exists():
            return p

    raise FileNotFoundError(
        f"找不到測試影像：{key}"
    )


# ============================================================
# Polygon helpers
# ============================================================

def bbox_to_polygon(bbox):
    x1, y1, x2, y2 = [
        float(v)
        for v in bbox
    ]

    return [
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
    ]


def sanitize_polygon(points, bbox):
    """
    Official checker accepts at most 100 points.
    Prefer YOLO segmentation polygon.
    Downsample uniformly if >100.
    Fall back to bbox if polygon is invalid.
    """

    clean = []

    for p in points or []:
        if (
            isinstance(p, (list, tuple))
            and len(p) == 2
        ):
            x, y = p

            try:
                x = float(x)
                y = float(y)
            except Exception:
                continue

            if (
                math.isfinite(x)
                and math.isfinite(y)
            ):
                clean.append(
                    [x, y]
                )

    if len(clean) < 3:
        return bbox_to_polygon(
            bbox
        )

    if len(clean) > MAX_VERTICES:
        n = len(clean)

        indices = [
            min(
                n - 1,
                int(
                    round(
                        i * (n - 1)
                        / (MAX_VERTICES - 1)
                    )
                ),
            )
            for i in range(
                MAX_VERTICES
            )
        ]

        clean = [
            clean[i]
            for i in indices
        ]

    return clean


# ============================================================
# VLM loading
# ============================================================

def load_vlm():
    print(
        "Loading VLM processor..."
    )

    processor = (
        AutoProcessor.from_pretrained(
            e2e.MODEL_NAME,
            min_pixels=e2e.MIN_PIXELS,
            max_pixels=e2e.MAX_PIXELS,
        )
    )

    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=(
                torch.float16
            ),
            bnb_4bit_use_double_quant=True,
        )
    )

    print(
        "Loading 4-bit Qwen2.5-VL base model..."
    )

    base_model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            e2e.MODEL_NAME,
            quantization_config=(
                quantization_config
            ),
            torch_dtype=torch.float16,
            device_map={"": 0},
        )
    )

    print(
        "Loading current QLoRA adapter..."
    )

    model = (
        PeftModel.from_pretrained(
            base_model,
            str(
                e2e.GENERAL_ADAPTER
            ),
        )
    )

    model.eval()

    return model, processor


# ============================================================
# Reason generation
# ============================================================

def compact_text(text):
    text = str(
        text or ""
    ).strip()

    if len(text) > MAX_REASON_CHARS:
        text = text[
            :MAX_REASON_CHARS
        ]

    return text


def build_reason(
    modality,
    diagnosis,
):
    """
    Use current model outputs, but keep wording conservative.
    The current cause prediction is not very reliable, so:
    - cause_not_specified is not written as a concrete cause
    - mechanism/effect evidence is emphasized
    """

    cause = diagnosis.get(
        "cause",
        []
    ) or []

    cause_zh = diagnosis.get(
        "cause_zh",
        []
    ) or []

    mechanism_zh = diagnosis.get(
        "mechanism_zh",
        []
    ) or []

    if modality == "EO":
        observed = (
            "影像中可見太陽能模組裂痕與局部結構損傷。"
        )

        reason_text = diagnosis.get(
            "reason_zh",
            ""
        )

    else:
        observed = (
            "熱影像中可見局部異常高溫區，形成熱點。"
        )

        reason_text = "；".join(
            x
            for x in [
                diagnosis.get(
                    "cause_reason_zh",
                    ""
                ),
                diagnosis.get(
                    "observation_reason_zh",
                    ""
                ),
            ]
            if str(x).strip()
        )

    parts = [
        observed
    ]

    # Add a specific predicted cause only when model did not output unknown.
    specific_causes = [
        zh
        for tag, zh in zip(
            cause,
            cause_zh,
        )
        if tag
        != "cause_not_specified"
    ]

    if specific_causes:
        parts.append(
            "模型研判可能根因為"
            + "、".join(
                specific_causes
            )
            + "。"
        )

    specified_mechanisms = [
        x
        for x in mechanism_zh
        if x != "機制未明"
    ]

    if specified_mechanisms:
        parts.append(
            "可能涉及"
            + "、".join(
                specified_mechanisms
            )
            + "。"
        )

    if reason_text:
        parts.append(
            str(reason_text).strip()
        )

    return compact_text(
        "".join(parts)
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test-csv",
        default="test_images.csv",
    )

    parser.add_argument(
        "--test-root",
        default=".",
    )

    parser.add_argument(
        "--output",
        default=(
            "results/"
            "submission_current_model.json"
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "0 = run all test images. "
            "Use e.g. 5 for a dry run."
        ),
    )

    args = parser.parse_args()

    test_csv = resolve_project_path(
        args.test_csv
    )

    test_root = resolve_project_path(
        args.test_root
    )

    output_path = resolve_project_path(
        args.output
    )

    if not test_csv.exists():
        raise FileNotFoundError(
            f"找不到：{test_csv}"
        )

    test_keys = load_test_list(
        test_csv
    )

    if args.limit > 0:
        test_keys = test_keys[
            :args.limit
        ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 72)
    print(
        "CURRENT MODEL -> OFFICIAL SUBMISSION JSON"
    )
    print("=" * 72)

    print(
        f"Images to run: "
        f"{len(test_keys)}"
    )

    model, processor = (
        load_vlm()
    )

    # Load both YOLO models only once.
    print(
        "Loading EO YOLO..."
    )

    eo_yolo = YOLO(
        str(
            e2e.EO_YOLO_WEIGHTS
        )
    )

    print(
        "Loading IR YOLO..."
    )

    ir_yolo = YOLO(
        str(
            e2e.IR_YOLO_WEIGHTS
        )
    )

    yolo_models = {
        "EO": eo_yolo,
        "IR": ir_yolo,
    }

    submission = {}

    total_objects = 0
    total_anomalies = 0

    class_counter = {
        "solar_panel": 0,
        "crack": 0,
        "hotspot": 0,
    }

    for i, key in enumerate(
        test_keys,
        start=1,
    ):
        modality = modality_from_key(
            key
        )

        image_path = resolve_test_image(
            key,
            test_root,
        )

        print()
        print(
            f"[{i}/{len(test_keys)}] "
            f"{key}"
        )

        full_image = (
            Image.open(
                image_path
            )
            .convert(
                "RGB"
            )
        )

        yolo_model = (
            yolo_models[
                modality
            ]
        )

        result = (
            yolo_model.predict(
                source=str(
                    image_path
                ),
                conf=YOLO_CONF,
                verbose=False,
            )[0]
        )

        detections = (
            e2e.extract_detections(
                result,
                yolo_model,
            )
        )

        objects = []

        for detection in detections:
            label = (
                str(
                    detection.get(
                        "yolo_class_name",
                        ""
                    )
                )
                .strip()
                .lower()
            )

            if label not in VALID_LABELS:
                continue

            # Prevent modality-incompatible anomaly labels.
            if (
                modality == "EO"
                and label == "hotspot"
            ):
                continue

            if (
                modality == "IR"
                and label == "crack"
            ):
                continue

            points = sanitize_polygon(
                detection.get(
                    "polygon",
                    []
                ),
                detection[
                    "bbox"
                ],
            )

            obj = {
                "label": label,
                "points": points,
            }

            if label in ANOMALY_LABELS:
                crop_padding = (
                    e2e.EO_CROP_PADDING
                    if modality == "EO"
                    else e2e.IR_CROP_PADDING
                )

                crop, _ = (
                    e2e.padded_crop(
                        full_image,
                        detection[
                            "bbox"
                        ],
                        padding_ratio=(
                            crop_padding
                        ),
                    )
                )

                if modality == "EO":
                    diagnosis, _ = (
                        e2e.diagnose_eo(
                            crop,
                            model,
                            processor,
                        )
                    )
                else:
                    diagnosis, _ = (
                        e2e.diagnose_ir(
                            crop,
                            model,
                            processor,
                        )
                    )

                reason = build_reason(
                    modality,
                    diagnosis,
                )

                if not reason:
                    reason = (
                        "模型偵測到異常區域，但無法由目前影像確認唯一根因。"
                    )

                obj[
                    "reason"
                ] = reason

                total_anomalies += 1

            objects.append(
                obj
            )

            class_counter[
                label
            ] += 1

        submission[
            key
        ] = objects

        total_objects += len(
            objects
        )

        print(
            f"  modality={modality}, "
            f"detections={len(detections)}, "
            f"submitted={len(objects)}"
        )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            submission,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    print()
    print("=" * 72)
    print(
        "SUBMISSION JSON GENERATED"
    )
    print("=" * 72)

    print(
        f"Images: "
        f"{len(submission)}"
    )

    print(
        f"Total objects: "
        f"{total_objects}"
    )

    print(
        f"Anomalies: "
        f"{total_anomalies}"
    )

    print(
        f"Class counts: "
        f"{class_counter}"
    )

    print()
    print(
        f"Saved:\n"
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
