from pathlib import Path
import argparse
import json
import re

import torch
from PIL import Image, ImageDraw

from ultralytics import YOLO

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
)

from peft import PeftModel


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EO_YOLO_WEIGHTS = (
    PROJECT_ROOT
    / "results"
    / "EO"
    / "baseline"
    / "weights"
    / "best.pt"
)

IR_YOLO_WEIGHTS = (
    PROJECT_ROOT
    / "results"
    / "IR"
    / "baseline"
    / "weights"
    / "best.pt"
)

GENERAL_ADAPTER = (
    PROJECT_ROOT
    / "results"
    / "qwen25vl_qlora_r8_full"
    / "final_adapter"
)


# ============================================================
# VLM settings
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 128 * 28 * 28

MAX_NEW_TOKENS = 260


# ============================================================
# YOLO / crop settings
# ============================================================

YOLO_CONF = 0.25

EO_CROP_PADDING = 0.10
IR_CROP_PADDING = 0.15


# ============================================================
# Defect classes
#
# solar_panel = normal/non-defect panel
# EO defect   = crack
# IR defect   = hotspot
# ============================================================

DEFECT_CLASSES = {
    "EO": {
        "crack",
    },
    "IR": {
        "hotspot",
    },
}


# ============================================================
# Taxonomy
# ============================================================

CAUSE_TAGS = [
    "cause_not_specified",
    "external_impact",
    "hidden_crack",
    "electrical_abnormality",
    "cell_string_failure",
    "bypass_diode_failure",
]

MECHANISM_TAGS = [
    "mechanism_not_specified",
    "surface_structural_damage",
    "conductive_path_damage",
    "local_resistance_increase",
    "current_path_interruption",
    "abnormal_heat_generation",
    "abnormal_current_distribution",
]

EFFECT_TAGS = [
    "crack",
    "hotspot",
]


# ============================================================
# Chinese mapping
# ============================================================

CAUSE_ZH = {
    "cause_not_specified": "根因未明",
    "external_impact": "外力撞擊",
    "hidden_crack": "隱裂",
    "electrical_abnormality": "電性異常",
    "cell_string_failure": "電池串故障",
    "bypass_diode_failure": "旁路二極體故障",
}

MECHANISM_ZH = {
    "mechanism_not_specified": "機制未明",
    "surface_structural_damage": "表面結構損傷",
    "conductive_path_damage": "導電路徑損傷",
    "local_resistance_increase": "局部電阻增加",
    "current_path_interruption": "電流路徑中斷",
    "abnormal_heat_generation": "異常發熱",
    "abnormal_current_distribution": "異常電流分布",
}

EFFECT_ZH = {
    "crack": "裂痕",
    "hotspot": "熱點",
}


# ============================================================
# Path helpers
# ============================================================

def safe_relative_path(path: Path) -> str:
    path = path.resolve()

    try:
        return str(
            path.relative_to(
                PROJECT_ROOT.resolve()
            )
        )
    except ValueError:
        return str(path)


# ============================================================
# JSON helpers
# ============================================================

def parse_json_output(text):

    text = text.strip()

    text = re.sub(
        r"^```json\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"^```\s*",
        "",
        text,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL,
    )

    if match:
        try:
            return json.loads(
                match.group(0)
            )
        except Exception:
            pass

    return None


def translate_tags(tags, mapping):

    if tags is None:
        tags = []

    if isinstance(tags, str):
        tags = [tags]

    return [
        mapping.get(tag, tag)
        for tag in tags
    ]


# ============================================================
# VLM generation
# ============================================================

def run_vlm(
    model,
    processor,
    image,
    prompt,
    use_adapter=True,
    max_new_tokens=MAX_NEW_TOKENS,
):

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    inputs = {
        key: (
            value.to(model.device)
            if hasattr(value, "to")
            else value
        )
        for key, value in inputs.items()
    }

    def generate():

        with torch.inference_mode():

            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        input_length = (
            inputs["input_ids"].shape[1]
        )

        generated_only = (
            generated[:, input_length:]
        )

        return processor.batch_decode(
            generated_only,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    if use_adapter:
        return generate()

    with model.disable_adapter():
        return generate()


# ============================================================
# Modality classification
# ============================================================

def classify_modality(
    image,
    model,
    processor,
):

    prompt = """
Classify the imaging modality of this photovoltaic solar-panel image.

Choose exactly one:

EO = ordinary visible-light / RGB optical image
IR = infrared / thermal image

Return ONLY valid JSON:

{
  "modality": "EO"
}

or

{
  "modality": "IR"
}
"""

    output = run_vlm(
        model=model,
        processor=processor,
        image=image,
        prompt=prompt,
        use_adapter=False,
        max_new_tokens=30,
    )

    parsed = parse_json_output(output)

    if parsed is None:
        raise RuntimeError(
            f"Failed to parse modality output:\n{output}"
        )

    modality = (
        str(parsed.get("modality", ""))
        .strip()
        .upper()
    )

    if modality not in [
        "EO",
        "IR",
    ]:
        raise RuntimeError(
            f"Invalid modality prediction: {modality}"
        )

    return modality, output


# ============================================================
# EO prompt
# ============================================================

def build_eo_prompt():

    return f"""
You are analyzing one EO visible-light crop from a photovoltaic solar panel.

The YOLO model has already localized this crop as a CRACK defect region.

Return ONLY valid JSON.

Allowed cause tags:
{CAUSE_TAGS}

Allowed mechanism tags:
{MECHANISM_TAGS}

Allowed effect tags:
{EFFECT_TAGS}

Output:

{{
  "cause": ["tag"],
  "mechanism": ["tag"],
  "effect": ["tag"],
  "reason_zh": "用繁體中文簡短說明影像證據"
}}

Rules:

1. The directly observed effect is a crack.

2. Visible structural damage supports:
   "surface_structural_damage".

3. If damage visibly disrupts an active conductive region,
   "conductive_path_damage" may also be used.

4. A visible crack alone does NOT establish its upstream cause.

5. Do NOT call a visible crack "hidden_crack".

6. Use "external_impact" only when clear impact-specific morphology
   such as an impact point or concentrated shattered region is visible.

7. Do NOT infer "cell_string_failure", "bypass_diode_failure",
   or "electrical_abnormality" from EO appearance alone.

8. If no specific upstream cause is visually supported:
   cause = ["cause_not_specified"].

9. effect MUST include "crack".
"""


# ============================================================
# IR base prompt: cause only
# ============================================================

def build_ir_cause_prompt():

    return f"""
You are analyzing one IR thermal crop from a photovoltaic solar panel.

The YOLO model has already localized this crop as a HOTSPOT defect region.

Your task is ONLY to determine the upstream cause.

Return ONLY valid JSON.

Allowed cause tags:
{CAUSE_TAGS}

Output:

{{
  "cause": ["tag"],
  "cause_reason_zh": "用繁體中文簡短說明判斷根因的熱影像證據"
}}

Rules:

1. Do NOT infer external_impact from IR thermal morphology alone.

2. A hotspot alone does NOT prove hidden_crack,
   cell_string_failure, or bypass_diode_failure.

3. Use hidden_crack only when the thermal spatial pattern
   is consistent with a localized internal structural interruption.

4. Use electrical_abnormality only when the thermal morphology
   supports abnormal electrical behavior beyond a generic hotspot.

5. Use cell_string_failure ONLY when the abnormal temperature
   pattern clearly spans or follows a cell-string-level region,
   not merely because one panel is warm.

6. Use bypass_diode_failure ONLY when the thermal pattern is
   sufficiently characteristic of bypass-diode-related behavior.

7. Prefer the smallest set of supported causes.

8. If the thermal image does not distinguish a specific upstream cause,
   return:
   ["cause_not_specified"].
"""


# ============================================================
# IR QLoRA prompt: mechanism + effect only
# ============================================================

def build_ir_mechanism_effect_prompt():

    return f"""
Analyze this IR thermal crop of a photovoltaic solar panel.

The YOLO model has already localized this crop as a HOTSPOT defect region.

Your task is ONLY to identify:
1. the directly observed effect
2. the supported physical mechanism

Return ONLY valid JSON.

Allowed mechanism tags:
{MECHANISM_TAGS}

Allowed effect tags:
{EFFECT_TAGS}

Output:

{{
  "mechanism": ["tag"],
  "effect": ["tag"],
  "observation_reason_zh": "用繁體中文簡短描述可直接觀察到的熱異常與支持的機制"
}}

Rules:

1. Do not predict root cause in this task.

2. effect MUST include "hotspot".

3. Possible supported mechanisms include:
   - local_resistance_increase
   - abnormal_heat_generation
   - abnormal_current_distribution
   - current_path_interruption

4. Multiple mechanisms are allowed when supported.

5. If the image clearly supports the hotspot effect but the mechanism
   is uncertain, use "mechanism_not_specified" rather than inventing one.
"""


# ============================================================
# Diagnosis
# ============================================================

def diagnose_eo(
    crop,
    model,
    processor,
):

    raw = run_vlm(
        model=model,
        processor=processor,
        image=crop,
        prompt=build_eo_prompt(),
        use_adapter=False,
    )

    pred = (
        parse_json_output(raw)
        or {}
    )

    cause = pred.get(
        "cause",
        []
    )

    mechanism = pred.get(
        "mechanism",
        []
    )

    effect = pred.get(
        "effect",
        []
    )

    if "crack" not in effect:
        effect = list(effect) + ["crack"]

    diagnosis = {
        "cause": cause,
        "cause_zh": translate_tags(
            cause,
            CAUSE_ZH,
        ),

        "mechanism": mechanism,
        "mechanism_zh": translate_tags(
            mechanism,
            MECHANISM_ZH,
        ),

        "effect": effect,
        "effect_zh": translate_tags(
            effect,
            EFFECT_ZH,
        ),

        "reason_zh": pred.get(
            "reason_zh",
            pred.get(
                "reason",
                ""
            )
        ),
    }

    return diagnosis, raw


def diagnose_ir(
    crop,
    model,
    processor,
):

    # --------------------------------------------------------
    # Base model: cause only
    # --------------------------------------------------------

    cause_raw = run_vlm(
        model=model,
        processor=processor,
        image=crop,
        prompt=build_ir_cause_prompt(),
        use_adapter=False,
    )

    cause_pred = (
        parse_json_output(
            cause_raw
        )
        or {}
    )

    # --------------------------------------------------------
    # General QLoRA: mechanism + effect only
    # --------------------------------------------------------

    me_raw = run_vlm(
        model=model,
        processor=processor,
        image=crop,
        prompt=build_ir_mechanism_effect_prompt(),
        use_adapter=True,
    )

    me_pred = (
        parse_json_output(
            me_raw
        )
        or {}
    )

    cause = cause_pred.get(
        "cause",
        []
    )

    mechanism = me_pred.get(
        "mechanism",
        []
    )

    effect = me_pred.get(
        "effect",
        []
    )

    if "hotspot" not in effect:
        effect = list(effect) + ["hotspot"]

    diagnosis = {
        "cause": cause,
        "cause_zh": translate_tags(
            cause,
            CAUSE_ZH,
        ),

        "cause_reason_zh": (
            cause_pred.get(
                "cause_reason_zh",
                cause_pred.get(
                    "reason_zh",
                    cause_pred.get(
                        "reason",
                        ""
                    )
                )
            )
        ),

        "mechanism": mechanism,
        "mechanism_zh": translate_tags(
            mechanism,
            MECHANISM_ZH,
        ),

        "effect": effect,
        "effect_zh": translate_tags(
            effect,
            EFFECT_ZH,
        ),

        "observation_reason_zh": (
            me_pred.get(
                "observation_reason_zh",
                me_pred.get(
                    "reason_zh",
                    me_pred.get(
                        "reason",
                        ""
                    )
                )
            )
        ),
    }

    raw = {
        "cause_base_raw": cause_raw,
        "mechanism_effect_qlora_raw": me_raw,
    }

    return diagnosis, raw


# ============================================================
# Crop
# ============================================================

def padded_crop(
    image,
    bbox,
    padding_ratio,
):

    width, height = image.size

    x1, y1, x2, y2 = bbox

    box_width = (
        x2 - x1
    )

    box_height = (
        y2 - y1
    )

    pad_x = (
        box_width
        * padding_ratio
    )

    pad_y = (
        box_height
        * padding_ratio
    )

    x1 = max(
        0,
        int(
            x1 - pad_x
        )
    )

    y1 = max(
        0,
        int(
            y1 - pad_y
        )
    )

    x2 = min(
        width,
        int(
            x2 + pad_x
        )
    )

    y2 = min(
        height,
        int(
            y2 + pad_y
        )
    )

    crop = image.crop(
        (
            x1,
            y1,
            x2,
            y2,
        )
    )

    return crop, [
        x1,
        y1,
        x2,
        y2,
    ]


# ============================================================
# YOLO
# ============================================================

def run_yolo(
    image_path,
    modality,
):

    weights = (
        EO_YOLO_WEIGHTS
        if modality == "EO"
        else IR_YOLO_WEIGHTS
    )

    if not weights.exists():

        raise FileNotFoundError(
            f"YOLO weights not found:\n{weights}"
        )

    print(
        f"Loading {modality} YOLO:"
    )

    print(
        weights
    )

    yolo = YOLO(
        str(
            weights
        )
    )

    results = yolo.predict(
        source=str(
            image_path
        ),
        conf=YOLO_CONF,
        verbose=False,
    )

    return (
        yolo,
        results[0],
    )


# ============================================================
# Extract YOLO detections
# ============================================================

def extract_detections(
    result,
    yolo_model,
):

    detections = []

    boxes = result.boxes

    if boxes is None:
        return detections

    mask_polygons = []

    if result.masks is not None:
        mask_polygons = (
            result.masks.xy
        )

    for index in range(
        len(boxes)
    ):

        box = boxes[
            index
        ]

        xyxy = (
            box.xyxy[0]
            .detach()
            .cpu()
            .tolist()
        )

        cls_id = int(
            box.cls[0]
            .detach()
            .cpu()
            .item()
        )

        confidence = float(
            box.conf[0]
            .detach()
            .cpu()
            .item()
        )

        class_name = (
            yolo_model.names.get(
                cls_id,
                str(cls_id)
            )
        )

        polygon = []

        if index < len(
            mask_polygons
        ):

            polygon = (
                mask_polygons[
                    index
                ]
                .tolist()
            )

        detections.append({
            "bbox": xyxy,
            "polygon": polygon,
            "yolo_class_id": cls_id,
            "yolo_class_name": class_name,
            "yolo_confidence": confidence,
        })

    return detections


# ============================================================
# Keep only actual defects
# ============================================================

def filter_defect_detections(
    detections,
    modality,
):

    allowed_classes = {
        x.lower()
        for x in DEFECT_CLASSES[
            modality
        ]
    }

    filtered = []

    for detection in detections:

        class_name = (
            str(
                detection.get(
                    "yolo_class_name",
                    ""
                )
            )
            .strip()
            .lower()
        )

        if class_name in allowed_classes:

            filtered.append(
                detection
            )

    return filtered


# ============================================================
# Annotated output
# ============================================================

def draw_results(
    image,
    defects,
):

    annotated = (
        image.copy()
    )

    draw = ImageDraw.Draw(
        annotated
    )

    for index, defect in enumerate(
        defects,
        start=1,
    ):

        x1, y1, x2, y2 = (
            defect[
                "bbox"
            ]
        )

        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            width=3,
        )

        polygon = defect.get(
            "polygon",
            []
        )

        if len(polygon) >= 3:

            polygon_points = [
                (
                    float(p[0]),
                    float(p[1]),
                )
                for p in polygon
            ]

            draw.line(
                polygon_points
                +
                [
                    polygon_points[0]
                ],
                width=2,
            )

        diagnosis = defect.get(
            "diagnosis",
            {}
        )

        effect_text = ",".join(
            diagnosis.get(
                "effect",
                []
            )
        )

        cause_text = ",".join(
            diagnosis.get(
                "cause",
                []
            )
        )

        label = (
            f"{index}: "
            f"{defect['yolo_class_name']} "
            f"{defect['yolo_confidence']:.2f}"
        )

        if effect_text:
            label += (
                f" | {effect_text}"
            )

        if cause_text:
            label += (
                f" | {cause_text}"
            )

        draw.text(
            (
                x1,
                max(
                    0,
                    y1 - 15
                ),
            ),
            label,
        )

    return annotated


# ============================================================
# Main
# ============================================================

def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "image",
        help=(
            "Input EO or IR image"
        ),
    )

    parser.add_argument(
        "--modality",
        choices=[
            "auto",
            "EO",
            "IR",
        ],
        default="auto",
        help=(
            "auto = base VLM decides EO/IR. "
            "Use EO or IR to force modality."
        ),
    )

    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT
            / "results"
            / "end_to_end"
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # Input path
    # ========================================================

    input_path = Path(
        args.image
    )

    if not input_path.is_absolute():

        input_path = (
            PROJECT_ROOT
            / input_path
        )

    input_path = (
        input_path.resolve()
    )

    if not input_path.exists():

        raise FileNotFoundError(
            input_path
        )

    # ========================================================
    # Output path
    # ========================================================

    output_dir = Path(
        args.output
    )

    if not output_dir.is_absolute():

        output_dir = (
            PROJECT_ROOT
            / output_dir
        )

    output_dir = (
        output_dir.resolve()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    crop_dir = (
        output_dir
        / "crops"
        / input_path.stem
    )

    crop_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 72)
    print(
        "END-TO-END SOLAR DEFECT INFERENCE"
    )
    print("=" * 72)

    print(
        f"Input:\n"
        f"{input_path}"
    )

    print(
        f"\nOutput:\n"
        f"{output_dir}"
    )

    # ========================================================
    # Load image
    # ========================================================

    full_image = (
        Image.open(
            input_path
        )
        .convert(
            "RGB"
        )
    )

    # ========================================================
    # Load VLM processor
    # ========================================================

    print()
    print(
        "Loading VLM processor..."
    )

    processor = (
        AutoProcessor.from_pretrained(
            MODEL_NAME,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
    )

    # ========================================================
    # Load 4-bit base model
    # ========================================================

    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=(
                "nf4"
            ),
            bnb_4bit_compute_dtype=(
                torch.float16
            ),
            bnb_4bit_use_double_quant=True,
        )
    )

    print(
        "Loading 4-bit base VLM..."
    )

    base_model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            MODEL_NAME,
            quantization_config=(
                quantization_config
            ),
            torch_dtype=(
                torch.float16
            ),
            device_map={
                "": 0
            },
        )
    )

    # ========================================================
    # Load general QLoRA
    # ========================================================

    print(
        "Loading general QLoRA adapter..."
    )

    model = (
        PeftModel.from_pretrained(
            base_model,
            str(
                GENERAL_ADAPTER
            ),
        )
    )

    model.eval()

    # ========================================================
    # Modality routing
    # ========================================================

    if args.modality == "auto":

        print()
        print(
            "Classifying EO / IR..."
        )

        modality, modality_raw = (
            classify_modality(
                image=full_image,
                model=model,
                processor=processor,
            )
        )

    else:

        modality = (
            args.modality
        )

        modality_raw = (
            "manually specified"
        )

    print(
        f"Modality: "
        f"{modality}"
    )

    # ========================================================
    # YOLO segmentation
    # ========================================================

    print()
    print(
        "Running YOLO segmentation..."
    )

    yolo_model, yolo_result = (
        run_yolo(
            image_path=input_path,
            modality=modality,
        )
    )

    all_detections = (
        extract_detections(
            yolo_result,
            yolo_model,
        )
    )

    print()
    print(
        f"Total YOLO detections: "
        f"{len(all_detections)}"
    )

    # Print class summary
    class_counts = {}

    for detection in all_detections:

        name = (
            detection[
                "yolo_class_name"
            ]
        )

        class_counts[
            name
        ] = (
            class_counts.get(
                name,
                0
            )
            + 1
        )

    print(
        f"YOLO class counts: "
        f"{class_counts}"
    )

    # ========================================================
    # Keep only actual defects
    # ========================================================

    detections = (
        filter_defect_detections(
            all_detections,
            modality,
        )
    )

    print(
        f"Defect detections after filtering: "
        f"{len(detections)}"
    )

    print(
        f"Accepted defect classes: "
        f"{sorted(DEFECT_CLASSES[modality])}"
    )

    # ========================================================
    # Crop padding
    # ========================================================

    crop_padding = (
        EO_CROP_PADDING
        if modality == "EO"
        else IR_CROP_PADDING
    )

    # ========================================================
    # Diagnose every actual defect
    # ========================================================

    final_defects = []

    for index, detection in enumerate(
        detections,
        start=1,
    ):

        print()
        print(
            f"Defect "
            f"{index}/"
            f"{len(detections)}"
        )

        print(
            f"YOLO class: "
            f"{detection['yolo_class_name']}"
        )

        print(
            f"YOLO confidence: "
            f"{detection['yolo_confidence']:.3f}"
        )

        crop, crop_bbox = (
            padded_crop(
                full_image,
                detection[
                    "bbox"
                ],
                padding_ratio=(
                    crop_padding
                ),
            )
        )

        crop_path = (
            crop_dir
            / f"defect_{index:03d}.jpg"
        ).resolve()

        crop.save(
            crop_path
        )

        if modality == "EO":

            diagnosis, raw = (
                diagnose_eo(
                    crop,
                    model,
                    processor,
                )
            )

        else:

            diagnosis, raw = (
                diagnose_ir(
                    crop,
                    model,
                    processor,
                )
            )

        defect_record = {
            **detection,

            "crop_bbox": (
                crop_bbox
            ),

            "crop_path": (
                safe_relative_path(
                    crop_path
                )
            ),

            "diagnosis": (
                diagnosis
            ),

            "vlm_raw_output": (
                raw
            ),
        }

        final_defects.append(
            defect_record
        )

        print(
            json.dumps(
                diagnosis,
                ensure_ascii=False,
                indent=2,
            )
        )

    # ========================================================
    # Final JSON
    # ========================================================

    final_output = {
        "image": (
            safe_relative_path(
                input_path
            )
        ),

        "modality": (
            modality
        ),

        "modality_raw_output": (
            modality_raw
        ),

        "total_yolo_detections": (
            len(
                all_detections
            )
        ),

        "yolo_class_counts": (
            class_counts
        ),

        "accepted_defect_classes": (
            sorted(
                DEFECT_CLASSES[
                    modality
                ]
            )
        ),

        "number_of_defects": (
            len(
                final_defects
            )
        ),

        "defects": (
            final_defects
        ),
    }

    json_path = (
        output_dir
        / f"{input_path.stem}_result.json"
    ).resolve()

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # ========================================================
    # Annotated image
    #
    # Only actual defects are drawn.
    # Normal solar_panel detections are not drawn here.
    # ========================================================

    annotated = (
        draw_results(
            full_image,
            final_defects,
        )
    )

    annotated_path = (
        output_dir
        / (
            f"{input_path.stem}"
            f"_annotated.jpg"
        )
    ).resolve()

    annotated.save(
        annotated_path
    )

    # ========================================================
    # Done
    # ========================================================

    print()
    print("=" * 72)
    print(
        "INFERENCE COMPLETE"
    )
    print("=" * 72)

    print(
        f"Modality: "
        f"{modality}"
    )

    print(
        f"Total YOLO detections: "
        f"{len(all_detections)}"
    )

    print(
        f"Actual defects: "
        f"{len(final_defects)}"
    )

    print()
    print(
        f"JSON:\n"
        f"{json_path}"
    )

    print()
    print(
        f"Annotated image:\n"
        f"{annotated_path}"
    )

    print()
    print(
        f"Crops:\n"
        f"{crop_dir}"
    )


if __name__ == "__main__":
    main()
