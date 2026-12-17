from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_INPUT = (
    PROJECT_ROOT
    / "results"
    / "vlm_multimodal_train.jsonl"
)

VAL_INPUT = (
    PROJECT_ROOT
    / "results"
    / "vlm_multimodal_val.jsonl"
)

TRAIN_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "qlora_train.jsonl"
)

VAL_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "qlora_val.jsonl"
)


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


def read_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            rows.append(json.loads(line))

    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                )
                + "\n"
            )


def build_instruction(task_type):

    common = f"""
You are analyzing defects in photovoltaic solar panels.

Classify the image evidence using the following taxonomy.

Allowed cause tags:
{CAUSE_TAGS}

Allowed mechanism tags:
{MECHANISM_TAGS}

Allowed effect tags:
{EFFECT_TAGS}

Return only valid JSON with this format:

{{
  "cause": ["tag1"],
  "mechanism": ["tag1"],
  "effect": ["tag1"],
  "reason": "brief explanation"
}}

Use only the allowed tags.
Multiple labels are allowed when supported.
"""

    if task_type == "EO_only":

        modality = """
Input modality:
One EO visible-light image.

Use visible structural evidence such as cracks,
surface damage, breakage, or impact morphology.
"""

    elif task_type == "IR_only":

        modality = """
Input modality:
One IR thermal image.

Use thermal evidence such as hotspots,
temperature non-uniformity, local heating,
or current-distribution patterns.
"""

    elif task_type == "EO_IR_pair":

        modality = """
Input modality:
Two images of the same physical solar-panel region.

Image 1 is EO visible-light.
Image 2 is IR thermal.

Use structural information from EO and thermal/electrical
information from IR jointly.
"""

    else:
        raise ValueError(
            f"Unknown task_type: {task_type}"
        )

    return (
        common.strip()
        + "\n\n"
        + modality.strip()
    )


def build_target(row):

    gt = row["ground_truth"]

    cause = gt.get(
        "cause",
        []
    )

    mechanism = gt.get(
        "mechanism",
        []
    )

    effect = gt.get(
        "effect",
        []
    )

    reason = gt.get(
        "reason",
        ""
    )

    target = {
        "cause": cause,
        "mechanism": mechanism,
        "effect": effect,
        "reason": reason,
    }

    return json.dumps(
        target,
        ensure_ascii=False
    )


def convert_row(row):

    task_type = row[
        "task_type"
    ]

    instruction = build_instruction(
        task_type
    )

    target = build_target(
        row
    )

    images = []

    if task_type == "EO_only":

        images.append(
            row["images"]["EO"]
        )

    elif task_type == "IR_only":

        images.append(
            row["images"]["IR"]
        )

    elif task_type == "EO_IR_pair":

        images.append(
            row["images"]["EO"]
        )

        images.append(
            row["images"]["IR"]
        )

    converted = {
        "id": row["id"],
        "stem": row["stem"],
        "task_type": task_type,
        "images": images,
        "instruction": instruction,
        "target": target,
    }

    return converted


def convert_file(
    input_path,
    output_path
):

    rows = read_jsonl(
        input_path
    )

    converted = []

    failures = 0

    for row in rows:

        try:
            converted.append(
                convert_row(
                    row
                )
            )

        except Exception as e:

            failures += 1

            print(
                f"Failed: "
                f"{row.get('id')} "
                f"{e}"
            )

    write_jsonl(
        output_path,
        converted
    )

    print()
    print(
        f"Input: "
        f"{input_path}"
    )

    print(
        f"Output: "
        f"{output_path}"
    )

    print(
        f"Converted: "
        f"{len(converted)}"
    )

    print(
        f"Failures: "
        f"{failures}"
    )


def main():

    print()
    print("=" * 70)
    print(
        "BUILD QLORA TRAINING DATASET"
    )
    print("=" * 70)

    convert_file(
        TRAIN_INPUT,
        TRAIN_OUTPUT
    )

    convert_file(
        VAL_INPUT,
        VAL_OUTPUT
    )

    print()
    print("=" * 70)
    print(
        "DONE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()