from pathlib import Path
import json
import random
import re
import math

import cv2
import numpy as np


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SINGLE_DATASET = (
    PROJECT_ROOT
    / "results"
    / "vlm_dataset_with_crops.jsonl"
)

PAIRING_JSON = (
    PROJECT_ROOT
    / "results"
    / "panel_matches_v7_fast"
    / "panel_matches_v7_fast.json"
)

RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "vlm_multimodal"
)

PAIR_CROP_ROOT = (
    OUTPUT_ROOT
    / "paired_crops"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
)

MASTER_JSONL = (
    RESULT_ROOT
    / "vlm_multimodal_dataset.jsonl"
)

TRAIN_JSONL = (
    RESULT_ROOT
    / "vlm_multimodal_train.jsonl"
)

VAL_JSONL = (
    RESULT_ROOT
    / "vlm_multimodal_val.jsonl"
)

TEST_JSONL = (
    RESULT_ROOT
    / "vlm_multimodal_test.jsonl"
)


# ============================================================
# Dataset settings
# ============================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

EO_PADDING_RATIO = 0.10
IR_PADDING_RATIO = 0.15

DEFECT_LABELS = {
    "crack",
    "hotspot",
}


# ============================================================
# Basic helpers
# ============================================================

def read_jsonl(path):

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            rows.append(
                json.loads(line)
            )

    return rows


def write_jsonl(
    path,
    rows
):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                )
                + "\n"
            )


# ============================================================
# Parse sample IDs
# ============================================================

ID_PATTERN = re.compile(
    r"^(EO|IR)_(train_\d+)_(.+)_(\d+)$"
)


def parse_sample_id(sample_id):

    match = ID_PATTERN.match(
        sample_id
    )

    if match is None:
        return None

    dataset = match.group(1)
    stem = match.group(2)
    label = match.group(3)
    shape_index = int(
        match.group(4)
    )

    return {
        "dataset": dataset,
        "stem": stem,
        "label": label,
        "shape_index": shape_index,
    }


# ============================================================
# Ground truth normalization
# ============================================================

def normalize_ground_truth(row):

    return {
        "cause": row.get(
            "cause_tags",
            []
        ),

        "mechanism": row.get(
            "mechanism_tags",
            []
        ),

        "effect": row.get(
            "effect_tags",
            []
        ),

        "reason": row.get(
            "reason",
            ""
        ),
    }


# ============================================================
# Image / annotation IO
# ============================================================

def find_image(
    dataset,
    stem
):

    folder = (
        RAW_ROOT
        / dataset
        / "images"
    )

    for ext in [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    ]:

        path = (
            folder
            / f"{stem}{ext}"
        )

        if path.exists():
            return path

    return None


def load_annotation(
    dataset,
    stem
):

    path = (
        RAW_ROOT
        / dataset
        / "labels"
        / f"{stem}.json"
    )

    if not path.exists():
        return None

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def get_shape(
    annotation,
    shape_index
):

    if annotation is None:
        return None

    shapes = annotation.get(
        "shapes",
        []
    )

    if (
        shape_index < 0
        or shape_index >= len(shapes)
    ):
        return None

    return shapes[
        shape_index
    ]


# ============================================================
# Crop
# ============================================================

def polygon_bbox(points):

    pts = np.asarray(
        points,
        dtype=np.float32
    )

    xmin = float(
        pts[:, 0].min()
    )

    xmax = float(
        pts[:, 0].max()
    )

    ymin = float(
        pts[:, 1].min()
    )

    ymax = float(
        pts[:, 1].max()
    )

    return (
        xmin,
        ymin,
        xmax,
        ymax
    )


def crop_shape(
    image,
    shape,
    padding_ratio
):

    points = shape.get(
        "points",
        []
    )

    if len(points) < 3:
        return None

    (
        xmin,
        ymin,
        xmax,
        ymax
    ) = polygon_bbox(
        points
    )

    width = (
        xmax - xmin
    )

    height = (
        ymax - ymin
    )

    pad_x = (
        width
        * padding_ratio
    )

    pad_y = (
        height
        * padding_ratio
    )

    x1 = max(
        0,
        int(
            math.floor(
                xmin - pad_x
            )
        )
    )

    y1 = max(
        0,
        int(
            math.floor(
                ymin - pad_y
            )
        )
    )

    x2 = min(
        image.shape[1],
        int(
            math.ceil(
                xmax + pad_x
            )
        )
    )

    y2 = min(
        image.shape[0],
        int(
            math.ceil(
                ymax + pad_y
            )
        )
    )

    if (
        x2 <= x1
        or y2 <= y1
    ):
        return None

    return image[
        y1:y2,
        x1:x2
    ].copy()


# ============================================================
# GT helpers
# ============================================================

def unique_list(values):

    output = []

    for value in values:

        if value not in output:
            output.append(
                value
            )

    return output


def clean_tags(
    tags,
    unspecified_tag
):

    tags = unique_list(
        tags
    )

    if (
        unspecified_tag in tags
        and len(tags) > 1
    ):
        tags.remove(
            unspecified_tag
        )

    return tags


def merge_ground_truth(
    eo_gt,
    ir_gt
):

    gt_list = []

    if eo_gt:
        gt_list.append(
            eo_gt
        )

    if ir_gt:
        gt_list.append(
            ir_gt
        )

    if not gt_list:
        return None

    causes = []
    mechanisms = []
    effects = []
    reasons = []

    for gt in gt_list:

        causes.extend(
            gt.get(
                "cause",
                []
            )
        )

        mechanisms.extend(
            gt.get(
                "mechanism",
                []
            )
        )

        effects.extend(
            gt.get(
                "effect",
                []
            )
        )

        reason = gt.get(
            "reason"
        )

        if reason:
            reasons.append(
                reason
            )

    # ========================================================
    # Clean conflicting "not specified" labels
    # ========================================================

    causes = clean_tags(
        causes,
        "cause_not_specified"
    )

    mechanisms = clean_tags(
        mechanisms,
        "mechanism_not_specified"
    )

    effects = unique_list(
        effects
    )

    reasons = unique_list(
        reasons
    )

    return {
        "cause": causes,

        "mechanism": mechanisms,

        "effect": effects,

        "reason": " / ".join(
            reasons
        ),
    }


# ============================================================
# Build lookup from current single-modality samples
# ============================================================

def build_single_lookup(
    single_rows
):

    lookup = {}

    parsed_rows = []

    failed = 0

    for row in single_rows:

        parsed = parse_sample_id(
            row["id"]
        )

        if parsed is None:

            failed += 1
            continue

        row = dict(
            row
        )

        row["stem"] = (
            parsed[
                "stem"
            ]
        )

        row["shape_index"] = (
            parsed[
                "shape_index"
            ]
        )

        row["modality"] = (
            parsed[
                "dataset"
            ]
        )

        row["ground_truth"] = (
            normalize_ground_truth(
                row
            )
        )

        key = (
            parsed["dataset"],
            parsed["stem"],
            parsed["shape_index"],
        )

        lookup[
            key
        ] = row

        parsed_rows.append(
            row
        )

    print(
        f"Single samples parsed: "
        f"{len(parsed_rows)}"
    )

    print(
        f"Single parse failures: "
        f"{failed}"
    )

    return (
        lookup,
        parsed_rows
    )


# ============================================================
# Single-modality records
# ============================================================

def build_single_records(
    parsed_rows
):

    records = []

    for row in parsed_rows:

        modality = row[
            "modality"
        ]

        records.append({
            "id": row[
                "id"
            ],

            "task_type": (
                f"{modality}_only"
            ),

            "stem": row[
                "stem"
            ],

            "modalities": [
                modality
            ],

            "images": {
                modality: row[
                    "crop_path"
                ]
            },

            "labels": {
                modality: row[
                    "label"
                ]
            },

            "ground_truth": (
                row[
                    "ground_truth"
                ]
            ),

            "source": (
                "single_modality"
            ),
        })

    return records


# ============================================================
# Build paired records
# ============================================================

def build_paired_records(
    pairing_results,
    single_lookup
):

    PAIR_CROP_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    pairing_stems_used = 0
    paired_samples_created = 0

    skipped_normal_normal = 0
    skipped_no_gt = 0
    crop_failures = 0
    missing_image = 0

    for pair_result in pairing_results:

        if (
            pair_result.get(
                "status"
            )
            != "high_confidence"
        ):
            continue

        stem = pair_result[
            "stem"
        ]

        eo_image_path = (
            find_image(
                "EO",
                stem
            )
        )

        ir_image_path = (
            find_image(
                "IR",
                stem
            )
        )

        if (
            eo_image_path is None
            or ir_image_path is None
        ):

            missing_image += 1
            continue

        eo_image = cv2.imread(
            str(
                eo_image_path
            )
        )

        ir_image = cv2.imread(
            str(
                ir_image_path
            )
        )

        if (
            eo_image is None
            or ir_image is None
        ):

            missing_image += 1
            continue

        eo_annotation = (
            load_annotation(
                "EO",
                stem
            )
        )

        ir_annotation = (
            load_annotation(
                "IR",
                stem
            )
        )

        stem_used = False

        for match in pair_result.get(
            "matches",
            []
        ):

            match_id = (
                match[
                    "match_id"
                ]
            )

            eo_shape_index = (
                match[
                    "eo_shape_index"
                ]
            )

            ir_shape_index = (
                match[
                    "ir_shape_index"
                ]
            )

            eo_label = (
                match[
                    "eo_label"
                ]
            )

            ir_label = (
                match[
                    "ir_label"
                ]
            )

            if (
                eo_label not in DEFECT_LABELS
                and
                ir_label not in DEFECT_LABELS
            ):

                skipped_normal_normal += 1
                continue

            eo_single = (
                single_lookup.get(
                    (
                        "EO",
                        stem,
                        eo_shape_index
                    )
                )
            )

            ir_single = (
                single_lookup.get(
                    (
                        "IR",
                        stem,
                        ir_shape_index
                    )
                )
            )

            eo_gt = (
                eo_single.get(
                    "ground_truth"
                )
                if eo_single
                else None
            )

            ir_gt = (
                ir_single.get(
                    "ground_truth"
                )
                if ir_single
                else None
            )

            merged_gt = (
                merge_ground_truth(
                    eo_gt,
                    ir_gt
                )
            )

            if merged_gt is None:

                skipped_no_gt += 1
                continue

            eo_shape = get_shape(
                eo_annotation,
                eo_shape_index
            )

            ir_shape = get_shape(
                ir_annotation,
                ir_shape_index
            )

            if (
                eo_shape is None
                or ir_shape is None
            ):

                crop_failures += 1
                continue

            eo_crop = crop_shape(
                image=eo_image,
                shape=eo_shape,
                padding_ratio=EO_PADDING_RATIO
            )

            ir_crop = crop_shape(
                image=ir_image,
                shape=ir_shape,
                padding_ratio=IR_PADDING_RATIO
            )

            if (
                eo_crop is None
                or ir_crop is None
            ):

                crop_failures += 1
                continue

            pair_id = (
                f"PAIR_"
                f"{stem}_"
                f"{match_id}"
            )

            eo_out = (
                PAIR_CROP_ROOT
                / f"{pair_id}_EO.jpg"
            )

            ir_out = (
                PAIR_CROP_ROOT
                / f"{pair_id}_IR.jpg"
            )

            cv2.imwrite(
                str(
                    eo_out
                ),
                eo_crop
            )

            cv2.imwrite(
                str(
                    ir_out
                ),
                ir_crop
            )

            eo_rel = str(
                eo_out.relative_to(
                    PROJECT_ROOT
                )
            ).replace(
                "\\",
                "/"
            )

            ir_rel = str(
                ir_out.relative_to(
                    PROJECT_ROOT
                )
            ).replace(
                "\\",
                "/"
            )

            record = {
                "id": pair_id,

                "task_type": (
                    "EO_IR_pair"
                ),

                "stem": stem,

                "modalities": [
                    "EO",
                    "IR"
                ],

                "images": {
                    "EO": eo_rel,
                    "IR": ir_rel,
                },

                "labels": {
                    "EO": eo_label,
                    "IR": ir_label,
                },

                "ground_truth": (
                    merged_gt
                ),

                "pairing": {
                    "match_id": (
                        match_id
                    ),

                    "eo_shape_index": (
                        eo_shape_index
                    ),

                    "ir_shape_index": (
                        ir_shape_index
                    ),

                    "distance": (
                        match.get(
                            "distance"
                        )
                    ),

                    "pairing_score": (
                        pair_result.get(
                            "hybrid_score"
                        )
                    ),

                    "score_gap": (
                        pair_result.get(
                            "score_gap"
                        )
                    ),

                    "pairing_status": (
                        pair_result.get(
                            "status"
                        )
                    ),
                },

                "source": (
                    "paired_high_confidence"
                ),
            }

            records.append(
                record
            )

            paired_samples_created += 1
            stem_used = True

        if stem_used:
            pairing_stems_used += 1

    print()
    print(
        "Paired-data build:"
    )

    print(
        f"  high-confidence stems used: "
        f"{pairing_stems_used}"
    )

    print(
        f"  paired defect samples: "
        f"{paired_samples_created}"
    )

    print(
        f"  skipped normal-normal: "
        f"{skipped_normal_normal}"
    )

    print(
        f"  skipped without GT: "
        f"{skipped_no_gt}"
    )

    print(
        f"  crop failures: "
        f"{crop_failures}"
    )

    print(
        f"  missing images: "
        f"{missing_image}"
    )

    return records


# ============================================================
# Stem-level split
# ============================================================

def build_stem_split(
    records
):

    stems = sorted(
        {
            row[
                "stem"
            ]
            for row in records
        }
    )

    rng = random.Random(
        RANDOM_SEED
    )

    rng.shuffle(
        stems
    )

    n = len(
        stems
    )

    n_train = int(
        n
        * TRAIN_RATIO
    )

    n_val = int(
        n
        * VAL_RATIO
    )

    train_stems = set(
        stems[
            :n_train
        ]
    )

    val_stems = set(
        stems[
            n_train:
            n_train + n_val
        ]
    )

    test_stems = set(
        stems[
            n_train + n_val:
        ]
    )

    return (
        train_stems,
        val_stems,
        test_stems
    )


def assign_split(
    records,
    train_stems,
    val_stems,
    test_stems
):

    train = []
    val = []
    test = []

    for row in records:

        stem = row[
            "stem"
        ]

        row = dict(
            row
        )

        if stem in train_stems:

            row[
                "split"
            ] = "train"

            train.append(
                row
            )

        elif stem in val_stems:

            row[
                "split"
            ] = "val"

            val.append(
                row
            )

        elif stem in test_stems:

            row[
                "split"
            ] = "test"

            test.append(
                row
            )

    return (
        train,
        val,
        test
    )


# ============================================================
# Summary
# ============================================================

def summarize(
    name,
    rows
):

    task_counts = {}
    modality_counts = {}

    for row in rows:

        task = row[
            "task_type"
        ]

        task_counts[
            task
        ] = (
            task_counts.get(
                task,
                0
            )
            + 1
        )

        for modality in row.get(
            "modalities",
            []
        ):

            modality_counts[
                modality
            ] = (
                modality_counts.get(
                    modality,
                    0
                )
                + 1
            )

    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print(
        f"Total records: "
        f"{len(rows)}"
    )

    print()
    print(
        "Task counts:"
    )

    for key in sorted(
        task_counts
    ):

        print(
            f"  {key}: "
            f"{task_counts[key]}"
        )

    print()
    print(
        "Modality usage:"
    )

    for key in sorted(
        modality_counts
    ):

        print(
            f"  {key}: "
            f"{modality_counts[key]}"
        )


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    PAIR_CROP_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print(
        "Building multimodal VLM dataset"
    )
    print("=" * 70)

    single_rows = (
        read_jsonl(
            SINGLE_DATASET
        )
    )

    (
        single_lookup,
        parsed_single_rows
    ) = build_single_lookup(
        single_rows
    )

    single_records = (
        build_single_records(
            parsed_single_rows
        )
    )

    print(
        f"Single records created: "
        f"{len(single_records)}"
    )

    with open(
        PAIRING_JSON,
        "r",
        encoding="utf-8"
    ) as f:

        pairing_results = (
            json.load(f)
        )

    paired_records = (
        build_paired_records(
            pairing_results,
            single_lookup
        )
    )

    print(
        f"Paired records created: "
        f"{len(paired_records)}"
    )

    all_records = (
        single_records
        + paired_records
    )

    print()
    print(
        f"Combined records: "
        f"{len(all_records)}"
    )

    (
        train_stems,
        val_stems,
        test_stems
    ) = build_stem_split(
        all_records
    )

    (
        train_rows,
        val_rows,
        test_rows
    ) = assign_split(
        all_records,
        train_stems,
        val_stems,
        test_stems
    )

    master_rows = (
        train_rows
        + val_rows
        + test_rows
    )

    write_jsonl(
        MASTER_JSONL,
        master_rows
    )

    write_jsonl(
        TRAIN_JSONL,
        train_rows
    )

    write_jsonl(
        VAL_JSONL,
        val_rows
    )

    write_jsonl(
        TEST_JSONL,
        test_rows
    )

    summarize(
        "MASTER",
        master_rows
    )

    summarize(
        "TRAIN",
        train_rows
    )

    summarize(
        "VAL",
        val_rows
    )

    summarize(
        "TEST",
        test_rows
    )

    print()
    print("=" * 70)
    print(
        "Build complete"
    )
    print("=" * 70)

    print()
    print(
        f"Master:\n"
        f"{MASTER_JSONL}"
    )

    print()
    print(
        f"Train:\n"
        f"{TRAIN_JSONL}"
    )

    print()
    print(
        f"Validation:\n"
        f"{VAL_JSONL}"
    )

    print()
    print(
        f"Test:\n"
        f"{TEST_JSONL}"
    )

    print()
    print(
        f"Paired crops:\n"
        f"{PAIR_CROP_ROOT}"
    )


if __name__ == "__main__":
    main()