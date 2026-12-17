from pathlib import Path
import json
import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_JSONL = (
    PROJECT_ROOT
    / "results"
    / "vlm_dataset.jsonl"
)

OUTPUT_JSONL = (
    PROJECT_ROOT
    / "results"
    / "vlm_dataset_with_crops.jsonl"
)

CROP_ROOT = (
    PROJECT_ROOT
    / "data"
    / "vlm_crops"
)


def clamp(value, min_value, max_value):
    return max(
        min_value,
        min(value, max_value)
    )


def polygon_bbox(points):
    """
    Polygon:
    [[x1, y1], [x2, y2], ...]

    Return:
    xmin, ymin, xmax, ymax
    """

    xs = [
        float(point[0])
        for point in points
    ]

    ys = [
        float(point[1])
        for point in points
    ]

    return (
        min(xs),
        min(ys),
        max(xs),
        max(ys)
    )


def padded_bbox(
    bbox,
    image_width,
    image_height,
    padding_ratio
):
    """
    Add padding around polygon bounding box.
    """

    xmin, ymin, xmax, ymax = bbox

    box_width = xmax - xmin
    box_height = ymax - ymin

    pad_x = (
        box_width
        * padding_ratio
    )

    pad_y = (
        box_height
        * padding_ratio
    )

    xmin = int(
        clamp(
            xmin - pad_x,
            0,
            image_width - 1
        )
    )

    ymin = int(
        clamp(
            ymin - pad_y,
            0,
            image_height - 1
        )
    )

    xmax = int(
        clamp(
            xmax + pad_x,
            xmin + 1,
            image_width
        )
    )

    ymax = int(
        clamp(
            ymax + pad_y,
            ymin + 1,
            image_height
        )
    )

    return (
        xmin,
        ymin,
        xmax,
        ymax
    )


def get_padding_ratio(dataset):
    """
    Dataset-specific padding.

    EO:
        10% padding

    IR:
        15% padding
    """

    if dataset == "EO":
        return 0.10

    elif dataset == "IR":
        return 0.15

    else:
        return 0.15


def main():

    # =====================================================
    # Check input dataset
    # =====================================================

    if not INPUT_JSONL.exists():

        print(
            f"Input JSONL not found:\n"
            f"{INPUT_JSONL}"
        )

        return

    # =====================================================
    # Create crop directories
    # =====================================================

    for dataset in [
        "EO",
        "IR"
    ]:

        dataset_crop_dir = (
            CROP_ROOT
            / dataset
        )

        dataset_crop_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Remove old crop JPG files
        for old_file in dataset_crop_dir.glob(
            "*.jpg"
        ):
            old_file.unlink()

    # =====================================================
    # Load JSONL
    # =====================================================

    rows = []

    with open(
        INPUT_JSONL,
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

    # =====================================================
    # Counters
    # =====================================================

    output_rows = []

    success_count = 0
    failed_count = 0

    dataset_counts = {
        "EO": 0,
        "IR": 0
    }

    # =====================================================
    # Generate crops
    # =====================================================

    for item in rows:

        sample_id = item["id"]
        dataset = item["dataset"]

        padding_ratio = (
            get_padding_ratio(
                dataset
            )
        )

        image_path = (
            PROJECT_ROOT
            / item["image_path"]
        )

        polygon = item["polygon"]

        # -------------------------------------------------
        # Read original image
        # -------------------------------------------------

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            print(
                f"WARNING: cannot read image "
                f"{image_path}"
            )

            failed_count += 1
            continue

        image_height, image_width = (
            image.shape[:2]
        )

        # -------------------------------------------------
        # Polygon → bounding box
        # -------------------------------------------------

        try:

            bbox = polygon_bbox(
                polygon
            )

        except Exception as e:

            print(
                f"WARNING: invalid polygon "
                f"{sample_id}: {e}"
            )

            failed_count += 1
            continue

        # -------------------------------------------------
        # Add dataset-specific padding
        # -------------------------------------------------

        (
            xmin,
            ymin,
            xmax,
            ymax
        ) = padded_bbox(
            bbox=bbox,
            image_width=image_width,
            image_height=image_height,
            padding_ratio=padding_ratio
        )

        # -------------------------------------------------
        # Crop
        # -------------------------------------------------

        crop = image[
            ymin:ymax,
            xmin:xmax
        ]

        if crop.size == 0:

            print(
                f"WARNING: empty crop "
                f"{sample_id}"
            )

            failed_count += 1
            continue

        # -------------------------------------------------
        # Output crop path
        # -------------------------------------------------

        crop_filename = (
            f"{sample_id}.jpg"
        )

        crop_path = (
            CROP_ROOT
            / dataset
            / crop_filename
        )

        success = cv2.imwrite(
            str(crop_path),
            crop
        )

        if not success:

            print(
                f"WARNING: failed to save "
                f"{crop_path}"
            )

            failed_count += 1
            continue

        # -------------------------------------------------
        # Add crop metadata
        # -------------------------------------------------

        new_item = dict(item)

        new_item["crop_path"] = str(
            crop_path.relative_to(
                PROJECT_ROOT
            )
        ).replace(
            "\\",
            "/"
        )

        new_item["crop_bbox"] = [
            xmin,
            ymin,
            xmax,
            ymax
        ]

        new_item[
            "crop_padding_ratio"
        ] = padding_ratio

        output_rows.append(
            new_item
        )

        success_count += 1

        if dataset in dataset_counts:

            dataset_counts[
                dataset
            ] += 1

    # =====================================================
    # Write updated JSONL
    # =====================================================

    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as f:

        for item in output_rows:

            f.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                )
                + "\n"
            )

    # =====================================================
    # Summary
    # =====================================================

    print()
    print("=" * 70)
    print("VLM crop generation complete")
    print("=" * 70)

    print(
        f"Input samples: "
        f"{len(rows)}"
    )

    print(
        f"Successful crops: "
        f"{success_count}"
    )

    print(
        f"Failed crops: "
        f"{failed_count}"
    )

    print()

    print("Dataset counts:")

    print(
        f"  EO: "
        f"{dataset_counts['EO']}"
    )

    print(
        f"  IR: "
        f"{dataset_counts['IR']}"
    )

    print()

    print("Padding ratios:")

    print(
        "  EO: 0.10"
    )

    print(
        "  IR: 0.15"
    )

    print()

    print("Crop root:")

    print(
        CROP_ROOT
    )

    print()

    print("Updated dataset:")

    print(
        OUTPUT_JSONL
    )


if __name__ == "__main__":
    main()