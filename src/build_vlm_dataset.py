from pathlib import Path
import json
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TAXONOMY_CSV = (
    PROJECT_ROOT
    / "results"
    / "reason_taxonomy_multilabel.csv"
)

OUTPUT_JSONL = (
    PROJECT_ROOT
    / "results"
    / "vlm_dataset.jsonl"
)

RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
)


def split_tags(value):
    """
    將 CSV 裡用 ; 分隔的 tags
    轉成 Python list。
    """

    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    return [
        x.strip()
        for x in value.split(";")
        if x.strip()
    ]


def find_image(dataset, json_file_name):
    """
    根據 JSON 檔名尋找對應圖片。
    """

    stem = Path(json_file_name).stem

    image_dir = (
        RAW_ROOT
        / dataset
        / "images"
    )

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG"
    ]

    for ext in extensions:

        image_path = (
            image_dir
            / f"{stem}{ext}"
        )

        if image_path.exists():
            return image_path

    return None


def find_matching_shapes(
    annotation_json,
    defect_label,
    target_reason
):
    """
    找出 JSON 裡：
    label 相同
    reason 相同
    的 defect shape。

    回傳：
    [
        (original_shape_index, shape),
        ...
    ]

    original_shape_index 是原始 JSON 裡的 shape index，
    用來建立唯一 ID。
    """

    matches = []

    shapes = annotation_json.get(
        "shapes",
        []
    )

    for original_index, shape in enumerate(shapes):

        if shape.get("label") != defect_label:
            continue

        reason = shape.get("reason")

        if isinstance(reason, str):
            reason = reason.strip()

        if reason == target_reason:

            matches.append(
                (
                    original_index,
                    shape
                )
            )

    return matches


def polygon_to_key(points):
    """
    將 polygon 轉成可 hash 的 tuple，
    用來檢查 duplicate object。
    """

    return tuple(
        tuple(float(v) for v in point)
        for point in points
    )


def main():

    # =====================================================
    # 檢查 taxonomy CSV
    # =====================================================

    if not TAXONOMY_CSV.exists():

        print(
            f"Taxonomy CSV not found:\n"
            f"{TAXONOMY_CSV}"
        )

        return

    # =====================================================
    # 讀 taxonomy
    # =====================================================

    df = pd.read_csv(
        TAXONOMY_CSV,
        encoding="utf-8-sig"
    )

    output_rows = []

    # 用來避免同一個 object 被重複輸出
    seen_objects = set()

    missing_images = 0
    missing_annotations = 0
    unmatched_shapes = 0
    duplicate_objects = 0

    # =====================================================
    # 掃描每一筆 reason
    # =====================================================

    for _, row in df.iterrows():

        dataset = str(
            row["dataset"]
        ).strip()

        json_file = str(
            row["json_file"]
        ).strip()

        label = str(
            row["label"]
        ).strip()

        reason = str(
            row["reason"]
        ).strip()

        # -------------------------------------------------
        # 找圖片
        # -------------------------------------------------

        image_path = find_image(
            dataset,
            json_file
        )

        if image_path is None:

            print(
                f"WARNING: image not found "
                f"for {dataset}/{json_file}"
            )

            missing_images += 1
            continue

        # -------------------------------------------------
        # 找 annotation JSON
        # -------------------------------------------------

        annotation_path = (
            RAW_ROOT
            / dataset
            / "labels"
            / json_file
        )

        if not annotation_path.exists():

            print(
                f"WARNING: annotation not found "
                f"{annotation_path}"
            )

            missing_annotations += 1
            continue

        # -------------------------------------------------
        # 讀 JSON
        # -------------------------------------------------

        with open(
            annotation_path,
            "r",
            encoding="utf-8"
        ) as f:

            annotation = json.load(f)

        # -------------------------------------------------
        # 找相同 label + reason 的 shape
        # -------------------------------------------------

        matching_shapes = find_matching_shapes(
            annotation_json=annotation,
            defect_label=label,
            target_reason=reason
        )

        if not matching_shapes:

            print(
                f"WARNING: no matching shape "
                f"for {json_file} / {label}"
            )

            unmatched_shapes += 1
            continue

        # -------------------------------------------------
        # 每個 defect object 建一筆 VLM sample
        # -------------------------------------------------

        for shape_index, shape in matching_shapes:

            points = shape.get(
                "points",
                []
            )

            if len(points) < 3:
                continue

            # -------------------------------------------------
            # 真正 object-level duplicate key
            # -------------------------------------------------

            object_key = (
                dataset,
                str(image_path.resolve()),
                label,
                polygon_to_key(points)
            )

            if object_key in seen_objects:

                duplicate_objects += 1
                continue

            seen_objects.add(
                object_key
            )

            # -------------------------------------------------
            # 唯一 ID
            # -------------------------------------------------

            sample_id = (
                f"{dataset}_"
                f"{Path(json_file).stem}_"
                f"{label}_"
                f"{shape_index}"
            )

            # -------------------------------------------------
            # 相對路徑
            # -------------------------------------------------

            relative_image_path = str(
                image_path.relative_to(
                    PROJECT_ROOT
                )
            ).replace(
                "\\",
                "/"
            )

            relative_annotation_path = str(
                annotation_path.relative_to(
                    PROJECT_ROOT
                )
            ).replace(
                "\\",
                "/"
            )

            # -------------------------------------------------
            # 建立 VLM sample
            # -------------------------------------------------

            item = {
                "id": sample_id,

                "dataset": dataset,

                "image_path": (
                    relative_image_path
                ),

                "annotation_path": (
                    relative_annotation_path
                ),

                "label": label,

                "polygon": points,

                "cause_tags": split_tags(
                    row.get(
                        "cause_tags",
                        ""
                    )
                ),

                "mechanism_tags": split_tags(
                    row.get(
                        "mechanism_tags",
                        ""
                    )
                ),

                "effect_tags": split_tags(
                    row.get(
                        "effect_tags",
                        ""
                    )
                ),

                "reason": reason
            }

            output_rows.append(
                item
            )

    # =====================================================
    # 寫 JSONL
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
    # 統計
    # =====================================================

    eo_count = sum(
        1
        for x in output_rows
        if x["dataset"] == "EO"
    )

    ir_count = sum(
        1
        for x in output_rows
        if x["dataset"] == "IR"
    )

    crack_count = sum(
        1
        for x in output_rows
        if x["label"] == "crack"
    )

    hotspot_count = sum(
        1
        for x in output_rows
        if x["label"] == "hotspot"
    )

    unique_ids = len(
        {
            x["id"]
            for x in output_rows
        }
    )

    # =====================================================
    # 輸出摘要
    # =====================================================

    print()
    print("=" * 70)
    print("VLM dataset build complete")
    print("=" * 70)

    print(
        f"Total samples: "
        f"{len(output_rows)}"
    )

    print()

    print("Dataset counts:")

    print(
        f"  EO: {eo_count}"
    )

    print(
        f"  IR: {ir_count}"
    )

    print()

    print("Label counts:")

    print(
        f"  crack: {crack_count}"
    )

    print(
        f"  hotspot: {hotspot_count}"
    )

    print()

    print(
        f"Unique IDs: "
        f"{unique_ids}"
    )

    print()

    print(
        f"Missing images: "
        f"{missing_images}"
    )

    print(
        f"Missing annotations: "
        f"{missing_annotations}"
    )

    print(
        f"Unmatched shapes: "
        f"{unmatched_shapes}"
    )

    print(
        f"Removed duplicate objects: "
        f"{duplicate_objects}"
    )

    print()

    print("Expected:")

    print(
        "  EO crack = 352"
    )

    print(
        "  IR hotspot = 444"
    )

    print(
        "  Total = 796"
    )

    print()

    print("Saved to:")

    print(
        OUTPUT_JSONL
    )

    print()


if __name__ == "__main__":
    main()