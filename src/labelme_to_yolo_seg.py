from pathlib import Path
import argparse
import json
import random
import shutil


# =========================================================
# 參數
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert LabelMe annotations to YOLO segmentation format."
    )

    parser.add_argument(
        "--type",
        choices=["EO", "IR"],
        required=True,
        help="Dataset type: EO or IR"
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation ratio. Default: 0.2"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split. Default: 42"
    )

    return parser.parse_args()


# =========================================================
# LabelMe polygon → YOLO normalized polygon
# =========================================================

def convert_polygon(points, width, height):
    """
    Convert LabelMe pixel coordinates:
        [[x1, y1], [x2, y2], ...]

    into YOLO normalized coordinates:
        x1/W y1/H x2/W y2/H ...
    """

    coords = []

    for x, y in points:
        x_norm = x / width
        y_norm = y / height

        coords.extend([
            x_norm,
            y_norm
        ])

    return coords


# =========================================================
# 判斷一張圖是否含 defect
# =========================================================

def contains_defect(json_file, defect_label):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for shape in data.get("shapes", []):
        if shape.get("label") == defect_label:
            return True

    return False


# =========================================================
# 分層切分
# =========================================================

def stratified_split(
    json_files,
    defect_label,
    val_ratio,
    seed
):
    """
    Split images into train / validation while preserving
    the proportion of defect-containing images.

    Example:
        crack images:
            80% train
            20% val

        non-crack images:
            80% train
            20% val
    """

    defect_files = []
    normal_files = []

    for json_file in json_files:

        if contains_defect(
            json_file,
            defect_label
        ):
            defect_files.append(json_file)

        else:
            normal_files.append(json_file)

    random.seed(seed)

    random.shuffle(defect_files)
    random.shuffle(normal_files)

    def split_group(files):

        n = len(files)

        if n == 0:
            return [], []

        val_count = int(round(n * val_ratio))

        # 避免有資料但 validation 完全為 0
        if n > 1:
            val_count = max(
                1,
                min(val_count, n - 1)
            )
        else:
            val_count = 0

        val_files = files[:val_count]
        train_files = files[val_count:]

        return train_files, val_files

    defect_train, defect_val = split_group(
        defect_files
    )

    normal_train, normal_val = split_group(
        normal_files
    )

    train_files = (
        defect_train
        + normal_train
    )

    val_files = (
        defect_val
        + normal_val
    )

    random.shuffle(train_files)
    random.shuffle(val_files)

    return (
        train_files,
        val_files,
        defect_train,
        defect_val,
        normal_train,
        normal_val
    )


# =========================================================
# 找對應圖片
# =========================================================

def find_image(image_dir, json_file, data):
    """
    First try imagePath from JSON.
    If not found, search by JSON stem.
    """

    image_name = Path(
        data.get("imagePath", "")
    ).name

    if image_name:
        candidate = (
            image_dir
            / image_name
        )

        if candidate.exists():
            return candidate

    stem = json_file.stem

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG"
    ]

    for ext in extensions:

        candidate = (
            image_dir
            / f"{stem}{ext}"
        )

        if candidate.exists():
            return candidate

    return None


# =========================================================
# 清除舊輸出
# =========================================================

def clear_output_folders(folders):

    for folder in folders:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        for item in folder.iterdir():

            if item.is_file():
                item.unlink()

            elif item.is_dir():
                shutil.rmtree(item)


# =========================================================
# 主程式
# =========================================================

def main():

    args = parse_args()

    dataset_type = args.type
    val_ratio = args.val_ratio
    seed = args.seed

    # -----------------------------------------------------
    # Dataset-specific defect class
    # -----------------------------------------------------

    if dataset_type == "EO":
        defect_label = "crack"

    elif dataset_type == "IR":
        defect_label = "hotspot"

    else:
        raise ValueError(
            f"Unknown dataset type: {dataset_type}"
        )

    # -----------------------------------------------------
    # Project paths
    # -----------------------------------------------------

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    raw_dir = (
        project_root
        / "data"
        / "raw"
        / dataset_type
    )

    image_dir = (
        raw_dir
        / "images"
    )

    label_dir = (
        raw_dir
        / "labels"
    )

    output_dir = (
        project_root
        / "data"
        / "yolo"
        / dataset_type
    )

    train_image_dir = (
        output_dir
        / "images"
        / "train"
    )

    val_image_dir = (
        output_dir
        / "images"
        / "val"
    )

    train_label_dir = (
        output_dir
        / "labels"
        / "train"
    )

    val_label_dir = (
        output_dir
        / "labels"
        / "val"
    )

    # -----------------------------------------------------
    # 基本檢查
    # -----------------------------------------------------

    print()
    print("=" * 60)
    print(f"Dataset type: {dataset_type}")
    print("=" * 60)

    print(f"Images: {image_dir}")
    print(f"Labels: {label_dir}")
    print(f"Defect class: {defect_label}")

    if not image_dir.exists():
        print("\nERROR: image directory does not exist.")
        return

    if not label_dir.exists():
        print("\nERROR: label directory does not exist.")
        return

    json_files = sorted(
        label_dir.glob("*.json")
    )

    if len(json_files) == 0:
        print("\nERROR: no JSON files found.")
        return

    print(
        f"\nFound {len(json_files)} JSON files."
    )

    # -----------------------------------------------------
    # 自動讀取 class names
    # -----------------------------------------------------

    class_names = set()

    for json_file in json_files:

        with open(
            json_file,
            "r",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        for shape in data.get(
            "shapes",
            []
        ):

            label = shape.get("label")

            if label:
                class_names.add(label)

    class_names = sorted(
        class_names
    )

    class_to_id = {
        name: class_id
        for class_id, name
        in enumerate(class_names)
    }

    print("\nDetected classes:")

    for name, class_id in class_to_id.items():
        print(
            f"  {class_id}: {name}"
        )

    # -----------------------------------------------------
    # 分層切分
    # -----------------------------------------------------

    (
        train_files,
        val_files,
        defect_train,
        defect_val,
        normal_train,
        normal_val
    ) = stratified_split(
        json_files=json_files,
        defect_label=defect_label,
        val_ratio=val_ratio,
        seed=seed
    )

    print("\nSplit summary:")

    print(
        f"  Train images: {len(train_files)}"
    )

    print(
        f"  Val images:   {len(val_files)}"
    )

    print()

    print(
        f"  Train defect images: "
        f"{len(defect_train)}"
    )

    print(
        f"  Val defect images:   "
        f"{len(defect_val)}"
    )

    print()

    print(
        f"  Train non-defect images: "
        f"{len(normal_train)}"
    )

    print(
        f"  Val non-defect images:   "
        f"{len(normal_val)}"
    )

    # -----------------------------------------------------
    # 清除舊 YOLO 輸出
    # -----------------------------------------------------

    clear_output_folders([
        train_image_dir,
        val_image_dir,
        train_label_dir,
        val_label_dir
    ])

    train_set = set(
        train_files
    )

    val_set = set(
        val_files
    )

    converted_count = 0
    warning_count = 0

    # -----------------------------------------------------
    # JSON → YOLO segmentation
    # -----------------------------------------------------

    for json_file in json_files:

        with open(
            json_file,
            "r",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        width = data.get(
            "imageWidth"
        )

        height = data.get(
            "imageHeight"
        )

        if not width or not height:

            print(
                f"WARNING: missing image size "
                f"in {json_file.name}"
            )

            warning_count += 1
            continue

        image_path = find_image(
            image_dir,
            json_file,
            data
        )

        if image_path is None:

            print(
                f"WARNING: image not found "
                f"for {json_file.name}"
            )

            warning_count += 1
            continue

        yolo_lines = []

        for shape in data.get(
            "shapes",
            []
        ):

            if (
                shape.get("shape_type")
                != "polygon"
            ):
                continue

            label = shape.get(
                "label"
            )

            points = shape.get(
                "points",
                []
            )

            if label not in class_to_id:
                continue

            if len(points) < 3:
                continue

            class_id = (
                class_to_id[label]
            )

            normalized_points = (
                convert_polygon(
                    points,
                    width,
                    height
                )
            )

            coordinate_string = " ".join(
                f"{value:.6f}"
                for value
                in normalized_points
            )

            yolo_lines.append(
                f"{class_id} "
                f"{coordinate_string}"
            )

        # -------------------------------------------------
        # 決定 train / val
        # -------------------------------------------------

        if json_file in train_set:

            target_image_dir = (
                train_image_dir
            )

            target_label_dir = (
                train_label_dir
            )

        elif json_file in val_set:

            target_image_dir = (
                val_image_dir
            )

            target_label_dir = (
                val_label_dir
            )

        else:
            continue

        # -------------------------------------------------
        # 複製 image
        # -------------------------------------------------

        shutil.copy2(
            image_path,
            target_image_dir
            / image_path.name
        )

        # -------------------------------------------------
        # 寫 YOLO label
        # -------------------------------------------------

        txt_path = (
            target_label_dir
            / f"{image_path.stem}.txt"
        )

        with open(
            txt_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "\n".join(
                    yolo_lines
                )
            )

        converted_count += 1

    # -----------------------------------------------------
    # data.yaml
    # -----------------------------------------------------

    yaml_path = (
        output_dir
        / "data.yaml"
    )

    output_dir_posix = (
        output_dir
        .resolve()
        .as_posix()
    )

    with open(
        yaml_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"path: {output_dir_posix}\n"
        )

        f.write(
            "train: images/train\n"
        )

        f.write(
            "val: images/val\n"
        )

        f.write("\n")

        f.write(
            "names:\n"
        )

        for (
            name,
            class_id
        ) in class_to_id.items():

            f.write(
                f"  {class_id}: {name}\n"
            )

    # -----------------------------------------------------
    # 最終摘要
    # -----------------------------------------------------

    print()
    print("=" * 60)
    print("Conversion complete")
    print("=" * 60)

    print(
        f"Converted images: "
        f"{converted_count}"
    )

    print(
        f"Warnings: "
        f"{warning_count}"
    )

    print()

    print(
        f"YOLO dataset saved to:\n"
        f"{output_dir}"
    )

    print()

    print(
        f"data.yaml:\n"
        f"{yaml_path}"
    )

    print()

    print("Class mapping:")

    for (
        name,
        class_id
    ) in class_to_id.items():

        print(
            f"  {class_id}: {name}"
        )

    print()


if __name__ == "__main__":
    main()