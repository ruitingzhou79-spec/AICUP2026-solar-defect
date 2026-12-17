from pathlib import Path
import shutil
import cv2
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_ROOT = PROJECT_ROOT / r"data\yolo\IR"

SRC_TRAIN_IMAGES = SRC_ROOT / r"images\train"
SRC_TRAIN_LABELS = SRC_ROOT / r"labels\train"

SRC_VAL_IMAGES = SRC_ROOT / r"images\val"
SRC_VAL_LABELS = SRC_ROOT / r"labels\val"

OUT_ROOT = PROJECT_ROOT / r"results\IR_pseudocolor_aug_3class"

OUT_TRAIN_IMAGES = OUT_ROOT / r"images\train"
OUT_TRAIN_LABELS = OUT_ROOT / r"labels\train"

OUT_VAL_IMAGES = OUT_ROOT / r"images\val"
OUT_VAL_LABELS = OUT_ROOT / r"labels\val"

OUT_COLOR_VAL_IMAGES = OUT_ROOT / r"images\val_color"
OUT_COLOR_VAL_LABELS = OUT_ROOT / r"labels\val_color"

TRAIN_YAML = OUT_ROOT / "data.yaml"
COLOR_VAL_YAML = OUT_ROOT / "data_color_val.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ============================================================
# IMPORTANT CLASS REMAP
#
# Original IR dataset:
#   0 = hotspot
#   1 = solar_panel
#
# Teammate last.pt:
#   0 = solar_panel
#   1 = crack
#   2 = hotspot
#
# We remap original IR labels so they match teammate last.pt.
# ============================================================

CLASS_REMAP = {
    0: 2,  # hotspot -> hotspot
    1: 0,  # solar_panel -> solar_panel
}

NAMES = {
    0: "solar_panel",
    1: "crack",
    2: "hotspot",
}


def image_files(folder):
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def clean_output():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    for p in [
        OUT_TRAIN_IMAGES,
        OUT_TRAIN_LABELS,
        OUT_VAL_IMAGES,
        OUT_VAL_LABELS,
        OUT_COLOR_VAL_IMAGES,
        OUT_COLOR_VAL_LABELS,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def find_label(label_dir, stem):
    p = label_dir / f"{stem}.txt"

    if not p.exists():
        raise FileNotFoundError(
            f"找不到 label:\n{p}"
        )

    return p


def remap_label_file(src, dst):
    lines_out = []

    for raw in src.read_text(
        encoding="utf-8"
    ).splitlines():

        raw = raw.strip()

        if not raw:
            continue

        parts = raw.split()

        old_class = int(
            float(parts[0])
        )

        if old_class not in CLASS_REMAP:
            raise ValueError(
                f"未知 class {old_class} in {src}"
            )

        new_class = CLASS_REMAP[
            old_class
        ]

        parts[0] = str(
            new_class
        )

        lines_out.append(
            " ".join(parts)
        )

    dst.write_text(
        "\n".join(lines_out)
        + ("\n" if lines_out else ""),
        encoding="utf-8",
    )


def save_colormap(gray, out_path, cmap):
    color = cv2.applyColorMap(
        gray,
        cmap,
    )

    if not cv2.imwrite(
        str(out_path),
        color,
    ):
        raise RuntimeError(
            f"寫入失敗: {out_path}"
        )


def build_train():
    files = image_files(
        SRC_TRAIN_IMAGES
    )

    counts = {
        "gray": 0,
        "inferno": 0,
        "magma": 0,
    }

    for i, image_path in enumerate(
        files,
        start=1,
    ):
        label_path = find_label(
            SRC_TRAIN_LABELS,
            image_path.stem,
        )

        gray_name = (
            image_path.stem
            + "_gray"
            + image_path.suffix.lower()
        )

        shutil.copy2(
            image_path,
            OUT_TRAIN_IMAGES
            / gray_name,
        )

        remap_label_file(
            label_path,
            OUT_TRAIN_LABELS
            / f"{image_path.stem}_gray.txt",
        )

        counts["gray"] += 1

        gray = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if gray is None:
            raise RuntimeError(
                f"讀取失敗: {image_path}"
            )

        for suffix, cmap in [
            (
                "inferno",
                cv2.COLORMAP_INFERNO,
            ),
            (
                "magma",
                cv2.COLORMAP_MAGMA,
            ),
        ]:
            out_img = (
                OUT_TRAIN_IMAGES
                / f"{image_path.stem}_{suffix}.jpg"
            )

            save_colormap(
                gray,
                out_img,
                cmap,
            )

            remap_label_file(
                label_path,
                OUT_TRAIN_LABELS
                / f"{image_path.stem}_{suffix}.txt",
            )

            counts[suffix] += 1

        if i % 100 == 0 or i == len(files):
            print(
                f"TRAIN [{i}/{len(files)}]"
            )

    return len(files), counts


def build_val():
    files = image_files(
        SRC_VAL_IMAGES
    )

    color_count = 0

    for i, image_path in enumerate(
        files,
        start=1,
    ):
        label_path = find_label(
            SRC_VAL_LABELS,
            image_path.stem,
        )

        # Original grayscale validation
        shutil.copy2(
            image_path,
            OUT_VAL_IMAGES
            / image_path.name,
        )

        remap_label_file(
            label_path,
            OUT_VAL_LABELS
            / f"{image_path.stem}.txt",
        )

        gray = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if gray is None:
            raise RuntimeError(
                f"讀取失敗: {image_path}"
            )

        for suffix, cmap in [
            (
                "inferno",
                cv2.COLORMAP_INFERNO,
            ),
            (
                "magma",
                cv2.COLORMAP_MAGMA,
            ),
        ]:
            out_img = (
                OUT_COLOR_VAL_IMAGES
                / f"{image_path.stem}_{suffix}.jpg"
            )

            save_colormap(
                gray,
                out_img,
                cmap,
            )

            remap_label_file(
                label_path,
                OUT_COLOR_VAL_LABELS
                / f"{image_path.stem}_{suffix}.txt",
            )

            color_count += 1

        if i % 50 == 0 or i == len(files):
            print(
                f"VAL   [{i}/{len(files)}]"
            )

    return len(files), color_count


def write_yamls():
    train_yaml = {
        "path": str(
            OUT_ROOT.resolve()
        ),
        "train": "images/train",
        "val": "images/val",
        "names": NAMES,
    }

    color_yaml = {
        "path": str(
            OUT_ROOT.resolve()
        ),
        "train": "images/train",
        "val": "images/val_color",
        "names": NAMES,
    }

    for path, data in [
        (
            TRAIN_YAML,
            train_yaml,
        ),
        (
            COLOR_VAL_YAML,
            color_yaml,
        ),
    ]:
        with path.open(
            "w",
            encoding="utf-8",
        ) as f:
            yaml.safe_dump(
                data,
                f,
                sort_keys=False,
                allow_unicode=True,
            )


def verify_labels(label_dir):
    counts = {
        0: 0,
        1: 0,
        2: 0,
    }

    files = list(
        label_dir.glob(
            "*.txt"
        )
    )

    for p in files:
        for raw in p.read_text(
            encoding="utf-8"
        ).splitlines():

            raw = raw.strip()

            if not raw:
                continue

            cid = int(
                float(
                    raw.split()[0]
                )
            )

            if cid not in counts:
                raise ValueError(
                    f"Unexpected class {cid}: {p}"
                )

            counts[cid] += 1

    return counts


def main():
    for p in [
        SRC_TRAIN_IMAGES,
        SRC_TRAIN_LABELS,
        SRC_VAL_IMAGES,
        SRC_VAL_LABELS,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    print(
        "=" * 80
    )

    print(
        "BUILD IR PSEUDO-COLOR AUG DATASET - 3 CLASS REMAP"
    )

    print(
        "=" * 80
    )

    print(
        "Original IR mapping:"
    )

    print(
        "  0 hotspot -> 2 hotspot"
    )

    print(
        "  1 solar_panel -> 0 solar_panel"
    )

    print()

    print(
        "Target teammate mapping:"
    )

    print(
        "  0 solar_panel"
    )

    print(
        "  1 crack"
    )

    print(
        "  2 hotspot"
    )

    print()

    clean_output()

    train_n, train_counts = (
        build_train()
    )

    val_n, color_val_n = (
        build_val()
    )

    write_yamls()

    train_class_counts = (
        verify_labels(
            OUT_TRAIN_LABELS
        )
    )

    val_class_counts = (
        verify_labels(
            OUT_VAL_LABELS
        )
    )

    color_val_class_counts = (
        verify_labels(
            OUT_COLOR_VAL_LABELS
        )
    )

    print()
    print(
        "=" * 80
    )

    print(
        "DONE"
    )

    print(
        "=" * 80
    )

    print(
        "Original train images:",
        train_n,
    )

    print(
        "Augmented train images:",
        sum(
            train_counts.values()
        ),
    )

    print(
        " gray:",
        train_counts["gray"],
    )

    print(
        " inferno:",
        train_counts["inferno"],
    )

    print(
        " magma:",
        train_counts["magma"],
    )

    print()

    print(
        "Original val images:",
        val_n,
    )

    print(
        "Pseudo-color val images:",
        color_val_n,
    )

    print()

    print(
        "TRAIN object counts by NEW class:"
    )

    print(
        train_class_counts
    )

    print(
        "VAL object counts by NEW class:"
    )

    print(
        val_class_counts
    )

    print(
        "COLOR VAL object counts by NEW class:"
    )

    print(
        color_val_class_counts
    )

    print()

    print(
        "Training YAML:"
    )

    print(
        TRAIN_YAML
    )

    print()

    print(
        "Color validation YAML:"
    )

    print(
        COLOR_VAL_YAML
    )


if __name__ == "__main__":
    main()
