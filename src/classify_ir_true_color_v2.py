from pathlib import Path
import csv
import math

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_IR_DIR = PROJECT_ROOT / r"data\raw\IR\images"
TRAIN_SPLIT_DIR = PROJECT_ROOT / r"data\yolo\IR\images\train"
VAL_SPLIT_DIR = PROJECT_ROOT / r"data\yolo\IR\images\val"
TEST_IR_DIR = PROJECT_ROOT / r"test\IR\image"

OUTPUT_DIR = PROJECT_ROOT / r"results\ir_color_classifier"
OUTPUT_CSV = OUTPUT_DIR / "ir_color_classification.csv"

# Pixel-level definition:
# saturation above this value counts as strongly colored.
SAT_PIXEL_THRESHOLD = 50

# Ignore near-black background.
VALUE_MIN = 35

# Auto threshold on fraction of strongly saturated foreground pixels.
# It is derived from train/val, but never lower than this.
MIN_COLOR_FRACTION_THRESHOLD = 0.05

# Contact sheet settings
MAX_SAMPLES = 20
THUMB_W = 320
THUMB_H = 256
COLS = 4
ROWS = 5


def image_files(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def find_raw_image(stem):
    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
        p = RAW_IR_DIR / f"{stem}{ext}"

        if p.exists():
            return p

    return None


def split_images(split_dir):
    out = []

    for p in image_files(split_dir):
        raw = find_raw_image(p.stem)

        if raw is not None:
            out.append(raw)

    return out


def percentile(values, q):
    vals = sorted(values)

    if not vals:
        return 0.0

    idx = int(round((len(vals) - 1) * q))
    idx = max(0, min(idx, len(vals) - 1))

    return float(vals[idx])


def color_features(image_path):
    """
    Returns:
      strong_color_fraction:
          fraction of non-dark pixels with HSV saturation > SAT_PIXEL_THRESHOLD

      sat_median:
          median saturation of non-dark pixels

      sat_p90:
          90th percentile saturation of non-dark pixels

      foreground_fraction:
          fraction of pixels with V >= VALUE_MIN
    """

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    # Downsample only for faster statistics.
    h, w = img.shape[:2]

    scale = min(
        1.0,
        320.0 / max(w, 1),
        256.0 / max(h, 1),
    )

    if scale < 1.0:
        img = cv2.resize(
            img,
            (
                max(1, int(round(w * scale))),
                max(1, int(round(h * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2HSV,
    )

    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    foreground = val >= VALUE_MIN

    foreground_count = int(
        foreground.sum()
    )

    total_count = int(
        foreground.size
    )

    if foreground_count == 0:
        return {
            "strong_color_fraction": 0.0,
            "sat_median": 0.0,
            "sat_p90": 0.0,
            "foreground_fraction": 0.0,
        }

    sat_fg = sat[
        foreground
    ]

    strong_color_fraction = float(
        np.mean(
            sat_fg
            > SAT_PIXEL_THRESHOLD
        )
    )

    sat_median = float(
        np.median(
            sat_fg
        )
    )

    sat_p90 = float(
        np.percentile(
            sat_fg,
            90,
        )
    )

    foreground_fraction = (
        foreground_count
        / total_count
    )

    return {
        "strong_color_fraction":
            strong_color_fraction,
        "sat_median":
            sat_median,
        "sat_p90":
            sat_p90,
        "foreground_fraction":
            foreground_fraction,
    }


def derive_threshold(train_features, val_features):
    known = [
        x["strong_color_fraction"]
        for x in (
            train_features
            + val_features
        )
    ]

    known_p995 = percentile(
        known,
        0.995,
    )

    # Require a meaningful margin above train/val grayscale behavior.
    threshold = max(
        MIN_COLOR_FRACTION_THRESHOLD,
        known_p995 + 0.02,
    )

    return (
        threshold,
        known_p995,
    )


def make_contact_sheet(
    name,
    selected_paths,
    score_by_path,
):
    canvas = np.zeros(
        (
            ROWS * THUMB_H,
            COLS * THUMB_W,
            3,
        ),
        dtype=np.uint8,
    )

    for idx, path in enumerate(
        selected_paths[
            :MAX_SAMPLES
        ]
    ):
        img = cv2.imread(
            str(path)
        )

        if img is None:
            continue

        score = score_by_path[
            path
        ]

        text = (
            f"{path.name}  "
            f"color_frac={score:.3f}"
        )

        cv2.rectangle(
            img,
            (0, 0),
            (
                img.shape[1],
                28,
            ),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            img,
            text,
            (5, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        thumb = cv2.resize(
            img,
            (
                THUMB_W,
                THUMB_H,
            ),
            interpolation=cv2.INTER_AREA,
        )

        r = idx // COLS
        c = idx % COLS

        y1 = r * THUMB_H
        y2 = y1 + THUMB_H
        x1 = c * THUMB_W
        x2 = x1 + THUMB_W

        canvas[
            y1:y2,
            x1:x2,
        ] = thumb

    out_path = (
        OUTPUT_DIR
        / f"{name}.jpg"
    )

    cv2.imwrite(
        str(out_path),
        canvas,
    )

    return out_path


def print_feature_summary(
    name,
    features,
):
    color_frac = [
        x["strong_color_fraction"]
        for x in features
    ]

    sat_med = [
        x["sat_median"]
        for x in features
    ]

    sat_p90 = [
        x["sat_p90"]
        for x in features
    ]

    print()
    print(
        "=" * 82
    )

    print(
        name
    )

    print(
        "=" * 82
    )

    print(
        "Images:",
        len(features),
    )

    print(
        "Strong-color fraction:"
        f" median={percentile(color_frac,0.50):.4f}"
        f" p95={percentile(color_frac,0.95):.4f}"
        f" p99={percentile(color_frac,0.99):.4f}"
        f" max={max(color_frac):.4f}"
    )

    print(
        "Saturation median:"
        f" median={percentile(sat_med,0.50):.1f}"
        f" p95={percentile(sat_med,0.95):.1f}"
        f" max={max(sat_med):.1f}"
    )

    print(
        "Saturation p90:"
        f" median={percentile(sat_p90,0.50):.1f}"
        f" p95={percentile(sat_p90,0.95):.1f}"
        f" max={max(sat_p90):.1f}"
    )


def main():
    for p in [
        TRAIN_SPLIT_DIR,
        VAL_SPLIT_DIR,
        TEST_IR_DIR,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_files = split_images(
        TRAIN_SPLIT_DIR
    )

    val_files = split_images(
        VAL_SPLIT_DIR
    )

    test_files = image_files(
        TEST_IR_DIR
    )

    print(
        "Computing HSV color features..."
    )

    train_features = [
        color_features(p)
        for p in train_files
    ]

    val_features = [
        color_features(p)
        for p in val_files
    ]

    test_features = [
        color_features(p)
        for p in test_files
    ]

    print_feature_summary(
        "TRAIN",
        train_features,
    )

    print_feature_summary(
        "VAL",
        val_features,
    )

    print_feature_summary(
        "TEST",
        test_features,
    )

    (
        threshold,
        known_p995,
    ) = derive_threshold(
        train_features,
        val_features,
    )

    print()
    print(
        "=" * 82
    )

    print(
        "AUTO THRESHOLD"
    )

    print(
        "=" * 82
    )

    print(
        f"Train/val p99.5 strong-color fraction = "
        f"{known_p995:.4f}"
    )

    print(
        f"Color classification threshold = "
        f"{threshold:.4f}"
    )

    records = []

    score_by_path = {}

    color_paths = []
    gray_paths = []

    for (
        path,
        features,
    ) in zip(
        test_files,
        test_features,
    ):
        score = features[
            "strong_color_fraction"
        ]

        score_by_path[
            path
        ] = score

        is_color = (
            score
            > threshold
        )

        if is_color:
            color_paths.append(
                path
            )
        else:
            gray_paths.append(
                path
            )

        records.append({
            "filename":
                path.name,
            "strong_color_fraction":
                score,
            "sat_median":
                features[
                    "sat_median"
                ],
            "sat_p90":
                features[
                    "sat_p90"
                ],
            "foreground_fraction":
                features[
                    "foreground_fraction"
                ],
            "is_color_thermal":
                int(
                    is_color
                ),
        })

    print()
    print(
        "=" * 82
    )

    print(
        "TEST CLASSIFICATION"
    )

    print(
        "=" * 82
    )

    print(
        f"Color thermal: "
        f"{len(color_paths)}/"
        f"{len(test_files)} "
        f"({len(color_paths)/len(test_files):.2%})"
    )

    print(
        f"Grayscale-like: "
        f"{len(gray_paths)}/"
        f"{len(test_files)} "
        f"({len(gray_paths)/len(test_files):.2%})"
    )

    # Strongest pseudo-color examples
    color_paths_sorted = sorted(
        color_paths,
        key=lambda p:
            score_by_path[p],
        reverse=True,
    )

    # Grayscale samples close to the classification boundary
    gray_paths_sorted = sorted(
        gray_paths,
        key=lambda p:
            score_by_path[p],
        reverse=True,
    )

    color_sheet = make_contact_sheet(
        "classified_color_thermal",
        color_paths_sorted,
        score_by_path,
    )

    gray_sheet = make_contact_sheet(
        "classified_grayscale_like",
        gray_paths_sorted,
        score_by_path,
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "strong_color_fraction",
                "sat_median",
                "sat_p90",
                "foreground_fraction",
                "is_color_thermal",
            ],
        )

        writer.writeheader()

        writer.writerows(
            records
        )

    print()
    print(
        "Saved CSV:"
    )

    print(
        OUTPUT_CSV
    )

    print()
    print(
        "Open these two images:"
    )

    print(
        color_sheet
    )

    print(
        gray_sheet
    )


if __name__ == "__main__":
    main()
