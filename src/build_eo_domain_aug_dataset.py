from pathlib import Path
import shutil
import random
import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]

SRC_ROOT = ROOT / r"data\yolo\EO"
OUT_ROOT = ROOT / r"results\EO_domain_aug"

TRAIN_IMG = SRC_ROOT / r"images\train"
TRAIN_LBL = SRC_ROOT / r"labels\train"
VAL_IMG = SRC_ROOT / r"images\val"
VAL_LBL = SRC_ROOT / r"labels\val"

OUT_TRAIN_IMG = OUT_ROOT / r"images\train"
OUT_TRAIN_LBL = OUT_ROOT / r"labels\train"
OUT_VAL_IMG = OUT_ROOT / r"images\val"
OUT_VAL_LBL = OUT_ROOT / r"labels\val"
OUT_OOD_IMG = OUT_ROOT / r"images\val_ood"
OUT_OOD_LBL = OUT_ROOT / r"labels\val_ood"

TRAIN_YAML = OUT_ROOT / "data.yaml"
OOD_YAML = OUT_ROOT / "data_ood_val.yaml"

SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTS
    )


def find_label(folder, stem):
    p = folder / f"{stem}.txt"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def copy_label(src, dst):
    shutil.copy2(src, dst)


def adjust_brightness_contrast(img, alpha, beta):
    # dst = alpha * img + beta
    out = cv2.convertScaleAbs(
        img,
        alpha=alpha,
        beta=beta,
    )
    return out


def gamma_correct(img, gamma):
    gamma = max(gamma, 1e-6)
    table = np.array(
        [
            ((i / 255.0) ** (1.0 / gamma)) * 255
            for i in range(256)
        ],
        dtype=np.uint8,
    )
    return cv2.LUT(img, table)


def add_glare(img, rng):
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # 1–2 bright elliptical glare blobs
    n_blob = rng.randint(1, 2)

    yy, xx = np.mgrid[0:h, 0:w]

    for _ in range(n_blob):
        cx = rng.uniform(0.15 * w, 0.85 * w)
        cy = rng.uniform(0.10 * h, 0.75 * h)

        sx = rng.uniform(0.05 * w, 0.18 * w)
        sy = rng.uniform(0.04 * h, 0.14 * h)

        strength = rng.uniform(70, 150)

        gauss = np.exp(
            -(
                ((xx - cx) ** 2) / (2 * sx * sx)
                + ((yy - cy) ** 2) / (2 * sy * sy)
            )
        )

        out += gauss[..., None] * strength

    # Mild global lift to mimic the brighter test domain.
    out *= rng.uniform(1.05, 1.20)

    return np.clip(out, 0, 255).astype(np.uint8)


def bright_variant(img, rng):
    # Test median gray is substantially brighter than train.
    alpha = rng.uniform(1.15, 1.45)
    beta = rng.uniform(10, 35)
    gamma = rng.uniform(1.10, 1.35)

    out = adjust_brightness_contrast(
        img,
        alpha,
        beta,
    )

    out = gamma_correct(
        out,
        gamma,
    )

    return out


def mild_zoom_variant(img, rng):
    """
    Image-only zoom-in with constant canvas size.
    NOTE:
    We do NOT use this for the saved labeled dataset, because a geometric
    transform would require polygon-coordinate remapping.
    Kept here only as reference; zoom will be handled by YOLO training args.
    """
    return img


def save_image(path, img):
    ok = cv2.imwrite(
        str(path),
        img,
    )
    if not ok:
        raise RuntimeError(f"Failed to write: {path}")


def load_names():
    yaml_path = SRC_ROOT / "data.yaml"

    with yaml_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = yaml.safe_load(f)

    return data["names"]


def build_train():
    rng = random.Random(SEED)
    files = image_files(TRAIN_IMG)

    counts = {
        "original": 0,
        "bright": 0,
        "glare": 0,
    }

    for i, image_path in enumerate(files, start=1):
        label_path = find_label(
            TRAIN_LBL,
            image_path.stem,
        )

        img = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if img is None:
            raise RuntimeError(image_path)

        # Original
        out_name = f"{image_path.stem}_orig.jpg"

        save_image(
            OUT_TRAIN_IMG / out_name,
            img,
        )

        copy_label(
            label_path,
            OUT_TRAIN_LBL / f"{image_path.stem}_orig.txt",
        )

        counts["original"] += 1

        # Bright / contrast variant
        bright = bright_variant(
            img,
            rng,
        )

        save_image(
            OUT_TRAIN_IMG / f"{image_path.stem}_bright.jpg",
            bright,
        )

        copy_label(
            label_path,
            OUT_TRAIN_LBL / f"{image_path.stem}_bright.txt",
        )

        counts["bright"] += 1

        # Glare variant
        glare = add_glare(
            img,
            rng,
        )

        save_image(
            OUT_TRAIN_IMG / f"{image_path.stem}_glare.jpg",
            glare,
        )

        copy_label(
            label_path,
            OUT_TRAIN_LBL / f"{image_path.stem}_glare.txt",
        )

        counts["glare"] += 1

        if i % 100 == 0 or i == len(files):
            print(f"TRAIN [{i}/{len(files)}]")

    return len(files), counts


def build_val():
    rng = random.Random(SEED + 1000)
    files = image_files(VAL_IMG)

    ood_count = 0

    for i, image_path in enumerate(files, start=1):
        label_path = find_label(
            VAL_LBL,
            image_path.stem,
        )

        img = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if img is None:
            raise RuntimeError(image_path)

        # Original val stays untouched.
        shutil.copy2(
            image_path,
            OUT_VAL_IMG / image_path.name,
        )

        copy_label(
            label_path,
            OUT_VAL_LBL / f"{image_path.stem}.txt",
        )

        # OOD val: one bright + one glare variant.
        bright = bright_variant(
            img,
            rng,
        )

        save_image(
            OUT_OOD_IMG / f"{image_path.stem}_bright.jpg",
            bright,
        )

        copy_label(
            label_path,
            OUT_OOD_LBL / f"{image_path.stem}_bright.txt",
        )

        glare = add_glare(
            img,
            rng,
        )

        save_image(
            OUT_OOD_IMG / f"{image_path.stem}_glare.jpg",
            glare,
        )

        copy_label(
            label_path,
            OUT_OOD_LBL / f"{image_path.stem}_glare.txt",
        )

        ood_count += 2

        if i % 50 == 0 or i == len(files):
            print(f"VAL   [{i}/{len(files)}]")

    return len(files), ood_count


def write_yamls(names):
    train_data = {
        "path": str(OUT_ROOT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }

    ood_data = {
        "path": str(OUT_ROOT.resolve()),
        "train": "images/train",
        "val": "images/val_ood",
        "names": names,
    }

    with TRAIN_YAML.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            train_data,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    with OOD_YAML.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            ood_data,
            f,
            sort_keys=False,
            allow_unicode=True,
        )


def main():
    for p in [
        TRAIN_IMG,
        TRAIN_LBL,
        VAL_IMG,
        VAL_LBL,
        SRC_ROOT / "data.yaml",
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    for p in [
        OUT_TRAIN_IMG,
        OUT_TRAIN_LBL,
        OUT_VAL_IMG,
        OUT_VAL_LBL,
        OUT_OOD_IMG,
        OUT_OOD_LBL,
    ]:
        p.mkdir(
            parents=True,
            exist_ok=True,
        )

    names = load_names()

    print("=" * 84)
    print("BUILD EO DOMAIN-AUGMENTED DATASET")
    print("=" * 84)

    train_n, train_counts = build_train()
    val_n, ood_n = build_val()

    write_yamls(names)

    print()
    print("=" * 84)
    print("DONE")
    print("=" * 84)

    print("Original train images:", train_n)
    print("Augmented train images:", sum(train_counts.values()))
    print("  original:", train_counts["original"])
    print("  bright  :", train_counts["bright"])
    print("  glare   :", train_counts["glare"])

    print()
    print("Original val images:", val_n)
    print("OOD val images:", ood_n)

    print()
    print("Training YAML:")
    print(TRAIN_YAML)

    print()
    print("OOD validation YAML:")
    print(OOD_YAML)


if __name__ == "__main__":
    main()
