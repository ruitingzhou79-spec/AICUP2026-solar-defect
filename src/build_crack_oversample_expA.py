from pathlib import Path
import argparse
import shutil
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def resolve_path(base_dir: Path, value):
    p = Path(value)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p

def infer_labels_dir(images_dir: Path):
    parts = list(images_dir.parts)
    try:
        idx = parts.index("images")
    except ValueError:
        raise RuntimeError(f"Cannot infer labels dir because 'images' is not in path:\n{images_dir}")
    parts[idx] = "labels"
    return Path(*parts)

def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def find_class_id(names, target_name):
    target_name = target_name.strip().lower()
    if isinstance(names, dict):
        for k, v in names.items():
            if str(v).strip().lower() == target_name:
                return int(k)
    elif isinstance(names, list):
        for i, v in enumerate(names):
            if str(v).strip().lower() == target_name:
                return i
    raise RuntimeError(f"Class '{target_name}' not found in YAML names: {names}")

def label_has_class(label_path: Path, class_id: int):
    if not label_path.exists():
        return False
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return False
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cid = int(float(parts[0]))
        except Exception:
            continue
        if cid == class_id:
            return True
    return False

def copy_pair(src_img: Path, src_lbl: Path, dst_img: Path, dst_lbl: Path):
    shutil.copy2(src_img, dst_img)
    if src_lbl.exists():
        shutil.copy2(src_lbl, dst_lbl)
    else:
        dst_lbl.write_text("", encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="Create EO YOLO training set with crack-positive oversampling.")
    parser.add_argument("--data-yaml", required=True, help="Original EO YOLO data.yaml")
    parser.add_argument("--factor", type=int, default=4, help="Total copies for crack-positive images. 4 = original + 3 duplicates.")
    parser.add_argument("--target-class", default="crack")
    parser.add_argument("--output-dir", default="results/EO_crack_oversample_x4")
    args = parser.parse_args()

    if args.factor < 1:
        raise ValueError("--factor must be >= 1")

    data_yaml = Path(args.data_yaml).resolve()
    output_dir = Path(args.output_dir).resolve()
    cfg = load_yaml(data_yaml)

    yaml_dir = data_yaml.parent
    dataset_root = resolve_path(yaml_dir, cfg.get("path", "."))
    train_value = cfg.get("train")

    if not isinstance(train_value, str):
        raise RuntimeError("This script expects YAML 'train' to be a directory path string.")

    train_images = resolve_path(dataset_root, train_value)
    if not train_images.is_dir():
        raise RuntimeError(f"Training image directory not found:\n{train_images}")

    train_labels = infer_labels_dir(train_images)
    if not train_labels.is_dir():
        raise RuntimeError(f"Training label directory not found:\n{train_labels}")

    class_id = find_class_id(cfg.get("names"), args.target_class)

    out_images = output_dir / "images" / "train"
    out_labels = output_dir / "labels" / "train"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    image_files = sorted(p for p in train_images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    total_images = 0
    positive_images = 0
    total_written = 0

    for img_path in image_files:
        total_images += 1
        label_path = train_labels / f"{img_path.stem}.txt"
        positive = label_has_class(label_path, class_id)
        if positive:
            positive_images += 1

        copies = args.factor if positive else 1
        for copy_idx in range(copies):
            new_stem = img_path.stem if copy_idx == 0 else f"{img_path.stem}__crackOS_{copy_idx:02d}"
            dst_img = out_images / f"{new_stem}{img_path.suffix.lower()}"
            dst_lbl = out_labels / f"{new_stem}.txt"
            copy_pair(img_path, label_path, dst_img, dst_lbl)
            total_written += 1

    new_cfg = dict(cfg)
    new_cfg["path"] = str(output_dir)
    new_cfg["train"] = "images/train"

    for split in ["val", "test"]:
        split_value = cfg.get(split)
        if isinstance(split_value, str):
            split_path = resolve_path(dataset_root, split_value)
            new_cfg[split] = str(split_path)

    out_yaml = output_dir / "data_oversample.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(new_cfg, f, allow_unicode=True, sort_keys=False)

    base_positive_rate = positive_images / total_images if total_images else 0.0
    positive_written = positive_images * args.factor
    new_positive_rate = positive_written / total_written if total_written else 0.0

    print()
    print("=" * 72)
    print("CRACK POSITIVE OVERSAMPLING COMPLETE")
    print("=" * 72)
    print(f"Target class        : {args.target_class} (class id {class_id})")
    print(f"Original train imgs : {total_images}")
    print(f"Crack-positive imgs : {positive_images}")
    print(f"Original positive % : {base_positive_rate:.2%}")
    print(f"Oversample factor   : {args.factor}x")
    print(f"New train imgs      : {total_written}")
    print(f"New positive %      : {new_positive_rate:.2%}")
    print()
    print(f"New YAML:\n{out_yaml}")
    print()
    print("Use this YAML for Exp A training and keep all other YOLO hyperparameters unchanged.")

if __name__ == "__main__":
    main()
