"""Shared, CPU-only helpers for modality-specific, official-group YOLO experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from aicup.data import REPO, TRAIN_ROOT, ANOMALY_OF, load_annotation
from aicup.labels import clean_shapes
from aicup.manifest import SEED

GROUP_FILE = REPO / "external/supplement/SolarDefectDataset_supplement/train_groups.csv"
CONFIG_DIR = REPO / "configs/separate_seg"
DEFAULT_DATA = REPO / "datasets/separate_seg"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def config(path):
    c = read_json(path)
    m = c["modality"]
    if m not in ANOMALY_OF or c["names"] != [ANOMALY_OF[m], "solar_panel"]:
        raise ValueError("Expected anomaly=0, solar_panel=1 for the requested modality")
    if not isinstance(c["anomaly_repeat"], int) or c["anomaly_repeat"] < 1:
        raise ValueError("anomaly_repeat must be a positive integer")
    if not isinstance(c["roundtrip_copies"], int) or c["roundtrip_copies"] < 0:
        raise ValueError("roundtrip_copies must be a non-negative integer")
    if m == "EO" and (c["roundtrip_copies"] or c["ir_normalize"]):
        raise ValueError("IR preprocessing cannot be applied to EO")
    # No image mixing or local photometric augmentation: preserve anomaly evidence.
    for k in ("mosaic", "mixup", "cutmix", "copy_paste"):
        if c["train"].get(k, 0) != 0:
            raise ValueError(f"{k} is disabled in this controlled baseline")
    if m == "IR" and (c["train"].get("hsv_h", 0) or c["train"].get("hsv_s", 0)):
        raise ValueError("IR hue/saturation augmentation is disabled")
    return c


def official_assignment(groups_path=GROUP_FILE, folds_path=CONFIG_DIR / "folds.json", train_root=TRAIN_ROOT):
    folds = read_json(folds_path)
    if set(folds) != {str(i) for i in range(5)}:
        raise ValueError("Expected five fold IDs 0..4")
    group_fold = {}
    for k, groups in folds.items():
        for g in groups:
            if g in group_fold:
                raise ValueError(f"Group assigned to multiple folds: {g}")
            group_fold[g] = int(k)
    with Path(groups_path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_stem = {}
    for r in rows:
        s, g = r["frame_id"], r["group"]
        if s in by_stem:
            raise ValueError(f"Duplicate official frame_id: {s}")
        if g not in group_fold:
            raise ValueError(f"Unknown official group: {g}")
        by_stem[s] = {"group": g, "fold": group_fold[g]}
    if set(group_fold) != {r["group"] for r in rows}:
        raise ValueError("Fold configuration contains missing official groups")
    for m in ("EO", "IR"):
        for directory, ext in (("image", ".jpg"), ("label", ".json")):
            actual = {p.stem for p in (Path(train_root) / m / directory).glob(f"*{ext}")}
            if actual != set(by_stem):
                raise ValueError(f"{m}/{directory} differs from official frame list")
    return by_stem


def rng_for(stem, copy=0):
    digest = hashlib.sha256(f"{SEED}:{stem}:{copy}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def label_text(objects, names, width, height):
    lines = []
    for obj in objects:
        idx = names.index(obj["label"])
        pts = np.asarray(obj["points"], dtype=float) / [width, height]
        if pts.shape[0] < 3 or not np.isfinite(pts).all() or (pts < 0).any() or (pts > 1).any():
            raise ValueError("Invalid cleaned segmentation polygon")
        lines.append(str(idx) + " " + " ".join(f"{v:.8f}" for v in pts.ravel()))
    return "\n".join(lines) + "\n"


def gt_for(stems, modality, root=TRAIN_ROOT, policy="raw"):
    out = {}
    for stem in stems:
        if policy == "clean":
            objs = clean_shapes(stem, modality, root)
        else:
            objs = [{"label": s.label, "points": s.points.tolist(), "reason": s.reason}
                    for s in load_annotation(stem, modality, root).shapes]
        out[f"train/{modality}/image/{stem}.jpg"] = objs
    return out


def runtime_dirs():
    # Runtime state belongs to this workspace, including on Windows sandboxed hosts.
    cache = REPO / ".runtime/separate_seg"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def verify_split(data_yaml):
    # Our data.yaml is JSON syntax, which is also valid YAML.
    p = Path(data_yaml).resolve()
    data, meta = read_json(p), read_json(p.parent / "split.json")
    if data["names"] != meta["config"]["names"]:
        raise ValueError("Class mapping changed after export")
    tr, va = set(meta["train_stems"]), set(meta["val_stems"])
    if not tr or not va or tr & va:
        raise ValueError("Train/validation frame leakage or empty split")
    if set(meta["train_groups"]) & set(meta["val_groups"]):
        raise ValueError("Official group leakage")
    for name in ("train", "val"):
        expected = meta[f"{name}_list_sha256"]
        if sha256(data[name]) != expected:
            raise ValueError(f"{name} list changed after export")
        paths = Path(data[name]).read_text(encoding="utf-8").splitlines()
        if not paths or any(not Path(x).is_file() for x in paths):
            raise ValueError(f"Missing {name} images; export again on the current host")
        stems = {Path(x).stem for x in paths}
        if stems != set(meta[f"{name}_stems"]):
            raise ValueError(f"{name} image membership differs from metadata")
        groups = {meta["source_group"][s] for s in stems}
        if groups != set(meta[f"{name}_groups"]):
            raise ValueError(f"{name} group membership differs from metadata")
        if name == "val" and (len(paths) != len(stems) or any(Path(x).parent.name != "original" for x in paths)):
            raise ValueError("Validation must contain unique, original images only")
        for x in paths:
            im = Path(x)
            label = im.parents[1].parent / "labels" / im.parent.name / (im.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"Missing label: {label}")
    return data, meta
