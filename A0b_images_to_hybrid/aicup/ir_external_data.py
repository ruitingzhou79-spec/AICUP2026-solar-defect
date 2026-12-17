"""Audit and prepare external IR module classification data, without polygon labels.

Paths in records.jsonl are relative to its parent directory. ``sha256`` hashes the
original archive-member bytes; ``pixel_sha256`` hashes dimensions plus decoded RGB
pixels. The latter joins duplicate groups before splitting and deduplicating.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Callable

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "ir_hotspot" / "external_classes.json"
DEFAULT_OUTPUT = REPO_ROOT / "train_add"


def normalize_class(name: str) -> str:
    """Ignore PVF's inconsistent train/test numeric class prefixes."""
    return " ".join(re.sub(r"^\d+\s*", "", name).strip().casefold().split())


class _Groups:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, name: str) -> str:
        self.parent.setdefault(name, name)
        if self.parent[name] != name:
            self.parent[name] = self.find(self.parent[name])
        return self.parent[name]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        self.parent[max(a, b)] = min(a, b)


def _pixel_hash(image: Image.Image) -> str:
    payload = struct.pack(">II", *image.size) + image.tobytes()
    return hashlib.sha256(payload).hexdigest()


def _split(group: str, seed: int, val_fraction: float) -> str:
    value = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big")
    return "val" if value / 2**64 < val_fraction else "train"


def _write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prepare(
    out: str | Path = DEFAULT_OUTPUT,
    archive_dir: str | Path = REPO_ROOT / "others",
    config: str | Path = DEFAULT_CONFIG,
    val_fraction: float = 0.15,
    seed: int = 20261110,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Extract selected modules and create a reproducible, duplicate-safe manifest.

    PVF's original train/test partition is retained as provenance but replaced by
    a source-frame split. ISM has no scene/flight identifiers: its split protects
    exact duplicates only and must not be interpreted as scene-independent.
    Original ZIPs and competition train/test data are never changed.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    out, archive_dir, config = Path(out).resolve(), Path(archive_dir).resolve(), Path(config).resolve()
    settings = json.loads(config.read_text(encoding="utf-8"))
    if settings.get("schema_version") != 1:
        raise ValueError("Unsupported external class configuration schema")
    out.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []
    exclusions: list[dict] = []
    stats: dict[str, dict] = {}
    archives: dict[str, Path] = {}
    groups = _Groups()
    pixels: dict[str, list[dict]] = defaultdict(list)

    for dataset in ("ism", "pvf10"):
        spec = settings[dataset]
        archive = archive_dir / spec["archive"]
        if not archive.is_file():
            raise FileNotFoundError(archive)
        archives[dataset] = archive
        include = {normalize_class(k): int(v) for k, v in spec["include"].items()}
        if any(label not in (0, 1) for label in include.values()):
            raise ValueError(f"{dataset}: only normal=0 and hotspot=1 are supported")
        exclude = {normalize_class(k): v for k, v in spec["exclude"].items()}
        counts: Counter = Counter()
        skipped_variants: Counter = Counter()
        selected: list[tuple[str, str, str | None, str]] = []
        with zipfile.ZipFile(archive) as source:
            if dataset == "ism":
                metadata_name = "InfraredSolarModules/module_metadata.json"
                metadata = json.loads(source.read(metadata_name))
                for key, item in sorted(metadata.items(), key=lambda item: item[0]):
                    class_name = item["anomaly_class"]
                    member = (PurePosixPath(metadata_name).parent / item["image_filepath"]).as_posix()
                    selected.append((member, class_name, None, f"ism:{key}"))
            else:
                for member in sorted(source.namelist()):
                    path = PurePosixPath(member)
                    if path.suffix.casefold() not in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
                        continue
                    parts = path.parts
                    if len(parts) != 5 or parts[0] != "PVF-10":
                        raise ValueError(f"Unexpected PVF image layout: {member}")
                    if parts[1] != spec["variant"]:
                        skipped_variants[parts[1]] += 1
                        continue
                    if parts[2] not in ("train", "test"):
                        raise ValueError(f"Unexpected PVF original split: {member}")
                    match = re.fullmatch(r"(DJI_\d{14}_\d+_T)_\d+", path.stem)
                    if not match:
                        raise ValueError(f"Cannot identify PVF source frame: {member}")
                    selected.append((member, normalize_class(parts[3]), parts[2], f"pvf10:{match[1]}"))

            for index, (member, class_name, original_split, source_group) in enumerate(selected):
                normalized = normalize_class(class_name)
                counts[class_name] += 1
                if normalized not in include:
                    continue
                data = source.read(member)
                with Image.open(io.BytesIO(data)) as raw:
                    image = raw.convert("RGB")
                pixel_sha256 = _pixel_hash(image)
                record = {
                    "id": f"{dataset}:{hashlib.sha256(member.encode()).hexdigest()[:20]}",
                    "dataset": dataset,
                    "source_class": class_name,
                    "label": include[normalized],
                    "source_group": source_group,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "pixel_sha256": pixel_sha256,
                    "width": image.width,
                    "height": image.height,
                    "archive": archive.name,
                    "member": member,
                    "original_split": original_split,
                }
                groups.find(source_group)
                if pixels[pixel_sha256]:
                    groups.union(source_group, pixels[pixel_sha256][0]["source_group"])
                pixels[pixel_sha256].append(record)
                candidates.append(record)
                if progress and (index + 1) % 2000 == 0:
                    progress(f"Audited {dataset}: {index + 1}/{len(selected)} source images")

        for class_name, count in sorted(counts.items()):
            normalized = normalize_class(class_name)
            if normalized not in include:
                exclusions.append({
                    "dataset": dataset, "source_class": class_name, "count": count,
                    "reason": exclude.get(normalized, "Unmapped class: excluded by default pending review."),
                })
        stats[dataset] = {
            "archive": str(archive),
            "archive_size_bytes": archive.stat().st_size,
            "source_class_counts": dict(sorted(counts.items())),
            "selected_before_dedup": sum(r["dataset"] == dataset for r in candidates),
            "excluded_variant_image_counts": dict(sorted(skipped_variants.items())),
        }

    records: list[dict] = []
    duplicate_records: list[dict] = []
    conflicts: list[dict] = []
    for pixel_sha256, members in sorted(pixels.items()):
        members.sort(key=lambda r: (r["dataset"], r["member"]))
        if len({r["label"] for r in members}) > 1:
            conflicts.append({"pixel_sha256": pixel_sha256, "reason": "Identical pixels have conflicting binary labels", "sources": members})
            continue
        record = dict(members[0])
        record["group"] = groups.find(record["source_group"])
        record["split"] = _split(record["group"], seed, val_fraction)
        label_name = "hotspot" if record["label"] else "normal"
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", PurePosixPath(record["member"]).stem)
        record["path"] = f"images/{record['dataset']}/{label_name}/{stem}_{record['id'].split(':')[1][:8]}.png"
        if len(members) > 1:
            record["duplicate_source_ids"] = [r["id"] for r in members[1:]]
            duplicate_records.append({"retained_id": record["id"], "pixel_sha256": pixel_sha256, "sources": members})
        records.append(record)
    records.sort(key=lambda r: (r["dataset"], r["member"]))
    split_groups = {split: {r["group"] for r in records if r["split"] == split} for split in ("train", "val")}
    if split_groups["train"] & split_groups["val"]:
        raise AssertionError("Train/validation source groups overlap")
    if len({r["pixel_sha256"] for r in records}) != len(records):
        raise AssertionError("Pixel deduplication failed")
    if not records:
        raise ValueError("No usable selected images remain")
    for dataset in ("ism", "pvf10"):
        dataset_records = [r for r in records if r["dataset"] == dataset]
        with zipfile.ZipFile(archives[dataset]) as source:
            for index, record in enumerate(dataset_records):
                target = out / record["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(source.read(record["member"]))) as raw:
                    image = raw.convert("RGB")
                if _pixel_hash(image) != record["pixel_sha256"]:
                    raise ValueError(f"Archive content changed during preparation: {record['member']}")
                image.save(target, format="PNG")
                if progress and (index + 1) % 2000 == 0:
                    progress(f"Extracted {dataset}: {index + 1}/{len(dataset_records)} selected images")
        stats[dataset]["retained_counts"] = dict(sorted(Counter(f"{r['split']}/{'hotspot' if r['label'] else 'normal'}" for r in dataset_records).items()))

    summary = {
        "schema_version": 1,
        "manifest": "records.jsonl",
        "path_base": "Manifest parent directory (train_add by default); paths are portable POSIX relative paths.",
        "output_image_format": "Lossless RGB PNG; grayscale input replicated into RGB, no palette changes.",
        "sha256_definition": "Original archive-member bytes, before image conversion.",
        "pixel_sha256_definition": "SHA-256 of big-endian uint32 width,height followed by decoded RGB pixel bytes.",
        "seed": seed,
        "val_fraction": val_fraction,
        "split_method": "SHA-256(seed:group) threshold after unioning native source groups linked by exact pixel duplicates.",
        "pvf_grouping": "Source DJI frame, shared across original train/test. Resized versions are excluded.",
        "ism_grouping_limitation": "Scene/flight IDs are absent. Image IDs plus exact-duplicate protection do not prevent near-duplicate scene leakage.",
        "competition_overlap_audit": "Not performed; no competition test images or labels are used in this preparation.",
        "datasets": stats,
        "excluded_classes": exclusions,
        "selected_before_dedup": len(candidates),
        "retained_images": len(records),
        "duplicate_images_removed": sum(len(item["sources"]) - 1 for item in duplicate_records),
        "conflicting_pixel_groups_excluded": len(conflicts),
        "conflicting_images_excluded": sum(len(item["sources"]) for item in conflicts),
        "train_val_group_overlap": 0,
        "retained_pixel_duplicates": 0,
        "config": settings,
    }
    _write_jsonl(out / "records.jsonl", records)
    _write_jsonl(out / "duplicates.jsonl", duplicate_records)
    _write_jsonl(out / "conflicts.jsonl", conflicts)
    _write_json(out / "summary.json", summary)
    if progress:
        progress(f"Prepared {len(records)} external modules in {out}")
    return summary
