"""Cache frozen local pretrained features with strict provenance and chunk resume.

Example benchmark (no feature files written):
  python scripts/ir_hotspot/extract_pretrained.py --source competition --benchmark 64

Each <dataset>_<palette>.npz contains ids, features and source-aligned non-image
arrays. It is accompanied by .meta.json with hashes and a complete flag. External
train/val labels remain separate; extraction fits no parameters to either split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from aicup.ir_hotspot_classifier import read_external
from aicup.ir_pretrained import (DEFAULT_MODEL_DIR, MOBILENET_WEIGHTS, FrozenEncoder,
    image_array_sha256, palette_images, sha256_file, validate_images)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def competition_sources(directory):
    directory = Path(directory)
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for name, filename in (("gt", "gt_crops.npz"), ("candidates", "candidate_crops.npz")):
        path = directory / filename
        actual_hash = sha256_file(path)
        if actual_hash != meta["outputs"][filename]["sha256"]:
            raise ValueError(f"Competition crop data no longer matches its manifest: {path}")
        with np.load(path, allow_pickle=False) as source:
            images = source["images"]
            aligned = {key: source[key] for key in source.files if key != "images"}
        yield name, images, aligned, {"path": str(path.resolve()), "sha256": actual_hash,
                                      "manifest_sha256": sha256_file(meta_path)}


def external_source(manifest):
    manifest = Path(manifest)
    images, labels, rows = read_external(manifest)
    # Hash the actual normalised pixels below: changing a PNG cannot silently reuse a
    # feature cache merely because the JSONL has not changed. Original file provenance
    # stays in the manifest; paths are checked by read_external before opening files.
    aligned = {"ids": np.asarray([r["id"] for r in rows], dtype=str), "labels": labels,
               "dataset": np.asarray([r["dataset"] for r in rows], dtype=str),
               "groups": np.asarray([r["group"] for r in rows], dtype=str),
               "split": np.asarray([r["split"] for r in rows], dtype=str),
               "source_class": np.asarray([r["source_class"] for r in rows], dtype=str)}
    return "external", images, aligned, {"path": str(manifest.resolve()), "sha256": sha256_file(manifest)}


def validate_alignment(images, aligned):
    validate_images(images)
    if "ids" not in aligned or aligned["ids"].ndim != 1 or len(set(aligned["ids"].tolist())) != len(images):
        raise ValueError("Source IDs must be a unique one-dimensional vector")
    for key, values in aligned.items():
        if values.ndim == 0 or len(values) != len(images) or values.dtype.hasobject:
            raise ValueError(f"Source field is not safely row-aligned: {key}")


def check_features(features, count, dimension):
    if features.dtype != np.float32 or features.shape != (count, dimension) or not np.isfinite(features).all():
        raise ValueError(f"Cached features must be finite float32[N, {dimension}]")


def extract_dataset(encoder, name, images, aligned, source, out, *, palette="original", chunk_size=2048):
    validate_alignment(images, aligned)
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity = f"{name}_{palette}"
    destination, metadata_path = out / f"{identity}.npz", out / f"{identity}.meta.json"
    recipe = {"schema": 1, "dataset": name, "palette": palette,
              "palette_policy": "Only grayscale crops recolored; original RGB retained; black background retained",
              "source_sha256": source["sha256"], "source_manifest_sha256": source.get("manifest_sha256"),
              "input_images_sha256": image_array_sha256(images),
              "ids_sha256": object_hash(aligned["ids"].tolist()), "count": len(images),
              "encoder": encoder.metadata, "chunk_size": chunk_size,
              "code_sha256": {"encoder": sha256_file(ROOT / "aicup/ir_pretrained.py"),
                              "extractor": sha256_file(Path(__file__)),
                              "external_crop_loader": sha256_file(ROOT / "aicup/ir_hotspot_classifier.py")}}
    fingerprint = object_hash(recipe)
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing["fingerprint"] != fingerprint:
            raise ValueError(f"Feature cache parameters/data/model changed; use a new output directory: {identity}")
        if existing.get("complete"):
            if not destination.is_file() or sha256_file(destination) != existing["output_sha256"]:
                raise ValueError(f"Completed feature cache was changed or removed: {destination}")
            with np.load(destination, allow_pickle=False) as cache:
                if not np.array_equal(cache["ids"], aligned["ids"]):
                    raise ValueError("Completed cache ID order differs from source")
                check_features(cache["features"], len(images), encoder.feature_dim)
            print(f"Verified completed {identity}: {len(images)} rows", flush=True)
            return existing
    else:
        if destination.exists():
            raise ValueError(f"Unmanifested final feature cache already exists: {destination}")
        atomic_json(metadata_path, {"fingerprint": fingerprint, "complete": False, "recipe": recipe, "source": source})
    chunks_dir = out / "chunks" / identity
    chunks_dir.mkdir(parents=True, exist_ok=True)
    all_features = np.empty((len(images), encoder.feature_dim), np.float32)
    chunks, started = [], time.perf_counter()
    for start in range(0, len(images), chunk_size):
        stop = min(start + chunk_size, len(images))
        path = chunks_dir / f"{start:08d}_{stop:08d}.npz"
        ids = aligned["ids"][start:stop]
        resumed = path.exists()
        if resumed:
            with np.load(path, allow_pickle=False) as chunk:
                if str(chunk["fingerprint"].item()) != fingerprint or int(chunk["start"].item()) != start or int(chunk["stop"].item()) != stop:
                    raise ValueError(f"Chunk cache identity changed: {path}")
                if not np.array_equal(chunk["ids"], ids):
                    raise ValueError(f"Chunk row IDs changed: {path}")
                features = chunk["features"]
        else:
            features = encoder.encode(palette_images(images[start:stop], palette))
            check_features(features, stop - start, encoder.feature_dim)
            atomic_npz(path, ids=ids, features=features, start=np.array(start), stop=np.array(stop),
                       fingerprint=np.array(fingerprint))
        check_features(features, stop - start, encoder.feature_dim)
        all_features[start:stop] = features
        chunks.append({"path": str(path.relative_to(out)).replace("\\", "/"), "start": start, "stop": stop,
                       "sha256": sha256_file(path)})
        print(f"{identity} {stop}/{len(images)} {'resumed' if resumed else 'encoded'} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    atomic_npz(destination, features=all_features, **aligned)
    result = {"fingerprint": fingerprint, "complete": True, "recipe": recipe, "source": source,
              "output": str(destination.resolve()), "output_sha256": sha256_file(destination),
              "shape": list(all_features.shape), "fields": ["features", *aligned], "chunks": chunks,
              "seconds_this_invocation": time.perf_counter() - started}
    atomic_json(metadata_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("mobilenet_v3_small", "dinov2_small"), default="mobilenet_v3_small")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--weights", type=Path, default=MOBILENET_WEIGHTS, help="Local torchvision MobileNet pretrained .pth")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--external-manifest", type=Path, default=ROOT / "train_add/records.jsonl")
    parser.add_argument("--source", choices=("competition", "external", "all"), default="all")
    parser.add_argument("--palettes", default="original", help="Comma-separated original,inferno,magma")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--size", type=int, default=None, help="Default128 for MobileNet or112 for DINOv2")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="Encode N crops twice and exit without feature files")
    args = parser.parse_args()
    palettes = args.palettes.split(",")
    if len(set(palettes)) != len(palettes) or any(p not in ("original", "inferno", "magma") for p in palettes):
        raise ValueError("Palettes must be a nonduplicated list of original,inferno,magma")
    if args.benchmark < 0 or args.chunk_size <= 0:
        raise ValueError("Benchmark count must be nonnegative; chunk size must be positive")
    args.size = args.size or (128 if args.backbone == "mobilenet_v3_small" else 112)
    if args.out is None:
        prefix = "mobilenet" if args.backbone == "mobilenet_v3_small" else "dinov2"
        args.out = ROOT / "datasets/ir_hotspot_pretrained" / f"{prefix}_s{args.size}"
    encoder = FrozenEncoder(args.weights if args.backbone == "mobilenet_v3_small" else args.model_dir,
        backbone=args.backbone, size=args.size, batch=args.batch, device=args.device, threads=args.threads)

    def sources():
        if args.source in ("competition", "all"):
            yield from competition_sources(args.competition)
        if args.source in ("external", "all"):
            yield external_source(args.external_manifest)

    for name, images, aligned, source in sources():
        validate_alignment(images, aligned)
        if args.benchmark:
            sample = palette_images(images[:args.benchmark], palettes[0])
            encoder.encode(sample[:min(len(sample), args.batch)])
            started = time.perf_counter()
            first = encoder.encode(sample)
            elapsed = time.perf_counter() - started
            second = encoder.encode(sample)
            print(json.dumps({"benchmark_only": True, "dataset": name, "count": len(sample), "seconds": elapsed,
                "images_per_second": len(sample) / elapsed, "feature_shape": list(first.shape),
                "repeat_max_abs_error": float(np.max(np.abs(first-second))) if len(sample) else 0.,
                "encoder": encoder.metadata}, indent=2), flush=True)
            return
        for palette in palettes:
            extract_dataset(encoder, name, images, aligned, source, args.out, palette=palette, chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()
