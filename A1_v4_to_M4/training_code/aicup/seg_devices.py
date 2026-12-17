"""Device/batch validation without importing torch (also used by dry-run checks)."""
from __future__ import annotations
import re


def device_ids(value: str) -> list[int]:
    value = str(value).strip().lower()
    if value == "cpu":
        return []
    if not re.fullmatch(r"\d+(\s*,\s*\d+)*", value):
        raise ValueError("device must be cpu or explicit visible CUDA indices, e.g. 0 or 0,1,2,3")
    ids = [int(v) for v in value.split(",")]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate GPU indices are not allowed")
    return ids


def training_layout(device: str, batch: int, workers: int) -> dict:
    ids = device_ids(device)
    ranks = max(len(ids), 1)
    if not isinstance(batch, int) or batch <= 0 or batch % ranks:
        raise ValueError(f"batch is the GLOBAL batch; it must be a positive multiple of {ranks} (no AutoBatch)")
    if workers < 0:
        raise ValueError("workers must be non-negative")
    return {"device": ",".join(map(str, ids)) if ids else "cpu", "gpu_indices": ids,
            "world_size": ranks, "ddp": ranks > 1, "global_batch": batch,
            "batch_per_rank": batch // ranks, "train_workers_per_rank_limit": workers if ids else 0}


def prediction_device(value: str) -> str:
    ids = device_ids(value)
    if len(ids) > 1:
        raise ValueError("Held-out prediction is single-device; use --device 0 (runner: PREDICT_DEVICE=0)")
    return str(ids[0]) if ids else "cpu"
