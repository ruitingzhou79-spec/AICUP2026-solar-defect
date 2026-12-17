"""Record how every derived artifact was produced (script, args, seed, versions)."""
from __future__ import annotations

import json
import platform
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SEED = 20261010


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def write_manifest(out_dir: Path, script: str, args: dict, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "script": script,
        "argv": sys.argv,
        "args": {k: str(v) for k, v in args.items()},
        "seed": SEED,
        "time": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if extra:
        info.update(extra)
    name = Path(script).stem
    with open(out_dir / f"_manifest_{name}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
