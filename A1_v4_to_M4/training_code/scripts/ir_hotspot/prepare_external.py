"""Prepare audited external IR normal/hotspot module crops under train_add."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from aicup.ir_external_data import DEFAULT_CONFIG, DEFAULT_OUTPUT, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive-dir", type=Path, default=REPO_ROOT / "others")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    summary = prepare(**vars(args), progress=lambda line: print(line, flush=True))
    print(json.dumps({
        "output": str(args.out.resolve()),
        "retained_images": summary["retained_images"],
        "duplicate_images_removed": summary["duplicate_images_removed"],
        "conflicting_images_excluded": summary["conflicting_images_excluded"],
        "datasets": {name: data["retained_counts"] for name, data in summary["datasets"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
