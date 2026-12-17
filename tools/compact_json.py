"""Write a submission JSON on one line (no spaces, UTF-8, non-ASCII kept), as uploaded.

    python tools/compact_json.py results/submission_current_model.json results/submission_current_model_compact.json
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as f:
    data = json.load(f)
with open(dst, "w", encoding="utf-8", newline="") as f:
    f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(f"{src} -> {dst}")
