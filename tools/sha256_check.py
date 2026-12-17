"""Compare a file's SHA-256 with the value recorded for the uploaded file (expected/sha256.json).

    python tools/sha256_check.py <file> <key in expected/sha256.json>
Prints IDENTICAL or DIFFERS and appends the line to results/sha256_check.log. Exit code is 0 either way,
so a later stage still runs; read the log at the end.
"""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path, key = Path(sys.argv[1]), sys.argv[2]
want = json.loads((root / "expected/sha256.json").read_text(encoding="utf-8")).get(key, "")
got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
verdict = "IDENTICAL" if got == want else "DIFFERS"
line = f"{verdict:9s} {key:45s} {got[:16]}  (recorded {want[:16]})  {path}"
print("    " + line)
log = root / "results/sha256_check.log"
log.parent.mkdir(parents=True, exist_ok=True)
with log.open("a", encoding="utf-8") as f:
    f.write(line + "\n")
