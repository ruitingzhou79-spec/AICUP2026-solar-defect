"""Phase 2 step 12: check aicup/official_eval.py against the worked examples in the kit README.

  * sec. 5 example (crack, 2 GT / 3 predictions): R = 0.52, P = 0.37333, F1 = 0.43458;
    with one extra invalid polygon: P = 0.28, F1 = 0.36400
  * sec. 7.5 example (two categories): cases 1-4 -> F1_TEXT 0.5625, 0, 0, 0
  * sec. 7.2/7.3: empty-after-tokenisation candidate -> s ~ -1.21; identical sentence -> s ~ 1
Exit code 1 on any mismatch.

Usage:
    python scripts/phase2/p2_12_test_official_eval.py [--skip-bert]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aicup.official_eval import evaluate, sentence_scores, text_from_category_scores


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bert", action="store_true")
    args = ap.parse_args()
    ok = True

    def check(name, got, want, tol=1e-4):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name}: got {got:.6f}, want {want:.6f}")

    gts = {"img": [{"label": "crack", "points": rect(0, 0, 10, 10), "category": "A"},
                   {"label": "crack", "points": rect(20, 0, 30, 10), "category": "A"}]}
    preds = {"img": [{"label": "crack", "points": rect(0, 0, 10, 8)},
                     {"label": "crack", "points": rect(0, 0, 10, 5)},
                     {"label": "crack", "points": rect(5, 0, 30, 10)}]}
    r = evaluate(preds, gts, with_text=False)["per_class"]["crack"]
    check("sec5 R", r["R"], 0.52)
    check("sec5 P", r["P"], 1.12 / 3)
    check("sec5 F1", r["F1"], 0.4346, 1e-4)
    preds["img"].append({"label": "crack", "points": [[0, 0], [5, 5], [10, 10]]})  # collinear -> invalid
    r = evaluate(preds, gts, with_text=False)["per_class"]["crack"]
    check("sec5 P +invalid", r["P"], 0.28)
    check("sec5 F1 +invalid", r["F1"], 0.364, 1e-3)

    s_case1 = {"A": [0.80, 0.60, 0.0], "B": [0.70, 0.50]}
    check("sec7.5 case1", text_from_category_scores(s_case1, {"A", "B"})[1], 0.5625)
    check("sec7.5 case2", text_from_category_scores({"A": [0.8, 0.6, 0.0]}, {"A", "B"})[1], 0.0)
    check("sec7.5 case3", text_from_category_scores({"A": [0.8, 0.6, 0.0], "B": [0.10, -0.20]}, {"A", "B"})[1], 0.0)
    check("sec7.5 case4", text_from_category_scores({"A": [0.8, 0.6, 0.0], "B": [0.20, 0.20]}, {"A", "B"})[1], 0.0)

    if not args.skip_bert:
        refs = ["模組板破裂，破損已延伸並影響導電路徑。", "模組面板有局部實體損傷，表面已破損。"]
        s = sentence_scores(["模組板破裂，破損已延伸並影響導電路徑。", "​", "   "], [refs, refs, refs])
        check("sec7 identical sentence ~1", s[0], 1.0, 1e-3)
        check("sec7 zero-width only ~-1.21", s[1], -1.21, 0.01)
        check("sec7 blank -> 0", s[2], 0.0)
    print("ALL OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
