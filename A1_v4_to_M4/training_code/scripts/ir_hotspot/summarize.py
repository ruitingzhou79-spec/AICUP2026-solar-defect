"""Summarize a completed IR external-data comparison without selecting new settings.

Writes results.md and summary.json beside comparison.json. This command never
changes predictions, retrains a model, chooses a threshold, or creates a submission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
METRICS = ("TIoU_hotspot", "TIoU_solar_panel", "TIoU_crack", "F1_TIoU")
METHODS = ("fixed_detector", "official_only", "external_then_official")
NAMES = {"fixed_detector": "固定原偵測器", "official_only": "僅競賽資料分類器",
         "external_then_official": "外部預訓練＋競賽微調"}


def checked_metrics(value):
    result = {}
    for name in METRICS:
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f"Invalid localisation metric {name}: {number!r}")
        result[name] = float(number)
    return result


def checked_preservation(value):
    if value.get("geometry_preserved") is not True or value.get("eo_preserved") is not True:
        raise ValueError("Cannot summarize a result with failed geometry/EO preservation")
    if not value.get("geometry_sha256") or not value.get("eo_sha256"):
        raise ValueError("Preservation digests are missing")
    return value


def build_summary(report, source_path, source_bytes):
    folds = report["folds"]
    fold_ids = [fold["outer_fold"] for fold in folds]
    if len(fold_ids) != 5 or set(fold_ids) != set(range(5)):
        raise ValueError("The five-fold comparison is incomplete or has duplicate folds")
    pooled = report["pooled"]
    metrics = {method: checked_metrics(pooled[method] if method == "fixed_detector" else pooled[method]["metrics"])
               for method in METHODS}
    preservation = {method: checked_preservation(pooled[method]["preservation"])
                    for method in METHODS[1:]}
    a, b = preservation.values()
    if (a["geometry_sha256"], a["eo_sha256"]) != (b["geometry_sha256"], b["eo_sha256"]):
        raise ValueError("Compared classifier methods do not preserve the same geometry/EO branch")
    for method in METHODS[1:]:
        if not math.isclose(metrics[method]["TIoU_crack"], metrics["fixed_detector"]["TIoU_crack"], abs_tol=1e-12):
            raise ValueError("EO crack score changed despite a claimed preserved EO branch")
    external = metrics["external_then_official"]
    detector = metrics["fixed_detector"]
    official = metrics["official_only"]
    delta_official = {name: external[name] - official[name] for name in METRICS}
    delta_detector = {name: external[name] - detector[name] for name in METRICS}
    passes = external["TIoU_hotspot"] > detector["TIoU_hotspot"] and external["F1_TIoU"] >= detector["F1_TIoU"]
    per_fold = []
    for fold in sorted(folds, key=lambda f: f["outer_fold"]):
        row = {"outer_fold": fold["outer_fold"], "calibration_fold": fold["calibration_fold"],
               "fixed_detector": checked_metrics(fold["baseline"]), "methods": {}}
        for method in METHODS[1:]:
            item = fold["methods"][method]
            variants = {palette: checked_metrics(entry["metrics"]) for palette, entry in item["variants"].items()}
            for entry in item["variants"].values():
                checked_preservation(entry["preservation"])
            row["methods"][method] = {"threshold": item["threshold"], "variants": variants,
                                     "classification": item["classification"]}
        per_fold.append(row)
    return {
        "schema": 1, "source": str(source_path.resolve()),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "run_fingerprint": report["run_fingerprint"], "architecture": report["architecture"],
        "hyperparameters": report["hyperparameters"], "protocol": report["protocol"],
        "metrics": metrics, "external_minus_official_only": delta_official,
        "external_minus_fixed_detector": delta_detector,
        "verdict": "oof_candidate_requires_teammate_validation" if passes else "do_not_replace",
        "criterion": "External candidate hotspot TIoU must exceed the fixed detector and F1_TIoU must not decrease.",
        "replacement_authorized": False,
        "exact_teammate_validation": "not_available; no leaderboard improvement claim",
        "external_data_ablation_improved_hotspot": delta_official["TIoU_hotspot"] > 0,
        "preservation": preservation, "folds": per_fold,
        "limitations": [
            "This is one seed of a small CPU CNN at 64x32, not a conclusion about all architectures or external-data usefulness.",
            "Existing group-held-out detector best.pt checkpoints were selected on their validation folds; the classifier outer folds were not used for fitting or threshold selection.",
            "The fixed OOF detector is the existing separate-segmentation experiment, not exact teammate best-submission OOF; the leaderboard score 0.6324079 is not reproduced here.",
            "INFERNO/MAGMA validation images are synthetic transformations of the same official images, not independent real pseudocolor validation.",
            "F1_TEXT and the total competition score were not evaluated. Classification AP/F1 alone does not establish competition improvement.",
            "Thresholds were chosen on inner calibration folds; no settings are selected or changed by this summary.",
        ],
    }


def render_markdown(summary):
    lines = ["# IR 外部資料分類器驗證結果", "",
             "這份比較固定 OOF 面板輪廓與 EO 輸出，只改變 IR 面板的正常／hotspot 判斷。", "",
             "| 方法 | TIoU_hotspot | TIoU_solar_panel | TIoU_crack | F1_TIoU |",
             "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        row = summary["metrics"][method]
        lines.append("| " + NAMES[method] + " | " + " | ".join(f"{row[m]:.6f}" for m in METRICS) + " |")
    delta_official = summary["external_minus_official_only"]["TIoU_hotspot"]
    delta_detector = summary["external_minus_fixed_detector"]["TIoU_hotspot"]
    lines += ["", f"加入外部預訓練，相對僅競賽資料分類器的 hotspot TIoU 差值為 **{delta_official:+.6f}**；"
              f"相對固定原偵測器為 **{delta_detector:+.6f}**。"]
    if summary["verdict"] == "do_not_replace":
        lines += ["", "**判定：do_not_replace。** 外部資料候選未同時滿足「hotspot TIoU 高於原偵測器」及"
                  "「F1_TIoU 不下降」，因此不建議依此結果替換現有分類決策。"]
    else:
        lines += ["", "**判定：僅在這份 OOF 比較中通過候選條件。** hotspot TIoU 提升且 F1_TIoU 未下降；"
                  "仍缺少隊友完整流程的同等驗證，不能視為排行榜提升或直接替換依據。"]
    lines += ["", "| 外層 fold | 校準 fold | 原偵測器 hotspot | 僅競賽資料 hotspot | 外部＋競賽 hotspot |",
              "|---|---|---:|---:|---:|"]
    for fold in summary["folds"]:
        lines.append(f"| {fold['outer_fold']} | {fold['calibration_fold']} | {fold['fixed_detector']['TIoU_hotspot']:.6f} | "
                     f"{fold['methods']['official_only']['variants']['original']['TIoU_hotspot']:.6f} | "
                     f"{fold['methods']['external_then_official']['variants']['original']['TIoU_hotspot']:.6f} |")
    lines += ["", "兩個分類器方法的面板幾何與 EO 分支保存檢查均通過；完整雜湊與逐 fold、逐合成色盤結果見 `summary.json`。", "",
              "此模型是 64×32 輸入的小型 CPU CNN，僅執行一個 seed。偵測器原本的 `best.pt` 使用過其驗證 fold 選權重；"
              "分類器的外層 fold 沒有參與訓練、early stopping 或門檻選擇。", "",
              "固定 OOF 來自既有 separate-segmentation 實驗，並非隊友最高分提交的完整 OOF，不能當作 0.6324079 的重現。"
              "INFERNO／MAGMA 只是同一批競賽影像的合成壓力測試，不能證明真實偽彩色影像的泛化效果。", "",
              "沒有評估 F1_TEXT 或競賽總分；外部驗證 AP、分類 F1 或外部資料相對 scratch 的改善，不等於現有提交能進步。", "",
              f"來源：`{summary['source']}`", f"來源 SHA-256：`{summary['source_sha256']}`", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1")
    args = parser.parse_args()
    source = args.run / "comparison.json"
    if not source.is_file():
        raise FileNotFoundError(f"Completed comparison.json is required: {source}")
    raw = source.read_bytes()
    summary = build_summary(json.loads(raw.decode("utf-8")), source, raw)
    (args.run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.run / "results.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"run": str(args.run.resolve()), "verdict": summary["verdict"],
                      "external_minus_official_hotspot": summary["external_minus_official_only"]["TIoU_hotspot"],
                      "external_minus_detector_hotspot": summary["external_minus_fixed_detector"]["TIoU_hotspot"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
