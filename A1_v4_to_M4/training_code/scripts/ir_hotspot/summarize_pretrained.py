"""Validate and summarize a completed pretrained-feature five-fold comparison.

Only the predeclared legacy-grid primary comparison can pass the candidate gate.
Secondary thresholds are reported without selecting a winner or changing outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
METRICS = ("TIoU_hotspot", "TIoU_solar_panel", "TIoU_crack", "F1_TIoU")
LABELS = ("solar_panel", "hotspot", "crack")
METHODS = ("pretrained_official", "pretrained_external_joint")
POLICIES = ("legacy_grid", "fixed_0.5", "exact_calibration")
NAMES = {"fixed_detector": "固定原偵測器", "official_only": "原小型 CNN：僅競賽資料",
         "external_then_official": "原小型 CNN：外部預訓練＋競賽微調",
         "pretrained_official": "ImageNet 特徵＋僅競賽資料分類頭",
         "pretrained_external_joint": "ImageNet 特徵＋競賽／外部聯合分類頭"}


def number(value, name, low=0., high=1.):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {name}: {value!r}")
    return float(value)


def metrics(value):
    return {name: number(value[name], name) for name in METRICS}


def close(left, right, name):
    if not math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"Metric mismatch {name}: {left} != {right}")


def pooled_from_folds(rows):
    """Reconstruct pooled metrics from counts, not an average of fold F1s."""
    result = {"per_class": {}}
    present = []
    for label in LABELS:
        parts = [row["per_class"][label] for row in rows]
        for part in parts:
            for count in ("n_gt", "n_pred"):
                if isinstance(part[count], bool) or not isinstance(part[count], int) or part[count] < 0:
                    raise ValueError(f"Invalid {label} {count}")
            r, p = number(part["R"], "R"), number(part["P"], "P")
            close(part["F1"], 2 * r * p / (r + p) if r + p else 0., f"{label} fold F1")
        ng, npred = sum(p["n_gt"] for p in parts), sum(p["n_pred"] for p in parts)
        recall = sum(p["R"] * p["n_gt"] for p in parts) / ng if ng else 0.
        precision = sum(p["P"] * p["n_pred"] for p in parts) / npred if npred else 0.
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.
        result["per_class"][label] = {"n_gt": ng, "n_pred": npred, "R": recall, "P": precision, "F1": f1}
        result[f"TIoU_{label}"] = f1
        if ng or npred:
            present.append(f1)
    result["F1_TIoU"] = sum(present) / len(present) if present else 0.
    return result


def check_pool(rows, reported, context):
    actual = pooled_from_folds(rows)
    metrics(reported)
    for key in METRICS:
        close(actual[key], reported[key], f"{context}/{key}")
    for label in LABELS:
        for key in ("n_gt", "n_pred", "R", "P", "F1"):
            close(actual["per_class"][label][key], reported["per_class"][label][key], f"{context}/{label}/{key}")
    return metrics(reported)


def preserved(value):
    if value.get("geometry_preserved") is not True or value.get("eo_preserved") is not True:
        raise ValueError("Geometry/EO preservation check failed")
    for key in ("geometry_sha256", "eo_sha256"):
        if not isinstance(value.get(key), str) or len(value[key]) != 64:
            raise ValueError(f"Missing/invalid preservation hash: {key}")
    return tuple(value[k] for k in ("geometry_sha256", "eo_sha256", "total_objects", "eo_objects", "ir_objects"))


def five_folds(report):
    rows = report["folds"]
    if len(rows) != 5 or {row["outer_fold"] for row in rows} != set(range(5)):
        raise ValueError("Exactly five distinct completed outer folds are required")
    return {row["outer_fold"]: row for row in rows}


def build_summary(report, reference, diagnosis):
    folds, old_folds = five_folds(report), five_folds(reference)
    if report["protocol"]["primary_threshold"] != "legacy_grid":
        raise ValueError("Unexpected primary threshold policy")
    if set(report["protocol"]["secondary_thresholds"]) != set(POLICIES[1:]):
        raise ValueError("Unexpected secondary threshold policies")
    invariant = preserved(report["preservation"])
    for method in ("official_only", "external_then_official"):
        if preserved(reference["pooled"][method]["preservation"]) != invariant:
            raise ValueError("Reference and pretrained geometry/EO differ")
    validation_groups = set()
    per_fold = []
    for outer in range(5):
        row, old = folds[outer], old_folds[outer]
        for field in ("calibration_fold", "training_groups", "calibration_groups", "validation_groups"):
            if row[field] != old[field]:
                raise ValueError(f"Fold {outer} differs from v1: {field}")
        groups = [set(row[field]) for field in ("training_groups", "calibration_groups", "validation_groups")]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2] or validation_groups & groups[2]:
            raise ValueError("Group leakage or duplicate outer validation groups")
        validation_groups.update(groups[2])
        fold_geometry = preserved(old["methods"]["official_only"]["variants"]["original"]["preservation"])
        detail = {"outer_fold": outer, "calibration_fold": row["calibration_fold"],
                  "fixed_detector": metrics(old["baseline"]), "methods": {}}
        for method in METHODS:
            item = row["methods"][method]
            if item["run_fingerprint"] != report["run_fingerprint"]:
                raise ValueError("Fold run fingerprint mismatch")
            for policy in POLICIES:
                number(item["thresholds"][policy], "threshold")
                if preserved(item["policies"][policy]["preservation"]) != fold_geometry:
                    raise ValueError("Fold/policy changed geometry or EO")
                if sum(item["policies"][policy]["metrics"]["per_class"][label]["n_pred"] for label in LABELS) != item["policies"][policy]["preservation"]["total_objects"]:
                    raise ValueError("Metric prediction count differs from preserved object count")
                for label in LABELS:
                    if item["policies"][policy]["metrics"]["per_class"][label]["n_gt"] != old["baseline"]["per_class"][label]["n_gt"]:
                        raise ValueError("GT object counts changed")
                close(item["policies"][policy]["metrics"]["TIoU_crack"], old["baseline"]["TIoU_crack"], "protected fold crack")
            for palette in ("inferno", "magma"):
                if preserved(item["synthetic_palettes"][palette]["preservation"]) != fold_geometry:
                    raise ValueError("Synthetic palette evaluation changed geometry or EO")
            detail["methods"][method] = {"thresholds": item["thresholds"],
                "primary": metrics(item["policies"]["legacy_grid"]["metrics"]),
                "train_classification": item["train_classification"],
                "cal_classification": item["cal_classification"],
                "validation_classification": item["validation_classification"]}
        per_fold.append(detail)
    primary = {"fixed_detector": check_pool([old_folds[i]["baseline"] for i in range(5)],
                 reference["pooled"]["fixed_detector"], "reference detector")}
    for method in ("official_only", "external_then_official"):
        primary[method] = check_pool([old_folds[i]["methods"][method]["variants"]["original"]["metrics"] for i in range(5)],
                                    reference["pooled"][method]["metrics"], f"reference {method}")
    policies, synthetic = {}, {}
    for policy in POLICIES:
        policies[policy] = {}
        for method in METHODS:
            policies[policy][method] = check_pool([folds[i]["methods"][method]["policies"][policy]["metrics"] for i in range(5)],
                                                 report["pooled"][method][policy], f"{method}/{policy}")
    primary.update(policies["legacy_grid"])
    for palette in ("inferno", "magma"):
        synthetic[palette] = {method: check_pool([folds[i]["methods"][method]["synthetic_palettes"][palette]["metrics"] for i in range(5)],
                                                  report["pooled_synthetic"][method][palette], f"{method}/{palette}") for method in METHODS}
    detector = primary["fixed_detector"]
    candidates, deltas = {}, {}
    for method in METHODS:
        row = primary[method]
        passes = row["TIoU_hotspot"] > detector["TIoU_hotspot"] and row["F1_TIoU"] >= detector["F1_TIoU"]
        candidates[method] = {"passes_primary_gate": passes,
            "verdict": "oof_candidate_requires_exact_teammate_validation" if passes else "do_not_replace",
            "replacement_authorized": False}
        deltas[method] = {"minus_fixed_detector": {key: row[key] - detector[key] for key in METRICS},
                         "minus_old_official_cnn": {key: row[key] - primary["official_only"][key] for key in METRICS}}
    deltas["external_joint_minus_pretrained_official"] = {
        key: primary["pretrained_external_joint"][key] - primary["pretrained_official"][key] for key in METRICS}
    for method in METHODS:
        for policy in POLICIES:
            close(policies[policy][method]["TIoU_crack"], detector["TIoU_crack"], "pooled protected crack")
    diagnosis_summary = {"label_audit": diagnosis["label_audit"],
        "fold_positive_counts": [{"fold": row["fold"], "positives": row["positives"], "n": row["n"]} for row in diagnosis["data"]],
        "old_threshold_diagnostics": diagnosis["pooled_hotspot_localisation"],
        "official_only": [{"fold": row["outer_fold"], "threshold": row["saved_threshold"],
                            "train_ap": row["splits"]["train"]["saved_threshold"]["ap"],
                            "calibration_ap": row["splits"]["calibration"]["saved_threshold"]["ap"],
                            "outer": row["splits"]["outer"]["saved_threshold"]}
                           for row in diagnosis["models"] if row["method"] == "official_only"]}
    return {"schema": 1, "run_fingerprint": report["run_fingerprint"], "config": report["config"],
        "protocol": report["protocol"], "primary_policy": "legacy_grid", "primary_metrics": primary,
        "secondary_metrics": {policy: policies[policy] for policy in POLICIES[1:]},
        "synthetic_palette_metrics": synthetic, "deltas": deltas, "candidate_verdicts": candidates,
        "criterion": "Primary legacy_grid only: hotspot TIoU must exceed fixed detector and F1_TIoU must not decrease. Passing is an OOF candidate, not deployment approval.",
        "verification": {"all_five_folds_complete": True, "pooled_sufficient_statistics_match": True,
                         "same_v1_split_groups": True, "geometry_and_eo_unchanged": True},
        "preservation": report["preservation"], "folds": per_fold, "v1_diagnosis": diagnosis_summary,
        "limitations": [
            "ImageNet-pretrained MobileNetV3-small backbone is frozen; only a regularized linear head is fitted, not full-backbone fine-tuning.",
            "Same 64x32 crop pixels are resized to encoder input; resizing does not restore image detail.",
            "v2 uses fixed original/INFERNO/MAGMA training copies; v1 used stochastic flips/brightness/palettes, so this is a pipeline comparison rather than an isolated architecture-only ablation.",
            "Existing development folds were reused after v1 diagnosis; the detector best.pt was selected on its validation fold. This is not a pristine test estimate.",
            "Exact teammate OOF is unavailable; the leaderboard submission and its 0.6324079 score are not reproduced.",
            "Secondary thresholds and synthetic palettes are reported descriptively; no outer-fold winner is selected.",
            "INFERNO/MAGMA are synthetic transformations of the same images, not independent real pseudocolor validation.",
            "No F1_TEXT or total competition score is evaluated, and no submission or production replacement is made.",
        ]}


def table(metrics_by_name):
    lines = ["| 方法 | TIoU_hotspot | TIoU_solar_panel | TIoU_crack | F1_TIoU |", "|---|---:|---:|---:|---:|"]
    for name, row in metrics_by_name.items():
        lines.append("| " + NAMES[name] + " | " + " | ".join(f"{row[key]:.6f}" for key in METRICS) + " |")
    return lines


def render_markdown(summary):
    encoder = summary["config"]["encoder"]
    lines = ["# 預訓練視覺特徵：相同五折驗證", "",
        f"本次使用 `{encoder['encoder']}` 預訓練特徵，凍結視覺 backbone，只訓練正則化線性分類頭。這不是完整模型微調。原有 64×32 crop 放大至 {encoder['resize'][0]}×{encoder['resize'][1]}，不會補回原圖細節。", "",
        "兩組新方法分別只用競賽資料訓練分類頭，以及聯合加入外部 IR 資料。後者不是先外部預訓練再競賽微調；外部資料在分類頭訓練中的總權重為 "
        f"{summary['config']['external_weight']:.0%}。兩者使用相同五折、相同內層校準 fold 與固定 OOF 面板輪廓，EO 輸出完全保留。", "",
        "## 主要比較：legacy_grid", "", "主要門檻政策事先固定為與 v1 相同的內層校準網格，以下表格是判斷候選是否優於固定偵測器的依據。", ""]
    lines += table(summary["primary_metrics"])
    for method in METHODS:
        verdict = summary["candidate_verdicts"][method]
        delta = summary["deltas"][method]["minus_fixed_detector"]
        decision = "僅通過 OOF 候選條件，仍須隊友完整流程驗證" if verdict["passes_primary_gate"] else "未通過候選條件，不替換現有決策"
        lines += ["", f"**{NAMES[method]}：{decision}。** 相對固定原偵測器，hotspot TIoU {delta['TIoU_hotspot']:+.6f}，F1_TIoU {delta['F1_TIoU']:+.6f}。"]
    delta = summary["deltas"]["external_joint_minus_pretrained_official"]
    lines += ["", f"在相同預訓練特徵下，加入外部資料的主要比較差值：hotspot TIoU **{delta['TIoU_hotspot']:+.6f}**，F1_TIoU **{delta['F1_TIoU']:+.6f}**。", "",
              "| outer fold | 校準 fold | 原偵測器 hotspot | 預訓練＋競賽 | 預訓練＋競賽／外部 |", "|---|---|---:|---:|---:|"]
    for fold in summary["folds"]:
        lines.append(f"| {fold['outer_fold']} | {fold['calibration_fold']} | {fold['fixed_detector']['TIoU_hotspot']:.6f} | "
                     f"{fold['methods']['pretrained_official']['primary']['TIoU_hotspot']:.6f} | {fold['methods']['pretrained_external_joint']['primary']['TIoU_hotspot']:.6f} |")
    for policy, title in (("fixed_0.5", "固定 0.5"), ("exact_calibration", "內層精確校準")):
        lines += ["", f"## 次要診斷：{title}", "", "這是另列的預定政策，不從外層結果挑最佳門檻，也不拿它取代主要比較的採用判準。", ""]
        lines += table(summary["secondary_metrics"][policy])
    diagnosis = summary["v1_diagnosis"]
    first = next(row for row in diagnosis["official_only"] if row["fold"] == 0)
    lines += ["", "## 原小型 CNN 為何接近零分", "",
        f"標籤／索引檢查涵蓋 {diagnosis['label_audit']['all_gt_records_checked']:,} 筆，錯誤 {len(diagnosis['label_audit']['mismatches'])} 筆；另從原圖重製 27 個 crop，標籤與像素均吻合，未發現標籤反轉或 crop 損壞。", "",
        f"問題集中在跨拍攝群組泛化及校準失效。例如 fold0 訓練 AP={first['train_ap']:.4f}、校準 AP={first['calibration_ap']:.4f}，外層 AP={first['outer']['ap']:.4f}、AUC={first['outer']['auc']:.4f}；已有正確面板候選框的熱斑仍被分類成正常。", "",
        "舊門檻網格最低為 0.02，部分校準群組的熱斑分數全部低於它，全部門檻 F1 都是零時又選到 1，造成漏報。不過只改精確內層校準也無法解決群組間的分數漂移：原小型 CNN 的 hotspot TIoU 從 0.006667 只到 0.009544；固定 0.5 是 0.065435，仍低於固定偵測器。", "",
        "[完整 v1 診斷](../diagnosis_v1/report.md)；[來源 crop 與預測概率圖](../diagnosis_v1/source_crop_audit.png)。fold4 沒有 hotspot GT，該 fold 的 AP/AUC 不定義。", "",
        "## 驗證範圍", "",
        "已核對五折完整性、與 v1 相同的群組切分、面板幾何／EO 雜湊，以及各 fold 的物件數和 precision／recall 加權匯總是否等於 pooled 指標。不是直接平均五個 fold 的 F1。", "",
        "這批開發 fold 在 v1 診斷後再次使用，原偵測器的 best.pt 亦使用過其驗證 fold 選權重，因此不能視為全新未接觸的測試。v2 的固定色盤訓練副本與 v1 隨機增強也不同，結果是整體流程比較，不能把所有差異只歸因於 backbone。", "",
        "INFERNO／MAGMA 的逐折與匯總結果保存在 summary.json，只是同批官方影像的合成壓力測試，不能證明真實橘紅色 IR 的泛化。尚缺隊友最高分提交的等同 OOF 驗證；沒有評估 F1_TEXT 或競賽總分，也沒有替換或提交任何正式預測。", ""]
    if "source" in summary:
        lines += [f"來源：`{summary['source']}`", f"SHA-256：`{summary['source_sha256']}`", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/pretrained_v2")
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1/comparison.json")
    parser.add_argument("--diagnosis", type=Path, default=ROOT / "outputs/ir_hotspot/diagnosis_v1/diagnosis.json")
    args = parser.parse_args()
    source = args.run / "comparison.json"
    if not source.is_file():
        raise FileNotFoundError(f"Completed comparison.json required: {source}")
    raw, ref_raw, diagnosis_raw = source.read_bytes(), args.reference.read_bytes(), args.diagnosis.read_bytes()
    report = json.loads(raw)
    if report["config"]["reference_sha256"] != hashlib.sha256(ref_raw).hexdigest():
        raise ValueError("Reference file changed from the comparison's recorded hash")
    reference = json.loads(ref_raw)
    if report["reference"] != reference["pooled"]:
        raise ValueError("Embedded reference pooled metrics differ from source")
    summary = build_summary(report, reference, json.loads(diagnosis_raw))
    summary.update({"source": str(source.resolve()), "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "reference_source": str(args.reference.resolve()), "reference_sha256": hashlib.sha256(ref_raw).hexdigest(),
                    "diagnosis_source": str(args.diagnosis.resolve()), "diagnosis_sha256": hashlib.sha256(diagnosis_raw).hexdigest()})
    (args.run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.run / "results.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"run": str(args.run.resolve()), "verification": summary["verification"],
                      "candidate_verdicts": summary["candidate_verdicts"], "deltas": summary["deltas"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
